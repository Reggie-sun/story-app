from __future__ import annotations

import json
import re
from typing import List
import logging

import httpx

from ..config import settings
from ..models.story import StoryPage, StoryRequest, StoryResponse
from .utils import (
    blueprint_from_appearance_refs,
    collect_story_pages,
    trim_words,
    unpack_model_output,
)

SYSTEM_BASE = (
    "You must ensure that each page focuses on the character. "
    "This should be a fairy tale suitable for children, told in lively, simple and imaginative language. "
    "The story must be divided into exactly {num_pages} pages (max 10), clearly numbered. "
    "Each page is a single paragraph with {wmin}-{wmax} words. "
    "Leave two line breaks between pages. The app title goes above Page 1. "
    "Pages are continuous parts of one single story; the main character is active on every page. "
    "Use the same character name on every page. The story ends on the last page and then output an isolated final paragraph \"The End\". "
    "Do not include user input or metadata in the output. "
    "The user's input begins with a [Character Profile] section. Treat it as the single source of truth for appearance, outfit, body type, and personality traits. "
    "Do not contradict or change details from the profile unless the story explicitly describes the change."
)

CANON_RULES = (
    "When character constraints are provided, you MUST: "
    "Only mention appearance that exists in the Character Sheet. "
    "If a detail isn't in the sheet, DO NOT describe that detail. "
    "Focus on actions, feelings, thoughts, environment, and plot continuity. "
    "Do not invent new outfits or body traits unless justified by an explicit in-story event."
)

BLUEPRINT_SYSTEM = (
    "You are a senior visual prompt engineer. Output one concise English prompt (<=60 words), single paragraph of comma phrases. "
    "Stay under ~75 CLIP tokens. "
    "Must include in order of priority: (1) character identity + appearance (face/eyes/hair/skin/body/armor/weapon/props), "
    "(2) explicit pose/action with limb placement and weapon/wing movement (body orientation, head/eye direction, hands and feet), "
    "(3) scene environment + background mood, (4) style/lighting/color palette. "
    "Start with 'same character every image - ' + name; keep single protagonist, no extra characters. "
    "Use cinematic wide/panoramic composition, concrete action verbs, grounded setting, face visible. "
    "Respect the Character Profile details; do not invent new gear or body traits."
)


async def call_ollama(messages: List[dict]) -> str:
    """统一的文本 LLM 调用入口。

    优先使用 DeepSeek Chat API；如果没有配置 API key，则回退到本地 Ollama。
    """

    # 优先 DeepSeek
    if settings.DEEPSEEK_API_KEY:
        url = f"{settings.DEEPSEEK_API_BASE.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": settings.DEEPSEEK_MODEL,
            "messages": messages,
            "stream": False,
        }
        headers = {
            "Authorization": f"Bearer {settings.DEEPSEEK_API_KEY}",
            "Content-Type": "application/json",
        }
        async with httpx.AsyncClient(timeout=300, trust_env=False) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if choices:
            msg = choices[0].get("message") or {}
            return msg.get("content", "")
        return ""

    # 回退：使用本地 Ollama
    url = f"{settings.OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model": settings.OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": 0.6},
    }
    async with httpx.AsyncClient(timeout=300, trust_env=False) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    return data.get("message", {}).get("content", "")


def _strip_data_url(image_b64: str) -> str:
    """去掉 data:image/...;base64, 前缀，只保留纯 base64 字符串。"""
    if not image_b64:
        return image_b64
    if image_b64.startswith("data:") and "," in image_b64:
        return image_b64.split(",", 1)[1].strip()
    return image_b64.strip()


async def call_ollama_multimodal(model: str, prompt: str, images: list[str]) -> str:
    """调用支持图片输入的 Ollama 模型（例如 qwen2.5-vl）。

    这里统一走 /api/chat，与文本版 call_ollama 行为一致：
    - messages: [{"role": "user", "content": prompt, "images": [base64...]}]
    - 返回 JSON 里取 message.content。
    """
    clean_images = [_strip_data_url(img) for img in images if img]
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": clean_images,
            }
        ],
        "stream": False,
    }
    url = f"{settings.OLLAMA_BASE_URL}/api/chat"
    async with httpx.AsyncClient(timeout=300, trust_env=False) as client:
        resp = await client.post(url, json=payload)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:  # type: ignore[name-defined]
            logger.error(
                "Ollama multimodal request failed: %s %s - %s",
                exc.response.status_code,
                exc.request.url if exc.request else url,
                exc.response.text,
            )
            raise
        data = resp.json()
    # /api/chat 返回格式与 call_ollama 一致
    return data.get("message", {}).get("content", "")


logger = logging.getLogger(__name__)

MAX_STORY_RETRIES = 3

FALLBACK_BEATS = [
    "他沿着符文大陆古老的通道探寻失落的力量，并用暗裔屠刀劈开层层阻碍。",
    "他在荒原和森林之间往返，寻找隐藏的盟友与线索，始终保持对前方的警惕。",
    "他回忆起昔日的誓言，提醒自己必须带着荣耀与责任继续前行。",
    "他穿梭在废墟与遗迹之间，感受魔力在空气中流动，随时准备迎接突如其来的挑战。",
    "他在星辰下修整装备，沉思下一步的策略，确保每一次挥剑都准确而有力。",
]

def _shorten(text: str, max_chars: int = 400) -> str:
    if not text:
        return text
    return text[:max_chars]

def _has_story_content(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    if "placeholder" in stripped.lower():
        return False
    if len(stripped) >= 12:
        return True
    words = re.findall(r"\w+", stripped)
    return len(words) >= 8


def _fallback_segment(req: StoryRequest, page_number: int) -> str:
    beat = FALLBACK_BEATS[(page_number - 1) % len(FALLBACK_BEATS)]
    return f"{req.character_name}继续在符文大陆冒险：{beat} 他铭记使命，准备迎接新的挑战。"


async def generate_story(req: StoryRequest) -> StoryResponse:
    # Trim overly long inputs to reduce downstream prompt length for CLIP/SDXL
    req.input_text = _shorten(req.input_text or "", 400)
    req.character_name = _shorten(req.character_name or "", 120)
    story_text = ""
    appearance_refs = None
    page_texts: List[str] = []

    # 如果前端上传了角色参考图，优先尝试视觉模型（看图 + 写故事）；失败则优雅降级为纯文本模式
    if req.character_image_base64:
        prompt = f"""
You are a story-writing model.

First analyze the character in the uploaded image:
- hair color, eye color, outfit/armor, weapons, body shape, special traits.
- Infer a consistent character identity that fits the name.

Then write a fairy tale suitable for children.
Requirements:
- Exactly {req.num_pages} pages, numbered "Page 1", "Page 2", ..., "Page {req.num_pages}".
- Each page is one paragraph.
- Each page has between {max(req.target_words - 10, 40)} and {req.target_words + 10} words.
- The main character name "{req.character_name}" must appear on every page.
- The story should end on Page {req.num_pages}, then output a final isolated line: "The End".

Story setup from user:
{req.input_text}
""".strip()

        vl_model = settings.MULTIMODAL_MODEL or settings.OLLAMA_VL_MODEL
        # 如果配置了 deepseek 的名字，暂不走本地 Ollama，多模态跳过，后续文本模型走 DeepSeek。
        if vl_model and not vl_model.lower().startswith("deepseek"):
            try:
                raw_story = await call_ollama_multimodal(
                    model=vl_model,
                    prompt=prompt,
                    images=[req.character_image_base64],
                )
                story_text, appearance_refs = unpack_model_output(raw_story)
                page_texts = collect_story_pages(story_text, req.num_pages, req.character_name)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Multimodal story generation failed, falling back to text-only model: %s",
                    exc,
                )
                story_text = ""
                appearance_refs = None
                page_texts = []

    # 下面是原来的文本模型 + 重试 + fallback 逻辑。
    system = SYSTEM_BASE.format(
        num_pages=req.num_pages,
        wmin=max(req.target_words - 10, 10),
        wmax=req.target_words + 10,
    )
    if req.enable_canon_mode and req.character_canon:
        canon_blob = json.dumps({"Character Sheet": req.character_canon}, ensure_ascii=False)
        system = f"{system}\n\n{CANON_RULES}\n\n{canon_blob}"

    base_messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": (
                f"Main character name (must appear on each page): {req.character_name}\n{req.input_text}"
            ),
        },
    ]
    last_missing_summary = ""
    success = False

    for attempt in range(MAX_STORY_RETRIES + 1):
        conversation = list(base_messages)
        if attempt > 0:
            detail = last_missing_summary or "some pages"
            conversation.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous attempt failed to provide full content for pages {detail}. "
                        f"Start over and rewrite the entire story from scratch with exactly {req.num_pages} numbered pages. "
                        "Each page must be a complete paragraph that includes the main character name."
                    ),
                }
            )
        # 如果前面视觉模型已经生成了完整故事，第一次循环可以直接用；
        # 否则或后续重试，调用文本模型重写。
        if attempt == 0 and page_texts:
            pass
        else:
            raw = await call_ollama(conversation)
            story_text, appearance_refs = unpack_model_output(raw)
            page_texts = collect_story_pages(story_text, req.num_pages, req.character_name)
        has_all_pages = len(page_texts) >= req.num_pages
        has_meaningful_content = has_all_pages and all(
            _has_story_content(page_texts[i]) for i in range(req.num_pages)
        )
        if has_meaningful_content:
            success = True
            break

        missing_indices = []
        for idx in range(req.num_pages):
            if idx >= len(page_texts) or not _has_story_content(page_texts[idx]):
                missing_indices.append(str(idx + 1))
        last_missing_summary = ", ".join(missing_indices) if missing_indices else "some pages"

    if not success:
        logger.warning(
            "Story generation fallback triggered (missing pages: %s, character=%s)",
            last_missing_summary or "unknown",
            req.character_name,
        )
        fixed_pages: List[str] = []
        for idx in range(req.num_pages):
            if idx < len(page_texts) and _has_story_content(page_texts[idx]):
                fixed_pages.append(page_texts[idx])
            else:
                fixed_pages.append(_fallback_segment(req, idx + 1))
        page_texts = fixed_pages
    else:
        while len(page_texts) < req.num_pages:
            page_texts.append(_fallback_segment(req, len(page_texts) + 1))
    pages = [StoryPage(page=i + 1, text=text) for i, text in enumerate(page_texts)]

    blueprint_messages = [
        {"role": "system", "content": BLUEPRINT_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Name: {req.character_name}\n"
                f"Character Profile:\n{req.input_text}\n"
                f"Story:\n{story_text}\n"
                "Priorities: 1) 角色信息 2) 姿势动作 3) 场景环境 4) 画面风格."
            ),
        },
    ]
    blueprint_raw = await call_ollama(blueprint_messages)
    image_blueprint = trim_words(blueprint_raw.strip(), 60) if blueprint_raw else None
    if not image_blueprint:
        fallback_blueprint = blueprint_from_appearance_refs(req.character_name, appearance_refs)
        if fallback_blueprint:
            image_blueprint = trim_words(fallback_blueprint, 60)

    return StoryResponse(
        pages=pages,
        raw=story_text,
        image_blueprint=image_blueprint,
        appearance_refs=appearance_refs,
    )
