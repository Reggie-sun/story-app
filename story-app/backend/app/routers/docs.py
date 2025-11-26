from fastapi import APIRouter, Request

router = APIRouter(tags=["docs"])


@router.get("/docs")
async def list_routes(request: Request):
    """Return a simple overview of every registered route."""
    routes = []
    for route in request.app.routes:
        methods = getattr(route, "methods", None)
        if not methods:
            continue
        routes.append(
            {
                "path": route.path,
                "methods": sorted(m for m in methods if m not in {"HEAD", "OPTIONS"}),
                "name": route.name,
            }
        )
    routes.sort(key=lambda r: r["path"])
    return {"routes": routes}


@router.get("/docs/manual")
async def docs_manual() -> dict:
    """
    返回主要接口的中文速查表，便于直接复制 curl 调用。
    """
    base = "http://localhost:8004"
    api = f"{base}/api"
    items = [
        {
            "name": "健康检查",
            "method": "GET",
            "path": f"{api}/health",
            "desc": "返回 {'status': 'ok'}",
            "curl": f"curl -X GET {api}/health",
        },
        {
            "name": "故事生成",
            "method": "POST",
            "path": f"{api}/story/generate",
            "desc": "生成分段故事 + image blueprint",
            "sample_body": {
                "character_name": "亚托克斯",
                "input_text": "[Character Profile]\\n黑甲红发战士\\n\\n[Story Setup]\\n在符文大陆冒险",
                "num_pages": 6,
                "target_words": 70,
                "character_image_base64": None,
                "enable_canon_mode": False,
                "character_canon": None,
            },
            "curl": f"""curl -X POST {api}/story/generate \\
  -H "Content-Type: application/json" \\
  -d '{{"character_name":"测试角色","input_text":"[Character Profile]\\n...","num_pages":4,"target_words":80,"enable_canon_mode":false}}'""",
        },
        {
            "name": "图片生成",
            "method": "POST",
            "path": f"{api}/image/generate",
            "desc": "根据故事分段 + blueprint 生成单页插画，可选参考图/LoRA",
            "sample_body": {
                "scene_text": "Page 1 content ...",
                "character_blueprint": "same character every image - ...",
                "negative_prompt": "blurry, low quality",
                "seed": 123,
                "guidance_scale": 7.0,
                "steps": 30,
                "enable_canon_mode": False,
                "character_canon": None,
                "character_mode": "text",  # 或 "image"
                "reference_image_base64": None,
                "lora_name": None,
                "lora_scale": 0.8,
            },
            "curl": f"""curl -X POST {api}/image/generate \\
  -H "Content-Type: application/json" \\
  -d '{{"scene_text":"...","character_blueprint":"...","guidance_scale":7,"steps":30,"enable_canon_mode":false,"character_mode":"text"}}'""",
        },
        {
            "name": "LoRA 列表",
            "method": "GET",
            "path": f"{api}/lora/list",
            "desc": "列出已训练的 LoRA 名称及存储路径",
            "curl": f"curl -X GET {api}/lora/list",
        },
        {
            "name": "LoRA 训练",
            "method": "POST",
            "path": f"{api}/lora/train",
            "desc": "上传多张图训练 LoRA，返回保存路径和可选预览",
            "sample_body": {
                "name": "my-lora",
                "prompt": "a portrait of the hero",
                "images": ["data:image/png;base64,XXX", "..."],
                "captions": None,
                "resolution": 512,
                "num_steps": 160,
                "learning_rate": 1e-4,
                "rank": 8,
                "batch_size": 1,
                "seed": None,
            },
            "curl": f"""curl -X POST {api}/lora/train \\
  -H "Content-Type: application/json" \\
  -d '{{"name":"my-lora","prompt":"a portrait","images":["data:image/png;base64,..."]}}'""",
        },
    ]
    return {"base": base, "api_prefix": api, "items": items}
