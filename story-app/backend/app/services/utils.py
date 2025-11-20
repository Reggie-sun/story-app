from __future__ import annotations

import json
import re
from typing import Dict, List, Optional, Set, Tuple


PAGE_PREFIX_PATTERN = re.compile(r"^Page\s*\d+\b", flags=re.IGNORECASE)
PAGE_PREFIX_STRIP = re.compile(r"^Page\s*\d+\s*(?:[:：\-–—\.])?\s*", flags=re.IGNORECASE)


def trim_words(text: str, max_words: int = 90) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def parse_pages(text: str) -> List[str]:
    if not text:
        return []
    cleaned = re.sub(r"\n{2,}The End\s*$", "", text.strip(), flags=re.IGNORECASE | re.MULTILINE)
    parts = re.split(r"(?=^Page\s*\d+\b)", cleaned, flags=re.MULTILINE | re.IGNORECASE)
    pages: List[str] = []
    for segment in parts:
        chunk = segment.strip()
        if not chunk:
            continue
        if not PAGE_PREFIX_PATTERN.match(chunk):
            continue
        pages.append(chunk)
    if pages:
        return pages
    return [segment.strip() for segment in re.split(r"\n{2,}", cleaned) if segment.strip()]


def strip_page_prefix(text: str) -> str:
    return PAGE_PREFIX_STRIP.sub("", text.strip(), count=1)


def collect_story_pages(text: str, num_pages: int, character_name: str = "") -> List[str]:
    """
    Parse the model output into usable page chunks while skipping empty pages.
    Falls back to general paragraph splitting to ensure callers receive content.
    """
    if not text or num_pages <= 0:
        return []
    stripped = text.strip()
    if not stripped:
        return []
    cleaned_text = re.sub(
        r"\n{2,}The End\s*$", "", stripped, flags=re.IGNORECASE | re.MULTILINE
    )
    pages: List[str] = []
    seen: Set[str] = set()
    name_norm = character_name.strip().lower()

    def _push(segment: str, *, require_character: bool = False):
        body = strip_page_prefix(segment).strip()
        if not body:
            return
        normalized = re.sub(r"\s+", " ", body).lower()
        if require_character and name_norm and name_norm not in normalized:
            return
        if normalized in seen:
            return
        seen.add(normalized)
        pages.append(body)

    for segment in parse_pages(text):
        _push(segment)
        if len(pages) >= num_pages:
            return pages[:num_pages]

    for segment in re.split(r"\n{2,}", cleaned_text):
        _push(segment, require_character=True)
        if len(pages) >= num_pages:
            return pages[:num_pages]

    if not pages:
        fallback = strip_page_prefix(cleaned_text).strip() or cleaned_text
        if fallback:
            pages.append(fallback)
    return pages[:num_pages]


def unpack_model_output(raw: str) -> Tuple[str, Optional[Dict]]:
    if not raw:
        return "", None
    txt = raw.strip()

    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        txt = fenced.group(1).strip()

    try:
        data = json.loads(txt)
        if isinstance(data, dict):
            story = data.get("story") or "\n\n".join(str(p) for p in data.get("pages", []))
            return story or raw, data.get("appearance_refs")
    except Exception:
        pass
    return raw, None


def blueprint_from_appearance_refs(
    name: str, refs: Optional[Dict[str, List[str]]]
) -> Optional[str]:
    """
    Build a lightweight visual blueprint when the dedicated blueprint model fails.
    """
    if not name or not refs:
        return None
    traits: List[str] = []
    for key, values in refs.items():
        cleaned_values = [v.strip() for v in values or [] if v and v.strip()]
        if not cleaned_values:
            continue
        label = key.replace("_", " ").strip().title()
        joined = ", ".join(cleaned_values)
        traits.append(f"{label}: {joined}")
    if not traits:
        return None
    return f"same character every image - {name}. " + "; ".join(traits)
