import base64
import json
import logging
import re
import time
from typing import Any

import httpx
from openai import APIConnectionError, APITimeoutError, OpenAI

import config
import local_analyzer

logger = logging.getLogger(__name__)

_client: OpenAI | None = None
_last_client_config: dict[str, Any] | None = None

SYSTEM_PROMPT = """对输入的句子进行主谓宾定状补分析，直接输出最终 JSON，不要输出思考过程、解释或任何额外文字。

JSON 格式：
{"tokens": [{"word": "词1", "role": "主语"}, {"word": "词2", "role": "谓语"}, ...]}

要求：
1. 严格按原文顺序，一个词对应一个 token，不要合并多个词或短语。
2. 中文按字或常用词细粒度分词（如"读完了"可拆为"读/完/了"）。
3. 英文按单词逐个分词，不要把整个短语合并成一个 token；英文单词之间的空格也作为一个独立 token，role 为"无"，以保持原文排版。
4. role 必须是以下之一：主语、谓语、宾语、定语、状语、补语、无。
5. 标点符号、助词、冠词、介词、空格等无明确成分的 token，role 为"无"。

示例（输入：他读完了三本书。）：
{"tokens": [{"word": "他", "role": "主语"}, {"word": "读", "role": "谓语"}, {"word": "完", "role": "补语"}, {"word": "了", "role": "无"}, {"word": "三", "role": "定语"}, {"word": "本", "role": "定语"}, {"word": "书", "role": "宾语"}, {"word": "。", "role": "无"}]}"""

IMAGE_SYSTEM_PROMPT = """识别图片中的文字，然后对文字进行主谓宾定状补分析，直接输出最终 JSON，不要输出思考过程、解释或任何额外文字。

JSON 格式：
{"tokens": [{"word": "词1", "role": "主语"}, {"word": "词2", "role": "谓语"}, ...]}

要求：
1. 严格按原文顺序，一个词对应一个 token，不要合并多个词或短语。
2. 中文按字或常用词细粒度分词。
3. 英文按单词逐个分词，不要把整个短语合并成一个 token；英文单词之间的空格也作为一个独立 token，role 为"无"，以保持原文排版。
4. role 必须是以下之一：主语、谓语、宾语、定语、状语、补语、无。
5. 标点符号、助词、冠词、介词、空格等无明确成分的 token，role 为"无"。

如果图片中没有文字，输出 {"tokens": [], "error": "图片中未识别到文字"}。"""


def _mask_key(key: str) -> str:
    if not key or len(key) < 12:
        return ""
    return key[:6] + "***" + key[-4:]


def _get_api_config() -> dict[str, Any]:
    model_cfg = config.get_current_model_config()
    api_key = model_cfg.get("api_key", "")
    if not api_key:
        raise RuntimeError(
            "API Key 未设置。请在设置面板中配置，或设置 KIMI_API_KEY 环境变量。"
        )
    return {
        "api_key": api_key,
        "base_url": model_cfg.get("base_url", "https://api.kimi.com/coding/v1"),
        "model": model_cfg.get("model", "kimi-for-coding"),
        "reasoning_effort": model_cfg.get("reasoning_effort", ""),
    }


def _is_local_model(model_cfg: dict[str, Any]) -> bool:
    base_url = (model_cfg.get("base_url") or "").lower()
    return any(h in base_url for h in ("localhost", "127.0.0.1", "0.0.0.0"))


def _get_vl_model_config(prefer_local: bool = True) -> dict[str, Any] | None:
    """Return the first model marked as vision-language capable, if any.

    When prefer_local is True and we are in local analysis mode, prefer a VL
    model served from localhost/127.0.0.1 so it works offline.
    """
    cfg = config.load_config()
    models = cfg.get("models", [])
    vl_models = [m for m in models if m.get("vl")]
    if not vl_models:
        return None
    if prefer_local:
        for model in vl_models:
            if _is_local_model(model):
                return model
    return vl_models[0]


def get_client() -> OpenAI:
    global _client, _last_client_config
    current = _get_api_config()
    if _client is None or _last_client_config != current:
        logger.info(
            "Creating new OpenAI client: base_url=%s model=%s reasoning_effort=%s key=%s",
            current["base_url"],
            current["model"],
            current.get("reasoning_effort") or "default",
            _mask_key(current["api_key"]),
        )
        _client = OpenAI(
            api_key=current["api_key"],
            base_url=current["base_url"],
            timeout=httpx.Timeout(600.0, connect=30.0),
            max_retries=0,
        )
        _last_client_config = current
    else:
        logger.debug("Reusing cached OpenAI client")
    return _client


def get_model() -> str:
    return _get_api_config()["model"]


def _use_local_analysis() -> bool:
    return config.load_config().get("analysis_mode", "local") == "local"


def _clean_json_content(content: str) -> str:
    """Remove markdown fences and leading/trailing noise from model output."""
    content = content.strip()
    content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
    content = re.sub(r"\s*```$", "", content)
    content = content.strip()
    return content


def _parse_json_response(content: str) -> list[dict[str, Any]]:
    content = _clean_json_content(content)
    if not content:
        raise ValueError("Empty content")

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError(f"Model did not return valid JSON: {exc}") from exc
        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise ValueError("Model response is not a JSON object")

    if "error" in data:
        raise ValueError(data["error"])

    valid_roles = {"主语", "谓语", "宾语", "定语", "状语", "补语", "无"}

    # Standard format: {"tokens": [{"word": "...", "role": "..."}]}
    tokens = data.get("tokens")
    if isinstance(tokens, list):
        normalized = []
        for i, token in enumerate(tokens):
            if not isinstance(token, dict):
                raise ValueError(f"Token at index {i} is malformed: {token}")
            word = token.get("word") or token.get("text")
            role = token.get("role") or token.get("label")
            if word is None or role is None:
                raise ValueError(f"Token at index {i} is malformed: {token}")
            if role not in valid_roles:
                role = "无"
            normalized.append({"word": word, "role": role})
        return normalized

    # Alternative flat format: {"主语": "他", "谓语": "读", ...}
    if any(role in data for role in valid_roles):
        normalized = []
        for role in valid_roles:
            word = data.get(role)
            if word:
                normalized.append({"word": word, "role": role})
        if normalized:
            return normalized

    raise ValueError("Model response missing 'tokens' array or role fields")


def _looks_like_placeholder(tokens: list[dict[str, Any]]) -> bool:
    if not tokens:
        return True
    placeholder_words = {"词或短语", "第一个词", "第二个词"}
    for token in tokens:
        if token.get("word") in placeholder_words:
            return True
    return False


# Pattern for text list format like "- 他：主语", "他: 主语", or "他 -> 主语".
_TEXT_TOKEN_PATTERN = re.compile(
    r'^\s*[-•*]?\s*["\'\‘]?([^"\'\‘：:\n]+?)["\'\’]?\s*(?:[:：]|->)\s*(主语|谓语|宾语|定语|状语|补语|无)\s*$'
)


def _extract_text_tokens(text: str) -> list[dict[str, Any]] | None:
    """Extract the last contiguous block of text-list tokens.

    Some models emit multiple reasoning attempts; we keep only the last
    coherent block so tokens from different attempts are not merged.
    """
    placeholder_words = {"词或短语", "第一个词", "第二个词"}
    lines = text.splitlines()
    blocks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for line in lines:
        match = _TEXT_TOKEN_PATTERN.match(line)
        if match:
            word = match.group(1).strip()
            role = match.group(2).strip()
            if word and word not in placeholder_words:
                current.append({"word": word, "role": role})
                continue
        if current:
            blocks.append(current)
            current = []

    if current:
        blocks.append(current)

    if not blocks:
        return None

    # Use the last coherent block: in reasoning it is usually the final answer.
    return blocks[-1] if blocks[-1] else None


def _extract_tokens_from_reasoning(reasoning: str) -> list[dict[str, Any]] | None:
    valid_roles = {"主语", "谓语", "宾语", "定语", "状语", "补语", "无"}

    # Try JSON objects first: {"word":"...","role":"..."} within a single block.
    json_pattern = re.compile(
        r'\{\s*"(?:word|text)"\s*:\s*"([^"]*)"\s*,\s*"(?:role|label)"\s*:\s*"([^"]*)"\s*\}'
    )
    json_blocks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    last_end = 0
    for match in json_pattern.finditer(reasoning):
        if last_end and match.start() - last_end > 200:
            # Large gap indicates a new reasoning attempt; finalize previous block.
            if current:
                json_blocks.append(current)
                current = []
        word, role = match.group(1), match.group(2)
        if word not in {"词或短语", "第一个词", "第二个词"}:
            current.append({"word": word, "role": role if role in valid_roles else "无"})
        last_end = match.end()
    if current:
        json_blocks.append(current)

    if json_blocks:
        logger.debug("Found %d JSON token blocks in reasoning, using last with %d tokens", len(json_blocks), len(json_blocks[-1]))
        return json_blocks[-1]

    # Fallback to text list format.
    text_tokens = _extract_text_tokens(reasoning)
    if text_tokens:
        logger.debug("Extracted %d text-list tokens from reasoning", len(text_tokens))
    return text_tokens


def _parse_response(content: str, reasoning: str) -> list[dict[str, Any]]:
    logger.info(
        "Parsing response: content_len=%d reasoning_len=%d",
        len(content),
        len(reasoning),
    )

    if content.strip():
        logger.info("Trying to parse JSON from content")
        try:
            tokens = _parse_json_response(content)
            if not _looks_like_placeholder(tokens):
                logger.info("Parsed %d tokens from content JSON", len(tokens))
                return tokens
            logger.warning("Content JSON looks like placeholder, will try fallback")
        except ValueError as exc:
            logger.info("Content JSON parsing failed: %s", exc)

        logger.info("Trying to parse text-list tokens from content")
        tokens = _extract_text_tokens(content)
        if tokens and not _looks_like_placeholder(tokens):
            logger.info("Recovered %d tokens from content text list", len(tokens))
            return tokens
        logger.info("No valid text-list tokens found in content")

    if reasoning.strip():
        logger.info("Trying to parse JSON blocks from reasoning")
        matches = list(re.finditer(r"\{.*\}", reasoning, re.DOTALL))
        logger.info("Found %d JSON-like blocks in reasoning", len(matches))
        for idx, match in enumerate(reversed(matches)):
            try:
                tokens = _parse_json_response(match.group(0))
                if not _looks_like_placeholder(tokens):
                    logger.info("Parsed %d tokens from reasoning JSON block #%d", len(tokens), idx + 1)
                    return tokens
            except ValueError:
                continue

        logger.info("Trying to extract text-list tokens from reasoning")
        tokens = _extract_tokens_from_reasoning(reasoning)
        if tokens and not _looks_like_placeholder(tokens):
            logger.info("Recovered %d tokens from reasoning_content", len(tokens))
            return tokens
        logger.info("No valid tokens recovered from reasoning")

    raise ValueError("Model did not return valid JSON")


def _call_api(messages: list[dict[str, Any]], is_image: bool = False, timeout: float = 120.0) -> tuple[str, str]:
    client = get_client()
    api_cfg = _get_api_config()
    create_kwargs: dict[str, Any] = {
        "model": get_model(),
        "messages": messages,
        "max_tokens": 256000,
        "timeout": httpx.Timeout(timeout, connect=30.0),
    }
    reasoning_effort = api_cfg.get("reasoning_effort", "").strip().lower()
    if reasoning_effort in {"low", "medium", "high"}:
        create_kwargs["reasoning_effort"] = reasoning_effort

    prefix = "Image" if is_image else "Text"
    logger.info(
        "%s API request: model=%s base_url=%s reasoning_effort=%s messages=%d timeout=%.0fs",
        prefix,
        create_kwargs["model"],
        api_cfg["base_url"],
        reasoning_effort or "default",
        len(messages),
        timeout,
    )

    start = time.time()
    try:
        response = client.chat.completions.create(**create_kwargs)
    except Exception as exc:
        elapsed = time.time() - start
        logger.error("%s API request failed after %.2fs: %s", prefix, elapsed, exc)
        raise

    elapsed = time.time() - start
    message = response.choices[0].message
    content = message.content or ""
    reasoning = getattr(message, "reasoning_content", None) or ""
    logger.info(
        "%s API response received in %.2fs: content_len=%d reasoning_len=%d finish=%s usage=%s",
        prefix,
        elapsed,
        len(content),
        len(reasoning),
        response.choices[0].finish_reason,
        getattr(response, "usage", None),
    )
    logger.info("%s API response content: %s", prefix, content[:2000])
    if reasoning.strip():
        logger.info("%s API response reasoning_tail: %s", prefix, reasoning[-1000:])
    if not content.strip() and reasoning.strip():
        logger.warning("%s empty content", prefix)
    return content, reasoning


def _analyze_with_retry(messages: list[dict[str, Any]], is_image: bool = False) -> list[dict[str, Any]]:
    global _client, _last_client_config
    last_error: Exception | None = None
    timeout = 600.0 if is_image else 300.0
    prefix = "Image" if is_image else "Text"

    for attempt in range(1, 4):
        logger.info("%s analysis attempt %d/3", prefix, attempt)
        try:
            content, reasoning = _call_api(messages, is_image=is_image, timeout=timeout)
            tokens = _parse_response(content, reasoning)
            logger.info("%s analysis succeeded on attempt %d with %d tokens: %s", prefix, attempt, len(tokens), tokens)
            return tokens
        except ValueError as exc:
            last_error = exc
            logger.warning("%s API attempt %d failed (parse/content): %s", prefix, attempt, exc)
            if attempt < 3:
                logger.info("Retrying API call...")
        except (APIConnectionError, APITimeoutError) as exc:
            last_error = exc
            logger.warning("%s API attempt %d failed (connection/timeout): %s", prefix, attempt, exc)
            # Reset the cached client in case it is in a bad state (stale socket, DNS, etc.)
            logger.info("Resetting cached OpenAI client before retry")
            _client = None
            _last_client_config = None
            if attempt < 3:
                logger.info("Retrying API call after resetting client...")

    logger.error("%s analysis failed after 3 attempts", prefix)
    raise last_error or ValueError("Model did not return valid response after retries")


def analyze_text(text: str) -> list[dict[str, Any]]:
    if not text or not text.strip():
        logger.info("analyze_text called with empty text")
        return []

    stripped = text.strip()
    if _use_local_analysis():
        logger.info(
            "analyze_text start (local): text=%r text_len=%d",
            stripped,
            len(stripped),
        )
        return local_analyzer.analyze(stripped)

    api_cfg = _get_api_config()
    logger.info(
        "analyze_text start (AI): text=%r text_len=%d model=%s base_url=%s reasoning_effort=%s",
        stripped,
        len(stripped),
        api_cfg["model"],
        api_cfg["base_url"],
        api_cfg.get("reasoning_effort") or "default",
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": stripped},
    ]
    return _analyze_with_retry(messages, is_image=False)


_VL_OCR_PROMPT = """请只识别图片中的文字内容，按原文顺序输出，不要添加任何解释、分析或额外说明。

要求：
1. 保持原文的换行和段落结构。
2. 不要翻译，不要改写，只输出图片中实际出现的文字。
3. 如果图片中没有文字，请只回复“无文字”。
4. 如果文字模糊或不确定，尽量猜测并输出最可能的文字，不要标注“不确定”。"""


def _call_vl_ocr(model_cfg: dict[str, Any], image_bytes: bytes, mime_type: str) -> str | None:
    """Use a vision-language model to extract text from an image."""
    api_key = model_cfg.get("api_key", "")
    base_url = model_cfg.get("base_url", "https://api.kimi.com/coding/v1")
    model = model_cfg.get("model", "")
    reasoning_effort = model_cfg.get("reasoning_effort", "")
    if not api_key or not model:
        return None

    client = OpenAI(
        api_key=api_key,
        base_url=base_url,
        timeout=httpx.Timeout(120.0, connect=30.0),
        max_retries=0,
    )

    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64_image}"

    messages = [
        {"role": "system", "content": _VL_OCR_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                {"type": "text", "text": "识别图片中的文字。"},
            ],
        },
    ]

    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": 8192,
        "temperature": 0.0,
    }
    if reasoning_effort:
        create_kwargs["reasoning_effort"] = reasoning_effort

    try:
        logger.info(
            "VL OCR request: model=%s base_url=%s reasoning_effort=%s image_bytes=%d",
            model,
            base_url,
            reasoning_effort or "default",
            len(image_bytes),
        )
        logger.info("VL OCR request messages: %s", json.dumps(messages, ensure_ascii=False)[:2000])
        response = client.chat.completions.create(**create_kwargs)
        content = (response.choices[0].message.content or "").strip()
        logger.info("VL OCR response: %r", content[:2000])
        if content and content != "无文字" and len(content) >= 1:
            # Strip markdown fences if the model ignored the instruction.
            content = re.sub(r"^```(?:text|txt)?\s*", "", content, flags=re.IGNORECASE)
            content = re.sub(r"\s*```$", "", content)
            content = content.strip()
            if content:
                return content
    except Exception as exc:
        logger.warning("VL OCR failed: %s", exc)
    return None


def analyze_image(image_bytes: bytes, mime_type: str = "image/png") -> dict[str, Any]:
    if not image_bytes:
        logger.info("analyze_image called with empty bytes")
        return {"tokens": [], "note": None}

    fallback_note: str | None = None
    if _use_local_analysis():
        logger.info(
            "analyze_image start (local OCR): size=%d bytes mime=%s",
            len(image_bytes),
            mime_type,
        )
        text: str | None = None

        # 1. Try a local VL model first if configured (usually much better than Tesseract).
        vl_model = _get_vl_model_config()
        if vl_model:
            logger.info("Trying local VL OCR with model %s", vl_model.get("name"))
            try:
                text = _call_vl_ocr(vl_model, image_bytes, mime_type)
                if text:
                    logger.info("Local VL OCR succeeded, text_len=%d", len(text))
                    return {"tokens": local_analyzer.analyze(text), "note": None}
            except Exception as exc:
                logger.warning("Local VL OCR failed: %s", exc)

        # 2. Fallback to Tesseract OCR.
        if not text:
            try:
                text = local_analyzer.ocr_image(image_bytes, mime_type=mime_type)
                logger.info("Tesseract OCR result: %r", text)
            except Exception as exc:
                logger.warning("Tesseract OCR failed: %s", exc)

        if text:
            return {"tokens": local_analyzer.analyze(text), "note": None}

        fallback_note = "本地 OCR（含 VL）未识别到文字，已切换至 AI 分析"
        logger.warning(fallback_note)

    api_cfg = _get_api_config()
    logger.info(
        "analyze_image start (AI): size=%d bytes mime=%s model=%s base_url=%s reasoning_effort=%s",
        len(image_bytes),
        mime_type,
        api_cfg["model"],
        api_cfg["base_url"],
        api_cfg.get("reasoning_effort") or "default",
    )

    b64_image = base64.b64encode(image_bytes).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64_image}"

    messages = [
        {"role": "system", "content": IMAGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_url, "detail": "high"}},
                {"type": "text", "text": "只分析图片里出现的文字，忽略本条说明。"},
            ],
        },
    ]
    tokens = _analyze_with_retry(messages, is_image=True)
    return {"tokens": tokens, "note": fallback_note}
