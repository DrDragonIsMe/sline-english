import logging
import os
import time
from typing import Any

from flask import Flask, jsonify, render_template, request

import ai_client
import config
from url_fetch import fetch_text

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


def _mask_key(key: str) -> str:
    if not key or len(key) < 12:
        return ""
    return key[:6] + "***" + key[-4:]


def _mask_models(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe = []
    for m in models:
        copy = m.copy()
        copy["api_key"] = _mask_key(copy.get("api_key", ""))
        safe.append(copy)
    return safe


@app.route("/api/settings", methods=["GET"])
def get_settings():
    """Return current settings (api_key is masked)."""
    cfg = config.load_config()
    safe = {
        "current_model": cfg.get("current_model"),
        "models": _mask_models(cfg.get("models", [])),
        "colors": cfg.get("colors", {}),
        "analysis_mode": cfg.get("analysis_mode", "local"),
    }
    return jsonify(safe)


@app.route("/api/settings", methods=["POST"])
def save_settings():
    """Save settings."""
    data = request.get_json(silent=True) or {}
    current_cfg = config.load_config()
    old_models = {m["id"]: m for m in current_cfg.get("models", [])}

    new_models = []
    for m in data.get("models", []):
        if not isinstance(m, dict) or not m.get("id"):
            continue
        model_id = m["id"]
        old = old_models.get(model_id, {})
        api_key = m.get("api_key", "")
        # If key is masked/empty, preserve original
        if not api_key or "***" in api_key:
            api_key = old.get("api_key", "")
        new_models.append({
            "id": model_id,
            "name": m.get("name", old.get("name", m.get("model", ""))),
            "model": m.get("model", old.get("model", "")),
            "base_url": m.get("base_url", old.get("base_url", "https://api.kimi.com/coding/v1")),
            "api_key": api_key,
            "reasoning_effort": m.get("reasoning_effort", old.get("reasoning_effort", "")),
            "vl": bool(m.get("vl", old.get("vl", False))),
        })

    if not new_models:
        return jsonify({"error": "至少需要保留一个模型"}), 400

    current_model = data.get("current_model")
    if current_model not in {m["id"] for m in new_models}:
        current_model = new_models[0]["id"]

    colors = data.get("colors", {})
    if not isinstance(colors, dict):
        return jsonify({"error": "colors 必须是对象"}), 400
    roles = {"主语", "谓语", "宾语", "定语", "状语", "补语", "无"}
    colors = {k: v for k, v in colors.items() if k in roles}

    analysis_mode = data.get("analysis_mode", "local")
    if analysis_mode not in {"local", "ai"}:
        analysis_mode = "local"

    config.update_config({
        "current_model": current_model,
        "models": new_models,
        "colors": colors,
        "analysis_mode": analysis_mode,
    })
    ai_client._client = None
    ai_client._last_client_config = None
    return jsonify({"status": "ok"})



@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


def _format_tokens(tokens: list[dict[str, Any]]) -> str:
    """Render tokens with role markers into a single string."""
    markers = {
        "主语": ("══", "══"),
        "谓语": ("—", "—"),
        "宾语": ("﹏", "﹏"),
        "定语": ("（", "）"),
        "状语": ("［", "］"),
        "补语": ("＜", "＞"),
    }
    parts = []
    for token in tokens:
        word = token.get("word", "")
        role = token.get("role", "无")
        if role in markers:
            left, right = markers[role]
            parts.append(f"{left}{word}{right}")
        else:
            parts.append(word)
    return "".join(parts)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "文本不能为空"}), 400

    logger.info("[analyze] request from %s, text_length=%d", request.remote_addr, len(text))
    start = time.time()
    try:
        tokens = ai_client.analyze_text(text)
        elapsed = time.time() - start
        marked_text = _format_tokens(tokens)
        logger.info("[analyze] success in %.2fs, tokens=%d, marked_text=%r", elapsed, len(tokens), marked_text)
        return jsonify(
            {
                "tokens": tokens,
                "marked_text": marked_text,
            }
        )
    except Exception as exc:
        elapsed = time.time() - start
        logger.exception("[analyze] failed after %.2fs", elapsed)
        return jsonify({"error": f"分析失败：{exc}"}), 500


@app.route("/api/analyze_image", methods=["POST"])
def analyze_image():
    if "image" not in request.files:
        return jsonify({"error": "请上传图片"}), 400

    image = request.files["image"]
    if image.filename == "":
        return jsonify({"error": "请上传图片"}), 400

    image_bytes = image.read()
    if not image_bytes:
        return jsonify({"error": "图片内容为空"}), 400

    mime_type = image.mimetype or "image/png"
    logger.info("[analyze_image] request from %s, size=%d bytes, mime=%s", request.remote_addr, len(image_bytes), mime_type)
    start = time.time()

    try:
        result = ai_client.analyze_image(image_bytes, mime_type=mime_type)
        tokens = result.get("tokens", [])
        note = result.get("note")
        elapsed = time.time() - start
        marked_text = _format_tokens(tokens)
        logger.info("[analyze_image] success in %.2fs, tokens=%d, note=%r, marked_text=%r", elapsed, len(tokens), note, marked_text)
        response = {
            "tokens": tokens,
            "marked_text": marked_text,
        }
        if note:
            response["note"] = note
        return jsonify(response)
    except Exception as exc:
        elapsed = time.time() - start
        logger.exception("[analyze_image] failed after %.2fs", elapsed)
        return jsonify({"error": f"图片分析失败：{exc}"}), 500


@app.route("/api/fetch_url", methods=["POST"])
def fetch_url():
    data = request.get_json(silent=True) or {}
    url = data.get("url", "").strip()

    if not url:
        return jsonify({"error": "URL 不能为空"}), 400

    logger.info("Fetching URL: %s", url)
    start = time.time()
    try:
        text = fetch_text(url)
        logger.info("URL fetch done in %.2fs, text_length=%d", time.time() - start, len(text))
        return jsonify({"text": text})
    except Exception as exc:
        logger.exception("URL fetch failed after %.2fs", time.time() - start)
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    host = os.environ.get("HOST", "0.0.0.0")
    cfg = config.load_config()
    if not cfg.get("api_key"):
        logger.warning("API Key 未设置，请在设置面板中配置后再使用分析功能")

    try:
        from waitress import serve

        logger.info("Starting production server with waitress on %s:%d", host, port)
        serve(app, host=host, port=port, threads=16)
    except ImportError:
        logger.warning(
            "waitress not installed, falling back to Flask development server"
        )
        app.run(host=host, port=port, debug=False, threaded=True)
