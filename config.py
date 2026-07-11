import json
import os
import uuid
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).parent / "config.json"

DEFAULT_COLORS = {
    "主语": "#dc2626",
    "谓语": "#2563eb",
    "宾语": "#16a34a",
    "定语": "#7c3aed",
    "状语": "#ea580c",
    "补语": "#a16207",
    "无": "#1f2937",
}


def _migrate_legacy_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Convert old single-model config to multi-model config."""
    if "models" in cfg:
        return cfg

    model_id = str(uuid.uuid4())[:8]
    model = {
        "id": model_id,
        "name": cfg.get("model", "kimi-for-coding"),
        "model": cfg.get("model", "kimi-for-coding"),
        "base_url": cfg.get("base_url", "https://api.kimi.com/coding/v1"),
        "api_key": cfg.get("api_key", ""),
    }
    return {
        "current_model": model_id,
        "models": [model],
        "colors": cfg.get("colors", DEFAULT_COLORS.copy()),
        "analysis_mode": cfg.get("analysis_mode", "local"),
    }


def load_config() -> dict[str, Any]:
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            config = _migrate_legacy_config(saved)
            config["colors"] = {**DEFAULT_COLORS, **(config.get("colors") or {})}
            return config
        except (json.JSONDecodeError, IOError):
            pass

    default_model = os.environ.get("KIMI_MODEL", "kimi-for-coding")
    default_api_key = os.environ.get("KIMI_API_KEY", "")
    model_id = str(uuid.uuid4())[:8]
    return {
        "current_model": model_id,
        "models": [
            {
                "id": model_id,
                "name": default_model,
                "model": default_model,
                "base_url": "https://api.kimi.com/coding/v1",
                "api_key": default_api_key,
            }
        ],
        "colors": DEFAULT_COLORS.copy(),
        "analysis_mode": "local",
    }


def save_config(config: dict[str, Any]) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def get_current_model_config() -> dict[str, Any]:
    cfg = load_config()
    current_id = cfg.get("current_model")
    models = cfg.get("models", [])
    for model in models:
        if model.get("id") == current_id:
            return model
    if models:
        return models[0]
    raise RuntimeError("没有可用的模型配置")


def update_config(updates: dict[str, Any]) -> dict[str, Any]:
    config = load_config()
    config.update(updates)
    save_config(config)
    return config
