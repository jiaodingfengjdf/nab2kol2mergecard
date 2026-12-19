"""Configuration loader for NBA2K Online 2 Tactical Breakthrough Agent V3.0."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RULES_FILE = ROOT_DIR / "rules" / "probability_rules_2026.json"
PROMPT_FILE = ROOT_DIR / "prompts" / "system_tactical_v3.md"
SETTINGS_FILE = BACKEND_DIR / "settings.json"
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
LEGACY_FRONTEND_DIR = ROOT_DIR

DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_settings() -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "deepseek": {
            "api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
            "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            "default_model": os.environ.get("DEEPSEEK_DEFAULT_MODEL", "deepseek-flash"),
            "pro_model": os.environ.get("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro"),
            "default_thinking": "enabled",
            "default_reasoning_effort": "high",
            "safety_check_level": "low",
            "user_id": "ol2_private_owner",
        },
        "database": {
            "sqlite_path": str(DATA_DIR / "ol2_tactical_v3.db"),
            "postgres_dsn": os.environ.get(
                "DATABASE_URL",
                "postgresql+psycopg://ol2admin:ol2secret@localhost:5432/ol2_tactical",
            ),
            "mode": os.environ.get("DB_MODE", "sqlite"),
        },
        "auth": {
            "maintainer_token": os.environ.get("ADMIN_TOKEN", "ol2-maintainer-2026"),
        },
        "server": {
            "host": os.environ.get("HOST", "127.0.0.1"),
            "port": int(os.environ.get("PORT", "8008")),
        },
    }
    if SETTINGS_FILE.exists():
        try:
            loaded = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            for section, values in loaded.items():
                if isinstance(values, dict) and isinstance(defaults.get(section), dict):
                    defaults[section].update(values)
                else:
                    defaults[section] = values
        except Exception:
            pass
    # Environment variable override takes top priority when explicitly set
    if os.environ.get("DEEPSEEK_API_KEY"):
        defaults["deepseek"]["api_key"] = os.environ["DEEPSEEK_API_KEY"]
    return defaults


def save_runtime_deepseek_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_settings()
    cfg["deepseek"].update({k: v for k, v in updates.items() if v is not None})
    SETTINGS_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return cfg


def load_rules() -> Dict[str, Any]:
    return json.loads(RULES_FILE.read_text(encoding="utf-8"))


def load_system_prompt() -> str:
    if PROMPT_FILE.exists():
        return PROMPT_FILE.read_text(encoding="utf-8")
    return "你是 NBA2K Online 2 合卡与幸运突破首席量化博弈 Agent V3.0。"
