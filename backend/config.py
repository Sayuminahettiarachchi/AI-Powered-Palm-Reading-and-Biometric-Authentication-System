"""Configuration management for AI-Powered Palm Reading & Intelligent Chatbot Application."""

import json
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
RUNTIME_CONFIG_PATH = BASE_DIR / ".runtime_config.json"

load_dotenv(ENV_PATH)

MODEL_PATH = BASE_DIR / "models" / "palm_yolo_best.pt"
FRONTEND_DIR = BASE_DIR / "frontend"
ASSETS_DIR = FRONTEND_DIR / "assets"
SAMPLE_PALMS_DIR = ASSETS_DIR / "sample_palms"

# Academic & Responsible AI Disclaimer (Required by NIBM ICA 01 Page 1, 3, 6)
ACADEMIC_DISCLAIMER_EN = (
    "Academic & Cultural Note: Palmistry (Chiromancy) is a traditional cultural and entertainment "
    "practice, NOT a scientifically validated method for predicting personality, health, wealth, "
    "relationships, or future events. All generated interpretations are for educational and "
    "entertainment purposes only and must not be used for medical, financial, employment, "
    "relationship, or other consequential decisions."
)

ACADEMIC_DISCLAIMER_SI = (
    "ශාස්ත්‍රීය සහ සංස්කෘතික සටහන: හස්ත රේඛා ශාස්ත්‍රය (Palmistry) යනු සාම්ප්‍රදායික සංස්කෘතික සහ විනෝදාස්වාද ක්‍රමවේදයක් පමණක් වන අතර, "
    "පෞරුෂය, සෞඛ්‍යය, ධනය, සබඳතා හෝ අනාගත සිදුවීම් පුරෝකථනය කිරීම සඳහා විද්‍යාත්මකව තහවුරු කරන ලද ක්‍රමයක් නොවේ. "
    "මෙමගින් ලබා දෙන සියලුම විග්‍රහයන් අධ්‍යාපනික සහ විනෝදාස්වාද අරමුණු සඳහා පමණක් වන අතර වෛද්‍ය, මූල්‍ය හෝ වෙනත් තීරණ ගැනීම සඳහා භාවිතා නොකළ යුතුය."
)

# Supported current models (per Google GenAI SDK >= 2.30.1 & OpenAI SDK & DeepSeek)
DEPRECATED_GEMINI_PREFIXES = ("gemini-2.5", "gemini-2.0", "gemini-1.5")
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"


class AppConfig:
    """Manages runtime LLM provider and API key settings without exposing keys in code."""

    def __init__(self) -> None:
        self.provider: str = os.getenv("LLM_PROVIDER", "deepseek").strip().lower()
        self.gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
        self.openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()
        self.deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.gemini_model: str = self._sanitize_gemini_model(
            os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        )
        self.openai_model: str = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()
        self.deepseek_model: str = os.getenv("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL).strip()
        self.deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip()
        self._load_runtime_config()

    def _sanitize_gemini_model(self, model_name: str) -> str:
        if not model_name or any(model_name.startswith(p) for p in DEPRECATED_GEMINI_PREFIXES):
            return DEFAULT_GEMINI_MODEL
        return model_name

    def _load_runtime_config(self) -> None:
        if RUNTIME_CONFIG_PATH.exists():
            try:
                data = json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
                if data.get("provider"):
                    self.provider = data["provider"].strip().lower()
                if data.get("gemini_api_key"):
                    self.gemini_api_key = data["gemini_api_key"].strip()
                if data.get("openai_api_key"):
                    self.openai_api_key = data["openai_api_key"].strip()
                if data.get("deepseek_api_key"):
                    self.deepseek_api_key = data["deepseek_api_key"].strip()
                if data.get("gemini_model"):
                    self.gemini_model = self._sanitize_gemini_model(data["gemini_model"].strip())
                if data.get("openai_model"):
                    self.openai_model = data["openai_model"].strip()
                if data.get("deepseek_model"):
                    self.deepseek_model = data["deepseek_model"].strip()
                if data.get("deepseek_base_url"):
                    self.deepseek_base_url = data["deepseek_base_url"].strip()
            except Exception:
                pass

    def update(
        self,
        provider: str | None = None,
        gemini_api_key: str | None = None,
        openai_api_key: str | None = None,
        deepseek_api_key: str | None = None,
        gemini_model: str | None = None,
        openai_model: str | None = None,
        deepseek_model: str | None = None,
        deepseek_base_url: str | None = None,
    ) -> None:
        if provider:
            self.provider = provider.strip().lower()
        if gemini_api_key is not None and gemini_api_key.strip() != "":
            self.gemini_api_key = gemini_api_key.strip()
            os.environ["GEMINI_API_KEY"] = self.gemini_api_key
        if openai_api_key is not None and openai_api_key.strip() != "":
            self.openai_api_key = openai_api_key.strip()
            os.environ["OPENAI_API_KEY"] = self.openai_api_key
        if deepseek_api_key is not None and deepseek_api_key.strip() != "":
            self.deepseek_api_key = deepseek_api_key.strip()
            os.environ["DEEPSEEK_API_KEY"] = self.deepseek_api_key
        if gemini_model:
            self.gemini_model = self._sanitize_gemini_model(gemini_model.strip())
        if openai_model:
            self.openai_model = openai_model.strip()
        if deepseek_model:
            self.deepseek_model = deepseek_model.strip()
        if deepseek_base_url:
            self.deepseek_base_url = deepseek_base_url.strip()

        try:
            RUNTIME_CONFIG_PATH.write_text(
                json.dumps(
                    {
                        "provider": self.provider,
                        "gemini_api_key": self.gemini_api_key,
                        "openai_api_key": self.openai_api_key,
                        "deepseek_api_key": self.deepseek_api_key,
                        "gemini_model": self.gemini_model,
                        "openai_model": self.openai_model,
                        "deepseek_model": self.deepseek_model,
                        "deepseek_base_url": self.deepseek_base_url,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except Exception:
            pass

    def get_active_key(self) -> str:
        if self.provider == "openai":
            return self.openai_api_key or os.getenv("OPENAI_API_KEY", "").strip()
        if self.provider == "deepseek":
            return self.deepseek_api_key or os.getenv("DEEPSEEK_API_KEY", "").strip()
        return self.gemini_api_key or os.getenv("GEMINI_API_KEY", "").strip()

    def has_valid_key(self) -> bool:
        if self.provider == "openai":
            return bool(self.openai_api_key or os.getenv("OPENAI_API_KEY", "").strip())
        if self.provider == "deepseek":
            return bool(self.deepseek_api_key or os.getenv("DEEPSEEK_API_KEY", "").strip())
        if self.provider == "gemini":
            return bool(self.gemini_api_key or os.getenv("GEMINI_API_KEY", "").strip())
        return bool(self.gemini_api_key or self.openai_api_key or self.deepseek_api_key)

    def to_public_dict(self) -> dict:
        """Returns safe status without exposing raw API keys."""
        gem_key = self.gemini_api_key or os.getenv("GEMINI_API_KEY", "").strip()
        oai_key = self.openai_api_key or os.getenv("OPENAI_API_KEY", "").strip()
        dsk_key = self.deepseek_api_key or os.getenv("DEEPSEEK_API_KEY", "").strip()
        return {
            "provider": self.provider,
            "gemini_configured": bool(gem_key),
            "gemini_key_masked": f"{gem_key[:4]}...{gem_key[-4:]}" if len(gem_key) >= 8 else ("Configured" if gem_key else ""),
            "openai_configured": bool(oai_key),
            "openai_key_masked": f"{oai_key[:4]}...{oai_key[-4:]}" if len(oai_key) >= 8 else ("Configured" if oai_key else ""),
            "deepseek_configured": bool(dsk_key),
            "deepseek_key_masked": f"{dsk_key[:4]}...{dsk_key[-4:]}" if len(dsk_key) >= 8 else ("Configured" if dsk_key else ""),
            "gemini_model": self.gemini_model,
            "openai_model": self.openai_model,
            "deepseek_model": self.deepseek_model,
            "deepseek_base_url": self.deepseek_base_url,
            "yolo_model_loaded": MODEL_PATH.exists(),
            "yolo_model_path": str(MODEL_PATH.name),
        }


app_config = AppConfig()
