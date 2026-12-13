"""
הגדרות ספקים ומודלים. החלפת מודל = שינוי כאן (או בחירה בסרגל הצד), לא שינוי בקוד.

המפתחות נקראים ממשתני סביבה (.env במחשב, Secrets ב-Streamlit Cloud), ולעולם לא נכתבים כאן.
שמות המודלים החינמיים משתנים מדי פעם: לפני ההגשה בודקים בעמוד של הספק שהם עדיין קיימים
ותומכים ב-tool calling, וכותבים בדוח את תאריך הבדיקה.
"""
import os

try:  # במחשב המקומי: קורא את .env
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
    },
    "google": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
    },
}

# המודלים שמשווים ביניהם. label = מה שמוצג בסרגל הצד.
# נבדק מול https://console.groq.com/docs/models ו-/docs/deprecations ב-8.12.2026:
# llama-3.3-70b-versatile הושבת בשכבה החינמית (16.8.2026); qwen3.8-27b הוא מודל preview.
MODELS = [
    {"label": "GPT-OSS 120B (Groq)", "provider": "groq", "model": "openai/gpt-oss-120b"},
    {"label": "Qwen 3.8 27B (Groq)", "provider": "groq", "model": "qwen/qwen3.8-27b"},
    {"label": "GPT-OSS 20B (Groq)", "provider": "groq", "model": "openai/gpt-oss-20b"},
    {"label": "Gemini 2.5 Flash (Google)", "provider": "google", "model": "gemini-2.5-flash"},
]

DEFAULT_MODEL_LABEL = MODELS[0]["label"]
MAX_STEPS = 8          # מקסימום סבבים בלולאת הסוכן לשאלה אחת
TEMPERATURE = 0.0
MAX_TOKENS = 1024      # תקרת טוקנים לתשובה. נספרת במכסת הטוקנים לדקה, אז ערך נמוך מונע 429


def get_secret(name: str):
    """Return a secret from environment variables, falling back to Streamlit Secrets."""
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:  # noqa: BLE001
        return None


def model_by_label(label: str) -> dict:
    """Look up a model configuration in MODELS by its UI display label."""
    for model_cfg in MODELS:
        if model_cfg["label"] == label:
            return model_cfg
    raise KeyError(label)


def available_models() -> list[dict]:
    """Return only models whose provider API key is configured."""
    return [m for m in MODELS if get_secret(PROVIDERS[m["provider"]]["key_env"])]
