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
MODELS = [
    {"label": "Llama 3.3 70B (Groq)", "provider": "groq", "model": "llama-3.3-70b-versatile"},
    {"label": "GPT-OSS 20B (Groq)", "provider": "groq", "model": "openai/gpt-oss-20b"},
    {"label": "Gemini 2.5 Flash (Google)", "provider": "google", "model": "gemini-2.5-flash"},
]

DEFAULT_MODEL_LABEL = MODELS[0]["label"]
MAX_STEPS = 8          # מקסימום סבבים בלולאת הסוכן לשאלה אחת
TEMPERATURE = 0.0


def get_secret(name: str):
    """קודם משתנה סביבה; אם אין, מנסה Streamlit Secrets."""
    val = os.getenv(name)
    if val:
        return val
    try:
        import streamlit as st
        return st.secrets.get(name)
    except Exception:  # noqa: BLE001
        return None


def model_by_label(label: str) -> dict:
    for m in MODELS:
        if m["label"] == label:
            return m
    raise KeyError(label)


def available_models() -> list[dict]:
    """רק מודלים שיש להם מפתח מוגדר."""
    return [m for m in MODELS if get_secret(PROVIDERS[m["provider"]]["key_env"])]
