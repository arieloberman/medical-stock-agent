# הנחיות לכלי ה-AI בפרויקט

## על הפרויקט
סוכן LLM לניהול מלאי ציוד רפואי (פרויקט 6 בקורס). Python 3.11, Streamlit, OpenAI SDK מול ספקים
עם API תואם (Groq, Google AI Studio, OpenRouter).

## כללים
- כל חישוב נעשה בפונקציה ב-`tools.py`, לא במודל ולא ב-`app.py`.
- כל כלי מחזיר dict שאפשר להמיר ל-JSON. בשגיאה מחזירים `{"error": "<הסבר בעברית>"}` ולא זורקים חריגה.
- אין יותר מ-4 כלים לסוכן.
- פעולה שכותבת (`draft_purchase_request`) לא מתבצעת בתוך לולאת הסוכן; רק אחרי לחיצה על "אשר" באפליקציה.
- מפתחות API נקראים רק דרך `config.get_secret`. אסור לכתוב מפתח בקוד, בהערות או בקבצי דוגמה.
- שמות מודלים וספקים מוגדרים רק ב-`config.py`.
- הממשק בעברית ומימין לשמאל. לא מציגים traceback למשתמש.
- כל שינוי ב-`tools.py` או ב-`data/generate.py` → להריץ את `eval/run_eval.py --summary` ולוודא ש-`questions.json` עדיין תואם.

## git
- לא עושים commit ל-main. כל שינוי ב-branch (`feature/...`, `fix/...`) ונכנס דרך Pull Request עם review.
- הודעות commit מתארות מה השתנה ולמה.
