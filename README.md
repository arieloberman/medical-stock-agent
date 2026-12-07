# 🩺 Medical Stock Agent: סוכן מלאי לציוד רפואי

סוכן מבוסס מודל שפה שעוזר למנהל/ת מחסן הציוד הרפואי במרכז רפואי (בית חולים, מרפאה וכדומה) להחליט **מה להזמין היום ובאיזו כמות**.
הסוכן מחשב לכל פריט מלאי ביטחון (SS), נקודת הזמנה (ROP) וכמות הזמנה כלכלית (EOQ), מסמן פריטים
שההערכה עליהם לא אמינה, ויוצר טיוטות הזמנה רק אחרי אישור המשתמש.

פרויקט גמר בקורס Vibe Coding, מבוסס על פרויקט 6 (ניהול מלאי והזמנות חוזרות) מנספח א'.

- **דמו חי:** `<קישור ל-Streamlit Cloud>`
- **עמוד הפרויקט:** `<קישור ל-GitHub Pages>`

## מבנה

| קובץ | תפקיד |
|---|---|
| `data/generate.py` | יוצר את הנתונים הסינתטיים (seed קבוע) |
| `tools.py` | ארבעת הכלים: חישובים דטרמיניסטיים שמחזירים JSON |
| `agent.py` | לולאת הסוכן ו-system prompt |
| `config.py` | ספקים ומודלים. החלפת מודל = שינוי הגדרה |
| `app.py` | אפליקציית Streamlit |
| `eval/questions.json` | 33 שאלות בדיקה, עם כלל הצלחה לכל אחת |
| `eval/run_eval.py` | הרצת ההערכה, רווח וילסון וגרף השוואה |
| `CLAUDE.md` | קובץ ההנחיות לכלי ה-AI |

## הכלים

| כלי | מקבל | מחזיר |
|---|---|---|
| `get_stock` | `sku?`, `name_query?` | מלאי במחסן ובהזמנה |
| `get_demand_stats` | `sku`, `days=90` | ממוצע וסטיית תקן של הביקוש היומי, מספר ימים, האם אמין |
| `inventory_policy` | `sku?`, `service_level=0.95`, `only_needing_order?` | SS, ROP, EOQ, האם צריך להזמין וכמות |
| `draft_purchase_request` | `sku`, `qty`, `reason` | טיוטה ב-`data/purchase_requests.csv` (רק אחרי "אשר") |

הנוסחאות: `SS = z·σ·√L`, `ROP = d̄·L + SS`, `EOQ = √(2DS/H)`, כאשר `D = 365·d̄`, `H = unit_cost·holding_rate`,
ו-z = 1.28 / 1.65 / 2.33 לרמות שירות 90% / 95% / 99%. מזמינים כאשר `on_hand + on_order ≤ ROP`.

## התקנה והרצה

```bash
pip install -r requirements.txt
cp .env.example .env          # ומלאו לפחות מפתח אחד
python data/generate.py       # (הנתונים כבר בריפו; זה רק כדי לייצר מחדש)
streamlit run app.py
```

### משתני סביבה
| משתנה | מתי צריך |
|---|---|
| `GROQ_API_KEY` | למודלים של Groq |
| `GEMINI_API_KEY` | למודלים של Google AI Studio |
| `OPENROUTER_API_KEY` | למודלים של OpenRouter |

ב-Streamlit Cloud מגדירים אותם ב-Settings → Secrets, לא בקוד.

## הערכה

```bash
python eval/run_eval.py --model "Llama 3.3 70B (Groq)"
python eval/run_eval.py --all
python eval/run_eval.py --summary     # סיכום + eval/results/model_comparison.png
```

כל שאלה רצה בשיחה חדשה. ההצלחה נבדקת בקוד מול פלט הכלים. אם ההרצה נעצרת בגלל מגבלת קצב,
מריצים שוב והיא ממשיכה מאותה שאלה.

## נתונים

נתונים סינתטיים: 40 פריטי ציוד רפואי ו-180 ימי היסטוריית ביקוש (עד 30.11.2026).
מקרים שהוכנסו בכוונה: פריט עונתי (ערכת בדיקה מהירה לשפעת, MED-031), פריט חדש עם 10 ימי היסטוריה
(MED-038), פריט בלי ביקוש (MED-040), פריט שמכוסה על ידי הזמנה פתוחה (MED-006), ופריט שנכנס לרשימה
רק ברמת שירות 99% (MED-022).
