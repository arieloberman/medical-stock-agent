"""
יצירת נתונים סינתטיים למחסן ציוד רפואי במרכז רפואי.

הרצה:  python data/generate.py
הסקריפט דטרמיניסטי (seed קבוע), כך שכל אחד מקבל בדיוק אותם קבצים.

קבצים שנוצרים בתיקייה data/:
  items.csv   - sku, name, unit, unit_cost, order_cost, holding_rate, lead_time_days
  stock.csv   - sku, on_hand, on_order
  demand.csv  - date, sku, qty   (שורה לכל יום, כולל ימים עם 0)

יחידות: מזרקים, מחטים ומבחנות נספרים בקופסאות של 100 (כך מזמינים אותם במציאות).
תאריכי תפוגה וספקים לא נכללים בכוונה (מחוץ להיקף הפרויקט).

מקרים שהוכנסו בכוונה:
  MED-031  ערכת בדיקה מהירה שפעת/קורונה - קפיצה עונתית ב-30 הימים האחרונים
  MED-038  מזרק אינסולין בטיחותי        - פריט חדש, 10 ימי היסטוריה בלבד
  MED-040  סד צוואר מבוגר XL             - פריט בלי ביקוש בכלל
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd

SEED = 42
HISTORY_DAYS = 180
END_DATE = pd.Timestamp("2026-11-30")  # היום האחרון בהיסטוריה. "היום" באפליקציה = 1.12.2026
OUT = Path(__file__).resolve().parent

# sku, name, unit, unit_cost (₪), order_cost (₪), lead_time_days, mean_daily_demand
ITEMS = [
    ("MED-001", "כפפות ניטריל מידה M", "קופסה 100", 28.0, 120, 5, 14),
    ("MED-002", "כפפות ניטריל מידה L", "קופסה 100", 28.0, 120, 5, 9),
    ("MED-003", "כפפות סטריליות לטקס 7.5", "זוג", 3.2, 150, 7, 40),
    ("MED-004", "מזרק 5 מ\"ל", "קופסה 100", 60.0, 100, 4, 2.2),
    ("MED-005", "מזרק 10 מ\"ל", "קופסה 100", 80.0, 100, 4, 1.5),
    ("MED-006", "מחט 21G", "קופסה 100", 30.0, 90, 4, 2.6),
    ("MED-007", "מסכה כירורגית", "קופסה 50", 15.0, 110, 6, 18),
    ("MED-008", "מסכת N95", "יחידה", 4.5, 160, 10, 60),
    ("MED-009", "סט עירוי", "יחידה", 3.8, 140, 6, 85),
    ("MED-010", "סליין 0.9% 500 מ\"ל", "שקית", 4.1, 200, 8, 110),
    ("MED-011", "פד גזה סטרילי 10x10", "חבילה 10", 2.5, 90, 5, 70),
    ("MED-012", "תחבושת אלסטית 10 ס\"מ", "יחידה", 6.0, 90, 7, 12),
    ("MED-013", "ונפלון 20G", "יחידה", 5.5, 150, 7, 75),
    ("MED-014", "ונפלון 22G", "יחידה", 5.5, 150, 7, 45),
    ("MED-015", "ספוגית אלכוהול", "קופסה 200", 18.0, 80, 4, 6),
    ("MED-016", "תכשיר חיטוי ידיים 500 מ\"ל", "בקבוק", 14.0, 100, 6, 25),
    ("MED-017", "מגבוני חיטוי משטחים", "חבילה", 22.0, 100, 6, 16),
    ("MED-018", "חלוק חד-פעמי", "יחידה", 7.0, 130, 9, 55),
    ("MED-019", "כיסוי נעליים", "זוג", 0.5, 70, 5, 90),
    ("MED-020", "אלקטרודות א.ק.ג.", "חבילה 50", 24.0, 90, 7, 8),
    ("MED-021", "נייר א.ק.ג.", "גליל", 19.0, 90, 10, 5),
    ("MED-022", "חוסם עורקים חד-פעמי", "יחידה", 1.2, 70, 5, 35),
    ("MED-023", "פלסטר רפואי 2.5 ס\"מ", "גליל", 4.0, 80, 5, 20),
    ("MED-024", "משקפי חמצן (קנולה)", "יחידה", 3.5, 110, 8, 22),
    ("MED-025", "מסכת חמצן מבוגר", "יחידה", 6.5, 110, 8, 10),
    ("MED-026", "קטטר שתן פולי 16Fr", "יחידה", 9.0, 140, 9, 11),
    ("MED-027", "שקית שתן 2 ליטר", "יחידה", 4.2, 100, 9, 13),
    ("MED-028", "מבחנה לבדיקת דם EDTA", "קופסה 100", 90.0, 120, 6, 1.8),
    ("MED-029", "חוט תפירה ניילון 3-0", "יחידה", 16.0, 130, 12, 7),
    ("MED-030", "להב סקלפל מס' 11", "יחידה", 1.5, 70, 8, 15),
    ("MED-031", "ערכת בדיקה מהירה שפעת/קורונה", "ערכה", 12.0, 150, 10, 20),  # עונתי
    ("MED-032", "ג'ל אולטרסאונד 250 מ\"ל", "בקבוק", 9.0, 80, 7, 6),
    ("MED-033", "כיסוי פרובה למדחום", "קופסה 100", 21.0, 70, 6, 4),
    ("MED-034", "שרוול לחץ דם חד-פעמי", "יחידה", 11.0, 100, 10, 9),
    ("MED-035", "צינורית שאיבה", "יחידה", 2.8, 90, 7, 18),
    ("MED-036", "סדין חד-פעמי למיטה", "יחידה", 3.0, 100, 7, 65),
    ("MED-037", "מד סוכר - סטיקים", "קופסה 50", 38.0, 120, 8, 7),
    ("MED-038", "מזרק אינסולין בטיחותי", "קופסה 100", 110.0, 110, 6, 0.5),  # חדש
    ("MED-039", "חבישת קצף פוליאורתן", "יחידה", 13.0, 120, 9, 8),
    ("MED-040", "סד צוואר מבוגר XL", "יחידה", 85.0, 150, 14, 0),  # בלי ביקוש
    ("MED-041", "כפפות ניטריל מידה S", "קופסה 100", 28.0, 120, 5, 7),
    ("MED-042", "ונפלון 18G", "יחידה", 5.5, 150, 7, 30),
]

HOLDING_RATE = 0.25  # שיעור החזקה שנתי (25% מעלות היחידה)
NEW_ITEM, SEASONAL_ITEM, NO_DEMAND_ITEM = "MED-038", "MED-031", "MED-040"
# פריטים שבכוונה יהיו מתחת לנקודת ההזמנה (כדי שלסוכן יהיה מה להמליץ)
FORCE_LOW = {"MED-004", "MED-008", "MED-009", "MED-010", "MED-013", "MED-018",
             "MED-024", "MED-028", "MED-031", "MED-036", "MED-038"}
# פריט עם הזמנה פתוחה שמכסה אותו (on_hand נמוך אבל on_hand+on_order מעל ROP)
COVERED_BY_ORDER = {"MED-006"}
# פריט "גבולי": לא צריך הזמנה ברמת שירות 95%, אבל כן ב-99%
BORDERLINE_99 = {"MED-022"}


def main():
    """Generate deterministic synthetic CSV datasets (items.csv, stock.csv, demand.csv) using a fixed seed."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(END_DATE - pd.Timedelta(days=HISTORY_DAYS - 1), END_DATE, freq="D")

    items_rows, demand_rows = [], []
    for sku, name, unit, cost, order_cost, lead_time, mean_demand in ITEMS:
        items_rows.append(dict(sku=sku, name=name, unit=unit, unit_cost=cost,
                               order_cost=order_cost, holding_rate=HOLDING_RATE,
                               lead_time_days=lead_time))
        item_dates = dates[-10:] if sku == NEW_ITEM else dates
        for day in item_dates:
            if sku == NO_DEMAND_ITEM:
                daily_qty = 0
            else:
                expected_demand = mean_demand
                if day.dayofweek in (4, 5):  # שישי-שבת: פחות פעילות
                    expected_demand *= 0.6
                if sku == SEASONAL_ITEM and day > END_DATE - pd.Timedelta(days=30):
                    expected_demand *= 3.5  # עונת שפעת
                daily_qty = int(rng.poisson(expected_demand))
            demand_rows.append(dict(date=day.date().isoformat(), sku=sku, qty=daily_qty))

    items = pd.DataFrame(items_rows)
    demand = pd.DataFrame(demand_rows)

    # מלאי: מחשבים ROP "אמיתי" (95%, 90 יום) כדי לקבוע מלאי שיוצר את המקרים הרצויים
    stock_rows = []
    for item in items.itertuples():
        recent_demand = demand[demand.sku == item.sku].tail(90).qty
        dbar, sd = recent_demand.mean(), recent_demand.std(ddof=1) if len(recent_demand) > 1 else 0.0
        rop = dbar * item.lead_time_days + 1.65 * sd * math.sqrt(item.lead_time_days)
        if item.sku == NO_DEMAND_ITEM:
            on_hand, on_order = 6, 0
        elif item.sku in FORCE_LOW:
            on_hand, on_order = int(rop * rng.uniform(0.35, 0.8)), 0
        elif item.sku in BORDERLINE_99:
            on_hand, on_order = int(rop * 1.04), 0
        elif item.sku in COVERED_BY_ORDER:
            on_hand, on_order = int(rop * 0.5), int(rop * 1.2)
        else:
            on_hand, on_order = int(rop * rng.uniform(1.3, 2.6)), 0
        stock_rows.append(dict(sku=item.sku, on_hand=on_hand, on_order=on_order))
    stock = pd.DataFrame(stock_rows)

    items.to_csv(OUT / "items.csv", index=False, encoding="utf-8")
    stock.to_csv(OUT / "stock.csv", index=False, encoding="utf-8")
    demand.to_csv(OUT / "demand.csv", index=False, encoding="utf-8")
    print(f"items: {len(items)}, stock: {len(stock)}, demand rows: {len(demand)}")


if __name__ == "__main__":
    main()
