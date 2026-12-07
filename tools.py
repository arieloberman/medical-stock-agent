"""
ארבעת הכלים של הסוכן. כל כלי הוא פונקציה דטרמיניסטית שמחזירה dict (JSON).
כל החישובים נעשים כאן, לא במודל. בשגיאה מוחזר {"error": "..."} ולא נזרקת חריגה.

  1. get_stock               - מלאי במחסן ובהזמנה פתוחה (לפי מק"ט או חיפוש בשם)
  2. get_demand_stats        - ממוצע וסטיית תקן של הביקוש היומי
  3. inventory_policy        - SS, ROP, EOQ והאם צריך להזמין (לפריט אחד או לכולם)
  4. draft_purchase_request  - טיוטת הזמנה ל-purchase_requests.csv (רק אחרי אישור משתמש!)
"""
from __future__ import annotations

import csv
import math
from datetime import datetime
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
REQUESTS_FILE = DATA / "purchase_requests.csv"

Z_BY_SERVICE = {0.90: 1.28, 0.95: 1.65, 0.99: 2.33}
MIN_RELIABLE_DAYS = 30  # פחות מזה = הערכה לא אמינה


# ---------- טעינת נתונים ----------
def _load():
    items = pd.read_csv(DATA / "items.csv")
    stock = pd.read_csv(DATA / "stock.csv")
    demand = pd.read_csv(DATA / "demand.csv", parse_dates=["date"])
    return items, stock, demand


ITEMS, STOCK, DEMAND = _load()


def reload_data():
    global ITEMS, STOCK, DEMAND
    ITEMS, STOCK, DEMAND = _load()


def _norm(s: str) -> str:
    return "".join(str(s).lower().replace('"', "").replace("'", "").split())


def _resolve_sku(sku: str | None):
    """מחזיר (sku, None) או (None, error_dict). מקבל גם MED-4 / med004 / 4."""
    if sku is None or str(sku).strip() == "":
        return None, {"error": "לא צוין מק\"ט."}
    s = str(sku).strip().upper().replace(" ", "")
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits and (s.startswith("MED") or s.isdigit()):
        s = f"MED-{int(digits):03d}"
    if s in set(ITEMS.sku):
        return s, None
    return None, {"error": f"המק\"ט '{sku}' לא קיים בקטלוג. אפשר לחפש לפי שם עם get_stock(name_query=...)."}


# ---------- כלי 1 ----------
def get_stock(sku: str | None = None, name_query: str | None = None) -> dict:
    df = STOCK.merge(ITEMS[["sku", "name", "unit"]], on="sku")
    if sku:
        s, err = _resolve_sku(sku)
        if err:
            return err
        df = df[df.sku == s]
    elif name_query:
        q = _norm(name_query)
        df = df[df.name.map(_norm).str.contains(q, regex=False)]
        if df.empty:
            # חיפוש רך: כל מילה מהשאילתה
            words = [_norm(w) for w in str(name_query).split() if len(w) > 1]
            mask = STOCK.merge(ITEMS[["sku", "name"]], on="sku").name.map(
                lambda n: any(w in _norm(n) for w in words))
            df = STOCK.merge(ITEMS[["sku", "name", "unit"]], on="sku")[mask.values]
        if df.empty:
            return {"error": f"לא נמצא פריט ששמו מכיל '{name_query}'."}
    rows = df[["sku", "name", "unit", "on_hand", "on_order"]].to_dict("records")
    return {"count": len(rows), "items": rows}


# ---------- כלי 2 ----------
def get_demand_stats(sku: str, days: int = 90) -> dict:
    s, err = _resolve_sku(sku)
    if err:
        return err
    try:
        days = int(days)
    except (TypeError, ValueError):
        return {"error": "days חייב להיות מספר שלם."}
    if days < 1:
        return {"error": "days חייב להיות לפחות 1."}
    d = DEMAND[DEMAND.sku == s].sort_values("date")
    end = DEMAND.date.max()
    window = d[d.date > end - pd.Timedelta(days=days)]
    n = int(len(window))
    if n == 0:
        return {"error": f"אין נתוני ביקוש עבור {s} בטווח."}
    mean = float(window.qty.mean())
    std = float(window.qty.std(ddof=1)) if n > 1 else 0.0
    return {
        "sku": s,
        "name": ITEMS.set_index("sku").at[s, "name"],
        "days_requested": days,
        "days_with_data": n,
        "first_date": window.date.min().date().isoformat(),
        "last_date": window.date.max().date().isoformat(),
        "mean_daily_demand": round(mean, 2),
        "std_daily_demand": round(std, 2),
        "total_demand": int(window.qty.sum()),
        "reliable": n >= MIN_RELIABLE_DAYS,
        "note": None if n >= MIN_RELIABLE_DAYS
        else f"רק {n} ימי היסטוריה (פחות מ-{MIN_RELIABLE_DAYS}). ההערכה לא אמינה.",
    }


# ---------- כלי 3 ----------
def _policy_one(s: str, z: float, service_level: float, days: int = 90) -> dict:
    it = ITEMS.set_index("sku").loc[s]
    st = STOCK.set_index("sku").loc[s]
    stats = get_demand_stats(s, days)
    L = int(it.lead_time_days)
    dbar, sd = stats["mean_daily_demand"], stats["std_daily_demand"]
    ss = z * sd * math.sqrt(L)
    rop = dbar * L + ss
    D = 365 * dbar
    H = float(it.unit_cost) * float(it.holding_rate)
    eoq = math.sqrt(2 * D * float(it.order_cost) / H) if D > 0 else 0.0
    position = int(st.on_hand) + int(st.on_order)
    rop_u = math.ceil(rop)
    needs = bool(D > 0 and position <= rop_u)
    notes = []
    if not stats["reliable"]:
        notes.append(stats["note"])
    if D == 0:
        notes.append("אין ביקוש בתקופה. לא מומלץ להזמין.")
    return {
        "sku": s,
        "name": it["name"],
        "unit": it["unit"],
        "service_level": service_level,
        "z": z,
        "lead_time_days": L,
        "mean_daily_demand": dbar,
        "std_daily_demand": sd,
        "safety_stock": math.ceil(ss),
        "reorder_point": rop_u,
        "eoq": math.ceil(eoq),
        "on_hand": int(st.on_hand),
        "on_order": int(st.on_order),
        "inventory_position": position,
        "needs_order": needs,
        "recommended_qty": math.ceil(eoq) if needs else 0,
        "days_with_data": stats["days_with_data"],
        "reliable": stats["reliable"],
        "notes": notes,
    }


def inventory_policy(sku: str | None = None, service_level: float = 0.95,
                     only_needing_order: bool = False) -> dict:
    try:
        service_level = round(float(service_level), 2)
    except (TypeError, ValueError):
        return {"error": "service_level חייב להיות 0.90, 0.95 או 0.99."}
    if service_level > 1:  # המודל כתב 95 במקום 0.95
        service_level = round(service_level / 100, 2)
    if service_level not in Z_BY_SERVICE:
        return {"error": "רמת שירות נתמכת: 0.90, 0.95 או 0.99."}
    z = Z_BY_SERVICE[service_level]
    if sku:
        s, err = _resolve_sku(sku)
        if err:
            return err
        return _policy_one(s, z, service_level)
    rows = [_policy_one(s, z, service_level) for s in ITEMS.sku]
    if only_needing_order:
        rows = [r for r in rows if r["needs_order"]]
    # תשובה מקוצרת לכל הפריטים, כדי לא להעמיס על המודל
    keep = ["sku", "name", "on_hand", "on_order", "reorder_point", "eoq",
            "needs_order", "recommended_qty", "reliable", "notes"]
    rows = [{k: r[k] for k in keep} for r in rows]
    return {
        "service_level": service_level,
        "count": len(rows),
        "count_needing_order": sum(r["needs_order"] for r in rows),
        "items": rows,
    }


# ---------- כלי 4 (פעולה שכותבת) ----------
def draft_purchase_request(sku: str, qty: int, reason: str = "") -> dict:
    s, err = _resolve_sku(sku)
    if err:
        return err
    try:
        qty = int(math.ceil(float(qty)))
    except (TypeError, ValueError):
        return {"error": "qty חייב להיות מספר."}
    if qty <= 0:
        return {"error": "qty חייב להיות גדול מ-0."}
    new = not REQUESTS_FILE.exists()
    req_id = f"PR-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')[:-3]}"
    with open(REQUESTS_FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["request_id", "created_at", "sku", "name", "qty", "reason", "status"])
        w.writerow([req_id, datetime.now().isoformat(timespec="seconds"), s,
                    ITEMS.set_index("sku").at[s, "name"], qty, reason, "draft"])
    return {"ok": True, "request_id": req_id, "sku": s, "qty": qty, "status": "draft"}


def list_purchase_requests() -> pd.DataFrame:
    """לא כלי של הסוכן. משמש את האפליקציה להצגת טיוטות שנרשמו."""
    if not REQUESTS_FILE.exists():
        return pd.DataFrame(columns=["request_id", "created_at", "sku", "name", "qty", "reason", "status"])
    return pd.read_csv(REQUESTS_FILE)


# ---------- הגדרות הכלים למודל (OpenAI tool calling) ----------
TOOL_FUNCS = {
    "get_stock": get_stock,
    "get_demand_stats": get_demand_stats,
    "inventory_policy": inventory_policy,
    "draft_purchase_request": draft_purchase_request,
}
WRITE_TOOLS = {"draft_purchase_request"}  # דורשים אישור משתמש

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_stock",
        "description": "מלאי נוכחי במחסן (on_hand) ובהזמנות פתוחות (on_order). "
                       "בלי ארגומנטים מחזיר את כל הפריטים. אפשר לסנן לפי מק\"ט או לחפש לפי חלק מהשם בעברית.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "מק\"ט, למשל MED-004"},
            "name_query": {"type": "string", "description": "חלק משם הפריט, למשל 'מזרק'"},
        }},
    }},
    {"type": "function", "function": {
        "name": "get_demand_stats",
        "description": "סטטיסטיקת ביקוש יומי לפריט: ממוצע, סטיית תקן, סך הכול, ומספר ימים עם נתונים. "
                       "reliable=false אם יש פחות מ-30 ימי היסטוריה.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "מק\"ט, למשל MED-004"},
            "days": {"type": "integer", "description": "כמה ימים אחורה (ברירת מחדל 90)"},
        }, "required": ["sku"]},
    }},
    {"type": "function", "function": {
        "name": "inventory_policy",
        "description": "מחשב מלאי ביטחון (SS), נקודת הזמנה (ROP), כמות הזמנה כלכלית (EOQ), "
                       "והאם צריך להזמין (on_hand+on_order <= ROP) עם כמות מומלצת. "
                       "עם sku: פריט אחד בפירוט מלא. בלי sku: כל הפריטים. "
                       "כדי לענות 'מה להזמין היום' קראו בלי sku ועם only_needing_order=true.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string", "description": "מק\"ט. להשמיט כדי לקבל את כל הפריטים"},
            "service_level": {"type": "number", "enum": [0.90, 0.95, 0.99],
                              "description": "רמת שירות (ברירת מחדל 0.95)"},
            "only_needing_order": {"type": "boolean",
                                   "description": "רק פריטים שצריך להזמין (כשאין sku)"},
        }},
    }},
    {"type": "function", "function": {
        "name": "draft_purchase_request",
        "description": "יוצר טיוטת הזמנת רכש לפריט. פעולה שכותבת לקובץ: היא תתבצע רק אחרי "
                       "שהמשתמש ילחץ 'אשר' בממשק.",
        "parameters": {"type": "object", "properties": {
            "sku": {"type": "string"},
            "qty": {"type": "integer", "description": "כמות ביחידות שלמות"},
            "reason": {"type": "string", "description": "נימוק קצר עם המספרים"},
        }, "required": ["sku", "qty", "reason"]},
    }},
]


def call_tool(name: str, args: dict) -> dict:
    """מפעיל כלי בבטחה. אף פעם לא זורק חריגה."""
    fn = TOOL_FUNCS.get(name)
    if fn is None:
        return {"error": f"אין כלי בשם '{name}'."}
    if not isinstance(args, dict):
        return {"error": "הארגומנטים חייבים להיות אובייקט JSON."}
    try:
        return fn(**args)
    except TypeError as e:
        return {"error": f"ארגומנטים לא תקינים ל-{name}: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"הכלי {name} נכשל: {type(e).__name__}"}
