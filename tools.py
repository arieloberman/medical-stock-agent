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


_FINALS = str.maketrans("ךםןףץ", "כמנפצ")  # אותיות סופיות -> רגילות (סדין ~ סדינים)


def _norm(s: str) -> str:
    return "".join(str(s).lower().replace('"', "").replace("'", "").split()).translate(_FINALS)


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


_PREFIXES = "לבהומשכ"  # אותיות שימוש: "לשפעת" -> "שפעת", "והמסכות" -> "מסכות"


def _word_variants(w: str) -> set[str]:
    """צורות משוערות למילה: בלי אותיות שימוש, ויחיד במקום רבים/סמיכות (חלוקים->חלוק, ערכות->ערכה)."""
    w = _norm(w)
    out = set()
    for stem in {w, w[1:] if len(w) > 4 and w[0] in _PREFIXES else w}:
        out |= _plural_variants(stem)
    return {v for v in out if len(v) >= 3}  # צורות קצרות מדי תופסות פריטים לא קשורים


def _plural_variants(w: str) -> set[str]:
    out = {w}
    if len(w) > 3 and w.endswith("ה"):  # סמיכות: מסכה -> מסכת (מסכת N95), ערכה -> ערכת
        out.add(w[:-1] + "ת")
    if len(w) > 3 and w.endswith(("ימ", "ות")):  # אחרי _norm, ם סופית הפכה ל-מ
        out.add(w[:-2])
    if len(w) > 3 and w.endswith("ות"):
        out.add(w[:-2] + "ה")
    if len(w) > 3 and w.endswith("יות"):
        out.add(w[:-3] + "ית")
    if len(w) > 3 and w.endswith("י"):
        out.add(w[:-1])
    return out


def _name_matches(name: str, query: str) -> bool:
    """הפריט מתאים אם כל מילה משמעותית בשאילתה (או צורת היחיד שלה) מופיעה בשם."""
    n = _norm(name)
    if _norm(query) in n:
        return True
    words = [w for w in str(query).replace("-", " ").split() if len(_norm(w)) > 1 or (_norm(w).isascii() and _norm(w).isalnum())]  # גם "5" או "S"
    return bool(words) and all(any(v in n for v in (_word_variants(w) or {_norm(w)})) for w in words)


# ---------- כלי 1 ----------
def get_stock(sku: str | None = None, name_query: str | None = None) -> dict:
    df = STOCK.merge(ITEMS[["sku", "name", "unit"]], on="sku")
    if sku:
        s, err = _resolve_sku(sku)
        if err:
            return err
        df = df[df.sku == s]
    elif name_query:
        df = df[df.name.map(lambda n: _name_matches(n, name_query))]
        if df.empty:
            return {"error": f"לא נמצא פריט ששמו מתאים ל-'{name_query}'."}
    df = df.merge(ITEMS[["sku", "lead_time_days"]], on="sku")
    rows = df[["sku", "name", "unit", "on_hand", "on_order", "lead_time_days"]].to_dict("records")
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
    if days > 30 and stats["days_with_data"] > 30:
        recent = get_demand_stats(s, 30)["mean_daily_demand"]
        if dbar > 0 and recent > 1.5 * dbar:
            notes.append(f"הביקוש ב-30 הימים האחרונים ({recent} ליום) גבוה משמעותית מהממוצע ל-{days} יום "
                         f"({dbar} ליום), אולי בגלל עונתיות. אפשר לחשב מחדש עם days=30.")
    if D == 0:
        notes.append("אין ביקוש בתקופה. לא מומלץ להזמין.")
    return {
        "sku": s,
        "name": it["name"],
        "unit": it["unit"],
        "service_level": service_level,
        "days": days,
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
                     only_needing_order: bool = False, days: int = 90) -> dict:
    try:
        service_level = round(float(service_level), 2)
    except (TypeError, ValueError):
        return {"error": "service_level חייב להיות 0.90, 0.95 או 0.99."}
    if service_level > 1:  # המודל כתב 95 במקום 0.95
        service_level = round(service_level / 100, 2)
    if service_level not in Z_BY_SERVICE:
        return {"error": "רמת שירות נתמכת: 0.90, 0.95 או 0.99."}
    z = Z_BY_SERVICE[service_level]
    try:
        days = int(days)
    except (TypeError, ValueError):
        return {"error": "days חייב להיות מספר שלם."}
    if not 7 <= days <= 180:
        return {"error": "days חייב להיות בין 7 ל-180 (יש 180 ימי היסטוריה)."}
    if sku:
        s, err = _resolve_sku(sku)
        if err:
            return err
        return _policy_one(s, z, service_level, days)
    rows = [_policy_one(s, z, service_level, days) for s in ITEMS.sku]
    if only_needing_order:
        rows = [r for r in rows if r["needs_order"]]
    # תשובה מקוצרת לכל הפריטים, כדי לא להעמיס על המודל
    keep = ["sku", "name", "unit", "on_hand", "on_order", "reorder_point", "eoq",
            "needs_order", "recommended_qty", "reliable", "notes"]
    rows = [{k: r[k] for k in keep} for r in rows]
    return {
        "service_level": service_level,
        "days": days,
        "count": len(rows),
        "count_needing_order": sum(r["needs_order"] for r in rows),
        "items": rows,
    }


# ---------- כלי 4 (פעולה שכותבת) ----------
MAX_QTY = 100_000


def validate_purchase_request(sku, qty) -> dict:
    """בודק את הארגומנטים בלי לכתוב כלום. מחזיר {"sku", "qty"} או {"error"}."""
    s, err = _resolve_sku(sku)
    if err:
        return err
    try:
        q = int(math.ceil(float(qty)))
    except (TypeError, ValueError):
        return {"error": "qty חייב להיות מספר."}
    if q <= 0:
        return {"error": "כמות ההזמנה חייבת להיות גדולה מ-0."}
    if q > MAX_QTY:
        return {"error": f"כמות של {q} חריגה (מעל {MAX_QTY}). נדרש אישור ידני מחוץ למערכת."}
    return {"sku": s, "qty": q}


def draft_purchase_request(sku: str, qty: int, reason: str = "") -> dict:
    v = validate_purchase_request(sku, qty)
    if "error" in v:
        return v
    s, qty = v["sku"], v["qty"]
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


def _simulate_one(s: str, z: float, service_level: float, days: int = 90) -> dict:
    """מריץ סימולציה יומית של מדיניות (ROP, EOQ) על days הימים האחרונים עבור פריט אחד."""
    pol = _policy_one(s, z, service_level, days)
    d = DEMAND[DEMAND.sku == s].sort_values("date")
    end = DEMAND.date.max()
    window = d[d.date > end - pd.Timedelta(days=days)]

    L = pol["lead_time_days"]
    rop = pol["reorder_point"]
    eoq = pol["eoq"]
    # מלאי התחלתי במצב יציב: ROP + חצי EOQ (או המלאי הנוכחי בפריט בלי ביקוש)
    on_hand = rop + math.ceil(eoq / 2) if eoq > 0 else pol["on_hand"]
    arrivals: dict[int, int] = {}
    stockout_days = 0
    unmet_units = 0
    total_demand = 0
    orders_placed = 0
    daily = []

    for idx, row in enumerate(window.itertuples()):
        arrived_qty = arrivals.pop(idx, 0)
        on_hand += arrived_qty
        qty = int(row.qty)
        total_demand += qty
        unmet = max(0, qty - on_hand)
        stockout = unmet > 0
        if stockout:
            stockout_days += 1
            unmet_units += unmet
        on_hand = max(0, on_hand - qty)

        ordered = False
        on_order = sum(arrivals.values())
        if eoq > 0 and on_hand + on_order <= rop:
            arrivals[idx + L] = arrivals.get(idx + L, 0) + eoq
            orders_placed += 1
            ordered = True

        daily.append({
            "date": row.date.date().isoformat(),
            "demand": qty,
            "on_hand": on_hand,
            "stockout": stockout,
            "ordered": ordered,
            "arrived": arrived_qty > 0,
        })

    n = len(daily)
    in_stock_rate = round(100.0 * (n - stockout_days) / n, 1) if n else 100.0
    fill_rate = round(100.0 * (total_demand - unmet_units) / total_demand, 1) if total_demand else 100.0
    avg_inv = round(sum(r["on_hand"] for r in daily) / n, 1) if n else float(on_hand)
    unit_cost = float(ITEMS.set_index("sku").at[s, "unit_cost"])
    return {
        "sku": s,
        "name": pol["name"],
        "unit": pol["unit"],
        "service_level": service_level,
        "days_simulated": n,
        "reliable": pol["reliable"],
        "lead_time_days": L,
        "reorder_point": rop,
        "safety_stock": pol["safety_stock"],
        "eoq": eoq,
        "stockout_days": stockout_days,
        "unmet_units": unmet_units,
        "in_stock_rate": in_stock_rate,
        "fill_rate": fill_rate,
        "orders_placed": orders_placed,
        "avg_inventory": avg_inv,
        "avg_inventory_value": round(avg_inv * unit_cost, 2),
        "daily": daily,
    }


def simulate_policy(sku: str | None = None, service_level: float = 0.95, days: int = 90) -> dict:
    """לא כלי של הסוכן. סימולציית 90 יום למדיניות המלאי עבור האפליקציה (הרחבת הבונוס)."""
    service_level = round(float(service_level), 2)
    if service_level not in Z_BY_SERVICE:
        return {"error": "רמת שירות נתמכת: 0.90, 0.95 או 0.99."}
    z = Z_BY_SERVICE[service_level]
    if sku:
        s, err = _resolve_sku(sku)
        if err:
            return err
        return _simulate_one(s, z, service_level, days)
    rows = [_simulate_one(s, z, service_level, days) for s in ITEMS.sku]
    rows.sort(key=lambda r: (-r["stockout_days"], r["sku"]))
    keep = ["sku", "name", "unit", "reorder_point", "eoq", "days_simulated",
            "stockout_days", "in_stock_rate", "orders_placed", "avg_inventory", "reliable"]
    summary_rows = [{k: r[k] for k in keep} for r in rows]
    all_dates = {d["date"] for r in rows for d in r["daily"]}
    stockout_dates = {d["date"] for r in rows for d in r["daily"] if d["stockout"]}
    n_calendar_days = len(all_dates)
    days_without_stockout = n_calendar_days - len(stockout_dates)
    total_stockouts = sum(r["stockout_days"] for r in rows)
    return {
        "service_level": service_level,
        "days": days,
        "total_items": len(rows),
        "calendar_days": n_calendar_days,
        "days_without_stockout": days_without_stockout,
        "items_with_stockout": sum(r["stockout_days"] > 0 for r in rows),
        "total_stockout_days": total_stockouts,
        "overall_in_stock_rate": round(100.0 * days_without_stockout / n_calendar_days, 1) if n_calendar_days else 100.0,
        "avg_inventory_value_nis": round(sum(r["avg_inventory_value"] for r in rows)),
        "items": summary_rows,
    }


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
        "description": "מלאי נוכחי במחסן (on_hand), בהזמנות פתוחות (on_order), יחידת ספירה וזמן אספקה בימים (lead_time_days). "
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
            "days": {"type": "integer",
                     "description": "על כמה ימי ביקוש אחרונים לבסס את החישוב (7-180, ברירת מחדל 90). "
                                    "להשתמש ב-30 כשיש עונתיות או כשהמשתמש מבקש 'לפי החודש האחרון'"},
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
