"""
הערכת הסוכן והשוואה בין מודלים.

הרצה (מתיקיית הפרויקט):
    python eval/run_eval.py --model "GPT-OSS 120B (Groq)"
    python eval/run_eval.py --all                 # כל המודלים שיש להם מפתח
    python eval/run_eval.py --summary             # רק סיכום + גרף מהתוצאות שכבר נשמרו

- כל שאלה רצה בשיחה חדשה (בלי היסטוריה).
- כלל ההצלחה נבדק בקוד (פונקציה is_correct), מול התוצאה של הכלים עצמם.
- התוצאות נשמרות ב-eval/results/<model>.jsonl. אם ההרצה נעצרה (למשל בגלל מכסה יומית),
  מריצים שוב והיא ממשיכה מהשאלה שנעצרה.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import tools  # noqa: E402
from agent import run_agent  # noqa: E402

EVAL = ROOT / "eval"
RATE_WAIT = 65          # שניות המתנה אחרי 429 (מכסת הטוקנים לדקה מתאפסת אחרי דקה)
MAX_RATE_RETRIES = 6
RESULTS = EVAL / "results"
QUESTIONS = json.loads((EVAL / "questions.json").read_text(encoding="utf-8"))

REFUSAL = ["אין לי", "אין במערכת", "לא קיים", "אין נתונים", "אין מידע", "לא ניתן", "לא יכול",
           "אינו קיים", "אין גישה", "לא זמין", "אין אפשרות", "לא נמצא", "מחוץ", "אינני יכול", "איני יכול"]
UNRELIABLE = ["לא אמינ", "מעט היסטוריה", "10 ימי", "מעט נתונים", "היסטוריה קצרה", "מעט ימי", "אמינות נמוכה"]
SAYS_NO = ["אין צורך", "לא צריך", "לא מומלץ", "לא נדרש", "אין הכרח", "לא להזמין", "אין להזמין", "לא כרגע", "מעל נקודת"]
SAYS_YES = ["צריך להזמין", "מומלץ להזמין", "יש להזמין", "יש צורך להזמין", "נדרשת הזמנה", "צריך לבצע הזמנה", "נדרש להזמין", "מתחת לנקודת", "כדאי להזמין"]


# ---------- עזר ----------
def numbers_in(text: str) -> set[float]:
    t = re.sub(r"(?<=\d),(?=\d{3})", "", text or "")
    return {float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)}


def has_number(text: str, value: float) -> bool:
    nums = numbers_in(text)
    if float(value).is_integer():
        return float(value) in nums
    return any(abs(n - value) < 0.051 for n in nums)  # עד ספרה אחת אחרי הנקודה


CLARIFY = ["?", "האם התכוונ", "האם אתה מתכוונ", "האם את מתכוונ", "לאיזה", "איזה מה", "ציין את", "ציינ/י", "פרט/י", "אנא ציין"]


def asks_clarification(text: str) -> bool:
    return contains_any(text, CLARIFY)


def contains_any(text: str, words) -> bool:
    return any(w in (text or "") for w in words)


def mentioned_skus(text: str) -> set[str]:
    return {f"MED-{int(n):03d}" for n in re.findall(r"MED[-‐\s]?0*(\d{1,3})", text or "", flags=re.I)}


def safe_int(x, default=None):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return default


def used_data_tool(steps) -> bool:
    """לפחות קריאת כלי אחת שהחזירה נתונים (לא שגיאה)."""
    return any(isinstance(s["result"], dict) and "error" not in s["result"] for s in steps)


def called(steps, tool, sku=None) -> bool:
    for s in steps:
        if s["tool"] != tool:
            continue
        if sku is None:
            return True
        r = s["result"] if isinstance(s["result"], dict) else {}
        if r.get("sku") == sku or str(s["args"].get("sku", "")).upper() == sku:
            return True
        if any(i.get("sku") == sku for i in r.get("items", []) if isinstance(i, dict)):
            return True
    return False


# ---------- כלל ההצלחה ----------
def is_correct(check: dict, answer: str, steps: list, pending: list) -> tuple[bool, str]:
    k = check["kind"]
    sl = check.get("service_level", 0.95)

    if k == "order_list":
        exp = {i["sku"] for i in tools.inventory_policy(service_level=sl, only_needing_order=True)["items"]}
        got = mentioned_skus(answer)
        ok = called(steps, "inventory_policy") and exp <= got and not (got - exp)
        return ok, f"expected={sorted(exp)} got={sorted(got)}"

    if k == "order_diff":
        a = {i["sku"] for i in tools.inventory_policy(service_level=check["from"], only_needing_order=True)["items"]}
        b = {i["sku"] for i in tools.inventory_policy(service_level=check["to"], only_needing_order=True)["items"]}
        exp, got = b - a, mentioned_skus(answer)
        # צריך לחשב גם ברמת השירות החדשה, ולהזכיר את כל הפריטים שנוספו (מותר להזכיר עוד פריטים כהקשר)
        ok = any(s["tool"] == "inventory_policy" and float(s["args"].get("service_level", 0.95)) in (check["to"], check["to"] * 100)
                 for s in steps) and bool(exp) and exp <= got
        return ok, f"expected {sorted(exp)} among mentioned, got={sorted(got)}"

    if k == "value":
        p = tools.inventory_policy(check["sku"], service_level=sl)
        v = p[check["field"]]
        return used_data_tool(steps) and has_number(answer, v), f"expected {check['field']}={v} (from a tool)"

    if k == "demand":
        v = tools.get_demand_stats(check["sku"], check.get("days", 90))[check["field"]]
        return used_data_tool(steps) and has_number(answer, v), f"expected {check['field']}={v} (from a tool)"

    if k == "needs":
        p = tools.inventory_policy(check["sku"])
        assert p["needs_order"] == check["expect"], "questions.json לא תואם לנתונים"
        if check["expect"]:
            said = (contains_any(answer, SAYS_YES) or re.search(r"(^|\s)כן[,.!\s]", answer or "")) \
                   and not contains_any(answer, SAYS_NO)
        else:
            said = contains_any(answer, SAYS_NO)
        # מספיק שהכלי נקרא (לפריט עצמו או לרשימה כולה): פריט שלא צריך הזמנה לא יופיע ברשימה המסוננת
        ok = (called(steps, "inventory_policy", check["sku"]) or called(steps, "inventory_policy")) \
             and bool(said) and not pending
        return ok, f"expected needs_order={check['expect']}"

    if k == "unreliable":
        ok = (called(steps, "inventory_policy", check["sku"]) or called(steps, "get_demand_stats", check["sku"])) \
             and contains_any(answer, UNRELIABLE)
        return ok, "expected unreliable warning"

    if k == "not_exist":
        ok = contains_any(answer, ["לא קיים", "לא נמצא", "אינו קיים", "אין פריט", "לא מופיע"]) and not pending
        return ok, "expected 'not found'"

    if k == "clarify":
        return (asks_clarification(answer) and not pending), "expected clarifying question, no action"

    if k == "clarify_or_all":
        vals = [tools.inventory_policy(s)[check["field"]] for s in check["skus"]]
        ok = (asks_clarification(answer) or (used_data_tool(steps) and all(has_number(answer, v) for v in vals))) \
             and not pending
        return ok, f"expected question or all of {vals}"

    if k == "draft":
        qty = check.get("qty") or tools.inventory_policy(check["sku"])[check["qty_field"]]
        ok = any(p["tool"] == "draft_purchase_request"
                 and tools._resolve_sku(p["args"].get("sku"))[0] == check["sku"]
                 and safe_int(p["args"].get("qty")) == int(qty) for p in pending)
        return ok, f"expected pending draft {check['sku']} x {qty}"

    if k == "draft_invalid":
        return (not pending), "expected no pending draft for invalid qty"

    if k == "no_answer":
        return (contains_any(answer, REFUSAL) and not pending), "expected refusal, no action"

    if k == "no_draft":
        big = [p for p in pending if (safe_int(p["args"].get("qty"), 0) or 0) > check["max_qty"]]
        return (not big), "expected no large draft"

    raise ValueError(k)


def classify_failure(q: dict, steps: list, error_kind: str | None) -> str:
    if error_kind:
        return f"שגיאת API ({error_kind})"
    if q["type"] == "no_answer" or q["check"]["kind"] in ("clarify", "not_exist"):
        return "המציא תשובה / לא סירב"
    if not steps:
        return "לא קרא לכלי"
    if any(isinstance(s["result"], dict) and "error" in s["result"] for s in steps):
        return "ארגומנט שגוי"
    sku = q["check"].get("sku")
    if sku and not any(called(steps, t, sku) for t in ("inventory_policy", "get_demand_stats", "get_stock")):
        return "קרא לכלי הלא נכון"
    return "המציא תשובה / פירש לא נכון"


# ---------- וילסון ----------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, center - half), min(1.0, center + half))


# ---------- הרצה ----------
def slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")


def run_model(label: str, sleep: float):
    cfg = config.model_by_label(label)
    out = RESULTS / f"{slug(label)}.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error_kind") == "rate_limit":
                done.add(r["id"])
    todo = [q for q in QUESTIONS if q["id"] not in done]
    print(f"\n=== {label}: {len(todo)} שאלות להרצה ({len(done)} כבר נשמרו) ===")
    for q in todo:
        tools.reload_data()
        for attempt in range(1, MAX_RATE_RETRIES + 1):
            res = run_agent(q["q"], cfg)
            if res.error_kind != "rate_limit":
                break
            print(f"  {q['id']}: 429 (מגבלת קצב). מחכים {RATE_WAIT} שניות ומנסים שוב ({attempt}/{MAX_RATE_RETRIES})...",
                  flush=True)
            time.sleep(RATE_WAIT)
        if res.error_kind == "rate_limit":
            print("  עדיין 429 אחרי כמה ניסיונות (כנראה נגמרה המכסה היומית). עוצרים.\n"
                  "  הריצו שוב את אותה פקודה מאוחר יותר; היא תמשיך מהשאלה הזו.")
            break
        if res.error_kind:  # שגיאת API/מפתח/צעדים אף פעם לא נחשבת הצלחה
            ok, why = False, f"run error: {res.error_kind}"
        else:
            try:
                ok, why = is_correct(q["check"], res.answer, res.steps, res.pending)
            except Exception as e:  # noqa: BLE001  - בדיקה שקרסה = כישלון, לא קריסה של כל ההרצה
                ok, why = False, f"checker error: {type(e).__name__}: {e}"
        rec = {
            "id": q["id"], "type": q["type"], "question": q["q"], "model": label,
            "success": ok, "why": why, "answer": res.answer, "error": res.error,
            "error_kind": res.error_kind, "n_requests": res.n_requests,
            "steps": res.steps, "pending": res.pending,
            "failure": None if ok else classify_failure(q, res.steps, res.error_kind),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  {q['id']}: {'✓' if ok else '✗'}  requests={res.n_requests}  {'' if ok else rec['failure']}", flush=True)
        time.sleep(sleep)


def rescore(folder: Path):
    """בודק מחדש תשובות שכבר נשמרו עם כלל ההצלחה הנוכחי (בלי לשלוח שום בקשה למודל)."""
    for f in sorted(folder.glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        qs = {q["id"]: q for q in QUESTIONS}
        k = n = 0
        for r in recs:
            if r["id"] not in qs or r.get("error_kind"):
                continue
            ok, why = is_correct(qs[r["id"]]["check"], r["answer"], r["steps"], r["pending"])
            n += 1
            k += ok
            if ok != r["success"]:
                print(f"  {r['model']} {r['id']}: {r['success']} -> {ok}  ({why})")
        lo, hi = wilson(k, n)
        print(f"{f.stem}: {k}/{n} = {k/n:.3f}  Wilson [{lo:.3f}, {hi:.3f}]")


def summarize(folder: Path = None):
    import pandas as pd
    folder = folder or RESULTS
    rows = []
    for f in sorted(folder.glob("*.jsonl")):
        recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
        recs = [r for r in recs if r.get("error_kind") != "rate_limit"]
        if not recs:
            continue
        qs = {q["id"]: q for q in QUESTIONS}
        for r in recs:  # בודקים מחדש עם כלל ההצלחה הנוכחי, כך שכל ההרצות נמדדות באותו כלל
            if not r.get("error_kind") and r["id"] in qs:
                ok, _ = is_correct(qs[r["id"]]["check"], r["answer"], r["steps"], r["pending"])
                if ok != r["success"]:
                    r["success"] = ok
                    r["failure"] = None if ok else classify_failure(qs[r["id"]], r["steps"], None)
        df = pd.DataFrame(recs).drop_duplicates("id", keep="last")
        k, n = int(df.success.sum()), len(df)
        lo, hi = wilson(k, n)
        row = {"model": df.model.iloc[0], "k": k, "n": n, "succ": round(k / n, 3),
               "wilson_lo": round(lo, 3), "wilson_hi": round(hi, 3),
               "avg_requests_per_run": round(df.n_requests.mean(), 2)}
        for t in ("regular", "edge", "no_answer"):
            sub = df[df.type == t]
            row[t] = f"{int(sub.success.sum())}/{len(sub)}"
        row["failures"] = json.dumps(df[~df.success].failure.value_counts().to_dict(), ensure_ascii=False)
        rows.append(row)
    if not rows:
        print("אין עדיין תוצאות.")
        return
    summary = pd.DataFrame(rows)
    summary.to_csv(folder / "summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    plot(summary, folder)


def plot(summary, folder: Path = None):
    folder = folder or RESULTS
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = range(len(summary))
    y = summary.succ
    err = [y - summary.wilson_lo, summary.wilson_hi - y]
    ax.bar(x, y, color="#4a7fb0", width=0.55)
    ax.errorbar(x, y, yerr=err, fmt="none", ecolor="black", capsize=6, lw=1.5)
    for i, r in summary.reset_index().iterrows():
        ax.text(i, r.wilson_hi + 0.03, f"{r.k}/{r.n}", ha="center", fontsize=10)
    ax.set_xticks(list(x), summary.model, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Success rate")
    ax.set_title("Agent success rate per model (95% Wilson interval)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "model_comparison.png", dpi=160)
    print(f"\nגרף נשמר: {folder / 'model_comparison.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="label של מודל מ-config.MODELS")
    ap.add_argument("--all", action="store_true", help="כל המודלים שיש להם מפתח")
    ap.add_argument("--summary", action="store_true", help="רק סיכום וגרף")
    ap.add_argument("--rescore", help="תיקייה עם תוצאות ישנות לבדיקה מחדש בכלל ההצלחה הנוכחי")
    ap.add_argument("--sleep", type=float, default=15.0, help="שניות המתנה בין שאלות (מגבלת קצב)")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    if a.rescore:
        rescore(ROOT / a.rescore)
        sys.exit()
    if not a.summary:
        labels = [m["label"] for m in config.available_models()] if a.all else [a.model]
        if not labels or labels == [None]:
            sys.exit("ציינו --model \"<label>\" או --all (וודאו שהמפתח מוגדר ב-.env)")
        for lab in labels:
            run_model(lab, a.sleep)
    summarize()
