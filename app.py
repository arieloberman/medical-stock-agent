"""
אפליקציית Streamlit: סוכן לניהול מלאי ציוד רפואי.
הרצה מקומית:  streamlit run app.py
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
import tools
from agent import run_agent

st.set_page_config(page_title="סוכן מלאי ציוד רפואי", page_icon="🩺", layout="wide")

# ---------- עברית: מימין לשמאל ----------
st.markdown("""
<style>
.stApp, .stMarkdown, .stChatMessage, .stTextInput, .stSelectbox, .stRadio,
[data-testid="stSidebar"], [data-testid="stExpander"], .stAlert, .stTabs, .stButton { direction: rtl; text-align: right; }
[data-testid="stChatInput"] textarea { direction: rtl; text-align: right; }
code, pre { direction: ltr; text-align: left; }
</style>
""", unsafe_allow_html=True)

COL_HE = {
    "sku": "מק\"ט", "name": "פריט", "unit": "יחידה", "on_hand": "במלאי", "on_order": "בהזמנה",
    "reorder_point": "נקודת הזמנה (ROP)", "eoq": "EOQ", "safety_stock": "מלאי ביטחון",
    "needs_order": "צריך להזמין", "recommended_qty": "כמות מומלצת", "reliable": "הערכה אמינה",
    "notes": "הערות", "mean_daily_demand": "ביקוש יומי ממוצע", "std_daily_demand": "סטיית תקן",
    "lead_time_days": "זמן אספקה (ימים)", "inventory_position": "מלאי + בהזמנה",
    "days_with_data": "ימי היסטוריה", "total_demand": "סך ביקוש",
}

EXAMPLES = [
    "מה צריך להזמין היום?",
    "מה נקודת ההזמנה של סט עירוי?",
    "כמה מזרקי אינסולין צריך להזמין?",
    "האם צריך להזמין סד צוואר?",
    "צור טיוטת הזמנה לסט עירוי בכמות המומלצת",
]

# ---------- מצב ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_q" not in st.session_state:
    st.session_state.pending_q = None


def new_chat():
    st.session_state.messages = []
    st.session_state.pending_q = None


def to_df(rows):
    df = pd.DataFrame(rows)
    if "notes" in df:
        df["notes"] = df["notes"].map(lambda v: " ".join(v) if isinstance(v, list) else (v or ""))
    for c in ("needs_order", "reliable"):
        if c in df:
            df[c] = df[c].map({True: "כן", False: "לא"})
    return df.rename(columns=COL_HE)


def result_table(steps):
    """טבלה מתוצאת הכלי האחרון שמחזיר רשימה או מספרים."""
    for s in reversed(steps):
        r = s["result"]
        if not isinstance(r, dict) or "error" in r:
            continue
        if isinstance(r.get("items"), list) and r["items"]:
            return to_df(r["items"])
        if s["tool"] == "inventory_policy" and "reorder_point" in r:
            keep = ["sku", "name", "on_hand", "on_order", "mean_daily_demand", "std_daily_demand",
                    "lead_time_days", "safety_stock", "reorder_point", "eoq", "needs_order",
                    "recommended_qty", "reliable", "notes"]
            return to_df([{k: r[k] for k in keep}])
        if s["tool"] == "get_demand_stats" and "mean_daily_demand" in r:
            keep = ["sku", "name", "days_with_data", "mean_daily_demand", "std_daily_demand",
                    "total_demand", "reliable"]
            return to_df([{k: r[k] for k in keep}])
    return None


# ---------- סרגל צד ----------
with st.sidebar:
    st.header("🩺 הגדרות")
    avail = config.available_models()
    options = [m["label"] for m in (avail or config.MODELS)]
    model_label = st.selectbox("מודל", options)
    if not avail:
        st.warning("לא הוגדר אף מפתח API. הוסיפו מפתח ב-.env או ב-Secrets.")
    service = st.radio("רמת שירות (לטבלת ההזמנה)", [0.90, 0.95, 0.99], index=1,
                       format_func=lambda v: f"{int(v*100)}%", horizontal=True)
    st.button("🗒️ שיחה חדשה", on_click=new_chat, width='stretch')
    st.caption("הנתונים סינתטיים. ההיסטוריה עד 30.11.2026.")
    st.caption("בשכבה החינמית האפליקציה 'נרדמת' אחרי זמן בלי שימוש; הטעינה הראשונה יכולה לקחת עשרות שניות.")

st.title("סוכן מלאי לציוד רפואי")
st.caption("שאלו בשפה חופשית על מלאי, נקודות הזמנה וכמויות. כל מספר מגיע מכלי חישוב, ואפשר לראות איזה.")

tab_chat, tab_order, tab_item, tab_req = st.tabs(
    ["💬 שיחה", "📦 להזמנה היום", "📈 פריט", "📝 טיוטות שנרשמו"])

# ---------- לשונית שיחה ----------
with tab_chat:
    cols = st.columns(len(EXAMPLES))
    for c, q in zip(cols, EXAMPLES):
        if c.button(q, width='stretch'):
            st.session_state.pending_q = q

    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            if m.get("error"):
                st.error(m["error"])
            if m.get("content"):
                st.markdown(m["content"])
            if m.get("table") is not None:
                st.dataframe(m["table"], hide_index=True, width='stretch')
            if m.get("steps"):
                with st.expander(f"🔧 צעדי הסוכן ({len(m['steps'])} קריאות לכלים)"):
                    for j, s in enumerate(m["steps"], 1):
                        st.markdown(f"**{j}. `{s['tool']}`**")
                        st.markdown("ארגומנטים:")
                        st.json(s["args"], expanded=False)
                        st.markdown("תוצאה:")
                        st.json(s["result"], expanded=False)
            for k, p in enumerate(m.get("pending", [])):
                a = p["args"]
                box = st.container(border=True)
                box.markdown(f"**פעולה ממתינה לאישור:** טיוטת הזמנה ל-`{a.get('sku')}`, "
                             f"כמות **{a.get('qty')}**  \nנימוק: {a.get('reason', '')}")
                if p.get("status") == "approved":
                    box.success(f"אושר ונרשם: {p['outcome'].get('request_id')}")
                elif p.get("status") == "rejected":
                    box.info("בוטל. לא נרשם דבר.")
                elif p.get("status") == "failed":
                    box.error(p["outcome"].get("error"))
                else:
                    b1, b2 = box.columns(2)
                    if b1.button("✅ אשר", key=f"ok_{i}_{k}"):
                        out = tools.draft_purchase_request(a.get("sku"), a.get("qty"), a.get("reason", ""))
                        p["status"] = "failed" if "error" in out else "approved"
                        p["outcome"] = out
                        st.rerun()
                    if b2.button("❌ בטל", key=f"no_{i}_{k}"):
                        p["status"] = "rejected"
                        st.rerun()

    typed = st.chat_input("כתבו שאלה...")
    question = typed or st.session_state.pending_q
    st.session_state.pending_q = None
    if question:
        history = [{"role": m["role"], "content": m["content"]}
                   for m in st.session_state.messages if m.get("content")]
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("הסוכן עובד..."):
            res = run_agent(question, config.model_by_label(model_label), history=history)
        st.session_state.messages.append({
            "role": "assistant",
            "content": res.answer,
            "steps": res.steps,
            "table": result_table(res.steps),
            "pending": [dict(p, status="waiting") for p in res.pending],
            "error": res.error,
        })
        st.rerun()

# ---------- לשונית להזמנה היום ----------
with tab_order:
    st.subheader(f"פריטים להזמנה היום (רמת שירות {int(service*100)}%)")
    pol = tools.inventory_policy(service_level=service, only_needing_order=True)
    if pol["count"] == 0:
        st.success("אין פריטים שצריך להזמין.")
    else:
        df = pd.DataFrame(pol["items"])
        df["reason"] = df.apply(lambda r: f"מלאי+בהזמנה {r.on_hand + r.on_order} ≤ ROP {r.reorder_point}", axis=1)
        df["notes"] = df["notes"].map(lambda v: " ".join(v))
        df.insert(0, "בחר", df["reliable"])  # פריט לא אמין לא מסומן כברירת מחדל
        view = df[["בחר", "sku", "name", "on_hand", "on_order", "reorder_point",
                   "recommended_qty", "reason", "notes"]].rename(columns=COL_HE | {"reason": "נימוק"})
        edited = st.data_editor(view, hide_index=True, width='stretch',
                                disabled=[c for c in view.columns if c not in ("בחר", "כמות מומלצת")])
        st.caption("⚠️ פריטים עם מעט היסטוריה לא מסומנים כברירת מחדל. אפשר לשנות כמות לפני יצירה.")
        if st.button("📝 צור טיוטות הזמנה לשורות המסומנות", type="primary"):
            chosen = edited[edited["בחר"]]
            ok, failed = [], []
            for _, r in chosen.iterrows():
                out = tools.draft_purchase_request(r["מק\"ט"], r["כמות מומלצת"], r["נימוק"])
                if "error" in out:
                    failed.append(f"{r['מק"ט']}: {out['error']}")
                else:
                    ok.append(out["request_id"])
            if not ok and not failed:
                st.info("לא סומנו שורות.")
            if ok:
                st.success(f"נוצרו {len(ok)} טיוטות. אפשר לראות אותן בלשונית 'טיוטות שנרשמו'.")
            for f in failed:
                st.error(f"לא נוצרה טיוטה ל-{f}")

# ---------- לשונית פריט ----------
with tab_item:
    names = {f"{r.sku} · {r.name}": r.sku for r in tools.ITEMS.itertuples()}
    pick = st.selectbox("בחרו פריט", list(names))
    sku = names[pick]
    p = tools.inventory_policy(sku, service_level=service)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("במלאי + בהזמנה", p["inventory_position"])
    c2.metric("נקודת הזמנה (ROP)", p["reorder_point"])
    c3.metric("מלאי ביטחון", p["safety_stock"])
    c4.metric("EOQ", p["eoq"])
    for n in p["notes"]:
        st.warning(n)

    hist = tools.DEMAND[tools.DEMAND.sku == sku].sort_values("date")
    fig = go.Figure()
    fig.add_bar(x=hist.date, y=hist.qty, name="ביקוש יומי", marker_color="#9db4c0")
    fig.add_scatter(x=hist.date, y=hist.qty.rolling(7, min_periods=1).mean(),
                    name="ממוצע נע 7 ימים", line=dict(color="#1f4e79", width=2))
    fig.update_layout(title="ביקוש היסטורי", height=320, margin=dict(t=40, b=20),
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, width='stretch')

    # תחזית מלאי פשוטה: ירידה בקצב הביקוש הממוצע, מול קו ROP.
    # ההזמנה הפתוחה (on_order) מניחים שתגיע בעוד זמן אספקה אחד (L ימים).
    days = list(range(0, 31))
    rate, L = p["mean_daily_demand"], p["lead_time_days"]
    proj = [max(0, p["on_hand"] - rate * d) for d in days]
    proj_in = [max(0, p["on_hand"] + (p["on_order"] if d >= L else 0) - rate * d) for d in days]
    fig2 = go.Figure()
    if p["on_order"] > 0:
        fig2.add_scatter(x=days, y=proj_in, name=f"מלאי צפוי כולל ההזמנה הפתוחה ({p['on_order']}, מגיעה ביום {L})",
                         line=dict(color="#1f4e79", width=2))
        fig2.add_scatter(x=days, y=proj, name="בלי ההזמנה הפתוחה", line=dict(color="#9db4c0", dash="dot"))
    else:
        fig2.add_scatter(x=days, y=proj, name="מלאי צפוי (אין הזמנה פתוחה)", line=dict(color="#1f4e79", width=2))
    fig2.add_hline(y=p["reorder_point"], line_dash="dash", line_color="#c0392b",
                   annotation_text="ROP")
    fig2.add_hline(y=p["safety_stock"], line_dash="dot", line_color="#e67e22",
                   annotation_text="מלאי ביטחון")
    fig2.update_layout(title="מלאי מול נקודת ההזמנה (30 הימים הבאים)", xaxis_title="ימים מהיום",
                       height=320, margin=dict(t=40, b=20), legend=dict(orientation="h"))
    st.plotly_chart(fig2, width='stretch')

# ---------- לשונית טיוטות ----------
with tab_req:
    reqs = tools.list_purchase_requests()
    if reqs.empty:
        st.info("עדיין לא נרשמו טיוטות הזמנה.")
    else:
        st.dataframe(reqs.iloc[::-1], hide_index=True, width='stretch')
        st.download_button("⬇️ הורדה כ-CSV", reqs.to_csv(index=False).encode("utf-8-sig"),
                           "purchase_requests.csv", "text/csv")
