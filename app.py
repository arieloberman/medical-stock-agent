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
.stApp, [data-testid="stSidebar"], [data-testid="stMain"] { direction: rtl; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
[data-testid="stHeading"], [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"],
[data-testid="stMetric"], [data-testid="stExpander"] summary, .stAlert, .stChatMessage {
    direction: rtl; text-align: right; }
[data-baseweb="tab-list"] { direction: rtl; }
[data-testid="stChatInput"] textarea { direction: rtl; text-align: right; }
/* כרטיסי ה-KPI: ממורכזים (כותרת + אייקון עזרה + מספר) */
.st-key-order_kpis [data-testid="stMetric"], .st-key-order_kpis [data-testid="stMetric"] *,
.st-key-sim_kpis [data-testid="stMetric"], .st-key-sim_kpis [data-testid="stMetric"] * {
    text-align: center !important; justify-content: center !important; }
.st-key-order_kpis [data-testid="stMetricLabel"], .st-key-sim_kpis [data-testid="stMetricLabel"] {
    display: flex !important; align-items: center !important; justify-content: center !important; gap: 0.35rem !important; }
.st-key-order_kpis [data-testid="stMetricLabel"] > *, .st-key-sim_kpis [data-testid="stMetricLabel"] > * {
    width: auto !important; flex: 0 1 auto !important; }
.st-key-order_kpis [data-testid="stMetricLabel"] *, .st-key-sim_kpis [data-testid="stMetricLabel"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
/* ---------- עיצוב ---------- */
.hero { background: linear-gradient(135deg, #0F766E 0%, #14B8A6 100%); color: #fff;
    padding: 1.1rem 1.4rem; border-radius: 14px; margin-bottom: 0.8rem; }
.hero h1 { color: #fff !important; font-size: 1.9rem; margin: 0; padding: 0; }
.hero p { color: #E6FFFB !important; margin: 0.3rem 0 0 0; font-size: 0.98rem; }
[data-testid="stMetric"] { background: #F0F7F6; border: 1px solid #CCE7E3; border-radius: 12px; padding: 0.6rem 0.8rem; }
[data-baseweb="tab"] { font-weight: 600; }
[data-testid="stSidebar"] { border-left: 1px solid #CCE7E3; }
.st-key-examples button { border-radius: 999px; border-color: #99D5CF; }
/* קוד ו-JSON נשארים משמאל לימין, אחרת הסוגריים מתהפכים */
code, pre, [data-testid="stJson"], [data-testid="stJson"] * { direction: ltr !important; text-align: left !important; }
</style>
""", unsafe_allow_html=True)

COL_HE = {
    "sku": "מק\"ט", "name": "פריט", "unit": "יחידה", "on_hand": "במלאי", "on_order": "בהזמנה",
    "reorder_point": "נקודת הזמנה (ROP)", "eoq": "כמות הזמנה כלכלית (EOQ)", "safety_stock": "מלאי ביטחון",
    "needs_order": "צריך להזמין", "recommended_qty": "כמות מומלצת", "reliable": "הערכה אמינה",
    "notes": "הערות", "mean_daily_demand": "ביקוש יומי ממוצע", "std_daily_demand": "סטיית תקן",
    "lead_time_days": "זמן אספקה (ימים)", "inventory_position": "מלאי + בהזמנה",
    "days_with_data": "ימי היסטוריה", "total_demand": "סך ביקוש",
}

# תווית קצרה לכפתור -> השאלה המלאה שנשלחת לסוכן
EXAMPLES = {
    "מה להזמין היום?": "מה צריך להזמין היום?",
    "נקודת הזמנה: סט עירוי": "מה נקודת ההזמנה של סט עירוי?",
    "מזרקי אינסולין": "כמה מזרקי אינסולין צריך להזמין?",
    "להזמין סד צוואר?": "האם צריך להזמין סד צוואר?",
    "טיוטה: סט עירוי": "צור טיוטת הזמנה לסט עירוי בכמות המומלצת",
}

# ---------- מצב ----------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_q" not in st.session_state:
    st.session_state.pending_q = None


def new_chat():
    """Reset the chat message history and any pending example question in session state."""
    st.session_state.messages = []
    st.session_state.pending_q = None


def format_results_table(rows):
    """Format a list of tool result records into a localized Hebrew RTL DataFrame."""
    df = pd.DataFrame(rows)
    if "unit" in df and "name" in df:  # היחידה נכנסת לשם הפריט, למשל "מזרק 5 מ"ל (קופסה 100)"
        df["name"] = [n if u == "יחידה" else f"{n} ({u})" for n, u in zip(df["name"], df["unit"])]
        df = df.drop(columns="unit")
    # פחות עמודות = הטבלה נכנסת לרוחב המסך בלי גלילה
    if "recommended_qty" in df and "eoq" in df and len(df) > 1:
        df = df.drop(columns="eoq")
    if "needs_order" in df and df["needs_order"].nunique() == 1 and len(df) > 1:
        df = df.drop(columns="needs_order")
    if "reliable" in df and df["reliable"].all() and len(df) > 1:
        df = df.drop(columns="reliable")
    if "notes" in df:
        df["notes"] = df["notes"].map(lambda v: " ".join(v) if isinstance(v, list) else (v or ""))
    for c in ("needs_order", "reliable"):
        if c in df:
            df[c] = df[c].map({True: "כן", False: "לא"})
    df = df.rename(columns=COL_HE)
    if len(df) == 1:  # פריט אחד: טבלה אנכית של שדה וערך, כדי שלא תצא מרוחב המסך
        df = pd.DataFrame({"שדה": df.columns, "ערך": [str(v) for v in df.iloc[0]]})
    return rtl_cols(df)


def rtl_cols(df):
    """Reverse DataFrame column order so the primary column appears on the right in RTL layouts."""
    return df[df.columns[::-1]]


def rtl_fig(fig):
    """Configure a Plotly figure for RTL display (reversed x-axis, right-side y-axis, right-aligned title and legend)."""
    fig.update_layout(
        title=dict(x=1, xanchor="right"),
        legend=dict(orientation="h", x=1, xanchor="right", y=-0.25),
        xaxis=dict(autorange="reversed"),
        yaxis=dict(side="right"),
        margin=dict(l=20, r=60),
    )
    return fig


def result_table(steps):
    """Extract a display DataFrame from the most recent successful tool call that returned tabular or numeric data."""
    for step in reversed(steps):
        tool_result = step["result"]
        if not isinstance(tool_result, dict) or "error" in tool_result:
            continue
        if isinstance(tool_result.get("items"), list) and tool_result["items"]:
            return format_results_table(tool_result["items"])
        if step["tool"] == "inventory_policy" and "reorder_point" in tool_result:
            keep = ["sku", "name", "on_hand", "on_order", "mean_daily_demand", "std_daily_demand",
                    "lead_time_days", "safety_stock", "reorder_point", "eoq", "needs_order",
                    "recommended_qty", "reliable", "notes"]
            return format_results_table([{k: tool_result[k] for k in keep}])
        if step["tool"] == "get_demand_stats" and "mean_daily_demand" in tool_result:
            keep = ["sku", "name", "days_with_data", "mean_daily_demand", "std_daily_demand",
                    "total_demand", "reliable"]
            return format_results_table([{k: tool_result[k] for k in keep}])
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
    with st.expander("ℹ️ מה הסוכן יודע לעשות"):
        st.markdown(
            "**כן:**\n"
            "- מלאי נוכחי והזמנות פתוחות\n"
            "- ביקוש יומי ממוצע ופיזור\n"
            "- מלאי ביטחון, נקודת הזמנה (ROP) וכמות הזמנה (EOQ)\n"
            "- טיוטת הזמנת רכש, שנרשמת רק אחרי אישור שלכם\n\n"
            "**לא:**\n"
            "- תאריכי תפוגה ואצוות\n"
            "- בחירת ספקים ומחירים\n"
            "- שליחת הזמנה אמיתית לספק")
    st.caption("הנתונים סינתטיים. ההיסטוריה עד 30.11.2026.")
    st.caption("בשכבה החינמית האפליקציה 'נרדמת' אחרי זמן בלי שימוש; הטעינה הראשונה יכולה לקחת עשרות שניות.")

st.markdown(
    '<div class="hero"><h1>🩺 סוכן מלאי לציוד רפואי</h1>'
    '<p>שאלו בשפה חופשית על מלאי, נקודות הזמנה וכמויות. כל מספר מגיע מכלי חישוב, ואפשר לראות איזה.</p></div>',
    unsafe_allow_html=True)

tab_chat, tab_order, tab_item, tab_sim, tab_req = st.tabs(
    ["💬 שיחה", "📦 להזמנה היום", "📈 פריט", "🧪 סימולציית 90 יום", "📝 טיוטות שנרשמו"])

# ---------- לשונית שיחה ----------
with tab_chat:
    with st.container(key="examples"):
        cols = st.columns(len(EXAMPLES))
        for c, (label, q) in zip(cols, EXAMPLES.items()):
            if c.button(label, width='stretch', help=q):
                st.session_state.pending_q = q

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg.get("error"):
                st.error(msg["error"])
            if msg.get("content"):
                st.markdown(msg["content"])
            if msg.get("table") is not None:
                st.dataframe(msg["table"], hide_index=True, width='stretch')
            if msg.get("steps"):
                with st.expander(f"🔧 צעדי הסוכן ({len(msg['steps'])} קריאות לכלים)"):
                    for j, step in enumerate(msg["steps"], 1):
                        st.markdown(f"**{j}. `{step['tool']}`**")
                        st.markdown("ארגומנטים:")
                        st.json(step["args"], expanded=False)
                        st.markdown("תוצאה:")
                        st.json(step["result"], expanded=False)
            for k, pending_action in enumerate(msg.get("pending", [])):
                action_args = pending_action["args"]
                box = st.container(border=True)
                box.markdown(f"**פעולה ממתינה לאישור:** טיוטת הזמנה ל-`{action_args.get('sku')}`, "
                             f"כמות **{action_args.get('qty')}**  \nנימוק: {action_args.get('reason', '')}")
                if pending_action.get("status") == "approved":
                    box.success(f"אושר ונרשם: {pending_action['outcome'].get('request_id')}")
                elif pending_action.get("status") == "rejected":
                    box.info("בוטל. לא נרשם דבר.")
                elif pending_action.get("status") == "failed":
                    box.error(pending_action["outcome"].get("error"))
                else:
                    approve_col, cancel_col = box.columns(2)
                    if approve_col.button("✅ אשר", key=f"ok_{i}_{k}"):
                        outcome = tools.draft_purchase_request(
                            action_args.get("sku"), action_args.get("qty"), action_args.get("reason", "")
                        )
                        pending_action["status"] = "failed" if "error" in outcome else "approved"
                        pending_action["outcome"] = outcome
                        st.rerun()
                    if cancel_col.button("❌ בטל", key=f"no_{i}_{k}"):
                        pending_action["status"] = "rejected"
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
        # החלוקה זהה לתיבות הסימון בטבלה: אמין = מסומן מראש, לא אמין (מעט היסטוריה) = לא מסומן
        unreliable = df[~df["reliable"]]
        n_unreliable = len(unreliable)
        n_reliable = pol["count"] - n_unreliable
        m1, m2, m3 = st.container(key="order_kpis").columns(3)
        m1.metric("📦 פריטים מתחת לנקודת הזמנה", pol["count"],
                  help="פריטים שבהם מלאי + בהזמנה לא עולה על נקודת ההזמנה (ROP), לפי רמת השירות שנבחרה.")
        m2.metric("✅ מאושרים אוטומטית", n_reliable,
                  help="לפחות 30 ימי היסטוריית ביקוש. מסומנים מראש בטבלה.")
        m3.metric("⚠️ דורשים אימות", n_unreliable,
                  help="פחות מ-30 ימי היסטוריית ביקוש. לא מסומנים מראש: כדאי לבדוק את הכמות לפני שמזמינים.")

        df["reason"] = df.apply(lambda r: f"מלאי+בהזמנה ({r.on_hand + r.on_order}) לא מעל נקודת ההזמנה ({r.reorder_point})", axis=1)
        df["notes"] = df["notes"].map(lambda v: " ".join(v))
        df.insert(0, "בחר", df["reliable"])  # פריט לא אמין לא מסומן כברירת מחדל
        reasons = dict(zip(df.sku, df.reason))  # הנימוק נשמר בטיוטה, לא מוצג (חוסך רוחב)
        view = df[["בחר", "sku", "name", "on_hand", "on_order", "reorder_point",
                   "recommended_qty", "notes"]].rename(columns=COL_HE)
        view = rtl_cols(view)
        edited = st.data_editor(
            view, hide_index=True, width='stretch',
            disabled=[c for c in view.columns if c not in ("בחר", "כמות מומלצת")],
            column_config={"הערות": st.column_config.TextColumn(width="medium"),
                           "פריט": st.column_config.TextColumn(width="medium"),
                           "בחר": st.column_config.CheckboxColumn(width="small")})
        st.caption("⚠️ פריטים עם מעט היסטוריה לא מסומנים כברירת מחדל. אפשר לשנות כמות לפני יצירה.")
        if st.button("📝 צור טיוטות הזמנה לשורות המסומנות", type="primary"):
            chosen = edited[edited["בחר"]]
            ok, failed = [], []
            for _, r in chosen.iterrows():
                out = tools.draft_purchase_request(r["מק\"ט"], r["כמות מומלצת"], reasons[r["מק\"ט"]])
                if "error" in out:
                    failed.append("{}: {}".format(r['מק"ט'], out["error"]))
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
    needing_skus = {i["sku"] for i in pol["items"]}
    ordered_items = sorted(tools.ITEMS.itertuples(), key=lambda r: (r.sku not in needing_skus, r.sku))
    names = {f"{'🔴' if r.sku in needing_skus else '🟢'} {r.sku} · {r.name}": r.sku for r in ordered_items}
    pick = st.selectbox("בחרו פריט (פריטים שדורשים הזמנה מופיעים ראשונים)", list(names))
    sku = names[pick]
    policy = tools.inventory_policy(sku, service_level=service)
    status_txt = f"🔴 נדרשת הזמנה (כמות מומלצת: {policy['recommended_qty']})" if policy["needs_order"] else "🟢 מלאי תקין"
    st.caption(f"יחידת ספירה: **{policy['unit']}** · זמן אספקה: **{policy['lead_time_days']} ימים** · סטטוס: **{status_txt}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("במלאי + בהזמנה", policy["inventory_position"])
    c2.metric("נקודת הזמנה (ROP)", policy["reorder_point"])
    c3.metric("מלאי ביטחון", policy["safety_stock"])
    c4.metric("EOQ", policy["eoq"])
    for note in policy["notes"]:
        st.warning(note)

    hist = tools.DEMAND[tools.DEMAND.sku == sku].sort_values("date")
    demand_fig = go.Figure()
    demand_fig.add_bar(x=hist.date, y=hist.qty, name="ביקוש יומי", marker_color="#99D5CF")
    demand_fig.add_scatter(x=hist.date, y=hist.qty.rolling(7, min_periods=1).mean(),
                           name="ממוצע נע 7 ימים", line=dict(color="#0F766E", width=2))
    demand_fig.update_layout(title="ביקוש היסטורי", height=320, margin=dict(t=40, b=20))
    rtl_fig(demand_fig)
    st.plotly_chart(demand_fig, width='stretch')

    # תחזית מלאי פשוטה: ירידה בקצב הביקוש הממוצע, מול קו ROP.
    # ההזמנה הפתוחה (on_order) מניחים שתגיע בעוד זמן אספקה אחד (L ימים).
    days = list(range(0, 31))
    rate, L = policy["mean_daily_demand"], policy["lead_time_days"]
    projected_stock = [max(0, policy["on_hand"] - rate * d) for d in days]
    projected_with_order = [max(0, policy["on_hand"] + (policy["on_order"] if d >= L else 0) - rate * d) for d in days]
    forecast_fig = go.Figure()
    if policy["on_order"] > 0:
        forecast_fig.add_scatter(x=days, y=projected_with_order,
                                 name=f"מלאי צפוי כולל ההזמנה הפתוחה ({policy['on_order']}, מגיעה ביום {L})",
                                 line=dict(color="#0F766E", width=2))
        forecast_fig.add_scatter(x=days, y=projected_stock, name="בלי ההזמנה הפתוחה", line=dict(color="#99D5CF", dash="dot"))
    else:
        forecast_fig.add_scatter(x=days, y=projected_stock, name="מלאי צפוי (אין הזמנה פתוחה)", line=dict(color="#0F766E", width=2))
    forecast_fig.add_hline(y=policy["reorder_point"], line_dash="dash", line_color="#c0392b",
                           annotation_text=f"נקודת הזמנה (ROP): {policy['reorder_point']}", annotation_position="top left")
    forecast_fig.add_hline(y=policy["safety_stock"], line_dash="dot", line_color="#e67e22",
                           annotation_text=f"מלאי ביטחון: {policy['safety_stock']}", annotation_position="top left")
    forecast_fig.update_layout(title="מלאי מול נקודת ההזמנה (30 הימים הבאים)", xaxis_title="ימים מהיום",
                               height=320, margin=dict(t=40, b=20))
    rtl_fig(forecast_fig)
    st.plotly_chart(forecast_fig, width='stretch')

# ---------- לשונית סימולציית 90 יום (בונוס) ----------
with tab_sim:
    st.subheader(f"סימולציית 90 ימים למדיניות המלאי (רמת שירות {int(service*100)}%)")
    st.caption("בדיקה לאחור על 90 הימים האחרונים: מה היה קורה אילו המחסן היה פועל לפי מדיניות (ROP, EOQ) וזמן האספקה L.")

    sim_all = tools.simulate_policy(service_level=service, days=90)
    k1, k2, k3 = st.container(key="sim_kpis").columns(3)
    k1.metric("⚠️ סך ימי חוסר", sim_all["total_stockout_days"],
              help="סך הימים (בכלל הפריטים) שבהם הביקוש עלה על המלאי הזמין במהלך 90 ימי הסימולציה.")
    k2.metric("📦 פריטים שחוו חוסר", f"{sim_all['items_with_stockout']} מתוך {sim_all['total_items']}",
              help="כמה פריטים מתוך הקטלוג הגיעו לפחות ליום חוסר אחד ב-90 הימים.")
    k3.metric("✅ ימים ללא חוסר", f"{sim_all['overall_in_stock_rate']:.1f}%",
              help=f"{sim_all['days_without_stockout']} מתוך {sim_all['calendar_days']} ימים שבהם לא היה אף חוסר במחסן.")

    # השוואה בין 3 רמות השירות
    comp_rows = []
    for sl in (0.90, 0.95, 0.99):
        s_sl = sim_all if sl == service else tools.simulate_policy(service_level=sl, days=90)
        mark = " ◀ נבחר" if sl == service else ""
        comp_rows.append({
            "רמת שירות": f"{int(sl*100)}%{mark}",
            "סך ימי חוסר": s_sl["total_stockout_days"],
            "פריטים שחוו חוסר": s_sl["items_with_stockout"],
            "ימים ללא חוסר (%)": f"{s_sl['overall_in_stock_rate']:.1f}% ({s_sl['days_without_stockout']}/{s_sl['calendar_days']})",
            "שווי מלאי ממוצע (₪)": f"₪{s_sl['avg_inventory_value_nis']:,}",
        })
    st.markdown("**השוואה בין רמות שירות (90 ימים):**")
    st.dataframe(rtl_cols(pd.DataFrame(comp_rows)), hide_index=True, width='stretch')

    # גרף סימולציה לפריט נבחר (פריטים עם חוסרים ראשונים)
    sim_names = {
        f"{'🔴' if i['stockout_days'] > 0 else '🟢'} {i['sku']} · {i['name']} ({i['stockout_days']} ימי חוסר)": i["sku"]
        for i in sim_all["items"]
    }
    pick_sim = st.selectbox("בחרו פריט לצפייה במסלול המלאי ב-90 הימים האחרונים", list(sim_names))
    sim_item = tools.simulate_policy(sim_names[pick_sim], service_level=service, days=90)
    st.caption(
        f"יחידת ספירה: **{sim_item['unit']}** · ימי חוסר: **{sim_item['stockout_days']} מתוך {sim_item['days_simulated']}** "
        f"({sim_item['in_stock_rate']}% ללא חוסר) · הזמנות שיצאו: **{sim_item['orders_placed']}** · "
        f"מלאי ממוצע: **{sim_item['avg_inventory']}** · "
        f"מענה לביקוש (Fill Rate): **{sim_item['fill_rate']}%**"
    )
    ddf = pd.DataFrame(sim_item["daily"])
    fig_sim = go.Figure()
    fig_sim.add_scatter(x=ddf["date"], y=ddf["on_hand"], name="מלאי מדומה (סוף יום)",
                        line=dict(color="#0F766E", width=2))
    arr_df = ddf[ddf["arrived"]]
    if not arr_df.empty:
        fig_sim.add_scatter(x=arr_df["date"], y=arr_df["on_hand"], mode="markers",
                            name=f"הגעת הזמנה ({len(arr_df)})",
                            marker=dict(color="#2e7d32", size=9, symbol="triangle-up"))
    so_df = ddf[ddf["stockout"]]
    if not so_df.empty:
        fig_sim.add_scatter(x=so_df["date"], y=so_df["on_hand"], mode="markers",
                            name=f"יום חוסר ({len(so_df)})",
                            marker=dict(color="#c0392b", size=10, symbol="x"))
    fig_sim.add_hline(y=sim_item["reorder_point"], line_dash="dash", line_color="#c0392b",
                      annotation_text=f"נקודת הזמנה (ROP): {sim_item['reorder_point']}", annotation_position="top left")
    fig_sim.add_hline(y=sim_item["safety_stock"], line_dash="dot", line_color="#e67e22",
                      annotation_text=f"מלאי ביטחון: {sim_item['safety_stock']}", annotation_position="top left")
    fig_sim.update_layout(title=f"סימולציית מלאי ל-{sim_item['days_simulated']} ימים · {sim_item['name']}",
                          height=340, margin=dict(t=40, b=20))
    rtl_fig(fig_sim)
    st.plotly_chart(fig_sim, width='stretch')

    with st.expander("📋 טבלת סיכום לכל 42 הפריטים"):
        sim_df = pd.DataFrame(sim_all["items"])
        sim_df["reliable"] = sim_df["reliable"].map({True: "כן", False: "לא"})
        sim_df = sim_df.rename(columns=COL_HE | {
            "days_simulated": "ימי סימולציה", "stockout_days": "ימי חוסר",
            "in_stock_rate": "ללא חוסר (%)", "orders_placed": "הזמנות שיצאו",
            "avg_inventory": "מלאי ממוצע",
        })
        st.dataframe(rtl_cols(sim_df), hide_index=True, width='stretch')

# ---------- לשונית טיוטות ----------
with tab_req:
    reqs = tools.list_purchase_requests()
    if reqs.empty:
        st.info("עדיין לא נרשמו טיוטות הזמנה.")
    else:
        show = reqs.iloc[::-1].copy()
        show["created_at"] = pd.to_datetime(show["created_at"]).dt.strftime("%d.%m.%Y %H:%M")
        show["status"] = show["status"].map({"draft": "טיוטה"}).fillna(show["status"])
        show = show.rename(columns=COL_HE | {"request_id": "מס' בקשה", "created_at": "תאריך יצירה",
                                             "qty": "כמות", "reason": "נימוק", "status": "סטטוס"})
        st.dataframe(rtl_cols(show), hide_index=True, width='stretch')
        st.download_button("⬇️ הורדה כ-CSV", reqs.to_csv(index=False).encode("utf-8-sig"),
                           "purchase_requests.csv", "text/csv")
