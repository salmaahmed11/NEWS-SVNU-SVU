"""واجهة Streamlit للبحث في أخبار جامعة جنوب الوادي (SVU) والجامعة الأهلية (SVNU).

التشغيل محليًا:  streamlit run streamlit_app.py
"""
import streamlit as st

st.set_page_config(page_title="البحث في أخبار جامعة جنوب الوادي", page_icon="📰", layout="centered")

st.markdown(
    """
    <style>
    html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"] { direction: rtl; text-align: right; }
    .stTextInput input { direction: rtl; text-align: right; }
    .news-card { border: 1px solid rgba(128,128,128,.3); border-radius: 12px; padding: 14px 16px; margin-bottom: 12px; }
    .news-card h4 { margin: 0 0 6px 0; }
    .news-meta { color: gray; font-size: .85rem; margin-bottom: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="جاري تحميل النموذج وبناء الفهرس (أول مرة فقط، قد تستغرق دقائق)...")
def get_engine():
    from search_engine import NewsSearchEngine
    return NewsSearchEngine()


st.title("📰 البحث في أخبار جامعة جنوب الوادي")
st.caption("بحث دلالي + بحث بالكلمات المفتاحية في أخبار الجامعة الحكومية (SVU) والأهلية (SVNU).")

engine = get_engine()

with st.sidebar:
    st.header("⚙️ إعدادات البحث")
    mode_label = st.radio(
        "نوع البحث",
        ["هجين (الأفضل)", "دلالي (بالمعنى)", "كلمات مفتاحية"],
    )
    mode = {"هجين (الأفضل)": "hybrid", "دلالي (بالمعنى)": "vector", "كلمات مفتاحية": "keyword"}[mode_label]
    uni_label = st.selectbox("الجامعة", ["الكل", "حكومية", "أهلية"])
    uni_type = None if uni_label == "الكل" else uni_label
    top_k = st.slider("عدد النتائج", 1, 20, 5)
    st.markdown("---")
    st.metric("عدد الأخبار", int(engine.chunks["ID"].nunique()))
    st.metric("عدد المقاطع", len(engine.chunks))

query = st.text_input("اكتب سؤالك أو كلمات البحث", placeholder="مثال: مبادرة التبرع بالدم")

if query.strip():
    with st.spinner("جاري البحث..."):
        results = engine.search(query.strip(), mode=mode, top_k=top_k, university_type=uni_type)
    if not results:
        st.warning("مفيش خبر في أخبار الجامعة بيجاوب على السؤال ده.")
    else:
        top = results[0]
        st.subheader("أقرب إجابة")
        st.success(f"**{top['title']}** ({top['date']})\n\n{engine.lead(top['id'], top['title'])}")
        st.subheader(f"النتائج ({len(results)})")
        for r in results:
            st.markdown(
                f"""<div class="news-card">
                <h4>{r['title']}</h4>
                <div class="news-meta">{r['university']} · {r['university_type']} · {r['date']} · الدرجة: {r['score']}</div>
                <div>{r['snippet']}…</div>
                <div style="margin-top:8px"><a href="{r['link']}" target="_blank">🔗 فتح الخبر</a></div>
                </div>""",
                unsafe_allow_html=True,
            )
else:
    st.info("اكتب سؤالك في الخانة أعلاه لبدء البحث.")
