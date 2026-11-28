"""
app.py - Hybrid Fake News Detector (Streamlit)
Method 1: ML model trained on a dataset (pattern-based)
Method 2: Free web verification (fact-check sites + trusted news sources)
Run train.py first, then:  streamlit run app.py
"""
import re
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Fake News Detector", page_icon="📰")


@st.cache_resource
def load():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("vectorizer.pkl", "rb") as f:
        vec = pickle.load(f)
    return model, vec


def clean(t):
    t = t.lower()
    t = re.sub(r"^.*?\(reuters\)\s*-\s*", "", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


model, vec = load()

st.title("📰 Fake News Detector")
st.write("Paste any news headline or article. Two methods will analyse it.")

text = st.text_area("News text", height=200, placeholder="Paste news here...")

if st.button("Check"):
    if len(text.split()) < 5:
        st.warning("Please enter at least a few words.")
    else:
        # ---------- Method 1: ML ----------
        X = vec.transform([clean(text)])
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        st.subheader("Method 1: Pattern-based ML model")
        if pred == 1:
            st.error(f"Writing style looks FAKE (confidence {proba[1]*100:.1f}%)")
        else:
            st.success(f"Writing style looks REAL (confidence {proba[0]*100:.1f}%)")
        st.caption("Trained on a fixed dataset, so it judges writing style, not facts.")

        # ---------- Method 2: Web verification ----------
        st.subheader("Method 2: Web verification")
        try:
            from verify import verify          # loaded only when needed
            with st.spinner("Searching the web..."):
                res = verify(text)
        except Exception as e:
            res = {"verdict": "ERROR", "reason": f"Web verification unavailable: {e}",
                   "debunked": [], "trusted": []}

        if res["verdict"] == "FAKE":
            st.error("🚨 Likely FAKE: " + res["reason"])
        elif res["verdict"] == "REAL":
            st.success("✅ Likely REAL: " + res["reason"])
        elif res["verdict"] == "UNVERIFIED":
            st.warning("⚠️ Unverified: " + res["reason"])
        else:
            st.info(res["reason"])

        for title, items in [("Fact-check articles found", res["debunked"]),
                             ("Trusted news sources found", res["trusted"])]:
            if items:
                st.markdown(f"**{title}:**")
                for r in items[:5]:
                    st.markdown(f"- [{r['title']}]({r['url']})")

st.divider()
st.subheader("Model comparison (Method 1)")
try:
    st.dataframe(pd.read_csv("results.csv"), hide_index=True)
except FileNotFoundError:
    st.info("Run train.py to generate results.")
