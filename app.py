# ============================================================
#   IPL 2024 RAG Q&A — Streamlit Web App
#   Run with: streamlit run app.py
# ============================================================

import streamlit as st
from rag_engine import IPLRagPipeline

# ── Page Configuration ──────────────────────────────────────
st.set_page_config(
    page_title="IPL 2024 RAG Q&A",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for IPL orange theme ─────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0F1117; }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #1a1f35, #0F1117);
        border: 1px solid #FF6B00;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 24px;
        text-align: center;
    }
    .main-header h1 { color: #FF8C3A; font-size: 28px; margin: 0; }
    .main-header p  { color: #94A3B8; font-size: 14px; margin: 6px 0 0; }

    /* Answer box */
    .answer-box {
        background: #1C1F2E;
        border: 1px solid #FF6B00;
        border-radius: 10px;
        padding: 18px 20px;
        margin: 12px 0;
        color: #E2E8F0;
        line-height: 1.7;
        font-size: 14px;
        white-space: pre-wrap;
    }

    /* Source card */
    .source-card {
        background: #13151E;
        border: 1px solid #2A2D3A;
        border-radius: 8px;
        padding: 12px 14px;
        margin: 6px 0;
        font-size: 12px;
        color: #94A3B8;
        line-height: 1.5;
    }
    .source-score {
        color: #FF8C3A;
        font-weight: 600;
        font-size: 11px;
    }

    /* Question pill */
    .question-pill {
        background: #252836;
        border-radius: 20px;
        padding: 8px 16px;
        display: inline-block;
        cursor: pointer;
        font-size: 13px;
        color: #CBD5E1;
        border: 1px solid #3A3D4E;
        margin: 4px;
    }

    /* Stats card */
    .stat-card {
        background: #1C1F2E;
        border: 1px solid #2A2D3A;
        border-radius: 10px;
        padding: 14px;
        text-align: center;
    }
    .stat-val { font-size: 28px; font-weight: 700; color: #FF8C3A; }
    .stat-lbl { font-size: 11px; color: #6B7280; margin-top: 4px; }

    /* Sidebar */
    .css-1d391kg { background: #13151E; }

    /* Hide Streamlit branding */
    #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Load RAG pipeline (cached so it only builds once) ───────
@st.cache_resource
def load_pipeline():
    return IPLRagPipeline(csv_path='data/ipl_2024_matches.csv')


# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏏 About this App")
    st.markdown("""
    This is a **RAG (Retrieval-Augmented Generation)** system
    built on IPL 2024 match data.

    **How it works:**
    1. 📄 Your question is converted into a vector
    2. 🔍 FAISS/TF-IDF searches the IPL knowledge base
    3. 📋 Most relevant match documents are retrieved
    4. 💬 An answer is generated from that context

    **Tech Stack:**
    - Python 3
    - Scikit-learn (TF-IDF)
    - Pandas
    - Streamlit
    """)
    st.divider()
    st.markdown("**📊 Dataset**")
    st.markdown("66 IPL 2024 matches · League stage + Playoffs")
    st.divider()
    st.markdown("Built by **Joney Raj**")
    st.markdown("📍 Hyderabad, India")


# ── Main Header ──────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🏏 IPL 2024 RAG Q&A System</h1>
    <p>Ask anything about IPL 2024 — powered by Retrieval-Augmented Generation</p>
</div>
""", unsafe_allow_html=True)


# ── Load Pipeline ────────────────────────────────────────────
with st.spinner("🔄 Loading IPL knowledge base..."):
    rag = load_pipeline()
st.success("✅ Knowledge base loaded! Ready to answer questions.")


# ── Stats Row ────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown('<div class="stat-card"><div class="stat-val">66</div><div class="stat-lbl">Matches Indexed</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="stat-card"><div class="stat-val">10</div><div class="stat-lbl">Teams</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="stat-card"><div class="stat-val">KKR</div><div class="stat-lbl">🏆 Champion</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown('<div class="stat-card"><div class="stat-val">67%</div><div class="stat-lbl">🟠 SRH Win Rate</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ── Sample Questions ─────────────────────────────────────────
st.markdown("### 💡 Try a sample question:")

sample_questions = [
    "Who won IPL 2024?",
    "How did SRH perform this season?",
    "Who won the most Player of the Match awards?",
    "Does winning the toss help win the match?",
    "Which team has the best win rate?",
    "How did KKR perform in IPL 2024?",
    "Tell me about the IPL 2024 final",
    "Who is the best player in IPL 2024?",
]

# Display sample questions as clickable buttons (3 per row)
cols = st.columns(3)
for i, q in enumerate(sample_questions):
    with cols[i % 3]:
        if st.button(q, key=f"sample_{i}", use_container_width=True):
            st.session_state['selected_question'] = q


# ── Question Input ───────────────────────────────────────────
st.markdown("### 🔍 Ask your own question:")

# Pre-fill with selected sample question if any
default_q = st.session_state.get('selected_question', '')
question = st.text_input(
    label="Type your question here",
    value=default_q,
    placeholder="e.g. How many matches did SRH win?",
    label_visibility="collapsed"
)

ask_btn = st.button("🔍 Get Answer", type="primary", use_container_width=False)


# ── Answer Display ───────────────────────────────────────────
if ask_btn and question.strip():
    with st.spinner("🔍 Searching knowledge base..."):
        result = rag.ask(question)

    st.markdown("### 💬 Answer:")
    st.markdown(
        f'<div class="answer-box">{result["answer"]}</div>',
        unsafe_allow_html=True
    )

    # ── Sources ──
    with st.expander(f"📎 View {len(result['sources'])} source documents used"):
        st.markdown("*These are the IPL match documents the system retrieved to answer your question:*")
        for i, src in enumerate(result['sources'], 1):
            score_pct = round(src['score'] * 100, 1)
            st.markdown(f"""
            <div class="source-card">
                <span class="source-score">Source {i} — Relevance: {score_pct}%</span><br>
                {src['text']}
            </div>
            """, unsafe_allow_html=True)

    # ── How RAG worked (educational) ──
    with st.expander("🧠 How did RAG answer this? (Technical explanation)"):
        st.markdown(f"""
        **Step 1 — Your question was converted to a TF-IDF vector**
        > *"{question}"* → a numerical vector of {len(rag.index.vectorizer.vocabulary_)} dimensions

        **Step 2 — Cosine similarity was computed against all {len(rag.kb.documents)} documents**
        > The system found the {len(result['sources'])} most relevant documents from the IPL knowledge base

        **Step 3 — Retrieved context was passed to the answer generator**
        > The top match documents were used to construct your answer

        **Top retrieved document (relevance: {round(result['sources'][0]['score']*100,1) if result['sources'] else 0}%):**
        > {result['sources'][0]['text'][:300] + '...' if result['sources'] else 'None'}
        """)

elif ask_btn:
    st.warning("Please type a question first!")


# ── Footer ───────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center; color:#374151; font-size:12px;">
    IPL 2024 RAG Q&A System · Built with Python, Scikit-learn & Streamlit · By Joney Raj
</div>
""", unsafe_allow_html=True)
