"""
PDF Chatbot - RAG-powered PDF Q&A
Stack: LangChain + Gemini API + ChromaDB + PyPDF2 + Streamlit
"""

import streamlit as st
from utils.pdf_processor import extract_text_from_pdf, split_into_chunks
from utils.vector_store import create_vector_store, load_vector_store, clear_vector_store
from utils.rag_chain import build_rag_chain
import os

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF Chatbot 🔥",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stChatMessage { border-radius: 12px; padding: 8px; }
    .stChatMessage[data-testid="stChatMessage-user"] { background: #1e2130; }
    .stChatMessage[data-testid="stChatMessage-assistant"] { background: #161b2e; }
    .upload-box { border: 2px dashed #4f6df5; border-radius: 12px; padding: 20px; text-align: center; }
    .source-card { background: #1a1f35; border-left: 4px solid #4f6df5;
                   border-radius: 8px; padding: 12px; margin: 6px 0; font-size: 0.85em; }
    .metric-card { background: #1a1f35; border-radius: 10px; padding: 16px; text-align: center; }
    h1 { color: #ffffff !important; }
    .stSidebar { background: #0d1117 !important; }
</style>
""", unsafe_allow_html=True)

# ── Session State Init ─────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "page_count" not in st.session_state:
    st.session_state.page_count = 0

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    st.divider()

    # API Key
    api_key = st.text_input(
        "🔑 Gemini API Key",
        type="password",
        placeholder="AIza...",
        help="Get your key from https://aistudio.google.com/",
    )
    if api_key:
        api_key = api_key.strip()
        os.environ["GOOGLE_API_KEY"] = api_key

    st.divider()

    # Settings
    st.subheader("📐 RAG Settings")
    chunk_size    = st.slider("Chunk Size (tokens)", 200, 1000, 500, 50,
                              help="Size of each text chunk fed to the embedder")
    chunk_overlap = st.slider("Chunk Overlap", 0, 200, 50, 10,
                              help="Overlap between consecutive chunks to preserve context")
    top_k         = st.slider("Top-K Retrieval", 1, 10, 4,
                              help="Number of relevant chunks retrieved per query")

    st.divider()

    # PDF Upload
    st.subheader("📂 Upload PDF")
    uploaded_file = st.file_uploader("Drop your PDF here", type=["pdf"])

    if uploaded_file and api_key:
        if st.button("⚡ Process PDF", use_container_width=True, type="primary"):
            with st.spinner("📖 Reading PDF..."):
                text, page_count = extract_text_from_pdf(uploaded_file)

            with st.spinner("✂️ Splitting into chunks..."):
                chunks = split_into_chunks(text, chunk_size, chunk_overlap)

            with st.spinner("🧠 Creating embeddings & storing in ChromaDB..."):
                create_vector_store(chunks, api_key)

            st.session_state.pdf_processed = True
            st.session_state.pdf_name      = uploaded_file.name
            st.session_state.chunk_count   = len(chunks)
            st.session_state.page_count    = page_count
            st.session_state.messages      = []
            st.success("✅ PDF processed! Ask anything below.")

    elif uploaded_file and not api_key:
        st.warning("⚠️ Please enter your Gemini API key first.")

    # Clear
    if st.session_state.pdf_processed:
        st.divider()
        if st.button("🗑️ Clear & Reset", use_container_width=True):
            clear_vector_store()
            st.session_state.pdf_processed = False
            st.session_state.pdf_name      = None
            st.session_state.messages      = []
            st.session_state.chunk_count   = 0
            st.session_state.page_count    = 0
            st.rerun()

# ── Main Area ──────────────────────────────────────────────────────────────────
st.title("📄 PDF Chatbot 🔥")
st.caption("Upload any PDF → Ask questions → Get AI-powered answers using RAG")

# Stats row
if st.session_state.pdf_processed:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <h4>📄 PDF</h4><p>{st.session_state.pdf_name}</p></div>""",
            unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card'>
            <h4>📃 Pages</h4><h2>{st.session_state.page_count}</h2></div>""",
            unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='metric-card'>
            <h4>🧩 Chunks</h4><h2>{st.session_state.chunk_count}</h2></div>""",
            unsafe_allow_html=True)
    st.divider()

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            with st.expander("📚 Source Chunks Used"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(
                        f"<div class='source-card'><b>Chunk {i}</b> "
                        f"(Page {src.metadata.get('page', '?')}):<br>{src.page_content[:300]}...</div>",
                        unsafe_allow_html=True,
                    )

# Chat input
if not st.session_state.pdf_processed:
    st.info("👈 Upload a PDF and enter your Gemini API key in the sidebar to get started.")
else:
    if prompt := st.chat_input("Ask something about your PDF..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate answer
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                try:
                    vectorstore = load_vector_store(api_key)
                    chain       = build_rag_chain(vectorstore, api_key, top_k)
                    result      = chain.invoke({"query": prompt})
                    answer      = result["result"]
                    sources     = result["source_documents"]

                    st.markdown(answer)

                    with st.expander("📚 Source Chunks Used"):
                        for i, src in enumerate(sources, 1):
                            st.markdown(
                                f"<div class='source-card'><b>Chunk {i}</b> "
                                f"(Page {src.metadata.get('page', '?')}):<br>"
                                f"{src.page_content[:300]}...</div>",
                                unsafe_allow_html=True,
                            )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                except Exception as e:
                    err = f"❌ Error: {str(e)}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})
