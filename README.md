# 📄 PDF Chatbot — RAG-Powered Q&A

> Upload any PDF → Ask questions → Get AI-powered answers using RAG

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Streamlit |
| PDF Parsing | PyPDF2 |
| Text Splitting | LangChain RecursiveCharacterTextSplitter |
| Embeddings | Gemini `embedding-001` (768-dim) |
| Vector DB | ChromaDB (local persistence) |
| LLM | Gemini 1.5 Flash |
| RAG Chain | LangChain RetrievalQA |

## 🚀 Quick Start

```bash
# 1. Clone / unzip the project
cd pdf_chatbot

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

## 🔑 Get Gemini API Key

1. Visit https://aistudio.google.com/
2. Sign in with Google → "Get API Key"
3. Paste it in the sidebar of the app

## 📁 Project Structure

```
pdf_chatbot/
├── app.py                  ← Streamlit UI + chat loop
├── requirements.txt
├── README.md
├── utils/
│   ├── __init__.py
│   ├── pdf_processor.py    ← PyPDF2 extraction + LangChain chunking
│   ├── vector_store.py     ← Gemini embeddings + ChromaDB CRUD
│   └── rag_chain.py        ← RetrievalQA chain with custom prompt
└── chroma_db/              ← Auto-created on first PDF upload
```

## ⚙️ RAG Settings (tunable in sidebar)

| Setting | Default | Effect |
|---------|---------|--------|
| Chunk Size | 500 | Larger = more context per chunk, but less precise retrieval |
| Chunk Overlap | 50 | Higher = fewer gaps between chunks |
| Top-K | 4 | More chunks = richer context, but higher token cost |

## 🎯 How RAG Works (Interview Ready)

```
PDF → Extract Text → Split into Chunks → Embed with Gemini → Store in ChromaDB
                                                                       ↓
User Query → Embed Query → Similarity Search (HNSW) → Top-K Chunks
                                                              ↓
                              Prompt = "Answer using this context: {chunks} + {query}"
                                                              ↓
                                               Gemini 1.5 Flash → Answer
```
