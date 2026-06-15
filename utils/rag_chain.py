"""
RAG Chain Builder
Handles: Retriever + Gemini LLM + RetrievalQA chain assembly
"""

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import Chroma
import os


# ── Prompt Template ────────────────────────────────────────────────────────────
RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful AI assistant that answers questions strictly based
on the provided PDF context. Be concise, accurate, and cite which part of the
document supports your answer when possible.

If the answer cannot be found in the context below, clearly say:
"I couldn't find the answer in the provided PDF."

─────────────────────────────
CONTEXT FROM PDF:
{context}
─────────────────────────────

QUESTION: {question}

ANSWER:""",
)


def build_rag_chain(vectorstore: Chroma, api_key: str, top_k: int = 4) -> RetrievalQA:
    """
    Build a RetrievalQA chain:

    Flow:
        User Query
            ↓  embed query with Gemini embedding-001
        ChromaDB Retriever  ← returns top_k most similar chunks
            ↓
        RAG_PROMPT (context = chunks, question = query)
            ↓
        Gemini 1.5 Flash (LLM)
            ↓
        Answer + source_documents

    Args:
        vectorstore : loaded Chroma instance
        api_key     : Google AI API key
        top_k       : number of chunks to retrieve (k)
    """
    os.environ["GOOGLE_API_KEY"] = api_key

    # LLM: Gemini 1.5 Flash — fast, cost-effective, 1M context window
    llm = ChatGoogleGenerativeAI(
        model       = "gemini-2.5-flash",
        temperature = 0.3,          # lower = more factual / less creative
        convert_system_message_to_human = True,
        google_api_key = api_key,
    )

    # Retriever: similarity search with top_k chunks
    retriever = vectorstore.as_retriever(
        search_type   = "similarity",
        search_kwargs = {"k": top_k},
    )

    # Chain: ties retriever + prompt + LLM together
    chain = RetrievalQA.from_chain_type(
        llm                  = llm,
        chain_type           = "stuff",      # "stuff" = concatenate all chunks into one prompt
        retriever            = retriever,
        return_source_documents = True,
        chain_type_kwargs    = {"prompt": RAG_PROMPT},
    )

    return chain
