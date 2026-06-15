"""
PDF Processing Utility
Handles: text extraction + chunking with LangChain's RecursiveCharacterTextSplitter
"""

import PyPDF2
import io
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def extract_text_from_pdf(uploaded_file) -> tuple[str, int]:
    """
    Extract raw text from a PDF file object (Streamlit UploadedFile).
    Returns (full_text, page_count).
    """
    pdf_bytes = uploaded_file.read()
    reader    = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
    pages     = reader.pages

    full_text  = ""
    page_count = len(pages)

    for i, page in enumerate(pages):
        text = page.extract_text()
        if text:
            full_text += f"\n\n--- Page {i + 1} ---\n\n{text}"

    return full_text, page_count


def split_into_chunks(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[Document]:
    """
    Split raw text into overlapping LangChain Document chunks.

    Why RecursiveCharacterTextSplitter?
    - Tries to split on paragraphs → sentences → words → chars (in that order)
    - Preserves semantic meaning better than naive char splitting

    Returns a list of Document objects with 'page' metadata inferred from markers.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = chunk_size,
        chunk_overlap = chunk_overlap,
        separators    = ["\n\n", "\n", " ", ""],
    )

    raw_chunks = splitter.split_text(text)

    documents = []
    for chunk in raw_chunks:
        # Try to infer page number from the "--- Page X ---" markers we inserted
        page_num = "?"
        lines    = chunk.split("\n")
        for line in lines:
            if line.strip().startswith("--- Page"):
                try:
                    page_num = int(line.strip().split("Page")[1].split("---")[0].strip())
                except (IndexError, ValueError):
                    pass

        doc = Document(
            page_content = chunk,
            metadata     = {"page": page_num},
        )
        documents.append(doc)

    return documents
