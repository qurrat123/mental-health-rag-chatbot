from pathlib import Path

import fitz


def load_pdf_text(file_path: str) -> str:
    """
    Reads one PDF file and extracts text from all pages using PyMuPDF.
    """

    full_text = ""

    with fitz.open(file_path) as document:
        for page in document:
            page_text = page.get_text("text")

            if page_text:
                full_text += page_text + "\n"

    return full_text


def load_documents_from_folder(folder_path: str):
    """
    Reads all PDF files from a folder and returns their extracted text.
    """

    folder = Path(folder_path)
    documents = []

    for file_path in folder.glob("*.pdf"):
        with fitz.open(str(file_path)) as pdf_document:
            text_parts = []
            for page in pdf_document:
                page_text = page.get_text("text")
                if page_text:
                    text_parts.append(page_text)

            documents.append({
                "file_name": file_path.name,
                "file_path": str(file_path),
                "text": "\n".join(text_parts),
                "page_count": pdf_document.page_count,
            })

    return documents
