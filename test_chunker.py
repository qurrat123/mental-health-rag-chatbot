from app.rag.document_loader import load_documents_from_folder
from app.rag.chunker import chunk_text


DOCUMENTS_FOLDER = "data/documents"

documents = load_documents_from_folder(DOCUMENTS_FOLDER)

total_chunks = 0

print(f"Total documents loaded: {len(documents)}")
print("=" * 60)

for document in documents:
    chunks = chunk_text(document["text"], chunk_size=800, overlap=150)

    total_chunks += len(chunks)

    print(f"File name: {document['file_name']}")
    print(f"Original text length: {len(document['text'])} characters")
    print(f"Total chunks created: {len(chunks)}")

    if chunks:
        print("First chunk preview:")
        print(chunks[0][:500])

    print("-" * 60)

print(f"Total chunks from all documents: {total_chunks}")