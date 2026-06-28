from app.rag.document_loader import load_documents_from_folder


DOCUMENTS_FOLDER = "data/documents"


documents = load_documents_from_folder(DOCUMENTS_FOLDER)

print(f"Total documents loaded: {len(documents)}")
print("-" * 50)

for document in documents:
    print(f"File name: {document['file_name']}")
    print(f"File path: {document['file_path']}")
    print(f"Extracted text length: {len(document['text'])} characters")
    print("Text preview:")
    print(document["text"][:500])
    print("-" * 50)