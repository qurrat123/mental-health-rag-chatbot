from app.rag.document_loader import load_documents_from_folder
from app.rag.chunker import chunk_text
from app.rag.chroma_store import add_chunks_to_chroma, search_chroma


DOCUMENTS_FOLDER = "data/documents"


def main():
    print("Starting document ingestion...")

    documents = load_documents_from_folder(DOCUMENTS_FOLDER)

    print(f"Documents loaded: {len(documents)}")

    all_chunks = []

    for document in documents:
        chunks = chunk_text(document["text"], chunk_size=800, overlap=150)

        print(f"{document['file_name']} -> {len(chunks)} chunks")

        for index, chunk in enumerate(chunks):
            chunk_id = f"{document['file_name']}_chunk_{index}"

            all_chunks.append({
                "chunk_id": chunk_id,
                "file_name": document["file_name"],
                "file_path": document["file_path"],
                "chunk_index": index,
                "page_count": document.get("page_count", 0),
                "text": chunk
            })

    print(f"Total chunks prepared: {len(all_chunks)}")

    inserted_count = add_chunks_to_chroma(all_chunks)

    print(f"Chunks inserted into ChromaDB: {inserted_count}")

    print("\nTesting ChromaDB search...")
    results = search_chroma(
        query="How can I manage stress and anxiety?",
        n_results=3
    )

    print("\nTop search results:")
    for i, document in enumerate(results["documents"][0]):
        print(f"\nResult {i + 1}")
        print("-" * 40)
        print(document[:500])
        print("Metadata:", results["metadatas"][0][i])


if __name__ == "__main__":
    main()