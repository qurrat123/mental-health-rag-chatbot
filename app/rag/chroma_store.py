import chromadb

from app.rag.keyword_utils import (
    extract_keywords,
    keywords_to_metadata_string,
    detect_topics,
    topics_to_metadata_string,
)


CHROMA_DB_PATH = "chroma_db"
COLLECTION_NAME = "mental_health_documents"


def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    return collection


def build_chunk_metadata(chunk: dict) -> dict:
    keywords = extract_keywords(chunk["text"])
    topics = detect_topics(chunk["text"])

    return {
        "file_name": chunk["file_name"],
        "file_path": chunk["file_path"],
        "chunk_index": chunk["chunk_index"],
        "domain": "mental_health",
        "keywords": keywords_to_metadata_string(keywords),
        "topics": topics_to_metadata_string(topics),
        "page_count": chunk.get("page_count", 0),
    }


def add_chunks_to_chroma(chunks_data):
    collection = get_chroma_collection()

    ids = []
    documents = []
    metadatas = []

    for chunk in chunks_data:
        ids.append(chunk["chunk_id"])
        documents.append(chunk["text"])
        metadatas.append(build_chunk_metadata(chunk))

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    return len(ids)


def search_chroma(
    query: str,
    n_results: int = 3,
    where: dict | None = None,
):
    collection = get_chroma_collection()

    query_kwargs = {
        "query_texts": [query],
        "n_results": n_results,
    }

    if where:
        query_kwargs["where"] = where

    return collection.query(**query_kwargs)


def keyword_search_chroma(query_keywords: list[str], n_results: int = 5):
    """
    Simple keyword search over stored chunk metadata and text.
    """

    collection = get_chroma_collection()
    all_data = collection.get(include=["documents", "metadatas"])

    scored_chunks = []

    for index, document in enumerate(all_data.get("documents", [])):
        metadata = all_data["metadatas"][index]
        chunk_keywords = (metadata.get("keywords") or "").split(", ")
        chunk_topics = (metadata.get("topics") or "").split(", ")

        overlap = set(query_keywords) & set(chunk_keywords)
        topic_overlap = set(query_keywords) & set(chunk_topics)
        text_overlap = sum(1 for word in query_keywords if word in document.lower())

        score = (len(overlap) * 3) + (len(topic_overlap) * 2) + text_overlap

        if score > 0:
            scored_chunks.append({
                "id": all_data["ids"][index],
                "text": document,
                "metadata": metadata,
                "keyword_score": score,
            })

    scored_chunks.sort(key=lambda item: item["keyword_score"], reverse=True)
    return scored_chunks[:n_results]
