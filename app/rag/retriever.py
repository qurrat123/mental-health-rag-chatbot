from app.rag.chroma_store import search_chroma, keyword_search_chroma
from app.rag.keyword_utils import extract_keywords, infer_metadata_filter_from_query


def _merge_retrieval_results(semantic_chunks: list, keyword_chunks: list, top_k: int) -> list:
    merged = {}

    for chunk in semantic_chunks:
        chunk_id = chunk["metadata"].get("file_name", "") + "_" + str(chunk["metadata"].get("chunk_index", ""))
        merged[chunk_id] = {
            **chunk,
            "semantic_rank": chunk["rank"],
            "keyword_score": 0,
            "combined_score": 1.0 / chunk["rank"],
        }

    for index, chunk in enumerate(keyword_chunks, start=1):
        metadata = chunk["metadata"]
        chunk_id = metadata.get("file_name", "") + "_" + str(metadata.get("chunk_index", ""))

        if chunk_id in merged:
            merged[chunk_id]["keyword_score"] = chunk["keyword_score"]
            merged[chunk_id]["combined_score"] += chunk["keyword_score"] * 0.2
        else:
            merged[chunk_id] = {
                "rank": top_k + index,
                "text": chunk["text"],
                "metadata": {
                    "file_name": metadata.get("file_name", ""),
                    "file_path": metadata.get("file_path", ""),
                    "chunk_index": metadata.get("chunk_index", index),
                    "topics": metadata.get("topics", ""),
                    "keywords": metadata.get("keywords", ""),
                },
                "distance": None,
                "keyword_score": chunk["keyword_score"],
                "combined_score": chunk["keyword_score"] * 0.2,
            }

    ranked = sorted(merged.values(), key=lambda item: item["combined_score"], reverse=True)

    final_chunks = []
    for index, chunk in enumerate(ranked[:top_k], start=1):
        final_chunks.append({
            "rank": index,
            "text": chunk["text"],
            "metadata": chunk["metadata"],
            "distance": chunk.get("distance"),
            "keyword_score": chunk.get("keyword_score", 0),
            "retrieval_method": "hybrid_metadata_keyword_semantic",
        })

    return final_chunks


def retrieve_relevant_chunks(query: str, top_k: int = 5) -> list:
    """
    Hybrid retrieval:
    - semantic vector search in ChromaDB
    - metadata filter by domain/topic
    - keyword overlap scoring
    """

    query_keywords = extract_keywords(query)
    metadata_filter = infer_metadata_filter_from_query(query)

    try:
        semantic_results = search_chroma(
            query=query,
            n_results=top_k * 2,
            where=metadata_filter,
        )
    except Exception:
        semantic_results = search_chroma(
            query=query,
            n_results=top_k * 2,
            where={"domain": "mental_health"},
        )

    documents = semantic_results.get("documents", [[]])[0]
    metadatas = semantic_results.get("metadatas", [[]])[0]
    distances = semantic_results.get("distances", [[]])[0]

    semantic_chunks = []
    for index, text in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) else {}
        distance = distances[index] if index < len(distances) else None

        semantic_chunks.append({
            "rank": index + 1,
            "text": text,
            "metadata": {
                "file_name": metadata.get("file_name", ""),
                "file_path": metadata.get("file_path", ""),
                "chunk_index": metadata.get("chunk_index", index),
                "topics": metadata.get("topics", ""),
                "keywords": metadata.get("keywords", ""),
            },
            "distance": distance,
        })

    keyword_chunks = keyword_search_chroma(query_keywords, n_results=top_k * 2)

    return _merge_retrieval_results(
        semantic_chunks=semantic_chunks,
        keyword_chunks=keyword_chunks,
        top_k=top_k,
    )
