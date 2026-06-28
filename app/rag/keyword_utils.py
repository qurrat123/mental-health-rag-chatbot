import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "could", "should", "may", "might",
    "i", "you", "he", "she", "it", "we", "they", "my", "your", "what", "how",
    "why", "when", "where", "who", "which", "this", "that", "with", "from",
    "about", "can", "me", "tell", "please", "some", "any", "there", "their",
}

TOPIC_KEYWORDS = {
    "stress": ["stress", "stressed", "pressure", "overwhelmed", "anxiety", "anxious"],
    "mindfulness": ["mindfulness", "meditation", "breathing", "awareness", "present"],
    "rest": ["rest", "sleep", "tired", "fatigue", "recovery", "relax"],
    "wellbeing": ["wellbeing", "well-being", "mental", "health", "mood"],
}


def extract_keywords(text: str, max_keywords: int = 12) -> list[str]:
    words = re.findall(r"[a-zA-Z]{3,}", text.lower())
    keywords = []

    for word in words:
        if word in STOPWORDS:
            continue
        if word not in keywords:
            keywords.append(word)

        if len(keywords) >= max_keywords:
            break

    return keywords


def keywords_to_metadata_string(keywords: list[str]) -> str:
    return ", ".join(keywords)


def metadata_string_to_keywords(keywords_value: str) -> list[str]:
    if not keywords_value:
        return []

    return [part.strip().lower() for part in keywords_value.split(",") if part.strip()]


def detect_topics(text: str) -> list[str]:
    lower_text = text.lower()
    topics = []

    for topic, terms in TOPIC_KEYWORDS.items():
        if any(term in lower_text for term in terms):
            topics.append(topic)

    return topics or ["general"]


def topics_to_metadata_string(topics: list[str]) -> str:
    return ", ".join(topics)


def infer_metadata_filter_from_query(query: str) -> dict:
    topics = detect_topics(query)

    if topics and topics[0] != "general":
        return {
            "$and": [
                {"domain": "mental_health"},
                {"topics": {"$contains": topics[0]}},
            ]
        }

    return {"domain": "mental_health"}
