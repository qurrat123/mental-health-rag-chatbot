def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150):
    """
    Splits large text into smaller overlapping chunks.
    """

    chunks = []

    if not text:
        return chunks

    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]

        chunk = chunk.strip()

        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks