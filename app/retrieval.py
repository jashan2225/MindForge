import numpy as np
from .embeddings import generate_embeddings


# Divide text into overlapping chunks
def chunk_text(text, chunk_size=150, overlap=30):

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        chunks.append(chunk)

        if end >= len(words):
            break

    return chunks


# Divide pages into chunks with metadata
def chunk_pages(pages, chunk_size=150, overlap=30):

    chunks = []

    for page in pages:

        page_number = page["page"]
        page_text = page["text"]

        page_chunks = chunk_text(
            page_text,
            chunk_size,
            overlap
        )

        for chunk in page_chunks:

            chunks.append({
                "chunk_id": len(chunks) + 1,
                "page": page_number,
                "text": chunk
            })

    return chunks


# Build original document index
def build_document_index(text):

    chunks = chunk_text(text)

    if not chunks:
        raise ValueError("No text available to index.")

    embeddings = generate_embeddings(chunks)

    return chunks, embeddings


# Build document index with metadata
def build_page_index(pages):

    chunks = chunk_pages(pages)

    if not chunks:
        raise ValueError("No text available to index.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    return chunks, embeddings


# Retrieve relevant document chunks
def retrieve_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3
):

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    question_embedding = generate_embeddings([question])[0]

    scores = embeddings @ question_embedding

    ranked_indices = np.argsort(scores)[::-1]

    top_indices = ranked_indices[:top_k]

    results = []

    for index in top_indices:

        score = float(scores[index])

        if score >= min_score:

            results.append({
                "chunk": chunks[index],
                "score": score
            })

    return results


# Retrieve relevant chunks with metadata
def retrieve_page_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3
):

    results = retrieve_chunks(
        question,
        chunks,
        embeddings,
        top_k,
        min_score
    )

    formatted_results = []

    for result in results:

        chunk = result["chunk"]

        formatted_results.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "chunk": chunk["text"],
            "score": result["score"]
        })

    return formatted_results
