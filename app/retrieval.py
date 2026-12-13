
import numpy as np

from .embeddings import generate_embeddings


# -----------------------------------
# DIVIDE TEXT INTO OVERLAPPING CHUNKS
# -----------------------------------

def chunk_text(text, chunk_size=150, overlap=30):

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:

        raise ValueError(
            "Invalid chunk size or overlap."
        )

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


# -----------------------------------
# DIVIDE PAGES INTO METADATA CHUNKS
# -----------------------------------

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


# -----------------------------------
# BUILD ORIGINAL DOCUMENT INDEX
# -----------------------------------

def build_document_index(text):

    chunks = chunk_text(text)

    if not chunks:

        raise ValueError(
            "No text available to index."
        )

    embeddings = generate_embeddings(chunks)

    return chunks, embeddings


# -----------------------------------
# BUILD PAGE-AWARE DOCUMENT INDEX
# -----------------------------------

def build_page_index(pages):

    chunks = chunk_pages(pages)

    if not chunks:

        raise ValueError(
            "No text available to index."
        )

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = generate_embeddings(texts)

    return chunks, embeddings


# -----------------------------------
# STANDARD SIMILARITY RETRIEVAL
# -----------------------------------

def retrieve_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3
):

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if top_k <= 0:

        raise ValueError(
            "top_k must be positive."
        )

    question_embedding = (
        generate_embeddings([question])[0]
    )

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


# -----------------------------------
# MAXIMUM MARGINAL RELEVANCE SELECTION
# -----------------------------------

def select_mmr_indices(
    scores,
    embeddings,
    top_k=3,
    fetch_k=10,
    min_score=0.3,
    lambda_mult=0.7
):

    # Validate configuration

    if top_k <= 0:

        raise ValueError(
            "top_k must be positive."
        )

    if fetch_k < top_k:

        raise ValueError(
            "fetch_k must be greater than "
            "or equal to top_k."
        )

    if not 0 <= lambda_mult <= 1:

        raise ValueError(
            "lambda_mult must be between 0 and 1."
        )

    scores = np.asarray(scores)

    embeddings = np.asarray(embeddings)

    if scores.ndim != 1 or embeddings.ndim != 2:

        raise ValueError(
            "Invalid scores or embeddings dimensions."
        )

    if len(scores) != len(embeddings):

        raise ValueError(
            "Scores and embeddings must have "
            "the same number of entries."
        )

    # -----------------------------------
    # RANK CHUNKS BY QUERY RELEVANCE
    # -----------------------------------

    ranked_indices = np.argsort(scores)[::-1]

    # -----------------------------------
    # FILTER LOW-RELEVANCE CANDIDATES
    # -----------------------------------

    candidate_indices = [
        int(index)
        for index in ranked_indices
        if scores[index] >= min_score
    ][:fetch_k]

    print("\n--- MMR SELECTION DEBUG ---")

    print(
        "Candidate pool size:",
        len(candidate_indices)
    )

    print("Lambda:", lambda_mult)

    if not candidate_indices:

        return []

    # -----------------------------------
    # SELECT MOST RELEVANT CHUNK FIRST
    # -----------------------------------

    selected_indices = [
        candidate_indices.pop(0)
    ]

    print(
        "First selected index:",
        selected_indices[0]
    )

    print(
        "Relevance:",
        float(scores[selected_indices[0]])
    )

    # -----------------------------------
    # ITERATIVE MMR SELECTION
    # -----------------------------------

    while (
        candidate_indices
        and len(selected_indices) < top_k
    ):

        best_index = None

        best_mmr_score = -np.inf

        best_redundancy = None

        for index in candidate_indices:

            # Similarity to the user question

            relevance = float(scores[index])

            # Similarity to already selected chunks

            similarities = (
                embeddings[selected_indices]
                @ embeddings[index]
            )

            # Maximum redundancy

            redundancy = float(
                np.max(similarities)
            )

            # MMR formula

            mmr_score = (
                lambda_mult * relevance
                - (1 - lambda_mult) * redundancy
            )

            if mmr_score > best_mmr_score:

                best_mmr_score = mmr_score

                best_index = index

                best_redundancy = redundancy

        # Add best remaining candidate

        selected_indices.append(best_index)

        candidate_indices.remove(best_index)

        print("\nSelected index:", best_index)

        print(
            "Relevance:",
            float(scores[best_index])
        )

        print(
            "Redundancy:",
            best_redundancy
        )

        print(
            "MMR score:",
            best_mmr_score
        )

    print(
        "\nFinal selected indices:",
        selected_indices
    )

    return selected_indices


# -----------------------------------
# RETRIEVE CHUNKS USING MMR
# -----------------------------------

def retrieve_chunks_mmr(
    question,
    chunks,
    embeddings,
    top_k=3,
    fetch_k=10,
    min_score=0.3,
    lambda_mult=0.7
):

    if not question.strip():

        raise ValueError(
            "Question cannot be empty."
        )

    if len(chunks) != len(embeddings):

        raise ValueError(
            "Chunks and embeddings must match."
        )

    # Generate question embedding

    question_embedding = (
        generate_embeddings([question])[0]
    )

    # Calculate relevance scores

    scores = embeddings @ question_embedding

    # Select relevant and diverse chunks

    selected_indices = select_mmr_indices(
        scores=scores,
        embeddings=embeddings,
        top_k=top_k,
        fetch_k=fetch_k,
        min_score=min_score,
        lambda_mult=lambda_mult
    )

    results = []

    for index in selected_indices:

        results.append({
            "chunk": chunks[index],
            "score": float(scores[index])
        })

    return results


# -----------------------------------
# RETRIEVE PAGE CHUNKS WITH METADATA
# -----------------------------------

def retrieve_page_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3,
    use_mmr=False,
    fetch_k=10,
    lambda_mult=0.7
):

    # Choose retrieval strategy

    if use_mmr:

        results = retrieve_chunks_mmr(
            question=question,
            chunks=chunks,
            embeddings=embeddings,
            top_k=top_k,
            fetch_k=fetch_k,
            min_score=min_score,
            lambda_mult=lambda_mult
        )

    else:

        results = retrieve_chunks(
            question,
            chunks,
            embeddings,
            top_k,
            min_score
        )

    # Preserve source metadata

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
