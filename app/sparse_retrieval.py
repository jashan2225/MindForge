
import re

import numpy as np
from rank_bm25 import BM25Okapi


# Common words that contribute little to keyword retrieval.

STOP_WORDS = frozenset({
    "a", "an", "the",
    "is", "am", "are", "was", "were",
    "be", "been", "being",
    "do", "does", "did",
    "has", "have", "had",
    "what", "which", "who", "whom",
    "when", "where", "why", "how",
    "of", "to", "in", "on", "at",
    "for", "from", "by", "with",
    "and", "or",
    "this", "that", "these", "those",
    "it", "its", "they", "their",
    "can", "could", "would", "should",
    "will", "shall", "may", "might"
})


def tokenize(text):
    """
    Convert text into lowercase searchable tokens
    while removing common stop words.
    """

    if not isinstance(text, str):
        raise ValueError("Text must be a string.")

    tokens = re.findall(
        r"\b\w+\b",
        text.lower()
    )

    return [
        token
        for token in tokens
        if token not in STOP_WORDS
    ]


def build_sparse_index(chunks):
    """
    Build a BM25 index from document chunks.
    """

    if not chunks:
        raise ValueError(
            "Cannot build an index from empty chunks."
        )

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    if not any(tokenized_corpus):
        raise ValueError(
            "Document contains no searchable tokens."
        )

    bm25_index = BM25Okapi(tokenized_corpus)

    return bm25_index


def retrieve_sparse_chunks(
    question,
    chunks,
    bm25_index,
    top_k=10,
    min_score=0.0
):
    """
    Retrieve relevant document chunks using BM25
    with keyword overlap validation.
    """

    if not isinstance(question, str):
        raise ValueError(
            "Question must be a string."
        )

    if not question.strip():
        raise ValueError(
            "Question cannot be empty."
        )

    if type(top_k) is not int or top_k < 1:
        raise ValueError(
            "top_k must be a positive integer."
        )

    if (
        isinstance(min_score, bool)
        or not isinstance(min_score, (int, float))
        or not np.isfinite(min_score)
    ):
        raise ValueError(
            "min_score must be a finite number."
        )

    if len(chunks) != bm25_index.corpus_size:
        raise ValueError(
            "Chunks and BM25 index size do not match."
        )

    # Remove duplicate query tokens.
    query_tokens = list(dict.fromkeys(
        tokenize(question)
    ))

    if not query_tokens:
        return []

    query_token_set = set(query_tokens)

    # Calculate BM25 relevance scores.
    scores = bm25_index.get_scores(query_tokens)

    # Sort scores from highest to lowest.
    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    results = []

    for index in ranked_indices:

        score = float(scores[index])

        if not np.isfinite(score):
            continue

        # Use the token frequencies already stored
        # inside the BM25 index.
        document_tokens = (
            bm25_index.doc_freqs[index]
        )

        matched_tokens = query_token_set.intersection(
            document_tokens
        )

        # Reject chunks with no keyword overlap.
        if not matched_tokens:
            continue

        # A positive threshold is optional.
        # At the default threshold, retain matching
        # chunks even if BM25 scores are nonpositive.
        if min_score != 0.0 and score < min_score:
            continue

        chunk = chunks[index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "chunk": chunk["text"],
            "bm25_score": score
        })

        if len(results) >= top_k:
            break

    return results
