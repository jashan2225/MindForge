
from app.retrieval import build_page_index, retrieve_page_chunks


# Simulated PDF pages
pages = [
    {
        "page": 1,
        "text": "Supervised learning uses labeled training data."
    },
    {
        "page": 2,
        "text": "Unsupervised learning discovers patterns in unlabeled data."
    },
    {
        "page": 3,
        "text": "Neural networks consist of connected layers."
    }
]


# Build document index
chunks, embeddings = build_page_index(pages)


# Display indexing results
print("\n--- DOCUMENT INDEX ---")

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

for index, chunk in enumerate(chunks):

    print("\nChunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page"])
    print("Text:", chunk["text"])
    print("Embedding shape:", embeddings[index].shape)


# Verify chunk and embedding count
assert len(chunks) == len(embeddings)

print("\nChunk and embedding count matched.")


# Receive user question
question = input("\nEnter your question: ")


# Retrieve relevant chunks with metadata
results = retrieve_page_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3
)


# Display retrieval results
print("\n--- RETRIEVAL RESULTS ---")

print("Question:", question)
print("Retrieved chunks:", len(results))

if not results:

    print("No relevant chunks found.")

else:

    for result in results:

        print("\nChunk ID:", result["chunk_id"])
        print("Page:", result["page"])
        print("Similarity score:", result["score"])
        print("Text:", result["chunk"])
