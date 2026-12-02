

from app.retrieval import retrieve_chunks
from app.embeddings import generate_embeddings


chunks = [
    "Supervised learning trains models using labeled data.",
    "Unsupervised learning discovers hidden patterns in data.",
    "Football is a sport played between two teams.",
    "Python is a popular programming language.",
    "Neural networks consist of interconnected artificial neurons."
]

embeddings = generate_embeddings(chunks)

question = input("Ask a question: ")

results = retrieve_chunks(
    question,
    chunks,
    embeddings,
    top_k=3,
    min_score=0.3
)

print("\nSearch results:")

if not results:
    print("No relevant information found.")

for index, result in enumerate(results):

    print(f"\nRank {index + 1}")
    print("Score:", result["score"])
    print("Text:", result["chunk"])
