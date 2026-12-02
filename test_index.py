
from app.retrieval import build_document_index

# Create a sample document
text = """
Machine learning allows computers to learn from data.
Supervised learning uses labeled training examples.
Unsupervised learning discovers hidden patterns in data.
Neural networks are inspired by the human brain.
""" * 20

# Build the document index
chunks, embeddings = build_document_index(text)

# Display results
print("Total words:", len(text.split()))
print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

# Display the first chunk
print("\nFirst chunk:")
print(chunks[0])

# Verify that every chunk has an embedding
print("\nIndex test:", len(chunks) == len(embeddings))
