
import numpy as np
from app.embeddings import generate_embeddings

sentences = [
    "Machine learning learns from data.",
    "Artificial intelligence finds patterns in data.",
    "I enjoy playing football."
]

# Generate normalized embeddings
embeddings = generate_embeddings(sentences)

# Check embedding dimensions
print("Embedding shape:", embeddings.shape)

# Check vector lengths
print("\nVector lengths:")
print(np.linalg.norm(embeddings, axis=1))

# Calculate similarity using dot product
similarities = embeddings @ embeddings.T

print("\nSimilarity scores:")
print(similarities)
