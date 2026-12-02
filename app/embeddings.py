import streamlit as st
from sentence_transformers import SentenceTransformer


@st.cache_resource
def load_embedding_model():
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return model


def generate_embeddings(texts):
    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )
    return embeddings
