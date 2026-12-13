from pathlib import Path
import tomllib

from app.ai import rewrite_query

with Path(".streamlit/secrets.toml").open("rb") as file:
    secrets = tomllib.load(file)

api_key = secrets["GROQ_API_KEY"]

# Simulated conversation history
chat_history = [
    {
        "role": "user",
        "content": "What is supervised learning?"
    },
    {
        "role": "assistant",
        "content": (
            "Supervised learning is a type of machine "
            "learning that uses labeled training data."
        )
    }
]


# Receive follow-up question
question = input("Enter your question: ")


# Rewrite the question
rewritten_question = rewrite_query(
    question,
    chat_history,
    api_key
)


# Display results
print("\nOriginal question:")
print(question)

print("\nRewritten question:")
print(rewritten_question)
