
from app.token_utils import estimate_tokens, select_history


chat_history = [
    {
        "role": "user",
        "content": "What is machine learning?"
    },
    {
        "role": "assistant",
        "content": "Machine learning allows computers to learn from data."
    },
    {
        "role": "user",
        "content": "What is supervised learning?"
    },
    {
        "role": "assistant",
        "content": "Supervised learning uses labeled training data."
    },
    {
        "role": "user",
        "content": "Give me an example."
    },
    {
        "role": "assistant",
        "content": "Email spam detection is an example."
    }
]


token_budget = int(input("Enter token budget: "))


selected_history, used_tokens = select_history(
    chat_history,
    token_budget
)


print("\n--- TOKEN BUDGET DEBUG ---")

print("Total history messages:", len(chat_history))
print("Selected messages:", len(selected_history))
print("Token budget:", token_budget)
print("Estimated tokens used:", used_tokens)
print("Remaining budget:", token_budget - used_tokens)


print("\n--- SELECTED CONVERSATION ---")

for message in selected_history:

    print(f"{message['role']}: {message['content']}")
