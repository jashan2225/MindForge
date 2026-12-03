

import math


# -----------------------------------
# TOKEN ESTIMATION
# -----------------------------------

def estimate_tokens(text):

    return math.ceil(len(text) / 4)


# -----------------------------------
# CONVERSATION HISTORY SELECTION
# -----------------------------------

def select_history(chat_history, token_budget, max_messages=6):

    selected_history = []
    used_tokens = 0

    recent_history = chat_history[-max_messages:]

    # Process conversation turns from newest to oldest
    for index in range(len(recent_history), 1, -2):

        turn = recent_history[index - 2:index]

        # Estimate tokens for the conversation turn
        turn_tokens = sum(
            estimate_tokens(message["content"]) + 4
            for message in turn
        )

        # Check whether the turn fits within the budget
        if used_tokens + turn_tokens > token_budget:
            break

        # Preserve chronological order
        selected_history = turn + selected_history

        # Update token consumption
        used_tokens += turn_tokens

    return selected_history, used_tokens
