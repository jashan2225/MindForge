
import time
from groq import (
    Groq,
    RateLimitError,
    APIConnectionError,
    InternalServerError
)


# -----------------------------------
# AI NOTES GENERATION
# -----------------------------------

def generate_notes(text, api_key):

    client = Groq(api_key=api_key)

    prompt = f"""
    You are an expert AI study assistant.

    Convert the following learning material into
    clear, structured study notes.

    Include:

    1. A short summary
    2. Important concepts
    3. Detailed explanations
    4. Key takeaways

    Use headings, bullet points, and examples.
    Explain difficult concepts in simple language.
    Base your notes only on the provided material.

    Learning Material:

    {text}
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_completion_tokens=3000
    )

    notes = response.choices[0].message.content

    if not notes:
        raise ValueError("Groq returned an empty response.")

    return notes


# -----------------------------------
# AI NOTES GENERATION WITH RETRY
# -----------------------------------

def generate_notes_with_retry(text, api_key, max_retries=3):

    for attempt in range(max_retries):

        try:
            return generate_notes(text, api_key)

        except (
            RateLimitError,
            APIConnectionError,
            InternalServerError
        ):

            # Stop if the final attempt fails
            if attempt == max_retries - 1:
                raise

            # Exponential backoff
            wait_time = 2 ** (attempt + 1)

            print(
                f"Groq request failed. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


# -----------------------------------
# CHAT WITH PDF AND CONVERSATION MEMORY
# -----------------------------------

def chat_with_pdf(
    question,
    pdf_text,
    api_key,
    chat_history=None
):

    client = Groq(api_key=api_key)

    if chat_history is None:
        chat_history = []

    # Debugging information
    print("PDF characters:", len(pdf_text))
    print("PDF words:", len(pdf_text.split()))
    print("Chat history messages:", len(chat_history))

    messages = [
        {
            "role": "system",
            "content": (
                "You are MindForge, a helpful AI learning assistant. "
                "Answer questions using the provided PDF content. "
                "Explain concepts clearly and simply. "
                "Use previous conversation messages to understand "
                "follow-up questions. "
                "If the answer is not in the PDF, say so. "
                "Do not invent information.\n\n"
                f"PDF Content:\n{pdf_text}"
            )
        }
    ]

    for message in chat_history:
        messages.append({
            "role": message["role"],
            "content": message["content"]
        })

    messages.append({
        "role": "user",
        "content": question
    })

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        max_completion_tokens=1000
    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("Groq returned an empty response.")

    return answer
