
from pathlib import Path
import tomllib
from groq import Groq
# Load API key
with Path(".streamlit/secrets.toml").open("rb") as file:
    secrets = tomllib.load(file)

client = Groq(
    api_key=secrets["GROQ_API_KEY"]
)

# Test a listed model
try:
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
              {
                  "role": "user",
                  "content": "Explain Python in two simple sentences."
              }
        ],
        max_completion_tokens=1000
    )

    print("SUCCESS!")
    print(response.choices[0].message.content)

except Exception as error:
    print("ERROR:")
    print(error)
