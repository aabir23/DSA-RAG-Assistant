
from dotenv import load_dotenv
from openai import OpenAI
import os

# Load API key from .env
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    print("API key not found. Check your .env file.")
else:
    try:
        client = OpenAI(api_key=api_key)

        response = client.responses.create(
            model="gpt-4o-mini",
            input="Reply with exactly: OpenAI API is working!"
        )

        print("SUCCESS!")
        print("Response:", response.output_text)

    except Exception as e:
        print("API TEST FAILED")
        print("Error:", e)
