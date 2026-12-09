import os
from dotenv import load_dotenv
from groq import Groq

from src.generation.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt
)

load_dotenv()


class ResponseGenerator:

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY environment variable is missing."
            )

        self.client = Groq(api_key=api_key)
        self.model = "openai/gpt-oss-20b"

    def generate(self, question, intent, emotion, documents):
        context_parts = []

        for document in documents:
            metadata = document["metadata"]

            context_parts.append(
                f"Title: {metadata.get('title', '')}\n"
                f"Category: {metadata.get('category', '')}\n"
                f"Content: {metadata.get('content', '')}"
            )

        context = (
            "\n\n".join(context_parts)
            if context_parts
            else "No relevant knowledge was found."
        )

        user_prompt = build_user_prompt(
            question,
            intent,
            emotion,
            context
        )

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],
            temperature=0.4,
            max_tokens=500
        )

        return completion.choices[0].message.content.strip()
