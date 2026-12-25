# upstart-structured-output
UpStart Internship Task 02 - Structured Output using Python, Pydantic, and Gemini AI.
import json
import os
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from google import genai
from google.genai import types


class TicketExtraction(BaseModel):
    summary: str = Field(..., min_length=5, max_length=120)
    priority: Literal["low", "medium", "high"]
    tags: list[str] = Field(..., min_length=1, max_length=5)


def call_model(prompt: str, schema_json: str) -> str:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=json.loads(schema_json),
            temperature=0.2,
        ),
    )
    return response.text or ""


def extract_reliable_json(raw_text: str, max_retries: int = 2) -> TicketExtraction:
    schema_json = json.dumps(TicketExtraction.model_json_schema(), indent=2)
    current_prompt = (
        "Extract a support ticket as JSON matching this schema:\n"
        f"{schema_json}\n\n"
        f"Input:\n{raw_text}"
    )

    last_error: Exception | None = None
    candidate = ""

    for attempt in range(max_retries + 1):
        candidate = call_model(current_prompt, schema_json)
        try:
            parsed = json.loads(candidate)
            return TicketExtraction.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            current_prompt = (
                "Your previous output failed validation.\n"
                f"Error: {exc}\n"
                f"Invalid output: {candidate}\n\n"
                "Return ONLY corrected JSON matching this schema:\n"
                f"{schema_json}"
            )

    raise ValueError(f"Failed after {max_retries + 1} attempts: {last_error}")


if __name__ == "__main__":
    sample_input = "Users cannot reset passwords on Safari; login page spins forever."
    result = extract_reliable_json(sample_input)
    print(result.model_dump_json(indent=2))
