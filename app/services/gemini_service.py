from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config.settings import settings
from app.prompts.tutor_prompt import SYSTEM_INSTRUCTION


class GeminiService:
    """Service to interact with Google Gemini API."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        if not self.api_key:
            raise ValueError("Gemini API key is required but not provided.")
        self.client = genai.Client(api_key=self.api_key)

    def generate_answer(self, prompt: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        """Send prompt and optional history to Gemini API.

        Args:
            prompt: User question.
            history: List of dicts with 'role' ('user' or 'model') and 'text'.

        Returns:
            str: Raw text response from Gemini model.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Question cannot be empty.")

        contents = []

        # Limit and format conversation history
        if history:
            recent_history = history[-settings.MAX_HISTORY_TURNS:]
            for msg in recent_history:
                role = msg.get("role", "user")
                text = msg.get("text", "")
                if text:
                    contents.append(
                        types.Content(
                            role=role,
                            parts=[types.Part.from_text(text=text)]
                        )
                    )

        # Append current user prompt
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt.strip())]
            )
        )

        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.2,  # Low temperature for precise concise answers
            max_output_tokens=350,
        )

        models_to_try = [settings.DEFAULT_MODEL, "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash"]
        # Deduplicate preserving order
        unique_models = []
        for m in models_to_try:
            if m not in unique_models:
                unique_models.append(m)

        last_exception = None
        for model in unique_models:
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                if response and response.text:
                    return response.text
            except APIError as e:
                err_msg = str(e)
                last_exception = e
                # If 503 UNAVAILABLE or rate limited, try next model candidate
                if "503" in err_msg or "UNAVAILABLE" in err_msg or "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                    continue
                elif "API_KEY_INVALID" in err_msg or "400" in err_msg or "INVALID_ARGUMENT" in err_msg:
                    raise RuntimeError("Invalid Gemini API Key provided. Please check your .env settings.") from e
                else:
                    raise RuntimeError(f"Gemini API Error: {err_msg}") from e
            except Exception as e:
                last_exception = e
                continue

        if last_exception:
            err_msg = str(last_exception)
            if "503" in err_msg or "UNAVAILABLE" in err_msg:
                raise RuntimeError("Gemini servers are currently experiencing high demand (503). Please try submitting your question again in a few seconds.") from last_exception
            raise RuntimeError(f"Gemini API Error: {err_msg}") from last_exception

        return "Could not generate an answer."
