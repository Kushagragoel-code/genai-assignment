import json
import re
from typing import Any, Dict, Optional, Tuple, Union


class ResponseParser:
    """Parser utility to distinguish and validate raw string vs JSON card responses."""

    @staticmethod
    def parse(response_text: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        """Parse raw response from Gemini.

        Returns:
            Tuple[str, Optional[Dict[str, Any]]]:
                - ('text', None) with cleaned text content if standard response
                - ('json', parsed_dict) if valid JSON card format
        """
        if not response_text or not response_text.strip():
            return "text", {"content": "No response returned."}

        cleaned = response_text.strip()

        # Remove markdown json code blocks if present
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if json_match:
            json_candidate = json_match.group(1)
        elif cleaned.startswith("{") and cleaned.endswith("}"):
            json_candidate = cleaned
        else:
            json_candidate = None

        if json_candidate:
            try:
                parsed_data = json.loads(json_candidate)
                if isinstance(parsed_data, dict) and "type" in parsed_data:
                    return "json", parsed_data
            except (json.JSONDecodeError, ValueError):
                pass

        # Default plain text response
        # Ensure single line string formatting clean up
        cleaned_text = " ".join(cleaned.split())
        return "text", {"content": cleaned_text}
