"""Client for the local llama-server that turns a plain-language request into character fields."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Optional

from .prompts import CharacterSpec

SYSTEM_PROMPT = (
    "You turn a short character request into JSON fields for a photo-style full-body character sheet. "
    "Use concrete visual wording. "
    "description: age, gender, skin tone or ethnicity, face details and expression. Do not mention clothing here. "
    "build: plain silhouette words such as slender narrow torso, broad shoulders, narrow hips. "
    "outfit: fitted garments with explicit colors, for example a fitted forest green crop top and fitted black shorts. "
    "Never use the color grey. Never write negations such as no, not or without. "
    "hair_color: only the color. "
    "extra_negative: comma separated things the user explicitly does not want, or an empty string. "
    "If the user asks to change something, keep every other field from the previous character. "
    "Reply with the JSON object only."
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "build": {"type": "string"},
        "outfit": {"type": "string"},
        "hair_color": {"type": "string"},
        "extra_negative": {"type": "string"},
    },
    "required": ["description", "build", "outfit", "hair_color", "extra_negative"],
    "additionalProperties": False,
}


class LlmError(RuntimeError):
    pass


UNAVAILABLE = "The language model did not respond"


def is_unavailable(message: str) -> bool:
    """True for errors caused by the server being down or not ready, not by a bad answer."""
    return message.startswith(UNAVAILABLE)


class LlmClient:
    def __init__(self, base_url: str, timeout: int = 180):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def is_ready(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/health", timeout=3) as r:
                return r.status == 200
        except Exception:
            return False

    def build_messages(self, user_text: str, previous: Optional[CharacterSpec]) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if previous is not None:
            messages.append({"role": "assistant", "content": json.dumps(previous.to_dict())})
        messages.append({"role": "user", "content": user_text})
        return messages

    def extract_spec(self, user_text: str, previous: Optional[CharacterSpec] = None) -> CharacterSpec:
        payload = {
            "messages": self.build_messages(user_text, previous),
            "temperature": 0.4,
            "max_tokens": 500,
            "stream": False,
            "response_format": {"type": "json_schema", "json_schema": {"name": "character", "strict": True, "schema": SCHEMA}},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LlmError(f"{UNAVAILABLE}: {exc}") from exc
        return parse_spec(body["choices"][0]["message"]["content"])


def parse_spec(text: str) -> CharacterSpec:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise LlmError("The language model did not return the expected fields.")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LlmError("The language model returned invalid data.") from exc
    spec = CharacterSpec.from_dict(data)
    if not spec.description.strip():
        raise LlmError("The language model returned an empty description.")
    return spec
