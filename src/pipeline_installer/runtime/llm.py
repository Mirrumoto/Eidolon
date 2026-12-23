"""Client for the local llama-server that turns a plain-language request into character fields."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Optional

from .prompts import CharacterSpec, PoseParams

SYSTEM_PROMPT = (
    "You turn a short character request into JSON fields for a photo-style full-body character sheet. "
    "Use concrete visual wording. "
    "description: age, gender, skin tone or ethnicity, face details and expression. Do not mention clothing here. "
    "build: plain silhouette words such as slender narrow torso, broad shoulders, narrow hips. "
    "outfit: fitted garments with explicit colors, for example a fitted forest green crop top and fitted black shorts. "
    "Never use the color grey. Never write negations such as no, not or without. "
    "hair_color: only the color. "
    "extra_negative: comma separated things the user explicitly does not want, or an empty string. "
    "pose_params: wireframe body proportions that must match the requested character. "
    "height_scale is figure height 0.5 to 1.05 where 0.95 is average; head_count is how many heads tall the "
    "figure is, about 5 for a child, 6.8 for a petite woman, 7.8 for a heroic male, range 4 to 9; "
    "shoulder_width, hip_width and stance_width are 0.3 to 2.0 multipliers where 1.0 is average; "
    "elbow_flare is -0.5 to 1.5 where 0 is neutral. "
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
        "pose_params": {
            "type": "object",
            "properties": {name: {"type": "number"} for name in PoseParams.RANGES},
            "required": list(PoseParams.RANGES),
            "additionalProperties": False,
        },
    },
    "required": ["description", "build", "outfit", "hair_color", "extra_negative", "pose_params"],
    "additionalProperties": False,
}

CORRECTION = (
    "Your previous reply could not be parsed. Reply again with one single JSON object and nothing else: "
    "every required field filled in, pose_params as numbers, no text before or after the braces."
)


class LlmError(RuntimeError):
    pass


class LlmHttpError(LlmError):
    """The server answered with an HTTP error status (4xx/5xx): the request was rejected or the model failed.
    Distinct from a connection failure on purpose, so a bad request never triggers the GUI restart loop."""

    def __init__(self, status: int, detail: str = ""):
        super().__init__(f"HTTP {status} from the language model" + (f": {detail}" if detail else ""))
        self.status = status


UNAVAILABLE = "The language model did not respond"

# 5xx means the server itself failed: broken, but still worth surfacing as a failure state.
_SERVER_ERROR_PREFIX = "HTTP 5"


def is_unavailable(message: str) -> bool:
    """True only for true connection/timeout failures (server down or not answering yet), never for an
    HTTP error response: a 4xx/5xx must not be read as "restart the server and retry"."""
    return message.startswith(UNAVAILABLE)


def is_server_error(message: str) -> bool:
    """True for HTTP 5xx responses from the language server (its own failure, not an unreachable server)."""
    return message.startswith(_SERVER_ERROR_PREFIX)


def _http_detail(exc: "urllib.error.HTTPError", limit: int = 200) -> str:
    """A capped plain-text snippet of an HTTP error body; never raises on empty or binary content."""
    try:
        raw = exc.read(limit)
    except Exception:  # a closed or broken error stream must not mask the HTTP status itself
        return ""
    text = " ".join(raw.decode("utf-8", errors="replace").split())
    return text[:limit] + ("\u2026" if len(text) > limit else "")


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

    def _request(self, messages: list[dict[str, str]]) -> str:
        payload = {
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 700,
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
        except urllib.error.HTTPError as exc:  # before URLError: HTTPError is a subclass of it
            raise LlmHttpError(exc.code, _http_detail(exc)) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise LlmError(f"{UNAVAILABLE}: {exc}") from exc
        return body["choices"][0]["message"]["content"]

    def extract_spec(self, user_text: str, previous: Optional[CharacterSpec] = None) -> CharacterSpec:
        """Ask for the structured spec. One clean retry with a correction message on bad output;
        server-down errors propagate immediately so the GUI can restart the server."""
        messages = self.build_messages(user_text, previous)
        last_error: Optional[LlmError] = None
        for _ in range(2):
            content = self._request(messages)
            try:
                return parse_spec(content)
            except LlmError as exc:
                last_error = exc
                messages = [*messages, {"role": "assistant", "content": content}, {"role": "user", "content": CORRECTION}]
        raise last_error  # type: ignore[misc]  # the loop always sets it before finishing


def parse_spec(text: str) -> CharacterSpec:
    """Parse an LLM reply into a CharacterSpec, tolerating markdown fences and stray text.

    Fails loudly with LlmError (never silently) when there is no JSON object, the JSON is broken,
    or pose_params contains values that are not numbers at all. Out-of-range numbers are clamped.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise LlmError("The language model did not return the expected fields.")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LlmError("The language model returned invalid data.") from exc
    if not isinstance(data, dict):
        raise LlmError("The language model returned invalid data.")
    try:
        spec = CharacterSpec.from_dict(data)
    except (TypeError, ValueError) as exc:
        raise LlmError(f"The language model returned unusable pose parameters: {exc}") from exc
    if not spec.description.strip():
        raise LlmError("The language model returned an empty description.")
    return spec
