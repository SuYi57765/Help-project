"""Single-worker chat history. All stored turns are complete user/assistant pairs."""

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import tiktoken
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.config import Settings

Count = Callable[[list[BaseMessage]], int]


class SessionBusy(Exception):
    """A reply for this session is already in progress."""


class InputTooLong(Exception):
    """The required system and user messages exceed the input budget."""


@dataclass(frozen=True)
class TokenCounter:
    mode: str
    count: Count

    def __call__(self, messages: list[BaseMessage]) -> int:
        return self.count(messages)


# Only use documented chat framing for these text-only model families.
_CHAT_MODELS = {
    "gpt-4", "gpt-4-0613", "gpt-3.5-turbo", "gpt-3.5-turbo-0125",
    "gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-mini", "gpt-4o-mini-2024-07-18",
}
_VOCAB_SHA256 = {
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}


def _cached_encoding(model: str) -> tiktoken.Encoding | None:
    if model not in _CHAT_MODELS:
        return None
    name = tiktoken.encoding_name_for_model(model)
    cache = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get(
        "DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache")
    ))
    if not cache:
        return None
    url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
    file = Path(cache) / hashlib.sha1(url.encode()).hexdigest()
    try:
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
    except OSError:
        return None
    # get_encoding would fetch a missing or corrupt vocabulary on first use.
    if digest != _VOCAB_SHA256[name]:
        return None
    return tiktoken.get_encoding(name)


def make_counter(settings: Settings) -> TokenCounter:
    encoding = _cached_encoding(settings.model)
    if encoding is None:
        def estimate(messages: list[BaseMessage]) -> int:
            return 3 + count_tokens_approximately(messages, chars_per_token=1.0)

        return TokenCounter("estimated", estimate)

    roles = {"system": "system", "human": "user", "ai": "assistant"}

    def count_chat(messages: list[BaseMessage]) -> int:
        # Chat Completions text-only framing: three per message and reply priming.
        total = 3
        for message in messages:
            total += 3 + len(encoding.encode_ordinary(roles[message.type]))
            total += len(encoding.encode_ordinary(message.content))
        return total

    return TokenCounter(f"tiktoken:{encoding.name}", count_chat)


class History:
    def __init__(self, settings: Settings, count: Count | None = None):
        self.budget = settings.context_tokens - settings.output_tokens - settings.token_margin
        self.count = make_counter(settings) if count is None else count
        self._committed: dict[str, list[BaseMessage]] = {}
        self._pending: dict[str, list[BaseMessage]] = {}
        self._lock = Lock()

    def _fit(self, system: SystemMessage, pairs: list[BaseMessage],
             required: list[BaseMessage]) -> list[BaseMessage]:
        candidate = [system, *pairs, *required]
        if self.count(candidate) <= self.budget:
            return candidate
        if self.count([system, *required]) > self.budget:
            raise InputTooLong
        # Find the first retained pair that fits, assuming a monotone token count.
        low, high = 1, len(pairs) // 2
        while low < high:
            mid = (low + high) // 2
            if self.count([system, *pairs[mid * 2:], *required]) <= self.budget:
                high = mid
            else:
                low = mid + 1
        return [system, *pairs[low * 2:], *required]

    def begin(self, session_id: str, system: str, message: str) -> list[BaseMessage]:
        with self._lock:
            if session_id in self._pending:
                raise SessionBusy
            messages = self._fit(SystemMessage(content=system),
                                 self._committed.get(session_id, []),
                                 [HumanMessage(content=message)])
            self._pending[session_id] = messages
            return list(messages)

    def commit(self, session_id: str, reply: str) -> None:
        with self._lock:
            messages = self._pending[session_id]
            pairs = [*messages[1:], AIMessage(content=reply)]
            kept = self._fit(messages[0], pairs, [])[1:]
            if kept:
                self._committed[session_id] = kept
            else:
                self._committed.pop(session_id, None)
            del self._pending[session_id]

    def abort(self, session_id: str) -> None:
        with self._lock:
            self._pending.pop(session_id, None)
