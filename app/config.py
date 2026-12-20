import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import SecretStr


PROJECT_ENV = Path(__file__).resolve().parent.parent / ".env"


@dataclass(frozen=True)
class Settings:
    base_url: str
    model: str
    api_key: SecretStr
    structured_method: Literal["json_mode", "json_schema"] = "json_mode"
    structured_strict: bool = False
    context_tokens: int = 8192
    output_tokens: int = 1024
    token_margin: int = 256

    @classmethod
    def from_env(cls, env_file: Path = PROJECT_ENV) -> "Settings":
        file_values = dotenv_values(env_file, encoding="utf-8-sig", interpolate=False)
        values = {**file_values, **os.environ}

        def required(name: str, alias: str) -> str:
            value = (values.get(name, file_values.get(alias)) or "").strip()
            if not value:
                raise ValueError(f"{name} is required")
            return value

        def integer(name: str, default: int) -> int:
            try:
                return int(values.get(name, default))
            except (TypeError, ValueError):
                raise ValueError(f"{name} must be an integer") from None

        context = integer("CONTEXT_TOKENS", cls.context_tokens)
        output = integer("OUTPUT_TOKENS", cls.output_tokens)
        margin = integer("TOKEN_MARGIN", cls.token_margin)
        if output <= 0 or margin < 0 or context <= output + margin:
            raise ValueError("Require OUTPUT_TOKENS > 0, TOKEN_MARGIN >= 0 and "
                             "CONTEXT_TOKENS > OUTPUT_TOKENS + TOKEN_MARGIN")
        method = values.get("STRUCTURED_METHOD", cls.structured_method)
        if method not in ("json_mode", "json_schema"):
            raise ValueError("STRUCTURED_METHOD must be json_mode or json_schema")
        strict = (values.get("STRUCTURED_STRICT", "false") or "").strip().lower()
        if strict not in ("true", "false") or (strict == "true" and method == "json_mode"):
            raise ValueError("STRUCTURED_STRICT accepts true/false and requires json_schema for true")
        return cls(
            base_url=required("OPENAI_BASE_URL", "CHAT_BASE_URL"),
            model=required("OPENAI_MODEL", "CHAT_MODEL"),
            api_key=SecretStr(required("OPENAI_API_KEY", "CHAT_API_KEY")),
            structured_method=method,
            structured_strict=(strict == "true"),
            context_tokens=context,
            output_tokens=output,
            token_margin=margin,
        )
