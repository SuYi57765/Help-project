from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI

from app.config import Settings


def build_model(settings: Settings) -> ChatOpenAI:
    deepseek = urlsplit(settings.base_url).hostname == "api.deepseek.com"
    # DeepSeek documents max_tokens. LangChain rewrites its max_tokens argument
    # to max_completion_tokens, so pass the native field in extra_body.
    return ChatOpenAI(
        base_url=settings.base_url,
        model=settings.model,
        api_key=settings.api_key,
        use_responses_api=False,
        max_completion_tokens=None if deepseek else settings.output_tokens,
        extra_body={"max_tokens": settings.output_tokens} if deepseek else None,
    )
