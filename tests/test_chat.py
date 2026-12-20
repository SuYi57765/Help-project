import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessageChunk
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app


def settings():
    return Settings("http://upstream.invalid/v1", "fixture", SecretStr("test"))


def chunk(text="", reason=None):
    meta = {"finish_reason": reason} if reason else {}
    return AIMessageChunk(content=text, response_metadata=meta)


class ScriptedModel:
    def __init__(self, script):
        self.script = script
        self.requests = []

    async def astream(self, messages):
        self.requests.append(messages)
        for item in self.script:
            if isinstance(item, Exception):
                raise item
            yield item


def client(model):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(settings(), model)),
                             base_url="http://test")


def events(response):
    fields = {}
    result = []
    for line in response.text.splitlines():
        if not line and "event" in fields:
            result.append((fields["event"], json.loads(fields["data"])))
            fields = {}
        elif ": " in line:
            name, value = line.split(": ", 1)
            fields[name] = value
    return result


async def test_delta_contains_visible_utf8_and_quotes_newlines_as_json():
    text = '中文"引号"\r\ndata: 下一行\\'
    async with client(ScriptedModel([chunk(text, "stop")])) as api:
        response = await api.post("/chat/stream", json={"session_id": "s", "message": "问"})
    assert "中文".encode() in response.content
    assert events(response) == [("delta", {"text": text}), ("done", {})]


@pytest.mark.parametrize("body", [{}, {"message": "x", "session_id": " "},
                                  {"message": "  ", "session_id": "s"},
                                  {"message": "汉" * 9000, "session_id": "s"}])
async def test_reject_before_model_call(body):
    model = ScriptedModel([])
    async with client(model) as api:
        response = await api.post("/chat/stream", json=body)
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("application/json")
    assert model.requests == []


async def test_chat_preserves_roles_and_skips_metadata():
    model = ScriptedModel([chunk(), chunk([{"type": "reasoning", "reasoning": "hidden"},
                                          {"type": "text", "text": "答"}]),
                           chunk(" 案"), chunk(reason="stop"), chunk()])
    question = "  原文 {x}  "
    async with client(model) as api:
        for sid, message in [("s", question), ("s", "继续"), ("other", "继续")]:
            response = await api.post("/chat/stream", json={"session_id": sid, "message": message})
            result = events(response)
            assert result[:-1] == [("delta", {"text": "答"}), ("delta", {"text": " 案"})]
            assert result[-1][0] == "done"
    assert [m.type for m in model.requests[1]] == ["system", "human", "ai", "human"]
    assert [m.content for m in model.requests[1][1:]] == [question, "答 案", "继续"]
    assert question not in model.requests[1][0].content
    assert len(model.requests[2]) == 2


@pytest.mark.parametrize("script", [[chunk(reason="stop")], [chunk("  ", "stop")],
                                    [chunk("部分"), chunk(reason="length")], [chunk("部分")],
                                    [chunk("部分"), RuntimeError("SECRET_ORDER")]])
async def test_failed_generation_is_sanitized_and_retryable(script):
    model = ScriptedModel(script)
    async with client(model) as api:
        body = {"session_id": "s", "message": "问题"}
        response = await api.post("/chat/stream", json=body)
        result = events(response)
        assert result[-1][0] == "error"
        assert all(name != "done" for name, _ in result)
        assert "SECRET_ORDER" not in response.text
        model.script = [chunk("好", "stop")]
        response = await api.post("/chat/stream", json=body)
        assert events(response)[-1][0] == "done"
    assert len(model.requests[-1]) == 2


async def test_upstream_context_rejection_explains_length_without_echoing_payload():
    class UpstreamLengthError(Exception):
        code = "context_length_exceeded"

    model = ScriptedModel([UpstreamLengthError("SECRET_ORDER")])
    async with client(model) as api:
        response = await api.post("/chat/stream", json={"session_id": "s", "message": "问题"})
    assert events(response) == [("error", {"message": "上游模型拒绝了上下文长度"})]
    assert "SECRET_ORDER" not in response.text


@pytest.mark.parametrize(("message", "expected"), [
    ("prompt is too long: SECRET_ORDER", "上游模型拒绝了上下文长度"),
    ("invalid input: SECRET_ORDER", "上游模型生成失败"),
])
async def test_sdk_bad_request_is_classified_and_sanitized(message, expected):
    requests = []

    def reject(request):
        requests.append(request.url.path)
        return httpx.Response(400, json={"error": {
            "message": message, "type": "invalid_request_error", "code": "invalid_request_error",
        }})

    config = settings()
    async with httpx.AsyncClient(transport=httpx.MockTransport(reject)) as upstream:
        model = ChatOpenAI(model=config.model, base_url=config.base_url, api_key=config.api_key,
                           http_async_client=upstream, use_responses_api=False, max_retries=0)
        async with client(model) as api:
            response = await api.post("/chat/stream", json={"session_id": "s", "message": "问题"})
    assert requests == ["/v1/chat/completions"]
    assert events(response) == [("error", {"message": expected})]
    assert "SECRET_ORDER" not in response.text


class PausedHeaders:
    """Keep an ASGI request alive after acquisition but before sending its headers."""

    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, message):
        if message["type"] == "http.response.start":
            self.entered.set()
            await self.release.wait()


async def asgi_post(app, message, send):
    payload = json.dumps({"session_id": "s", "message": message}).encode()
    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": payload}
        await asyncio.Future()

    await app({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
               "http_version": "1.1", "method": "POST", "path": "/chat/stream",
               "query_string": b"", "headers": [(b"content-type", b"application/json")]},
              receive, send)


async def test_cancel_while_sending_headers_releases_slot():
    class WaitingModel:
        async def astream(self, messages):
            await asyncio.Future()
            yield chunk("unreachable")

    app = create_app(settings(), WaitingModel())
    headers = PausedHeaders()
    task = asyncio.create_task(asgi_post(app, "首问", headers))
    async with asyncio.timeout(3):
        await headers.entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        model = ScriptedModel([chunk("好", "stop")])
        app.state.model = model
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as api:
            retry = await api.post("/chat/stream", json={"session_id": "s", "message": "重试"})
        assert events(retry)[-1][0] == "done"
        assert len(model.requests[-1]) == 2


async def test_finishing_previous_response_cannot_abort_next_turn():
    committed = asyncio.Event()
    release = asyncio.Event()

    async def hold_done(message):
        if b"event: done" in message.get("body", b""):
            committed.set()
            await release.wait()

    class Model:
        async def astream(self, messages):
            if messages[-1].content == "次问":
                await asyncio.Future()
            yield chunk("好", "stop")

    app = create_app(settings(), Model())
    async with asyncio.timeout(3):
        async with asyncio.TaskGroup() as group:
            first = group.create_task(asgi_post(app, "首问", hold_done))
            await committed.wait()
            headers = PausedHeaders()
            second = group.create_task(asgi_post(app, "次问", headers))
            await headers.entered.wait()
            release.set()
            await first
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://test") as api:
                conflict = await api.post("/chat/stream", json={"session_id": "s", "message": "第三问"})
            assert conflict.status_code == 409
            second.cancel()
