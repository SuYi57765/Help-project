import json
from contextlib import asynccontextmanager

import httpx
import pytest
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app


EXCHANGE = {"order_id": "00123", "request_type": "换货", "expected_solution": "换一个杯子"}
MISSING = {"order_id": None, "request_type": None, "expected_solution": None}
ROUTE = "/after-sales/extract"


@asynccontextmanager
async def endpoint(content, method="json_mode", strict=False, *, reason="stop",
                   refusal=None, status=200, model_name="fixture-model", client_model=None):
    """Exercise the route and real SDK, replacing only the upstream HTTP transport."""
    requests = []

    def upstream(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "private detail"}})
        choice = {"index": 0, "finish_reason": reason,
                  "message": {"role": "assistant", "content": content, "refusal": refusal}}
        return httpx.Response(200, json={"id": "test", "object": "chat.completion",
                              "created": 1, "model": "test", "choices": [choice]})

    settings = Settings("http://fixture.invalid/v1", model_name, SecretStr("test"),
                        structured_method=method, structured_strict=strict)
    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as transport:
        model = ChatOpenAI(model=client_model or settings.model, base_url=settings.base_url,
                           api_key=settings.api_key, http_async_client=transport,
                           use_responses_api=False, max_retries=0)
        app = create_app(settings, model)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://app") as client:
            yield client, requests, app.state.history


@pytest.mark.parametrize(("method", "strict"), [
    ("json_mode", False), ("json_schema", True), ("json_schema", False),
])
async def test_protocol_extract_preserves_string_and_isolates_history(method, strict):
    description = " 订单00123的{杯子}碎了，请换一个。 "
    async with endpoint(json.dumps(EXCHANGE), method, strict) as (client, requests, history):
        history.begin("s", "客服", "我的旧订单")
        history.commit("s", "收到")
        response = await client.post(ROUTE, json={"description": description})
        assert response.status_code == 200
        assert response.json() == EXCHANGE
        [body] = requests
        assert "tools" not in body and "tool_choice" not in body
        system, user = body["messages"]
        assert system["role"] == "system" and "JSON" in system["content"]
        assert user == {"role": "user", "content": description}
        fmt = body["response_format"]
        if method == "json_mode":
            assert fmt == {"type": "json_object"}
        else:
            assert fmt["type"] == "json_schema"
            assert fmt["json_schema"]["strict"] is strict
            schema = fmt["json_schema"]["schema"]
            assert set(schema["required"]) == set(EXCHANGE)
            assert schema["additionalProperties"] is False
        messages = history.begin("s", "客服", "继续")
        assert [m.content for m in messages] == ["客服", "我的旧订单", "收到", "继续"]


async def test_all_three_fields_can_be_null():
    async with endpoint(json.dumps(MISSING)) as (client, _, _):
        response = await client.post(ROUTE, json={"description": "杯子碎了。"})
        assert response.status_code == 200
        assert response.json() == MISSING


@pytest.mark.parametrize("content", [
    "null", "{}", json.dumps({**MISSING, "unexpected": None}),
    json.dumps({**MISSING, "request_type": "取消"}), json.dumps({**MISSING, "order_id": 123}),
    "not JSON", "", json.dumps(EXCHANGE)[:-1], json.dumps(EXCHANGE) + "xxx",
])
async def test_invalid_provider_output_rejected(content):
    async with endpoint(content) as (client, _, _):
        response = await client.post(ROUTE, json={"description": "测试描述"})
        assert response.status_code == 502


@pytest.mark.parametrize("options", [
    {"status": 400}, {"reason": "length"}, {"refusal": "private detail"},
])
async def test_provider_failure_is_sanitized(options):
    async with endpoint(json.dumps(EXCHANGE), **options) as (client, _, _):
        response = await client.post(ROUTE, json={"description": "测试描述"})
        assert response.status_code == 502
        assert "private detail" not in response.text


async def test_incompatible_schema_configuration_never_triggers_tool_fallback():
    async with endpoint(json.dumps(EXCHANGE), method="json_schema", model_name="gpt-4") as (
        client, requests, _
    ):
        response = await client.post(ROUTE, json={"description": "测试描述"})
        assert response.status_code == 502
        assert not requests


@pytest.mark.parametrize(("configured", "injected", "expected_status"), [
    ("fixture-model", "gpt-4", 502),
    ("gpt-4", "fixture-model", 200),
])
async def test_schema_mode_checks_injected_model(configured, injected, expected_status):
    async with endpoint(json.dumps(EXCHANGE), method="json_schema", model_name=configured,
                        client_model=injected) as (client, requests, _):
        response = await client.post(ROUTE, json={"description": "测试描述"})
        assert response.status_code == expected_status
        if expected_status == 502:
            assert not requests
        else:
            [body] = requests
            assert body["model"] == injected
            assert body["response_format"]["type"] == "json_schema"
            assert "tools" not in body and "tool_choice" not in body
            assert response.json() == EXCHANGE
