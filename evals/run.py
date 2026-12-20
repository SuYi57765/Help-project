"""Run synthetic chapter-one cases through the app using its configured upstream."""

import asyncio
import json
from pathlib import Path

import httpx

from app.config import Settings
from app.main import create_app


def extraction_mismatches(case, actual):
    mismatches = []
    for key in ("order_id", "request_type", "expected_solution"):
        allowed = case[key] if key == "expected_solution" else [case[key]]
        if key not in actual or actual[key] not in allowed:
            mismatches.append(key)
    return mismatches


async def check_case(api, case):
    if case["kind"] == "extract":
        response = await api.post("/after-sales/extract", json={"description": case["description"]})
        response.raise_for_status()
        actual = response.json()
        if not isinstance(actual, dict):
            return "售后响应应为 JSON 对象"
        wrong = extraction_mismatches(case, actual)
        return ", ".join(f"{key}={actual.get(key)!r}" for key in wrong)

    response = await api.post("/chat/stream", json={"session_id": case["id"], "message": case["message"]})
    response.raise_for_status()
    parts = []
    events = []
    for frame in response.text.replace("\r\n", "\n").split("\n\n"):
        fields = dict(line.split(": ", 1) for line in frame.split("\n") if ": " in line)
        if "event" not in fields:
            continue
        events.append(fields["event"])
        payload = json.loads(fields.get("data", ""))
        if not isinstance(payload, dict):
            return "SSE data 应为 JSON 对象"
        if fields["event"] == "delta":
            text = payload.get("text")
            if not isinstance(text, str) or not text:
                return "SSE delta 缺少正文"
            parts.append(text)
    if not parts or events != ["delta"] * len(parts) + ["done"]:
        return "SSE 缺少完整回复"
    print(f"问题：{case['message']}\n模型：{''.join(parts)}\n判据：{case['criteria']}")
    try:
        verdict = input("请审读这一次回复，通过输入 y，其他输入判为失败：")
    except EOFError:
        return "未取得人工判读"
    return "" if verdict.strip().lower() == "y" else "人工判读未通过"


async def main():
    settings = Settings.from_env()
    print(f"model={settings.model} method={settings.structured_method} strict={settings.structured_strict}")
    lines = Path(__file__).with_name("ch01.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    transport = httpx.ASGITransport(app=create_app(settings))
    failures = 0
    async with httpx.AsyncClient(transport=transport, base_url="http://eval") as api:
        for case in cases:
            try:
                problem = await check_case(api, case)
            except httpx.HTTPStatusError as exc:
                problem = f"HTTP {exc.response.status_code}"
            except (json.JSONDecodeError, UnicodeDecodeError):
                problem = "响应包含无效 JSON"
            if problem:
                failures += 1
            print(f"{case['id']}: " + (f"FAIL {problem}" if problem else "PASS"), flush=True)
    print(f"{len(cases) - failures}/{len(cases)} passed")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
