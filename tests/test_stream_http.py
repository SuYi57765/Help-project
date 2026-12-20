import asyncio
import json
import socket
from contextlib import asynccontextmanager

import httpx
import uvicorn

from app.main import create_app
from test_chat import chunk, settings


class GatedModel:
    def __init__(self):
        self.release = asyncio.Event()
        self.closed = asyncio.Event()
        self.requests = []

    async def astream(self, messages):
        self.requests.append(messages)
        if messages[-1].content == "首问":
            try:
                yield chunk("好")
                await asyncio.wait_for(self.release.wait(), 5)
            finally:
                self.closed.set()
        yield chunk("的", "stop")


@asynccontextmanager
async def running_server(model):
    app = create_app(settings(), model)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            async with asyncio.timeout(5):
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("test server exited")
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}",
                                         trust_env=False, timeout=3) as api:
                yield api
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 5)


async def read_events(response):
    fields = {}
    async for line in response.aiter_lines():
        if not line and "event" in fields:
            yield fields["event"], json.loads(fields["data"])
            fields = {}
        elif ": " in line:
            key, value = line.split(": ", 1)
            fields[key] = value


async def test_first_delta_before_release_and_conflict_before_headers():
    model = GatedModel()
    body = {"session_id": "s", "message": "首问"}
    async with running_server(model) as api:
        async with api.stream("POST", "/chat/stream", json=body) as response:
            assert response.headers["content-type"].startswith("text/event-stream")
            stream = read_events(response)
            assert await anext(stream) == ("delta", {"text": "好"})
            busy = await api.post("/chat/stream", json=body)
            assert busy.status_code == 409
            other = await api.post("/chat/stream", json={"session_id": "t", "message": "其他"})
            assert other.status_code == 200
            model.release.set()
            rest = [event async for event in stream]
            assert rest[0] == ("delta", {"text": "的"})
            assert rest[-1][0] == "done"
        await api.post("/chat/stream", json={"session_id": "s", "message": "次问"})
    assert [m.content for m in model.requests[-1][1:]] == ["首问", "好的", "次问"]


async def test_disconnect_discards_inflight_turn_and_closes_upstream():
    model = GatedModel()
    async with running_server(model) as api:
        async with api.stream("POST", "/chat/stream",
                              json={"session_id": "s", "message": "首问"}) as response:
            assert await anext(read_events(response)) == ("delta", {"text": "好"})
        await asyncio.wait_for(model.closed.wait(), 2)
        retry = await api.post("/chat/stream", json={"session_id": "s", "message": "重试"})
        assert retry.status_code == 200
        assert len(model.requests[-1]) == 2
