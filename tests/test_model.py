import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from app.config import Settings
from app.model import build_model


@pytest.fixture
def env_file(tmp_path, monkeypatch):
    values = {
        "OPENAI_BASE_URL": "https://example.invalid/v1",
        "OPENAI_MODEL": "fixture-model",
        "OPENAI_API_KEY": "fixture-secret",
        "OUTPUT_TOKENS": "33",
    }
    for key in (*values, "CHAT_BASE_URL", "CHAT_MODEL", "CHAT_API_KEY",
                "CONTEXT_TOKENS", "TOKEN_MARGIN", "STRUCTURED_METHOD", "STRUCTURED_STRICT"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / ".env"
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")
    return path


@pytest.mark.parametrize(("host", "limit_field"), [
    ("127.0.0.1", "max_completion_tokens"), ("api.deepseek.com", "max_tokens"),
])
def test_actual_chat_completions_request(env_file, monkeypatch, host, limit_field):
    received = []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            received.append((self.path, body, self.headers["Authorization"]))
            reply = {"id": "chat-1", "object": "chat.completion", "created": 1,
                     "model": "fixture-model", "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "ok"}}]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Endpoint) as server:
        resolve = socket.getaddrinfo
        monkeypatch.setattr(socket, "getaddrinfo", lambda name, *args, **kwargs:
                            resolve("127.0.0.1" if name == host else name, *args, **kwargs))
        monkeypatch.setenv("NO_PROXY", host)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("OPENAI_BASE_URL", f"http://{host}:{server.server_port}/v1")
            model = build_model(Settings.from_env(env_file))
            assert model.invoke("test").content == "ok"
        finally:
            server.shutdown()
            thread.join()
    [(path, body, authorization)] = received
    assert path == "/v1/chat/completions"
    assert body["model"] == "fixture-model"
    assert body[limit_field] == 33
    assert {"max_completion_tokens", "max_tokens"}.intersection(body) == {limit_field}
    assert authorization == "Bearer fixture-secret"


def test_project_file_aliases_and_explicit_precedence(env_file, monkeypatch):
    env_file.write_text("CHAT_BASE_URL=http://localhost:8080/v1\nCHAT_MODEL=local\n"
                        "CHAT_API_KEY=alias-secret\nIGNORED=123\n", encoding="utf-8")
    settings = Settings.from_env(env_file)
    assert settings.base_url == "http://localhost:8080/v1"
    assert settings.model == "local"
    assert settings.structured_method == "json_mode"
    assert settings.structured_strict is False
    assert settings.api_key.get_secret_value() == "alias-secret"
    assert "alias-secret" not in repr(settings)
    monkeypatch.setenv("OPENAI_MODEL", "explicit")
    assert Settings.from_env(env_file).model == "explicit"


@pytest.mark.parametrize("missing", ["OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY"])
def test_missing_setting_fails_without_disclosing_secrets(env_file, missing):
    lines = env_file.read_text().splitlines()
    env_file.write_text("\n".join(line for line in lines if not line.startswith(missing)))
    with pytest.raises(ValueError, match=missing) as exc:
        Settings.from_env(env_file)
    assert "fixture-secret" not in str(exc.value)


@pytest.mark.parametrize(("key", "value"), [
    ("CONTEXT_TOKENS", "34"), ("OUTPUT_TOKENS", "0"), ("TOKEN_MARGIN", "-1"),
    ("CONTEXT_TOKENS", "many"), ("STRUCTURED_METHOD", "invalid"),
    ("STRUCTURED_STRICT", "maybe"),
])
def test_invalid_settings_fail_at_startup(env_file, monkeypatch, key, value):
    monkeypatch.setenv("TOKEN_MARGIN", "1")
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        Settings.from_env(env_file)


def test_json_mode_rejects_strict_schema_flag(env_file, monkeypatch):
    monkeypatch.setenv("STRUCTURED_METHOD", "json_mode")
    monkeypatch.setenv("STRUCTURED_STRICT", "true")
    with pytest.raises(ValueError, match="STRUCTURED_STRICT"):
        Settings.from_env(env_file)
