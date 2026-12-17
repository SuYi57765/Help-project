from dataclasses import replace

import pytest
import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import SecretStr

from app.config import Settings
from app.history import History, InputTooLong, SessionBusy, make_counter


SETTINGS = Settings("http://localhost/v1", "local", SecretStr("fake"),
                    context_tokens=20, output_tokens=5, token_margin=3)


def count(messages):
    return sum(1 + len(message.content) for message in messages)


def contents(messages):
    return [message.content for message in messages]


def test_exact_input_budget_and_overflow_do_not_leave_pending():
    history = History(SETTINGS, count=count)
    with pytest.raises(InputTooLong):
        history.begin("a", "s", "x" * 10)
    messages = history.begin("a", "s", "x" * 9)
    assert messages == [SystemMessage(content="s"), HumanMessage(content="x" * 9)]
    assert count(messages) == 12
    history.commit("a", "ok")
    history.begin("a", "s", "next")


def test_keeps_latest_complete_pairs_in_order():
    history = History(SETTINGS, count=count)
    for message, answer in zip("123", "abc"):
        history.begin("a", "s", message)
        history.commit("a", answer)
    assert history.begin("a", "s", "4") == [
        SystemMessage(content="s"), HumanMessage(content="2"), AIMessage(content="b"),
        HumanMessage(content="3"), AIMessage(content="c"), HumanMessage(content="4"),
    ]


def test_abort_restores_history_and_commit_discards_evicted_pairs():
    history = History(SETTINGS, count=count)
    history.begin("a", "s", "1")
    history.commit("a", "a")
    assert contents(history.begin("a", "s", "x" * 7)) == ["s", "x" * 7]
    history.abort("a")
    assert contents(history.begin("a", "s", "2")) == ["s", "1", "a", "2"]
    history.abort("a")
    history.begin("a", "s", "x" * 7)
    history.commit("a", "b")
    assert "1" not in contents(history.begin("a", "s", "3"))


def test_overlapping_requests_conflict_only_for_same_session():
    history = History(SETTINGS, count=count)
    history.begin("a", "s", "1")
    with pytest.raises(SessionBusy):
        history.begin("a", "s", "2")
    assert contents(history.begin("b", "s", "3")) == ["s", "3"]
    history.commit("b", "b")
    history.abort("a")
    assert contents(history.begin("a", "s", "4")) == ["s", "4"]
    assert contents(history.begin("b", "s", "4")) == ["s", "3", "b", "4"]


def test_unmapped_model_uses_labelled_estimate_with_chinese_and_role_overhead():
    counter = make_counter(SETTINGS)
    assert counter.mode == "estimated"
    assert counter([HumanMessage(content="售后" * 50)]) >= 100
    assert counter([HumanMessage(content=""), AIMessage(content="")]) > counter(
        [HumanMessage(content="")]
    )
    with pytest.raises(InputTooLong):
        History(SETTINGS).begin("a", "系统", "请帮我退货" * 100)


def test_recognized_model_without_local_vocabulary_remains_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tiktoken, "get_encoding", lambda name: pytest.fail("empty cache"))
    counter = make_counter(replace(SETTINGS, model="gpt-4o-2024-08-06"))
    assert counter.mode == "estimated"
    assert counter([HumanMessage(content="查单")]) > 0


def test_cached_counter_includes_wire_roles_and_preserves_special_token_text(monkeypatch):
    class ByteEncoding:
        name = "test"

        def encode_ordinary(self, text):
            return text.encode()

    monkeypatch.setattr("app.history._cached_encoding", lambda model: ByteEncoding())
    counter = make_counter(SETTINGS)
    assert counter.mode == "tiktoken:test"
    assert counter([HumanMessage(content="<|endoftext|>")]) == 3 + 3 + 4 + 13
