import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, field_validator

from app.history import History, InputTooLong, SessionBusy
from app.prompts import CHAT_SYSTEM


router = APIRouter()


class ChatInput(BaseModel):
    session_id: str
    message: str

    @field_validator("session_id", "message")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("输入不能为空")
        return value


@dataclass
class Turn:
    history: History
    session_id: str
    messages: list[BaseMessage]
    committed: bool = False


async def acquire_turn(body: ChatInput, request: Request) -> AsyncIterator[Turn]:
    history = request.app.state.history
    system = CHAT_SYSTEM.format(language="中文")
    try:
        messages = history.begin(body.session_id, system, body.message)
    except SessionBusy:
        raise HTTPException(409, "该会话正在生成回复") from None
    except InputTooLong:
        raise HTTPException(422, "输入超过上下文预算") from None
    turn = Turn(history, body.session_id, messages)
    try:
        yield turn
    finally:
        # A successful commit already freed the slot for the next request.
        if not turn.committed:
            history.abort(turn.session_id)


@router.post("/chat/stream", response_class=EventSourceResponse)
async def stream_chat(
    request: Request,
    turn: Annotated[Turn, Depends(acquire_turn, scope="request")],
) -> AsyncIterator[ServerSentEvent]:
    parts = []
    finish_reason = None
    try:
        async with aclosing(request.app.state.model.astream(turn.messages)) as chunks:
            async for chunk in chunks:
                reason = chunk.response_metadata.get("finish_reason")
                if reason is not None:
                    finish_reason = reason
                text = chunk.text
                if text:
                    parts.append(text)
                    payload = json.dumps({"text": text}, ensure_ascii=False)
                    yield ServerSentEvent(event="delta", raw_data=payload)
    except Exception as exc:
        detail = "上游模型生成失败"
        if isinstance(exc, ContextOverflowError) or getattr(exc, "code", None) in (
            "context_length_exceeded", "context_window_exceeded"
        ):
            detail = "上游模型拒绝了上下文长度"
        yield ServerSentEvent(event="error", data={"message": detail})
        return

    reply = "".join(parts)
    if finish_reason != "stop" or not reply.strip():
        detail = "上游未完整结束回复" if finish_reason != "stop" else "上游返回空回复"
        yield ServerSentEvent(event="error", data={"message": detail})
        return

    turn.history.commit(turn.session_id, reply)
    turn.committed = True
    yield ServerSentEvent(event="done", data={})
