from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, ValidationError

from app.config import Settings
from app.prompts import AFTER_SALES_SYSTEM


router = APIRouter()


class AfterSales(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    order_id: str | None
    request_type: Literal["退款", "退货退款", "换货", "维修", "补发", "其他"] | None
    expected_solution: str | None


class ExtractionInput(BaseModel):
    description: str


async def extract(description: str, model: ChatOpenAI, settings: Settings) -> AfterSales:
    options = {}
    if settings.structured_method == "json_schema":
        # The pinned ChatOpenAI silently substitutes tool calling for these names.
        if model.model_name == "gpt-4" or model.model_name.startswith(("gpt-3", "gpt-4-")):
            raise HTTPException(502, "当前模型不支持所配置的 JSON Schema 模式")
        options["strict"] = settings.structured_strict
    messages = [SystemMessage(content=AFTER_SALES_SYSTEM.format()),
                HumanMessage(content=description)]
    try:
        structured = model.with_structured_output(
            AfterSales.model_json_schema(), method=settings.structured_method,
            include_raw=True, **options,
        )
        result = await structured.ainvoke(messages)
    except Exception:
        raise HTTPException(502, "上游模型无法完成售后提取") from None

    raw = result["raw"]
    if raw.response_metadata.get("finish_reason") != "stop":
        raise HTTPException(502, "上游未完整结束售后提取")
    if raw.additional_kwargs.get("refusal") or result["parsing_error"] is not None:
        raise HTTPException(502, "上游未返回符合要求的售后 JSON")
    try:
        # LangChain can repair incomplete JSON. Validate the original text as received.
        return AfterSales.model_validate_json(raw.content)
    except ValidationError:
        raise HTTPException(502, "上游售后 JSON 未通过校验") from None


@router.post("/after-sales/extract")
async def extract_after_sales(body: ExtractionInput, request: Request) -> AfterSales:
    return await extract(body.description, request.app.state.model, request.app.state.settings)
