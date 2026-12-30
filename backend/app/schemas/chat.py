"""Genie chat request and response schemas."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    conversation_id: UUID | None = None
    message: str = Field(min_length=1, max_length=4000)


class ChatToolCall(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: dict[str, Any]


class ChatResponse(BaseModel):
    conversation_id: UUID
    message: str
    tool_calls: list[ChatToolCall]
    cart: dict[str, Any] | None = None
    order: dict[str, Any] | None = None
