"""Request/response schemas for the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    # Upper bound is enforced in the route using settings, so it stays configurable
    question: str = Field(min_length=1)
    # The server is stateless: the client sends recent turns with each question.
    history: list[HistoryMessage] = Field(default_factory=list, max_length=50)

    @field_validator("question")
    @classmethod
    def strip_question(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question must not be blank")
        return v

    @field_validator("history")
    @classmethod
    def must_alternate(cls, v: list[HistoryMessage]) -> list[HistoryMessage]:
        for prev, cur in zip(v, v[1:]):
            if prev.role == cur.role:
                raise ValueError("history must alternate between user and assistant")
        return v


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    pages: int


class UploadResult(BaseModel):
    document: DocumentInfo
    already_indexed: bool
