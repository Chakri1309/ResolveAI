from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

PromptVersion = Literal["v1", "v2"]
ReviewerName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=80)]


class Citation(BaseModel):
    index: int
    source: str
    page: int
    chunk_index: int
    score: float
    snippet: str


class RetrievedContext(BaseModel):
    index: int
    source: str
    page: int
    chunk_index: int
    score: float
    text: str
    doc_id: str

    def citation(self) -> Citation:
        clean = " ".join(self.text.split())
        snippet = clean[:220] + ("..." if len(clean) > 220 else "")
        return Citation(
            index=self.index,
            source=self.source,
            page=self.page,
            chunk_index=self.chunk_index,
            score=round(self.score, 4),
            snippet=snippet,
        )


class DocumentInfo(BaseModel):
    id: str
    filename: str
    title: str
    file_type: str
    pages: int
    chunks: int
    size_bytes: int
    uploaded_at: str


class AskRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=2000)]
    prompt_version: PromptVersion | None = None


class AnswerResponse(BaseModel):
    answer: str
    refused: bool
    citations: list[Citation] = Field(default_factory=list)
    provider: str
    prompt_version: str
    latency_ms: int
    fallback_used: bool = False


class ChatRequest(AskRequest):
    pass


class ToolCallInfo(BaseModel):
    tool: str
    arguments: dict[str, Any]
    result: Any


class DraftTicket(BaseModel):
    id: str
    subject: str
    description: str
    order_id: str | None = None
    priority: Literal["low", "medium", "high"]
    customer_email: str | None = None
    status: Literal["pending_approval", "approved", "rejected"]
    created_at: str
    reviewed_at: str | None = None
    reviewed_by: str | None = None
    rejection_reason: str | None = None
    ticket_id: str | None = None


class AgentResponse(AnswerResponse):
    draft: DraftTicket | None = None
    tool_calls: list[ToolCallInfo] = Field(default_factory=list)


class DraftCreate(BaseModel):
    subject: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=140)]
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=5, max_length=4000)]
    order_id: Annotated[str, StringConstraints(strip_whitespace=True, max_length=32)] | None = None
    priority: Literal["low", "medium", "high"] = "medium"
    customer_email: Annotated[str, StringConstraints(strip_whitespace=True, max_length=254)] | None = None


class ApprovalRequest(BaseModel):
    reviewer: ReviewerName


class RejectRequest(BaseModel):
    reviewer: ReviewerName
    reason: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] | None = None


class Ticket(BaseModel):
    id: str
    draft_id: str
    subject: str
    description: str
    order_id: str | None = None
    priority: Literal["low", "medium", "high"]
    customer_email: str | None = None
    status: Literal["open", "closed"]
    created_at: str
    approved_by: str


class Order(BaseModel):
    order_id: str
    customer_name: str
    customer_email: str
    item: str
    quantity: int
    status: str
    payment_status: str
    amount_inr: int
    ordered_at: str
    expected_delivery: str | None = None
    delivered_at: str | None = None
    carrier: str | None = None
    tracking_number: str | None = None
