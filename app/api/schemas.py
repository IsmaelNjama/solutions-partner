from pydantic import BaseModel, Field


class UsageSummary(BaseModel):
    """Cumulative usage/cost for one graph execution."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    cost_usd: float = 0.0
    pricing_complete: bool = True
    models: dict[str, dict] = Field(default_factory=dict)


class AgentRequest(BaseModel):
    query: str = Field(
        ..., min_length=1, max_length=9000, description="The user's question or prompt"
    )
    user_id: str = Field(default="anonymous")
    thread_id: str | None = Field(
        default=None,
        description="Optional conversation/thread id. If omitted, a new thread is created.",
    )


class AgentResponse(BaseModel):
    thread_id: str
    response: str
    usage: UsageSummary = Field(default_factory=UsageSummary)
