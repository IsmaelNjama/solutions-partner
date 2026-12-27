# app/api/routes.py

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.api.schemas import AgentRequest, AgentResponse
from app.api.services import stream_agent_tokens

router = APIRouter(prefix="/agent", tags=["agent"])


@router.post("/stream")
async def agent_stream_endpoint(request: AgentRequest):
    """
    Streaming agent endpoint.

    Streams newline-delimited JSON:

    {"type": "token", "content": "Once"}
    {"type": "token", "content": " upon"}
    {"type": "token", "content": " a"}
    ...
    {"type": "done", "thread_id": "..."}
    """
    return StreamingResponse(
        stream_agent_tokens(request),
        media_type="application/x-ndjson",
    )
