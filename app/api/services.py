import json
from collections.abc import AsyncGenerator
from uuid import uuid4

from langchain_core.messages import HumanMessage

from app.api.schemas import AgentRequest, AgentResponse, UsageSummary
from app.graph.workflow import workflow_app
from app.telemetry.cost import CostTrackingCallbackHandler, CostTracker
from app.telemetry.tracer import tracer
from app.utils.context import Context


def _prepare_agent_inputs(request: AgentRequest, tracker: CostTracker):
    thread_id = request.thread_id or str(uuid4())

    # The callback handler accumulates cost for every LLM call inside this
    # graph execution (router + agent). LangGraph propagates `config` into
    # every node, so nothing else needs to change in the graph itself.
    config = {
        "configurable": {
            "thread_id": thread_id,
            # Exposed to nodes so non-callback capture points can share the
            # same per-execution tracker.
            "cost_tracker": tracker,
        },
        "callbacks": [CostTrackingCallbackHandler(tracker)],
    }

    context = Context(
        user_id=request.user_id,
    )

    inputs = {
        "input": request.query,
        "messages": [HumanMessage(content=request.query)],
    }

    return thread_id, config, context, inputs


def _record_usage_on_span(span, tracker: CostTracker) -> dict:
    """Attach cumulative execution-level usage/cost attributes to a span."""
    for attribute, value in tracker.span_attributes().items():
        span.set_attribute(attribute, value)

    return tracker.to_payload()


def _extract_model_from_message(message) -> str:
    metadata = getattr(message, "response_metadata", None) or {}
    return str(
        metadata.get("model_name")
        or metadata.get("model")
        or getattr(message, "model", "unknown")
    )


def _record_event_usage(tracker: CostTracker, event: dict) -> None:
    """
    Record usage from an astream_events `on_chat_model_end` event.

    Both router and agent events are captured; the tracker deduplicates by
    run id, so calls already recorded through config callbacks are ignored.
    """
    output = event.get("data", {}).get("output")

    usage = getattr(output, "usage_metadata", None) or {}

    input_tokens = usage.get("input_tokens", 0) or 0
    output_tokens = usage.get("output_tokens", 0) or 0

    if not (input_tokens or output_tokens):
        return

    tracker.record(
        _extract_model_from_message(output),
        int(input_tokens),
        int(output_tokens),
        run_id=str(event.get("run_id")) if event.get("run_id") else None,
    )


def _content_to_text(content) -> str:
    """
    LangChain message content can sometimes be a string,
    sometimes a list of content blocks depending on provider/model.
    """
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for part in content:
            if isinstance(part, str):
                parts.append(part)

            elif isinstance(part, dict):
                parts.append(part.get("text", ""))

        return "".join(parts)

    return str(content)


async def stream_agent_tokens(request: AgentRequest) -> AsyncGenerator[str]:
    """
    Streaming endpoint.
    Streams tokens back as newline-delimited JSON.

    An http.request span wraps the entire stream. LLM usage for every model
    call in the execution (router + agent) is accumulated by the cost tracker
    attached via config callbacks, and the cumulative totals are recorded on
    the span and returned in the final "done" payload.
    """
    tracker = CostTracker()
    thread_id, config, context, inputs = _prepare_agent_inputs(
        request, tracker)

    with tracer.start_as_current_span("http.request") as http_span:
        http_span.set_attribute("http.method", "POST")
        http_span.set_attribute("http.route", "/agent/stream")
        http_span.set_attribute("agent.thread_id", thread_id)
        http_span.set_attribute(
            "agent.user_id", request.user_id or "anonymous")

        token_count = 0

        async for event in workflow_app.astream_events(
            inputs,
            config=config,
            context=context,
            version="v2",
        ):
            kind = event["event"]

            if kind == "on_chat_model_stream":
                node_name = event.get("metadata", {}).get("langgraph_node", "")

                # Skip structured JSON tokens produced by the router.
                if node_name == "router":
                    continue

                content = event["data"]["chunk"].content

                if content:
                    token_count += 1
                    payload = {
                        "type": "token",
                        "content": _content_to_text(content),
                    }

                    yield json.dumps(payload) + "\n"

            elif kind == "on_chat_model_end":
                # Every chat-model call in this execution (router and agent)
                # carries usage_metadata here. Capturing from the event
                # stream works even when config callbacks fail to propagate;
                # duplicate captures are dropped by run id in the tracker.
                _record_event_usage(tracker, event)

        http_span.set_attribute("agent.stream_chunks_sent", token_count)

        usage_payload = _record_usage_on_span(http_span, tracker)

    done_payload = {
        "type": "done",
        "thread_id": thread_id,
        "usage": usage_payload,
    }

    yield json.dumps(done_payload) + "\n"
