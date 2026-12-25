import json
from collections.abc import AsyncGenerator
from uuid import uuid4

from langchain_core.messages import HumanMessage

from app.api.schemas import AgentRequest, AgentResponse
from app.graph.workflow import workflow_app
from app.telemetry.tracer import tracer
from app.utils.context import Context


def _prepare_agent_inputs(request: AgentRequest):
    thread_id = request.thread_id or str(uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    context = Context(
        user_id=request.user_id,
    )

    inputs = {
        "input": request.query,
        "messages": [HumanMessage(content=request.query)],
    }

    return thread_id, config, context, inputs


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


async def run_agent_once(request: AgentRequest) -> AgentResponse:
    """
    Non-streaming endpoint.
    Returns the full final answer, wrapped in an http.request trace.
    """
    thread_id, config, context, inputs = _prepare_agent_inputs(request)

    # Top-level span mirrors the reference snippet's http.request span.
    # Child spans (router, retrieval, llm.call) are created inside the
    # workflow nodes and automatically nest under this one.
    with tracer.start_as_current_span("http.request") as http_span:
        http_span.set_attribute("http.method", "POST")
        http_span.set_attribute("http.route", "/agent")
        http_span.set_attribute("agent.thread_id", thread_id)
        http_span.set_attribute(
            "agent.user_id", request.user_id or "anonymous")

        result = await workflow_app.ainvoke(
            inputs,
            config=config,
            context=context,
        )

        final_message = result["messages"][-1]
        response_text = _content_to_text(final_message.content)

        # Record the final response length so you can spot unexpectedly short
        # or truncated answers without storing raw content.
        http_span.set_attribute("agent.response_length", len(response_text))

    return AgentResponse(
        thread_id=thread_id,
        response=response_text,
    )


async def stream_agent_tokens(request: AgentRequest) -> AsyncGenerator[str]:
    """
    Streaming endpoint.
    Streams tokens back as newline-delimited JSON.

    An http.request span wraps the entire stream. When the main agent LLM
    finishes, the on_chat_model_end event carries token-usage metadata which
    we record on a nested llm.usage span, mirroring the reference snippet's
    llm.call span attributes.
    """
    thread_id, config, context, inputs = _prepare_agent_inputs(request)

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
                # LangChain populates usage_metadata on the agent model's
                # final response. We skip the router (max_tokens=20) to avoid
                # double-counting and noise.
                node_name = event.get("metadata", {}).get("langgraph_node", "")

                if node_name == "router":
                    continue

                usage = event.get("data", {}).get("output", {})

                # usage_metadata lives on the AIMessage returned by the model.
                if hasattr(usage, "usage_metadata") and usage.usage_metadata:
                    meta = usage.usage_metadata
                    prompt_tokens = meta.get("input_tokens", 0)
                    completion_tokens = meta.get("output_tokens", 0)
                    total_tokens = meta.get("total_tokens", 0)

                    # Nebius Qwen3-30B-A3B-Instruct-2507 pricing
                    INPUT_PRICE_PER_TOKEN = 0.10 / 1_000_000
                    OUTPUT_PRICE_PER_TOKEN = 0.30 / 1_000_000

                    estimated_cost = (
                        prompt_tokens * INPUT_PRICE_PER_TOKEN
                        + completion_tokens * OUTPUT_PRICE_PER_TOKEN
                    )

                    with tracer.start_as_current_span("llm.usage") as llm_span:
                        llm_span.set_attribute("llm.provider", "nebius")
                        llm_span.set_attribute(
                            "llm.model", "Qwen/Qwen3-30B-A3B-Instruct-2507"
                        )
                        llm_span.set_attribute(
                            "llm.usage.prompt_tokens", prompt_tokens
                        )
                        llm_span.set_attribute(
                            "llm.usage.completion_tokens", completion_tokens
                        )
                        llm_span.set_attribute(
                            "llm.usage.total_tokens", total_tokens
                        )
                        llm_span.set_attribute(
                            "llm.cost_estimated_usd", estimated_cost
                        )

        http_span.set_attribute("agent.stream_chunks_sent", token_count)

    done_payload = {
        "type": "done",
        "thread_id": thread_id,
    }

    yield json.dumps(done_payload) + "\n"
