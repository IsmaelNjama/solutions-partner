from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from app.agent.agent import build_agent
from app.router.router import router_chain
from app.schemas.schemas import Route
from app.services.rag_service import retrieve_tech_info
from app.services.search_service import perform_web_search
from app.telemetry.tracer import tracer

from app.services.rag_service import get_results_with_scores


class State(TypedDict):
    input: str
    messages: Annotated[list, add_messages]
    query_type: str
    output: str


# Router node


def make_router_node(chain):
    """Return a LangGraph node that classifies the user query."""

    def router_node(state: State, config: RunnableConfig) -> dict:
        messages = state.get("messages", [])
        user_input = state.get("input") or (
            messages[-1].content if messages else "")
        history = "\n".join(msg.content for msg in messages[:-1])

        # Span mirrors the reference snippet's retrieval phase: it isolates
        # classification so routing errors are visible independently of LLM issues.
        with tracer.start_as_current_span("router") as router_span:
            router_span.set_attribute("router.model", "zai-org/GLM-5.3-Flash")
            router_span.set_attribute("router.input_length", len(user_input))

            # `config` carries the request's cost-tracking callbacks; passing
            # it through makes the router LLM call land in the same tracker
            # as the agent call for this execution.
            result: Route = chain.invoke(
                {
                    "input": user_input,
                    "history": history,
                },
                config=config,
            )

            router_span.set_attribute("router.query_type", result.query_type)

        print(f"[Router] query_type={result.query_type!r}")

        return {"query_type": result.query_type}

    return router_node


def route_after_router(state: State) -> str:
    """Conditional edge: fan out based on the router's decision."""
    query_type = state.get("query_type", "out_of_scope")
    print(f"[Router edge] routing to → {query_type!r}")

    if query_type == "query_docs":
        return "retrieve"
    if query_type == "web_search":
        return "web_search"
    return "agent"


# Retrieval nodes  (plain async — no ToolNode, no AIMessage dependency)


async def retrieve_node(state: State) -> dict:
    """
    The rag.retrieval span records how many documents came back, which is
    the primary diagnostic signal when answers are incomplete or hallucinated.
    """
    messages = state.get("messages", [])
    user_input = state.get("input") or (
        messages[-1].content if messages else "")

    print(f"[retrieve_node] querying docs for: {user_input!r}")

    with tracer.start_as_current_span("rag.retrieval") as retrieval_span:
        retrieval_span.set_attribute("rag.query_length", len(user_input))
        retrieval_span.set_attribute("rag.collection", "rag_search")
        retrieval_span.set_attribute("rag.top_k", 3)

        result = await retrieve_tech_info(user_input)

        results_with_scores = await get_results_with_scores(user_input)

        for idx, (doc, score) in enumerate(results_with_scores):
            print(
                f"[Result #{idx + 1}] Similarity Score (Distance): {score:.4f}")
            print(f"Source File: {doc.metadata.get('source')}")
            print(f"Pages: {doc.metadata.get('pages')}")
            print(f"Headings: {doc.metadata.get('headings')}")
            print(f"Content Preview:\n{doc.page_content[:600]}\n")
            print("="*80)

        # Rough document count: each document is separated by a double newline.
        # An empty result returns a single "no results" string with no separator.
        doc_count = result.count(
            "\n\n") + 1 if result and "\n\n" in result else (0 if "No relevant" in result else 1)
        retrieval_span.set_attribute("rag.documents_returned", doc_count)

    return {
        "messages": [ToolMessage(content=result, tool_call_id="retrieve_tech_info")]
    }


async def web_search_node(state: State) -> dict:
    """
    Run a Tavily web search.

    The web.search span records the result count so thin or missing results
    can be spotted without reading raw content.
    """
    messages = state.get("messages", [])
    user_input = state.get("input") or (
        messages[-1].content if messages else "")

    print(f"[web_search_node] searching web for: {user_input!r}")

    with tracer.start_as_current_span("web.search") as search_span:
        search_span.set_attribute("web.search.provider", "tavily")
        search_span.set_attribute("web.search.query_length", len(user_input))

        result = await perform_web_search(user_input)

        # Each Tavily result is separated by a double newline in the formatted output.
        result_count = result.count(
            "\n\n") + 1 if result and "\n\n" in result else (0 if "No search results" in result else 1)
        search_span.set_attribute("web.search.results_returned", result_count)

    return {"messages": [ToolMessage(content=result, tool_call_id="web_search")]}


# Build the graph

agent = build_agent(checkpointer=None)

workflow = StateGraph(State)

workflow.add_node("router", make_router_node(router_chain))
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("agent", agent)

workflow.set_entry_point("router")

workflow.add_conditional_edges(
    "router",
    route_after_router,
    {
        "retrieve": "retrieve",
        "web_search": "web_search",
        "agent": "agent",
    },
)

# Both retrieval paths converge on the agent for final synthesis.
workflow.add_edge("retrieve", "agent")
workflow.add_edge("web_search", "agent")
workflow.add_edge("agent", END)

workflow_app = workflow.compile(checkpointer=InMemorySaver())
