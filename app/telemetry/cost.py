"""
Cumulative cost tracking for a single LangGraph execution.

The tracker aggregates token usage and estimated cost across every LLM call
that happens inside one graph run (router classification + main agent answer),
instead of reporting cost per individual LLM call.

Wiring:
    tracker = CostTracker()
    handler = CostTrackingCallbackHandler(tracker)

    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [handler],
    }
    await workflow_app.ainvoke(inputs, config=config)

LangGraph propagates `config` (including callbacks) into every node, so both
the router chain and the agent's chat model emit `on_chat_model_end` events
that land in the same tracker. At the end of the run, call
`tracker.span_attributes()` to annotate the top-level execution span and
`tracker.to_payload()` to include the summary in API responses.
"""

from dataclasses import dataclass, field

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import ChatGeneration, LLMResult

# USD price per token, keyed by model id as reported by the provider.
# A None entry means "price not confirmed" — the model's tokens are still
# counted, its cost is treated as 0, and the run is flagged incomplete via
# `tracker.unpriced_models` so totals are never silently underestimated.
MODEL_PRICES_PER_TOKEN: dict[str, dict[str, float] | None] = {
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {
        "input": 0.10 / 1_000_000,
        "output": 0.30 / 1_000_000,
    },
    "zai-org/GLM-5.3-Flash": {
        "input": 0.15 / 1_000_000,
        "output": 0.50 / 1_000_000,
    },
    "Qwen/Qwen3-Embedding-8B": {
        "input": 0.01 / 1_000_000,
    },
}


@dataclass
class ModelUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    cost_usd: float = 0.0
    priced: bool = False


def _resolve_model(model: str) -> tuple[str, dict[str, float] | None]:
    """
    Map a reported model id to its canonical priced table entry.

    Providers sometimes report a bare or suffixed model id (e.g. without the
    org prefix, or with a dated suffix); fall back to matching on the final
    segment so usage from variants merges into one priced entry.
    """
    if model in MODEL_PRICES_PER_TOKEN:
        return model, MODEL_PRICES_PER_TOKEN[model]

    segments = model.split("/")
    suffixes = ("-2507",)

    base = segments[-1]
    for suffix in suffixes:
        if base.endswith(suffix):
            base = base[: -len(suffix)]

    for known in MODEL_PRICES_PER_TOKEN:
        known_base = known.split("/")[-1]
        for suffix in suffixes:
            if known_base.endswith(suffix):
                known_base = known_base[: -len(suffix)]

        if known_base == base:
            return known, MODEL_PRICES_PER_TOKEN[known]

    return model, None


@dataclass
class CostTracker:
    """Accumulates usage and cost for one graph execution."""

    models: dict[str, ModelUsage] = field(default_factory=dict)
    seen_runs: set[str] = field(default_factory=set)

    def record(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        run_id: str | None = None,
    ) -> None:
        """
        Accumulate one LLM call.

        `run_id` deduplicates capture: the same model call can be observed
        both through config callbacks and through astream_events, so recording
        it twice would double-count cost. Callers without a run id (fallback
        paths) pass None and are always recorded.
        """
        if run_id is not None:
            if run_id in self.seen_runs:
                return
            self.seen_runs.add(run_id)

        model, prices = _resolve_model(model or "unknown")

        cost = 0.0
        priced = prices is not None
        if prices is not None:
            # Embedding entries may only define an input price; missing keys
            # price that direction at zero.
            cost = (
                input_tokens * prices.get("input", 0.0)
                + output_tokens * prices.get("output", 0.0)
            )

        usage = self.models.setdefault(
            model, ModelUsage(priced=priced)
        )
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens
        usage.calls += 1
        usage.cost_usd += cost

    @property
    def unpriced_models(self) -> list[str]:
        return [model for model, usage in self.models.items() if not usage.priced]

    @property
    def total_input_tokens(self) -> int:
        return sum(usage.input_tokens for usage in self.models.values())

    @property
    def total_output_tokens(self) -> int:
        return sum(usage.output_tokens for usage in self.models.values())

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        return sum(usage.cost_usd for usage in self.models.values())

    @property
    def total_calls(self) -> int:
        return sum(usage.calls for usage in self.models.values())

    def span_attributes(self) -> dict[str, object]:
        """Cumulative attributes for the top-level execution span."""
        attributes: dict[str, object] = {
            "agent.usage.input_tokens": self.total_input_tokens,
            "agent.usage.output_tokens": self.total_output_tokens,
            "agent.usage.total_tokens": self.total_tokens,
            "agent.usage.llm_calls": self.total_calls,
            "agent.cost.total_usd": round(self.total_cost_usd, 8),
            "agent.cost.pricing_complete": not self.unpriced_models,
        }

        # Normalised model names keep the span attribute keys valid OTel keys.
        for model, usage in self.models.items():
            key = model.replace("/", ".").replace(" ", "_")
            attributes[f"agent.cost.model.{key}.input_tokens"] = usage.input_tokens
            attributes[f"agent.cost.model.{key}.output_tokens"] = usage.output_tokens
            attributes[f"agent.cost.model.{key}.usd"] = round(
                usage.cost_usd, 8)

        if self.unpriced_models:
            attributes["agent.cost.unpriced_models"] = ",".join(
                self.unpriced_models
            )

        return attributes

    def to_payload(self) -> dict[str, object]:
        """Serialisable summary for API responses."""
        return {
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "llm_calls": self.total_calls,
            "cost_usd": round(self.total_cost_usd, 8),
            "pricing_complete": not self.unpriced_models,
            "models": {
                model: {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "calls": usage.calls,
                    "cost_usd": round(usage.cost_usd, 8),
                    "priced": usage.priced,
                }
                for model, usage in self.models.items()
            },
        }


def _extract_model_name(response: LLMResult) -> str:
    """Best-effort model id resolution from an LLMResult."""
    llm_output = response.llm_output or {}

    if isinstance(llm_output, dict):
        model = llm_output.get("model_name") or llm_output.get("model")
        if model:
            return str(model)

    try:
        generation = response.generations[0][0]
        message = getattr(generation, "message", None)
        metadata = getattr(message, "response_metadata", None) or {}
        model = metadata.get("model_name") or metadata.get("model")
        if model:
            return str(model)
    except (IndexError, AttributeError):
        pass

    return "unknown"


class CostTrackingCallbackHandler(BaseCallbackHandler):
    """
    Feeds every LLM call inside one graph execution into a CostTracker.

    Attach it to the graph config under `callbacks`; LangGraph propagates the
    config into all nodes, so router and agent calls are both captured exactly
    once per execution.
    """

    def __init__(self, tracker: CostTracker) -> None:
        self.tracker = tracker

    def on_chat_model_end(
        self, response: LLMResult, *, run_id=None, **kwargs
    ) -> None:
        """Chat models (router, agent): usage_metadata on the final message."""
        model = _extract_model_name(response)

        try:
            generation = response.generations[0][0]
        except IndexError:
            return

        if not isinstance(generation, ChatGeneration):
            return

        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None) or {}

        input_tokens = usage.get("input_tokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or 0

        if input_tokens or output_tokens:
            self.tracker.record(
                model,
                int(input_tokens),
                int(output_tokens),
                run_id=str(run_id) if run_id is not None else None,
            )

    def on_llm_end(
        self, response: LLMResult, *, run_id=None, **kwargs
    ) -> None:
        """
        Embedding-style calls report usage through llm_output.token_usage.
        The Milvus vector store does not route embeddings through callbacks
        today, so this path only fires if that changes; it is harmless
        otherwise.
        """
        llm_output = response.llm_output or {}
        if not isinstance(llm_output, dict):
            return

        token_usage = llm_output.get("token_usage") or llm_output.get("usage")
        if not isinstance(token_usage, dict):
            return

        model = str(
            llm_output.get("model_name")
            or llm_output.get("model")
            or "unknown"
        )
        input_tokens = token_usage.get("prompt_tokens", 0) or 0

        if input_tokens:
            self.tracker.record(
                model,
                int(input_tokens),
                0,
                run_id=str(run_id) if run_id is not None else None,
            )
