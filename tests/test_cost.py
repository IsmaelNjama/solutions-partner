import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.telemetry.cost import (
    MODEL_PRICES_PER_TOKEN,
    CostTrackingCallbackHandler,
    CostTracker,
)


def chat_result(model: str, input_tokens: int, output_tokens: int) -> LLMResult:
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        response_metadata={"model_name": model},
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def embedding_result(model: str, input_tokens: int) -> LLMResult:
    return LLMResult(
        generations=[[]],
        llm_output={
            "model_name": model,
            "token_usage": {"prompt_tokens": input_tokens},
        },
    )


def test_cumulative_cost_across_router_and_agent_calls():
    tracker = CostTracker()
    handler = CostTrackingCallbackHandler(tracker)

    agent_model = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    router_model = "zai-org/GLM-5.3-Flash"

    handler.on_chat_model_end(chat_result(router_model, 40, 8))
    handler.on_chat_model_end(chat_result(agent_model, 1200, 340))

    prices = MODEL_PRICES_PER_TOKEN[agent_model]
    router_prices = MODEL_PRICES_PER_TOKEN[router_model]
    expected_agent_cost = 1200 * prices["input"] + 340 * prices["output"]
    expected_router_cost = 40 * router_prices["input"] + 8 * router_prices["output"]
    expected_total_cost = expected_agent_cost + expected_router_cost

    assert tracker.total_input_tokens == 1240
    assert tracker.total_output_tokens == 348
    assert tracker.total_tokens == 1588
    assert tracker.total_calls == 2
    assert tracker.total_cost_usd == pytest.approx(expected_total_cost)

    attributes = tracker.span_attributes()
    assert attributes["agent.usage.total_tokens"] == 1588
    assert attributes["agent.cost.total_usd"] == pytest.approx(expected_total_cost)
    assert attributes["agent.cost.pricing_complete"] is True

    payload = tracker.to_payload()
    assert payload["models"][agent_model]["cost_usd"] == pytest.approx(
        expected_agent_cost
    )
    assert payload["models"][router_model]["cost_usd"] == pytest.approx(
        expected_router_cost
    )
    assert payload["models"][router_model]["priced"] is True


def test_unpriced_model_does_not_inflate_cost():
    tracker = CostTracker()
    tracker.record("some/unknown-model", 1000, 1000)

    assert tracker.unpriced_models == ["some/unknown-model"]
    assert tracker.total_cost_usd == 0.0


def test_model_name_variants_resolve_to_same_pricing():
    tracker = CostTracker()
    tracker.record("Qwen/Qwen3-30B-A3B-Instruct-2507", 100, 100)
    tracker.record("Qwen3-30B-A3B-Instruct", 100, 100)

    prices = MODEL_PRICES_PER_TOKEN["Qwen/Qwen3-30B-A3B-Instruct-2507"]
    expected = 2 * (100 * prices["input"] + 100 * prices["output"])

    assert len(tracker.models) == 1
    assert tracker.total_cost_usd == pytest.approx(expected)


def test_embedding_usage_path_records_input_tokens_only():
    tracker = CostTracker()
    handler = CostTrackingCallbackHandler(tracker)

    handler.on_llm_end(embedding_result("Qwen/Qwen3-Embedding-8B", 150))

    embedding_prices = MODEL_PRICES_PER_TOKEN["Qwen/Qwen3-Embedding-8B"]

    assert tracker.total_input_tokens == 150
    assert tracker.total_output_tokens == 0
    assert tracker.total_cost_usd == pytest.approx(
        150 * embedding_prices.get("input", 0.0)
    )
    assert tracker.unpriced_models == []


def test_run_id_dedup_prevents_double_counting():
    tracker = CostTracker()
    handler = CostTrackingCallbackHandler(tracker)

    response = chat_result(
        "Qwen/Qwen3-30B-A3B-Instruct-2507", 500, 100
    )

    # The same call observed once through config callbacks and once through
    # astream_events carries the same run id and must only be counted once.
    handler.on_chat_model_end(response, run_id="call-1")
    tracker.record(
        "Qwen/Qwen3-30B-A3B-Instruct-2507",
        500,
        100,
        run_id="call-1",
    )

    assert tracker.total_calls == 1
    assert tracker.total_input_tokens == 500
    assert tracker.total_output_tokens == 100


def test_handler_accepts_run_id_kwarg():
    tracker = CostTracker()
    handler = CostTrackingCallbackHandler(tracker)

    handler.on_chat_model_end(
        chat_result("zai-org/GLM-5.3-Flash", 30, 5), run_id="call-2"
    )

    assert tracker.total_calls == 1
    assert tracker.seen_runs == {"call-2"}


def test_chat_result_without_usage_is_ignored():
    tracker = CostTracker()
    handler = CostTrackingCallbackHandler(tracker)

    message = AIMessage(content="no usage here")
    result = LLMResult(generations=[[ChatGeneration(message=message)]])

    handler.on_chat_model_end(result)

    assert tracker.total_calls == 0
