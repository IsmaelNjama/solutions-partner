"""
Telemetry bootstrap for solutions-partner.

Call `setup_telemetry()` once at application startup (in main.py).
After that, import `tracer` wherever you need to create spans.

Exporter selection is controlled by the OTEL_EXPORTER environment variable:
  - "otlp"    — sends traces to an OTLP/gRPC collector (e.g. Jaeger, Grafana Tempo).
                 Set OTEL_EXPORTER_OTLP_ENDPOINT to your collector's gRPC address.
                 Defaults to http://localhost:4317 if unset.
  - anything else (or unset) — prints spans to stdout for local development.

Example .env additions:
  OTEL_EXPORTER=otlp
  OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
  OTEL_SERVICE_NAME=solutions-partner      # optional override
"""

import os

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

import logging
logger = logging.getLogger(__name__)

# Correct usage
logger.info(
    "OTLP endpoint: %s", os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
)


def setup_telemetry() -> None:
    """
    Configure the global OpenTelemetry TracerProvider.

    Safe to call multiple times — subsequent calls are no-ops because
    the global provider is set only once.
    """
    # Guard: if the global provider is already a real TracerProvider, skip.
    if isinstance(trace.get_tracer_provider(), TracerProvider):
        return

    service_name = os.getenv("OTEL_SERVICE_NAME", "solutions-partner")

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    exporter_type = os.getenv("OTEL_EXPORTER", "console").lower()

    if exporter_type == "otlp":
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT",
                             "http://localhost:4317")
        exporter = OTLPSpanExporter(endpoint=endpoint, insecure=True)
    else:
        # Default: pretty-print spans to stdout so local dev needs zero infra.
        exporter = ConsoleSpanExporter()

    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)


# A module-level tracer instance imported by all instrumented files.
# This is intentionally created at import time; setup_telemetry() must be
# called before any requests are served so that the provider is wired up.
tracer = trace.get_tracer("solutions-partner")
