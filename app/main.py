from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.telemetry.tracer import setup_telemetry


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise the OpenTelemetry provider before the first request is served.
    # Doing it here (rather than at module level) keeps startup order explicit
    # and plays well with FastAPI's dependency injection.
    setup_telemetry()
    yield
    # No teardown required — BatchSpanProcessor flushes on its own schedule.


app = FastAPI(
    title="Solutions Partner Agent API",
    description="FastAPI endpoint for querying the LangGraph agent.",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(router)


@app.get("/health")
async def health():
    return Response(content="OK", status_code=200, media_type="text/plain")
