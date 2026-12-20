"""Per-stage timing and OpenTelemetry spans for the request path.

`stage(name)` times one step of a request. Each request collects its stage durations in a
context variable, which the middleware turns into a `Server-Timing` header, so the header works
with no exporter configured. When an exporter is configured, each stage is also a span under
a root span opened per request.

Outside a request (for example when the evaluation runner calls `search`) `stage` does nothing.
"""

import time
from collections.abc import Awaitable, Callable, Iterator, MutableMapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

from rag_eval_lab.settings import Settings

SERVICE_NAME = "rag-eval-lab"

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

# Durations in ms of the stages run so far by the current request, in execution order.
_timings: ContextVar[list[tuple[str, float]] | None] = ContextVar("rag_stage_timings", default=None)
_provider: TracerProvider | None = None
_tracer: trace.Tracer | None = None


def install(provider: TracerProvider | None) -> None:
    """Make `provider` the source of spans, or turn spans off with `None`.

    The provider is kept private to this module rather than registered globally, so it can be
    replaced and flushed without touching the process-wide OpenTelemetry state.
    """
    global _provider, _tracer
    previous = _provider
    _provider = provider
    _tracer = provider.get_tracer(SERVICE_NAME) if provider is not None else None
    if previous is not None and previous is not provider:
        previous.shutdown()


def setup_tracing(settings: Settings) -> None:
    """Configure span export from `settings.tracing`; `none` exports nothing."""
    if settings.tracing == "none":
        install(None)
        return
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE_NAME}))
    if settings.tracing == "console":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    else:
        # Imported here: the HTTP client stack is only needed when exporting over OTLP.
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        endpoint = settings.otlp_endpoint
        exporter = OTLPSpanExporter(
            endpoint=f"{endpoint.rstrip('/')}/v1/traces" if endpoint else None
        )
        provider.add_span_processor(BatchSpanProcessor(exporter))
    install(provider)


def shutdown_tracing() -> None:
    """Flush pending spans and stop exporting."""
    install(None)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Time the enclosed block as the request stage `name`.

    The duration is recorded for the current request, if any, and a span is opened when an
    exporter is configured. Safe to call anywhere: with neither, it only yields.
    """
    timings = _timings.get()
    tracer = _tracer
    if timings is None and tracer is None:
        yield
        return
    start = time.perf_counter()
    try:
        if tracer is None:
            yield
        else:
            with tracer.start_as_current_span(name):
                yield
    finally:
        if timings is not None:
            timings.append((name, (time.perf_counter() - start) * 1000))


def server_timing(timings: list[tuple[str, float]]) -> str:
    """Format stage durations as a `Server-Timing` header value."""
    return ", ".join(f"{name};dur={dur:.2f}" for name, dur in timings)


class TracingMiddleware:
    """ASGI middleware: one root span per HTTP request and a `Server-Timing` header.

    Written by hand rather than with the OpenTelemetry ASGI instrumentation, which would add a
    dependency for what is a few lines here.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        timings: list[tuple[str, float]] = []
        token = _timings.set(timings)

        async def send_with_timing(message: Message) -> None:
            if message["type"] == "http.response.start" and timings:
                headers = list(message.get("headers", []))
                headers.append((b"server-timing", server_timing(timings).encode("latin-1")))
                message["headers"] = headers
            await send(message)

        try:
            tracer = _tracer
            if tracer is None:
                await self.app(scope, receive, send_with_timing)
            else:
                with tracer.start_as_current_span(f"{scope['method']} {scope['path']}"):
                    await self.app(scope, receive, send_with_timing)
        finally:
            _timings.reset(token)
