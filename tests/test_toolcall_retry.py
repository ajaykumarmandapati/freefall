"""A turn whose reply the server's tool-call parser rejected is planned once more (public #1060).

Ollama runs its Qwen tool-call parser over every reply, with or without tools.
When the model starts tool-call XML it cannot finish, the stream ends with an
`error` event ("XML syntax error on line 3: unexpected EOF") instead of text.
"""

import asyncio

import httpx

from freefall.act.executor import Executor
from freefall.act.quartz import DryRunBackend
from freefall.brain import Brain, BrainConfig
from freefall.brain.loop import TOOLCALL_RETRY_FEEDBACK
from freefall.capture.ring import FrameRing
from freefall.clock import SessionClock
from freefall.decide.fake import FakeDecider
from freefall.providers import _http
from freefall.providers.base import Message, ProviderError
from freefall.providers.fake import FakeProvider
from freefall.providers.openai_compatible import OpenAICompatibleProvider
from freefall.safety.gate import SafetyGate
from freefall.safety.killswitch import KillSwitch
from freefall.types import DisplayGeometry, Frame

DISPLAY = DisplayGeometry(1, 0, 0, 1512, 982, 2.0)
PARSE_ERROR = ProviderError("ollama error: XML syntax error on line 3: unexpected EOF")


class FailingProvider(FakeProvider):
    """FakeProvider whose scripted call N streams its text, then raises errors[N] (if any)."""

    def __init__(self, script, errors, pause_s=0.0):
        super().__init__(script=script, chunk=5)
        self.errors = errors
        self.pause_s = pause_s  # before the error: lets the dispatcher run what already streamed

    async def stream(self, messages, **kw):
        async for piece in super().stream(messages, **kw):
            yield piece
        err = self.errors.get(len(self.calls) - 1)
        if err is not None:
            if self.pause_s:
                await asyncio.sleep(self.pause_s)
            raise err


def make(script, errors, pause_s=0.0, **cfg):
    clock = SessionClock()
    ring = FrameRing()
    ring.push(Frame(b"\xff\xd8jpeg", 1280, 831, clock.now(), display=DISPLAY))
    backend = DryRunBackend()
    ks = KillSwitch()
    provider = FailingProvider(script, errors, pause_s)
    decider = FakeDecider({"risk": 0, "step_done": 0.9})
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(backend, clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(**{"max_turns": 4, **cfg}),
        printer=lambda msg: None,
    )
    return brain, provider, backend


def test_parse_error_plans_the_turn_again_with_feedback():
    brain, provider, backend = make(["", 'click 10 10\ndone "ok"\n'], {0: PARSE_ERROR})
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert len(provider.calls) == 2
    assert TOOLCALL_RETRY_FEEDBACK in provider.calls[1]["messages"][1].content
    assert [e.kind for e in backend.posted].count("mouse_down") == 1


def test_a_second_parse_error_stops_the_task_as_before():
    brain, provider, backend = make(["", "", 'done "ok"\n'], {0: PARSE_ERROR, 1: PARSE_ERROR})
    result = asyncio.run(brain.run("t"))
    assert result.status == "error" and "XML syntax error" in result.error
    assert len(provider.calls) == 2
    assert not backend.posted


def test_only_one_retry_per_task_even_after_a_good_turn():
    script = ["", "wait 10\n", "", 'done "ok"\n']
    brain, provider, _ = make(script, {0: PARSE_ERROR, 2: PARSE_ERROR})
    result = asyncio.run(brain.run("t"))
    assert result.status == "error"
    assert len(provider.calls) == 3


def test_no_retry_after_a_line_of_the_same_turn_acted():
    # The click ran before the reply broke: planning again could run it twice.
    brain, provider, backend = make(["click 10 10\n", 'done "ok"\n'], {0: PARSE_ERROR}, pause_s=0.3)
    result = asyncio.run(brain.run("t"))
    assert result.status == "error"
    assert len(provider.calls) == 1
    assert [e.kind for e in backend.posted].count("mouse_down") == 1


def test_lines_still_queued_when_the_reply_broke_never_ran_so_the_turn_is_retried():
    # Without a pause the click is still queued when the stream fails: it is
    # dropped, nothing was posted, and the retried turn runs it once.
    brain, provider, backend = make(["click 10 10\n", 'click 10 10\ndone "ok"\n'], {0: PARSE_ERROR})
    result = asyncio.run(brain.run("t"))
    assert result.status == "done"
    assert len(provider.calls) == 2
    assert [e.kind for e in backend.posted].count("mouse_down") == 1


def test_other_provider_errors_still_stop_at_once():
    err = ProviderError("HTTP 500 from localhost: internal error")
    brain, provider, _ = make(["", 'done "ok"\n'], {0: err})
    result = asyncio.run(brain.run("t"))
    assert result.status == "error" and "HTTP 500" in result.error
    assert len(provider.calls) == 1


def test_ollama_stream_error_event_matches_the_retry(monkeypatch):
    # What Ollama sends: HTTP 200, then an error event in the SSE stream.
    body = 'data: {"error": {"message": "XML syntax error on line 3: unexpected EOF"}}\n\n'

    async def stream():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body))
        async with httpx.AsyncClient(transport=transport) as client:
            monkeypatch.setattr(_http, "client", lambda base_url: client)
            provider = OpenAICompatibleProvider("qwen", None, "http://localhost:11434/v1", vendor="ollama")
            return [s async for s in provider.stream([Message("user", "hello")])]

    try:
        asyncio.run(stream())
    except ProviderError as exc:
        caught = exc
    else:
        raise AssertionError("no ProviderError")

    brain, provider, _ = make(["", 'done "ok"\n'], {0: caught})
    assert asyncio.run(brain.run("t")).status == "done"
    assert len(provider.calls) == 2
