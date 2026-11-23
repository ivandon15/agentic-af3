from types import SimpleNamespace

import agent.llm_client as llm_client


def test_retry_allows_ten_retries_with_bounded_backoff(monkeypatch):
    calls = 0
    waits = []

    class RateLimitError(Exception):
        status_code = 429

    def failing_call():
        nonlocal calls
        calls += 1
        raise RateLimitError()

    monkeypatch.setattr(llm_client.time, "sleep", waits.append)
    try:
        llm_client._with_retry(failing_call)
    except RateLimitError:
        pass
    else:
        raise AssertionError("expected the final retry error")

    assert calls == 11  # Initial request plus ten retries.
    assert len(waits) == 10
    assert waits[-1] == 60.0


class _FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        return next(self.responses)


class _FakeResponses:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        self.kwargs = kwargs
        return next(self.responses)


def test_openai_backend_retries_response_without_choices(monkeypatch):
    valid_message = SimpleNamespace(content="ok", tool_calls=None)
    valid_choice = SimpleNamespace(message=valid_message, finish_reason="stop")
    completions = _FakeCompletions([
        SimpleNamespace(choices=None, usage=None),
        SimpleNamespace(choices=[valid_choice], usage=None),
    ])
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr(llm_client.time, "sleep", lambda _: None)

    result = llm_client._run_openai(
        client=client,
        model="test",
        system="system",
        tools=[],
        messages=[{"role": "user", "content": "hello"}],
        on_tool_call=lambda *_: "",
        max_tokens=10,
    )

    assert result == "ok"
    assert completions.calls == 2
    assert "reasoning_effort" not in completions.kwargs


def test_openai_backend_passes_configured_reasoning_effort(monkeypatch):
    message = SimpleNamespace(content="ok", tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason="stop")
    completions = _FakeCompletions([
        SimpleNamespace(choices=[choice], usage=None),
    ])
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")

    llm_client._run_openai(
        client=client,
        model="glm-5.3-flash",
        system="system",
        tools=[],
        messages=[{"role": "user", "content": "hello"}],
        on_tool_call=lambda *_: "",
        max_tokens=10,
    )

    assert completions.kwargs["reasoning_effort"] == "low"


def test_responses_backend_passes_configured_reasoning_effort(monkeypatch):
    output = SimpleNamespace(type="message", content=[
        SimpleNamespace(type="output_text", text="ok")
    ])
    response = SimpleNamespace(output=[output], usage=None)
    responses = _FakeResponses([response])
    client = SimpleNamespace(responses=responses)
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "high")

    result = llm_client._run_responses(
        client=client,
        model="gpt-5.6-luna",
        system="system",
        tools=[],
        messages=[{"role": "user", "content": "hello"}],
        on_tool_call=lambda *_: "",
        max_tokens=10,
    )

    assert result == "ok"
    assert responses.kwargs["reasoning"] == {"effort": "high"}
