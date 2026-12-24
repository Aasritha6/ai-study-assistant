import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "source_code"))

import llm
import timetable_agent

BLOCKS = [{"type": "study", "subject": "Maths", "start": "09:00", "end": "09:25", "duration_mins": 25,
           "task_type": "exam"}]


def fake_groq(monkeypatch, answer):
    sent = {}

    def create(**request):
        sent.update(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=answer))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(llm, "Groq", lambda **kwargs: client)
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    return sent


def test_groq_is_called_with_a_model_that_still_exists(monkeypatch):
    sent = fake_groq(monkeypatch, "hello")
    assert llm.complete("hi", "not-a-real-key") == "hello"
    # Groq shut this model down for free accounts on 16 August 2026.
    assert sent["model"] != "llama-3.3-70b-versatile"
    assert sent["max_tokens"] >= 4000


def test_an_empty_answer_is_an_error(monkeypatch):
    fake_groq(monkeypatch, None)
    with pytest.raises(RuntimeError, match="empty answer"):
        llm.complete("hi", "not-a-real-key")


def test_timetable_falls_back_to_the_plain_schedule_on_an_empty_answer(monkeypatch):
    fake_groq(monkeypatch, None)
    monkeypatch.setattr(timetable_agent, "get_weak_topics", lambda: [])
    text = timetable_agent.personalise_with_llm(BLOCKS, "not-a-real-key")
    assert "Study Maths" in text and "empty answer" in text


def groq_that_fails(monkeypatch, status):
    """The real Groq client, with a fake network that always answers with this status."""
    import groq
    import httpx

    private = {"error": {"message": "Rate limit reached in organization org_secret"}}
    network = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status, json=private)))
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    monkeypatch.setattr(llm, "Groq", lambda **kw: groq.Groq(api_key="x", http_client=network, max_retries=0))


@pytest.mark.parametrize("status, text", [(429, "request limit"), (500, "InternalServerError")])
def test_groq_errors_are_clear_and_hide_account_details(monkeypatch, status, text):
    groq_that_fails(monkeypatch, status)
    with pytest.raises(RuntimeError, match=text) as caught:
        llm.complete("hello", "not-a-real-key")
    assert "org_secret" not in str(caught.value)
