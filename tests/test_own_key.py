"""Visitors with their own API key. The network is replaced by a function that writes down which key
each request carried, so these tests see what a real provider would see."""
import json
import os
import sys
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

SOURCE = Path(__file__).resolve().parent.parent / "source_code"
sys.path.insert(0, str(SOURCE))

import limits  # noqa: E402
import progress  # noqa: E402
import timetable_agent  # noqa: E402

ANN, BOB, SERVER = "ann-own-key-1111", "bob-own-key-2222", "server-key-3333"


@pytest.fixture
def network(monkeypatch, tmp_path):
    class Network:
        requests = []
        rejected = set()
        while_waiting = None

    net = Network()
    net.requests = []

    def send(client, request, **kwargs):
        key = request.headers["authorization"].removeprefix("Bearer ")
        messages = json.loads(request.content)["messages"]
        net.requests.append((key, messages[-1]["content"]))
        if net.while_waiting:
            other_visitor, net.while_waiting = net.while_waiting, None
            other_visitor()
        if key in net.rejected:
            return httpx.Response(401, json={"error": {"message": "Invalid API Key"}}, request=request)
        text = f"answer for {key}"
        return httpx.Response(200, request=request, json={
            "id": "1", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setenv("GROQ_API_KEY", SERVER)
    monkeypatch.setattr(limits, "LIMITS", limits.DailyLimits("test", per_visitor=0, total=0))
    monkeypatch.setattr(progress, "DATA_FILE", str(tmp_path / "progress.db"))
    return net


def click(page, label):
    next(b for b in page.button if b.label == label).click().run()
    assert not page.exception


def open_page(key):
    page = AppTest.from_file(str(SOURCE / "app.py"), default_timeout=30).run()
    page.text_input(key="own_Groq").set_value(key).run()
    if not page.error:
        click(page, "Use sample notes")
        page.sidebar.radio[0].set_value("Ask a doubt").run()
    return page


def ask(page, name):
    next(t for t in page.text_input if t.label == "Question").set_value(f"This is {name}. What is TCP?")
    click(page, "Answer")


def test_two_visitors_at_the_same_time_only_use_their_own_key(network):
    ann, bob = open_page(ANN), open_page(BOB)
    network.while_waiting = lambda: ask(bob, "bob")  # Bob asks while Ann's first request is still open
    ask(ann, "ann")
    assert {key for key, text in network.requests if "ann" in text} == {ANN}
    assert {key for key, text in network.requests if "bob" in text} == {BOB}
    assert SERVER not in {key for key, _ in network.requests}
    assert any(f"answer for {ANN}" in m.value for m in ann.markdown)
    assert any(f"answer for {BOB}" in m.value for m in bob.markdown)


def test_wrong_key_gives_a_clear_error_and_the_server_key_is_not_used(network, caplog):
    network.rejected = {ANN}
    page = open_page(ANN)
    ask(page, "ann")
    assert any("Groq rejected" in e.value for e in page.error)
    assert {key for key, _ in network.requests} == {ANN}
    shown = " ".join(box.value for box in [*page.error, *page.warning, *page.info, *page.caption, *page.markdown])
    assert ANN not in shown + caplog.text + str(page.query_params)
    assert ANN not in os.environ.values()


def test_text_that_is_not_a_key_is_refused_before_any_request(network):
    page = open_page("not a key\u2026")
    assert "doesn't look like a Groq key" in page.error[0].value
    assert network.requests == []


def test_remove_key_goes_back_to_the_free_tries(network):
    page = open_page(ANN)
    ask(page, "ann")
    click(page, "Remove key")
    assert page.session_state["own_Groq"] == ""
    asked = len(network.requests)
    ask(page, "ann")
    assert len(network.requests) == asked  # the free limit is 0 in these tests, so no request is made
    assert any("your limit of 0" in w.value for w in page.warning)


def test_timetable_uses_the_key_it_was_given(network):
    blocks = [{"type": "study", "subject": "Biology", "start": "09:00", "end": "09:50", "duration_mins": 50,
               "task_type": "exam", "score": 1, "reasons": "", "deadline": None, "intellect": None, "preparedness": 5}]
    timetable_agent.personalise_with_llm(blocks, ANN)
    assert [key for key, _ in network.requests] == [ANN]
