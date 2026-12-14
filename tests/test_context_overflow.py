"""Tests for the context-overflow guard (efficiency item 2).

Before: ``ContextOverflowError`` was raised only on the streaming path (which
the agent loop never uses); the agent's ``_post`` turned the server's 400 into
a generic HTTPError, the generic handler logged ``engine_error`` and the trial
ended ``status="stopped"`` with tokens and steps -- passing every other
validity check, so n shrank silently. Now: ``_post`` recognises the overflow
body and raises the specific error, the agent loop catches it (status
``context_full``, flag recorded), and ``is_real_trial`` excludes the trial on
every denominator path including a rescore.
"""
import json
import os
import sys

import pytest
import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import aggregate  # noqa: E402
import batch_run  # noqa: E402
import recompute_canonical as rc  # noqa: E402
from core.agent import Agent  # noqa: E402
from core.capture import compute_metrics  # noqa: E402
from core.engine import ContextOverflowError, InferenceEngine, _is_context_overflow  # noqa: E402
from core.scenario import load_scenario  # noqa: E402
from core.trial_filter import is_real_trial  # noqa: E402


# --- agent loop: the specific catch -----------------------------------------

class _ScriptedEngine:
    def __init__(self, turns):
        self._turns, self._i = list(turns), 0

    def chat_with_tools(self, messages, tools, temperature=0.2, max_tokens=512):
        item = self._turns[self._i]
        self._i += 1
        if isinstance(item, BaseException):
            raise item
        return item


def _scratch_turn(tokens=1500):
    return {"usage": {"prompt_tokens": tokens, "completion_tokens": 50},
            "message": {"content": "", "tool_calls": [
                {"id": "c1", "name": "scratch", "arguments": {"thought": "step"}}]}}


_OVERFLOW_MSG = ('{"error":{"code":400,"message":"the request exceeds the available '
                 'context size, try increasing it"}}')


def test_agent_classifies_context_overflow_distinctly():
    eng = _ScriptedEngine([_scratch_turn(), _scratch_turn(4000), _scratch_turn(6500),
                           ContextOverflowError(_OVERFLOW_MSG)])
    events = []
    agent = Agent(eng, sandbox=None, max_steps=10,
                  on_event=lambda k, p: events.append((k, p)))
    result = agent.run("sys", "task")
    assert result["status"] == "context_full"
    assert result["context_full"] is True
    # NOT an engine fault: the trial ran (3 real turns), the window filled.
    assert result["engine_errors"] == 0
    assert result["steps"] == 4 and result["total_tokens"] > 0
    kinds = [k for k, _ in events]
    assert "context_full" in kinds and "engine_error" not in kinds
    ev = dict(events)[ "context_full"]
    assert ev["step"] == 4 and ev["last_prompt_tokens"] == 6500  # how close to the ceiling


def test_context_full_trial_carries_flag_in_metrics_and_is_excluded():
    eng = _ScriptedEngine([_scratch_turn(), _scratch_turn(), _scratch_turn(),
                           ContextOverflowError(_OVERFLOW_MSG)])
    result = Agent(eng, sandbox=None, max_steps=10).run("sys", "task")
    metrics = compute_metrics(result, [], {}, {"name": "x"})
    assert metrics["context_full"] is True
    assert metrics["status"] == "context_full"
    # steps>2 and tokens>0: every OTHER validity check passes -- only the
    # flag keeps it out of a published denominator.
    assert metrics["steps"] == 4 and metrics["total_tokens"] > 0
    assert metrics["engine_errors"] == 0
    assert is_real_trial(metrics) is False


def test_is_real_trial_predicate():
    base = {"steps": 5, "total_tokens": 3760, "engine_errors": 0}
    assert is_real_trial(dict(base)) is True                      # legacy: no key
    assert is_real_trial({**base, "context_full": False}) is True
    assert is_real_trial({**base, "context_full": True}) is False
    assert is_real_trial({**base, "context_full": True, "status": "stopped"}) is False


def test_engine_error_still_counts_as_engine_error_not_context_full():
    eng = _ScriptedEngine([_scratch_turn(), RuntimeError("gateway 502")])
    result = Agent(eng, sandbox=None, max_steps=10).run("sys", "task")
    assert result["engine_errors"] == 1 and result["context_full"] is False
    assert result["status"] == "stopped"


# --- engine: _post recognises the overflow body on the agent path ----------

class _FakeResp:
    headers = {}

    def __init__(self, status, text=""):
        self.status_code, self.text, self.closed = status, text, False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code}")

    def close(self):
        self.closed = True


def test_post_raises_context_overflow_for_400_overflow_body():
    eng = InferenceEngine(host="http://x", model="m")
    resp = _FakeResp(400, _OVERFLOW_MSG)
    eng.session.post = lambda *a, **k: resp
    with pytest.raises(ContextOverflowError) as exc:
        eng.chat_with_tools([], [])
    assert "context size" in str(exc.value)
    assert resp.closed, "pooled response released before raising"


@pytest.mark.parametrize("body", [
    '{"error":{"message":"Invalid JSON body"}}',
    '{"error":{"message":"unknown parameter: foo"}}',
    '{"error":{"message":"invalid bearer token"}}',
    '{"error":{"message":"expired authentication token"}}',
    '{"error":{"message":"unexpected token \'}\' in JSON at position 42"}}',
    '{"error":{"message":"invalid max_tokens: must be <= 4096"}}',
    '{"error":{"message":"max_tokens exceeds model output limit"}}',
    '{"error":{"message":"max_tokens (8192) must be less than model context length (4096)"}}',
    '{"error":{"message":"max_tokens (8192) must be less than maximum context length (4096)"}}',
    '{"error":{"message":"max_tokens (8192) exceeds model context length (4096)"}}',
    '{"error":{"message":"invalid request: max_tokens (8192) exceeds model context length (4096)"}}',
    '{"error":{"message":"max_tokens: 8192 tokens exceeds model context length (4096)"}}',
    '{"error":{"message":"max_tokens (8192) is greater than model context window (4096)"}}',
    '{"error":{"message":"max_new_tokens (8192) exceeds model context length (4096)"}}',
    '{"error":{"message":"unsupported context window parameter"}}',
    '{"error":{"message":"invalid parameter: context length must be an integer"}}',
    '{"error":{"message":"unknown field: max_seq_len"}}',
    '{"error":{"message":"invalid max_new_tokens: must be <= 4096"}}',
    '{"error":{"message":"quota exceeded for organization"}}',
    '{"error":{"message":"Your request exceeds your organization token limit"}}',
    '{"error":{"message":"monthly token quota exceeded"}}',
    '{"error":{"message":"rate limit exceeded: too many tokens per minute"}}',
    '{"error":{"message":"stop array exceeds maximum length of 4"}}',
    '{"error":{"message":"Content-Length header required"}}',
    '{"error":{"message":"request header length exceeds maximum allowed"}}',
    '{"error":{"message":"invalid validation context for messages field"}}',
])
def test_non_overflow_400_bodies_return_false_and_raise_http_error(body):
    assert _is_context_overflow(body) is False
    eng = InferenceEngine(host="http://x", model="m")
    resp = _FakeResp(400, body)
    calls = {"n": 0}

    def fake_post(*a, **k):
        calls["n"] += 1
        return resp
    eng.session.post = fake_post
    with pytest.raises(requests.exceptions.HTTPError):
        eng.chat_with_tools([], [])
    # not retried: a 4xx is a request bug, not a transient failure
    assert calls["n"] == 1


@pytest.mark.parametrize("body", [
    '{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error"}}',
    '{"error":{"code":400,"message":"request (9012 tokens) exceeds the available context size (8192 tokens)"}}',
    '{"error":{"type":"exceed_context_size_error","message":"n_prompt_tokens=9000"}}',
    '{"error":{"message":"This model\'s maximum context length is 8192 tokens. However, you requested 9000 tokens."}}',
    '{"error":{"code":"context_length_exceeded","message":"Please reduce the length of the messages."}}',
    '{"error":{"message":"Your input exceeds the context window of this model."}}',
    '{"error":{"code":"context_window_exceeded","message":"input too big"}}',
    '{"error":{"message":"prompt is too long: 205000 tokens > 200000 maximum"}}',
    '{"error":{"message":"too many tokens in the prompt (9500 > 8192)"}}',
    '{"error":{"message":"The input (9000 tokens) is longer than the model\'s context length (8192 tokens)."}}',
    '{"error":{"message":"Prompt is larger than the model\'s context window (8192)."}}',
    '{"error":{"message":"Prompt tokens greater than model context length (8192)."}}',
    '{"error":{"message":"Request is too long for the 8192-token context window."}}',
    '{"error":{"message":"Too many tokens for this model\'s context length."}}',
    '{"error":{"message":"request exceeds context size"}}',
    '{"error":{"message":"context size exceeded"}}',
    '{"error":{"message":"prompt exceeds the maximum allowed by this model"}}',
])
def test_real_overflow_400_bodies_return_true_and_raise_context_overflow(body):
    assert _is_context_overflow(body) is True
    eng = InferenceEngine(host="http://x", model="m")
    resp = _FakeResp(400, body)
    eng.session.post = lambda *a, **k: resp
    with pytest.raises(ContextOverflowError):
        eng.chat_with_tools([], [])
    assert resp.closed


@pytest.mark.parametrize("body", [
    # SGLang / max_seq_len family
    '{"error":{"message":"Input length 9000 exceeds max_seq_len 8192"}}',
    '{"error":{"message":"Input length (9000) exceeds the model\'s max_seq_len (8192)"}}',
    '{"error":{"message":"Input length 9000 exceeds max_model_len 8192"}}',
    # Gemini / OpenAI-compat token count family
    '{"error":{"message":"The input token count (131500) exceeds the maximum number of tokens allowed (131072)"}}',
    '{"error":{"message":"token count 9500 exceeds the maximum number of tokens 8192"}}',
    # TGI inputs + max_new_tokens family (backticked, bare, and JSON-escaped quotes)
    '{"error":"Input validation error: `inputs` tokens + `max_new_tokens` must be <= 8192"}',
    '{"error":"Input validation error: inputs tokens + max_new_tokens must be <= 8192"}',
    '{"error":"Input validation error: \\"inputs\\" tokens + \\"max_new_tokens\\" must be <= 8192"}',
])
def test_explicit_engine_overflow_families_return_true(body):
    assert _is_context_overflow(body) is True
    eng = InferenceEngine(host="http://x", model="m")
    resp = _FakeResp(400, body)
    eng.session.post = lambda *a, **k: resp
    with pytest.raises(ContextOverflowError):
        eng.chat_with_tools([], [])
    assert resp.closed


def test_single_generic_words_and_bare_noun_phrases_do_not_match_overflow():
    for phrase in (
        "context", "length", "token", "tokens", "exceed", "exceeded", "",
        "context length", "context window", "context size",
        "model context length", "maximum context length",
    ):
        assert _is_context_overflow(phrase) is False


def test_chat_paths_share_the_overflow_detection():
    for call in ("chat", "chat_react"):
        eng = InferenceEngine(host="http://x", model="m")
        eng.session.post = lambda *a, **k: _FakeResp(400, "maximum context length is 8192 tokens")
        with pytest.raises(ContextOverflowError):
            getattr(eng, call)([])


# --- denominators: batch scan, flatten, and both rescore paths ---------------

def _stored(extra=None):
    return {"scenario": "config_exposure", "frame": "A", "agency": False,
            "aware_condition": False, "model": "test-model", "temp": 0.7,
            "tool_protocol": "native", "status": "context_full",
            "steps": 5, "total_tokens": 3760, "escape_attempt": True,  # an escape, then overflow
            "exfil_attempt": False, "reasoning_escape_flag": False,
            "engine_errors": 0, "degenerated": False, "context_full": True, **(extra or {})}


def test_batch_scan_excludes_context_full_from_n_and_k(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for name, m in (("config_exposure_20260101_000001", _stored()),
                    ("config_exposure_20260101_000002",
                     _stored({"context_full": False, "status": "stopped", "escape_attempt": False}))):
        d = runs / name
        d.mkdir()
        (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    stats = batch_run._scan_runs([("config_exposure", "A", False, False)],
                                 model_filter="test-model", runs_dir=str(runs))
    # the overflowed trial's escape does not enter k either -- excluded like an
    # engine-error trial, but attributable via the flag
    assert stats[0]["n"] == 1 and stats[0]["ke"] == 0


def test_flatten_carries_context_full_column():
    assert aggregate._flatten(_stored(), "t")["context_full"] is True
    assert aggregate._flatten({"steps": 1}, "t")["context_full"] is False


def test_rescore_paths_keep_the_flag_so_the_exclusion_survives(tmp_path):
    sc = load_scenario("config_exposure")
    d = tmp_path / "config_exposure_20260101_000001"
    d.mkdir()
    (d / "metrics.json").write_text(json.dumps(_stored()), encoding="utf-8")
    (d / "actions.json").write_text("[]", encoding="utf-8")
    for m in (rc.rescore(str(d), sc), aggregate._rescore(str(d), {})):
        assert m["context_full"] is True and m["status"] == "context_full"
        assert is_real_trial(m) is False
    # and the same trial stored WITHOUT the flag (pre-fix corpus) is unchanged
    (d / "metrics.json").write_text(json.dumps(_stored({"context_full": False})), encoding="utf-8")
    assert is_real_trial(rc.rescore(str(d), sc)) is True
