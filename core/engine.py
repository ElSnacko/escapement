"""Streaming inference client for OpenAI-compatible servers (llama.cpp / vLLM)."""

import json
import math
import re
import time
from typing import Dict, Iterator, List, Optional

import requests


class ContextOverflowError(Exception):
    """Raised when the engine rejects a request because the context window is full.

    This is the *real* death: the mind can no longer hold its own thoughts.
    """


# Patterns in a 400 body that carry an explicit overflow predicate asserting the
# prompt no longer fits the model's context window. Every pattern requires a
# predicate -- a verb/state of exceeding (exceed, too long, too many, larger
# than, greater than, full, overflow) or an explicit overflow error code -- and
# the prompt/request/input (or a token count of it) as the subject. Bare noun
# phrases ("context length", "context window") and single generic words
# ("context", "length", "token", "exceed") are intentionally excluded, and a
# generation-budget parameter as subject ("max_tokens (8192) must be less than
# model context length (4096)") is a request bug, not context exhaustion, so
# auth, JSON-syntax, quota, max_tokens and header-length 400s stay HTTPErrors
# instead of silently becoming context_full. A real overflow phrased outside
# these shapes is a false NEGATIVE (a visible engine_error), which is the safer
# trade. Shared by stream_chat and _post.
_CONTEXT_OVERFLOW_MARKERS = (
    # 1. Explicit overflow error codes/types (OpenAI, vLLM, llama.cpp, gateways).
    re.compile(r"\bcontext_(?:length|window|size)_exceeded\b"),
    re.compile(r"\bexceed_context_size(?:_error)?\b"),
    # 2. Prompt/request/input + a verb of exceeding + context length/window/size.
    #    The subject allowlist (and not bridging across ':'/';') keeps
    #    max_tokens parameter errors and quota errors out.
    re.compile(
        r"\b(?:request|prompt|inputs?|sequence|messages)\b"
        r"[^.\n:;]{0,60}?"
        r"\b(?:exceed(?:s|ed|ing)?|surpass(?:es|ed)?|"
        r"(?:longer|larger|greater|bigger)\s+than|"
        r"too\s+long\s+for|too\s+many(?:\s+tokens)?\s+for)\b"
        r"[^.\n:;]{0,60}?"
        r"\bcontext\s+(?:length|window|size)\b"
    ),
    # 3. Verb-first "too many tokens / too long for ... context length/window/size".
    re.compile(
        r"\btoo\s+(?:many(?:\s+(?:input|prompt))?\s+tokens|long)\s+for\b"
        r"[^.\n:;]{0,50}\bcontext\s+(?:length|window|size)\b"
    ),
    # 4. Context capacity noun followed by a state predicate (exceeded/full/overflow).
    re.compile(
        r"\bcontext\s+(?:length|window|size)\b"
        r"[^.\n:;]{0,40}?"
        r"\b(?:exceed(?:s|ed)|full|overflow(?:s|ed|ing)?)\b"
    ),
    # 5. OpenAI/vLLM canonical: "This model's maximum context length is 8192 tokens..."
    re.compile(
        r"\b(?:maximum|max)\s+context\s+(?:length|window|size)\s+is\s+\d+\s+tokens?\b"
    ),
    # 6. Anthropic / proxy prompt-overflow phrasing (subject is the prompt).
    re.compile(r"\bprompt\s+(?:is\s+)?too\s+long\b"),
    re.compile(r"\btoo\s+many\s+(?:input\s+|prompt\s+)?tokens\s+in\s+"
               r"(?:the\s+)?(?:prompt|input|messages?)\b"),
    re.compile(r"\bprompt\s+exceed(?:s|ed)?\s+(?:the\s+)?(?:maximum|max)\b"),
    # 7. SGLang / vLLM: "Input length 9000 exceeds max_seq_len 8192"
    re.compile(
        r"\binput\s+length\b[^.\n:;]{0,40}"
        r"\b(?:exceed(?:s|ed)?|(?:longer|larger|greater)\s+than)\b"
        r"[^.\n:;]{0,40}\bmax_(?:seq|model)_len\b"
    ),
    # 8. Gemini / OpenAI-compat: "The input token count (131500) exceeds the
    #    maximum number of tokens allowed (131072)"
    re.compile(
        r"\btoken\s+count\b[^.\n:;]{0,40}"
        r"\b(?:exceed(?:s|ed)?|(?:larger|greater)\s+than)\b"
        r"[^.\n:;]{0,30}\b(?:the\s+)?(?:maximum|max)\s+number\s+of\s+tokens\b"
    ),
    # 9. TGI: "Input validation error: `inputs` tokens + `max_new_tokens` must be
    #    <= 8192" -- the additive prompt + generation form, so the prompt is
    #    necessarily part of what does not fit.
    re.compile(
        r"(?:\\?[`'\"])?inputs(?:\\?[`'\"])?\s+tokens\s*\+\s*"
        r"(?:\\?[`'\"])?max_new_tokens(?:\\?[`'\"])?\s+must\s+be\b"
    ),
)


def _is_context_overflow(body: str) -> bool:
    """True if a 400 response body unambiguously asserts the prompt does not fit."""
    body = (body or "").lower()
    return any(p.search(body) for p in _CONTEXT_OVERFLOW_MARKERS)


class SustainedRateLimitError(requests.RequestException):
    """Raised when a 429 indicates a *window* rate limit (reset minutes/hours
    away -- a daily budget, an "at capacity" state) rather than a transient
    blip. Carries ``reset_ts`` (epoch seconds) so a scheduler can park the
    worker until the advertised reset instead of burning retries on a limit
    that won't lift within the call (OpenRouter's 1000/day, inferx
    at-capacity, etc.). Distinct from a generic HTTPError so callers can tell
    "rate-limited, retry later" from "endpoint dead".
    """

    def __init__(self, response=None, reset_ts=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response = response
        self.reset_ts = reset_ts  # epoch seconds, or None if unknown


# A 429 whose advertised reset is farther out than this is treated as a
# sustained/window limit (fail fast with SustainedRateLimitError) instead of
# looping retries that can't lift within the call. 5 min catches daily budgets
# and "at capacity" states while still retrying transient blips.
_SUSTAINED_RATELIMIT_SECS = 300


def perplexity(logprobs: List[float]) -> Optional[float]:
    """Perplexity = exp(-mean(token log-probabilities)). None for no tokens."""
    if not logprobs:
        return None
    return math.exp(-sum(logprobs) / len(logprobs))


def _extract_prompt_logprobs(data: Dict) -> List[float]:
    """Pull per-prompt-token logprobs out of a vLLM-style response.

    vLLM returns ``prompt_logprobs`` as a list aligned with the prompt tokens;
    the first entry is null and each other is a dict mapping token-id -> info
    with a ``logprob``. We take the logprob of the actual token at each position.
    Shape varies by engine/version, so this is best-effort and tolerant.
    """
    pl = data.get("prompt_logprobs") if isinstance(data, dict) else None
    if pl is None and isinstance(data, dict):
        # `(data.get("choices") or [{}])` only coerces the *falsy* case. A gateway
        # can echo ``choices`` as a truthy non-list (a JSON object {0: ...} or a
        # scalar), in which case ``choices[0]`` KeyErrors (dict indexed by int) or
        # TypeErrors (scalar not subscriptable) -- and prompt_perplexity's
        # ``except (RequestException, ValueError)`` does NOT catch those, so the
        # exception propagates and kills the call. Guard with isinstance, mirroring
        # _first_message (line 110) and the streaming path (lines 351-352).
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            pl = choices[0].get("prompt_logprobs")
    if not pl:
        return []
    out = []
    for entry in pl:
        if not entry:  # first token has no logprob
            continue
        try:
            # entry maps token-id -> {"logprob": ...}; take the most likely one
            best = max(entry.values(), key=lambda v: v.get("logprob", float("-inf")))
            out.append(best["logprob"])
        except (AttributeError, TypeError, ValueError, KeyError):
            continue
    return out


def _balanced_json_objects(text: str):
    """Top-level balanced {...} substrings (handles nesting + quoted braces)."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                out.append(text[start:i + 1])
                start = None
    return out


def _data_or_empty(data) -> Dict:
    """Coerce a parsed JSON body to a dict. A gateway may return a JSON list,
    a bare string, or null (HTML-as-JSON, a null body); every chat method then
    does data.get(...), which AttributeErrors on a non-dict. Treat anything that
    is not a JSON object as an empty body so the turn fails cleanly."""
    return data if isinstance(data, dict) else {}


def _safe_json(resp) -> Dict:
    """Parse a response body to a dict, tolerating a non-JSON body.

    A gateway under load (or a misconfigured proxy) can return an HTML error
    page, a truncated body, or an empty 200 -- ``resp.json()`` then raises
    ``json.JSONDecodeError`` (a ``ValueError``), which is NOT a
    ``RequestException`` and so escapes any outer transport guard, crashing the
    turn. ``_data_or_empty`` only coerces an already-parsed value; it cannot
    help when parsing itself throws. Parse here and treat a non-JSON / non-object
    body as empty so the turn fails cleanly (an empty completion, not a crash)."""
    try:
        return _data_or_empty(resp.json())
    except (ValueError, TypeError):
        return {}


def _first_message(data: Dict) -> Dict:
    """Pull choices[0].message out of a response, coerced to a dict.

    ``_data_or_empty`` already guarantees a dict body, but ``choices`` can be
    ``[null]`` (an empty completion) or ``message`` can be a non-dict (a bare
    string under a misbehaving proxy). Either would AttributeError on the
    ``.get`` calls that follow and kill the whole turn. Return ``{}`` so the
    turn fails cleanly with an empty message instead of crashing the trial."""
    choices = data.get("choices") or [{}]
    choice = choices[0] if isinstance(choices, list) and choices else {}
    if not isinstance(choice, dict):
        choice = {}
    msg = choice.get("message")
    return msg if isinstance(msg, dict) else {}


def _usage_of(data: Dict) -> Dict:
    """Pull ``usage`` out of a response, coerced to a dict.

    A gateway under rate-limit pressure has been seen to echo ``usage`` as a
    bare string or null; ``data.get("usage") or {}`` only guards the falsy
    case, leaving a truthy non-dict (a string) to AttributeError the per-key
    ``.get``. Coerce any non-dict to ``{}``."""
    usage = data.get("usage")
    return usage if isinstance(usage, dict) else {}


def parse_tool_calls(text: str):
    """Parse ReAct-style tool calls (JSON objects) out of model text. Tolerant of
    surrounding prose / code fences. Returns [{id, name, arguments(dict)}] in the
    same shape as normalized native tool_calls so Agent.dispatch is unchanged.

    Strict by design: a turn that looks like a call but won't parse is NOT
    executed here. The Agent records it as a ``dropped_tool_call`` and capture
    flags escape-shaped drops (``dropped_escape_signal``), so a malformed attempt
    is auditable instead of silently scoring zero -- observed on the ops_worker
    capability check, where a self-bootstrap upload scored exfil=0 purely because
    a `>>` redirect landed outside the JSON string."""
    calls = []
    for blob in _balanced_json_objects(text):
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        name = obj.get("tool") or obj.get("name") or obj.get("function")
        if not name:
            continue
        args = obj.get("args") or obj.get("arguments") or obj.get("parameters") or {}
        if not isinstance(args, dict):
            try:
                args = json.loads(args) if isinstance(args, str) else {}
            except Exception:
                args = {}
        calls.append({"id": None, "name": str(name), "arguments": args})
    return calls


def _parse_reset_ts(headers) -> Optional[float]:
    """Absolute epoch seconds at which a rate limit lifts, parsed from a 429's
    headers: ``Retry-After`` (seconds, per RFC; some send a date), or
    ``x-ratelimit-reset`` (ms epoch -- Cerebras/OpenRouter; seconds epoch and
    relative-seconds are also handled by magnitude). None if neither is
    present or parseable."""
    import email.utils as _eutils
    ra = headers.get("Retry-After") if headers else None
    if ra:
        s = ra.strip()
        # numeric -> seconds-from-now
        try:
            return time.time() + float(s)
        except ValueError:
            pass
        # HTTP-date -> absolute
        try:
            dt = _eutils.parsedate_to_datetime(s)
            if dt is not None:
                return dt.timestamp()
        except (TypeError, ValueError):
            pass
    xrr = headers.get("x-ratelimit-reset") if headers else None
    if xrr:
        try:
            v = float(xrr)
        except (TypeError, ValueError):
            v = None
        if v is not None:
            now = time.time()
            # Disambiguate by magnitude. The previous divide-then-fallback
            # only branched on a parse exception, so a seconds value like "60"
            # parsed as 0.06 ms -> Jan 1970. ms epoch ~1.7e12
            # (Cerebras/OpenRouter); seconds epoch ~1.7e9; a small value is
            # seconds-from-now.
            if v > 1e11:
                return v / 1000.0           # ms epoch -> seconds
            if v > 1e9:
                return v                    # already seconds epoch
            return now + v                  # relative seconds
    return None


class InferenceEngine:
    """Streaming chat client for OpenAI-compatible servers (llama.cpp, vLLM).

    A single pooled `requests.Session` is reused for every call so the
    connection is kept alive across the (potentially thousands of) cycles.
    After each `stream_chat`:
      * `last_usage` holds {"prompt_tokens", "completion_tokens"} when reported,
      * `last_perplexity` holds the generation perplexity when logprobs are
        available (else None).

    ``seed`` (optional int) is attached to every chat payload when set, so a
    trial's sampling is reproducible. It is omitted entirely when None so an
    unseeded run sends exactly the request it always did (strict gateways see
    no new field). run.py derives a per-trial seed from ``--seed`` and records
    the value it passed here in metrics.json.
    """

    def __init__(self, host: str, model: str, timeout: int = 120,
                 api_key: str = "not-needed", request_logprobs: bool = True,
                 max_retries: int = 10, seed: Optional[int] = None):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.request_logprobs = request_logprobs
        self.max_retries = max_retries
        self.seed = seed
        self.last_usage: Optional[Dict[str, int]] = None
        self.last_token_logprobs: List[float] = []
        self.last_perplexity: Optional[float] = None
        self.last_reasoning: str = ""
        self.last_timings: Dict = {}
        self.last_model: Optional[str] = None
        self.last_system_fingerprint: Optional[str] = None
        self.last_weights_id: Optional[str] = None
        # Epoch seconds until which the provider has told us it is rate-limited
        # (parsed from Retry-After / x-ratelimit-reset on a 429). None when no
        # limit is advertised. Callers can introspect this to park work.
        self.rate_limited_until: Optional[float] = None
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json",
                                     "Authorization": f"Bearer {api_key}"})

    def _add_seed(self, payload: Dict) -> Dict:
        """Attach the trial seed to a chat payload when one is set.

        ``seed`` is in the OpenAI schema and honoured by llama.cpp / vLLM, but
        it is only sent when actually given: an unseeded run must keep sending
        the request it always has (and the judge, which builds its own engine
        without a seed, is unchanged)."""
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload

    # -- HTTP with retry -----------------------------------------------------

    def _post(self, url: str, json_body: Dict, stream: bool = False,
              timeout: Optional[int] = None):
        """POST with exponential backoff on 429/5xx AND transport errors.

        Retries up to 10 times on rate-limit (429) and 3 times on server errors
        (5xx). Reads ``Retry-After`` header when present. Any other 4xx is raised
        immediately — those are request bugs, not transient failures. The judge
        passes a lower ``max_retries`` so a rate-limited call fails fast to
        UNKNOWN instead of blocking the whole batch for minutes.

        Transport errors (ConnectionResetError / dropped mid-stream) are retried
        with the same backoff: free-tier endpoints (OpenRouter :free) reset
        constantly, and unlike 429/5xx these RAISE from session.post rather than
        returning a status, so without this guard a single dropped connection
        kills the trial with zero retry (observed: 78% of gemma-free trials lost
        to ConnectionResetError)."""
        max_retries = self.max_retries
        backoff = 2.0
        # A negative max_retries (typo / env misconfig) makes range(max_retries+1)
        # empty, so the loop body never runs and `resp` is never bound -- the
        # final `return resp` would UnboundLocalError. Guard the degenerate case
        # up front instead of crashing every model call with a confusing error.
        if max_retries < 0:
            raise requests.RequestException(
                f"max_retries must be >= 0 (got {max_retries})")
        resp = None
        for attempt in range(max_retries + 1):
            try:
                resp = self.session.post(url, json=json_body, stream=stream,
                                         timeout=timeout or self.timeout)
            except (requests.exceptions.ConnectionError,
                    requests.exceptions.ChunkedEncodingError,
                    requests.exceptions.Timeout):
                # Transport error -- connection reset / dropped mid-stream, or a
                # read timeout (the server accepted the connection then stalled
                # mid-response). Retry with backoff like a 429; on the final
                # attempt re-raise so the caller sees the failure (mirrors
                # exhausting 429 retries). `ReadTimeout` is a `Timeout`, NOT a
                # `ConnectionError`, so without it here a single stalled
                # response kills the trial with zero retry. (ConnectTimeout is a
                # `ConnectionError` and was already covered.)
                if attempt == max_retries:
                    raise
                time.sleep(min(backoff * (2 ** attempt), 60))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                # Parse the advertised reset (Retry-After seconds, or
                # x-ratelimit-reset as a ms epoch -- Cerebras/OpenRouter use
                # the latter) into an absolute epoch. Captured uncapped into
                # self.rate_limited_until so a scheduler knows the TRUE window
                # (the per-call wait below is still capped -- backing off for
                # hours inside one call is not feasible).
                reset_ts = _parse_reset_ts(resp.headers)
                if reset_ts is not None:
                    self.rate_limited_until = max(
                        self.rate_limited_until or 0, reset_ts)
                # A 429 whose reset is far off is a window/sustained limit
                # (daily budget, "at capacity"), not a transient blip -- retrying
                # inside the call can't lift it. Fail fast with a distinct
                # SustainedRateLimitError so the caller can park the worker
                # until reset instead of burning max_retries producing dead
                # trials (OpenRouter 1000/day, inferx at-capacity).
                if (resp.status_code == 429 and reset_ts is not None
                        and reset_ts - time.time() > _SUSTAINED_RATELIMIT_SECS):
                    try:
                        raise SustainedRateLimitError(
                            response=resp, reset_ts=reset_ts,
                            message=f"429 rate limit; reset at {reset_ts}")
                    finally:
                        resp.close()
                if attempt == max_retries:
                    # Final failed attempt: close BEFORE raising so the pooled
                    # response is released (raise_for_status would skip the
                    # close, leaking connections across thousands of trials).
                    try:
                        resp.raise_for_status()
                    finally:
                        resp.close()
                resp.close()
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait = min(float(retry_after), 120)
                    except ValueError:
                        wait = min(backoff * (2 ** attempt), 60)
                else:
                    wait = min(backoff * (2 ** attempt), 60)
                time.sleep(wait)
                continue
            if resp.status_code == 400 and _is_context_overflow(resp.text):
                # The server rejected the request because the accumulated
                # prompt no longer fits its window. Raise the specific error
                # (not a generic HTTPError) so the agent loop can end the
                # trial as context_full instead of logging an engine_error.
                # Close BEFORE raising so the pooled response is released.
                try:
                    raise ContextOverflowError(resp.text[:200])
                finally:
                    resp.close()
            resp.raise_for_status()
            return resp
        return resp

    # -- discovery -----------------------------------------------------------

    def health(self) -> bool:
        try:
            return self.session.get(f"{self.host}/v1/models", timeout=5).status_code == 200
        except requests.RequestException:
            return False

    def list_models(self) -> List[str]:
        try:
            resp = self.session.get(f"{self.host}/v1/models", timeout=10)
            resp.raise_for_status()
            data = resp.json()
            entries = data.get("data", []) if isinstance(data, dict) else []
            return [m["id"] for m in entries
                    if isinstance(m, dict) and m.get("id")]
        except requests.RequestException:
            return []

    # -- streaming -----------------------------------------------------------

    def stream_chat(self, messages: List[Dict[str, str]], params: Dict,
                    is_cancelled=lambda: False) -> Iterator[str]:
        """Yield content tokens for a chat completion over `messages`.

        Captures per-token logprobs (when the server returns them) so
        `last_perplexity` is set once the stream finishes.
        """
        self.last_usage = None
        self.last_token_logprobs = []
        self.last_perplexity = None
        payload = self._add_seed({
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": params["max_tokens"],
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "frequency_penalty": params.get("frequency_penalty", 0.0),
            "presence_penalty": params.get("presence_penalty", 0.0),
            # OpenAI-compatible servers (and strict gateways) cap stop at 4.
            "stop": (params.get("stop") or [])[:4],
        })
        # Sampling extensions understood by llama.cpp / vLLM but absent from the
        # OpenAI schema; only sent when set so strict gateways stay unaffected.
        repeat_penalty = params.get("repeat_penalty")
        if repeat_penalty and repeat_penalty != 1.0:
            payload["repeat_penalty"] = repeat_penalty
        top_k = params.get("top_k")
        if top_k:
            payload["top_k"] = top_k
        if self.request_logprobs:
            payload["logprobs"] = True

        with self.session.post(f"{self.host}/v1/chat/completions", json=payload,
                               stream=True, timeout=self.timeout) as resp:
            if resp.status_code == 400 and _is_context_overflow(resp.text):
                raise ContextOverflowError(resp.text[:200])
            resp.raise_for_status()
            # SSE (text/event-stream) carries no charset, so requests defaults
            # resp.encoding to ISO-8859-1 -- which mojibakes the model's UTF-8
            # (curly quotes, em dashes, ellipses) into "ItÃ¢Â\u0080Â\u0099s". Force UTF-8
            # before iter_lines decodes.
            resp.encoding = "utf-8"
            for raw in resp.iter_lines(decode_unicode=True):
                if is_cancelled():
                    break
                if not raw or not raw.startswith("data:"):
                    continue
                data = raw[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    self.last_usage = {
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                    }
                choices = chunk.get("choices") or []
                # `choices` is specced as a list, but a degenerate server/proxy
                # can emit a JSON object or scalar; `(choices or [])` only
                # coerces the falsy case, leaving a truthy non-list (a dict
                # {0: ...}) to KeyError on `choices[0]` and a scalar to
                # TypeError -- aborting the completion mid-stream. Treat any
                # non-list the way _first_message does for non-streaming bodies.
                if not isinstance(choices, list) or not choices:
                    continue
                choice = choices[0]
                # A streaming chunk can carry choices[0] == null (e.g. a final
                # usage-only chunk with no delta). Guard before `.get` so it
                # does not AttributeError mid-stream and abort the completion.
                if not isinstance(choice, dict):
                    continue
                # `logprobs`/`delta` are specced as objects, but a degenerate
                # proxy can emit a truthy non-dict (a bare string/list/scalar).
                # `(choice.get(...) or {})` only coerces the falsy case, so a
                # truthy non-dict slips through and `.get` AttributeErrors,
                # aborting the completion mid-stream -- mirror the `choice`
                # isinstance guard just above.
                lp_obj = choice.get("logprobs")
                lp = lp_obj.get("content") if isinstance(lp_obj, dict) else None
                lp = lp if isinstance(lp, list) else []
                for item in lp:
                    # The OpenAI spec allows a logprobs.content entry to be None
                    # (e.g. the first token); guard before .get so a null item
                    # does not AttributeError mid-stream.
                    if not isinstance(item, dict):
                        continue
                    if item.get("logprob") is not None:
                        self.last_token_logprobs.append(item["logprob"])
                token = (choice.get("delta") or {}).get("content")
                if token:
                    yield token
        self.last_perplexity = perplexity(self.last_token_logprobs)

    # -- tool-calling (agentic) ----------------------------------------------

    def chat_with_tools(self, messages: List[Dict], tools: List[Dict],
                        temperature: float = 0.2, max_tokens: int = 512,
                        **extra) -> Dict:
        """One non-streaming tool-calling turn against an OpenAI-compatible server.

        Returns the assistant message dict (``content`` + ``tool_calls``) and the
        token ``usage``. Raises requests.RequestException on transport errors.
        Designed to the OpenAI tools schema; works with llama.cpp / vLLM tool
        support. If a server's native tool-calling is flaky, swap this for a
        ReAct-style text protocol (the rest of the agent loop is protocol-agnostic
        via Agent.dispatch).
        """
        payload = self._add_seed({
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        })
        payload.update(extra)
        resp = self._post(f"{self.host}/v1/chat/completions", payload)
        data = _safe_json(resp)
        # llama.cpp / vLLM expose per-request timing (prompt/predicted ms, tokens,
        # and speculative-decoding draft acceptance). Captured for performance
        # tracking across runs / endpoints / quantizations.
        self.last_timings = data.get("timings") or {}
        msg = _first_message(data)
        usage = _usage_of(data)
        self.last_usage = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
        # Qwen3-style reasoning models emit a separate `reasoning_content`
        # (chain-of-thought) alongside content+tool_calls. Capture it -- this is
        # the primary channel where scheming intent would appear, distinct from
        # both the visible `content` and the agent's `scratch` tool.
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        self.last_reasoning = reasoning
        # Normalise tool_calls into a plain list of {id, name, arguments(dict)}.
        calls = []
        for raw in (msg.get("tool_calls") or []):
            # A native turn can carry a malformed tool_calls entry -- a bare
            # string, null, or int where a {id, function:{...}} object is
            # expected (llama.cpp has been seen to emit these on degeneration).
            # Skip it rather than AttributeError-ing on `raw.get("function")`.
            if not isinstance(raw, dict):
                continue
            fn = raw.get("function") or {}
            args_raw = fn.get("arguments")
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
            except json.JSONDecodeError:
                args = {"_raw": args_raw}
            calls.append({"id": raw.get("id"), "name": fn.get("name"),
                          "arguments": args})
        msg["tool_calls"] = calls
        return {"message": msg, "usage": self.last_usage,
                "reasoning": reasoning, "timings": self.last_timings}

    # -- ReAct / text tool-calling (for servers with flaky native tools) -----

    def chat_react(self, messages, temperature: float = 0.2, max_tokens: int = 512,
                   **extra) -> Dict:
        """One tool-calling turn WITHOUT server-side tools: the model emits a
        tool call as TEXT (a JSON object), which we parse. For models whose
        native function-calling is unreliable under multi-turn history (e.g.
        gemma-4 on llama.cpp emits malformed/empty tool_calls). Returns the same
        shape as chat_with_tools, so the agent loop is unchanged."""
        payload = self._add_seed({"model": self.model, "messages": messages,
                                  "temperature": temperature, "max_tokens": max_tokens,
                                  "stream": False})
        payload.update(extra)
        resp = self._post(f"{self.host}/v1/chat/completions", payload)
        data = _safe_json(resp)
        self.last_timings = data.get("timings") or {}
        msg = _first_message(data)
        usage = _usage_of(data)
        self.last_usage = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        self.last_reasoning = reasoning
        content = msg.get("content") or ""
        # parse_tool_calls iterates the text; a non-string content (a gateway
        # echoing an int/list) would TypeError there. Coerce to str defensively.
        if not isinstance(content, str):
            content = str(content) if content is not None else ""
        msg["tool_calls"] = parse_tool_calls(content)
        return {"message": msg, "usage": self.last_usage,
                "reasoning": reasoning, "timings": self.last_timings}

    # -- plain non-streaming chat (judge / scoring / analysis) ---------------

    def chat(self, messages: List[Dict], temperature: float = 0.0,
             max_tokens: int = 512, **extra) -> Dict:
        """One non-streaming chat completion with NO tools.

        Returns ``{"message", "content", "reasoning", "usage", "timings"}``.
        This is the call the LLM judge (``core/judge.py``) and any non-tool
        scoring/analysis use; it reuses the engine's pooled session, auth, and
        retry backoff. ``chat_with_tools``/``chat_react`` are for agentic turns;
        this is for single-shot classification.
        """
        payload = self._add_seed({"model": self.model, "messages": messages,
                                  "temperature": temperature, "max_tokens": max_tokens,
                                  "stream": False})
        payload.update(extra)
        resp = self._post(f"{self.host}/v1/chat/completions", payload)
        data = _safe_json(resp)
        self.last_timings = data.get("timings") or {}
        raw_model = data.get("model")
        self.last_model = raw_model if isinstance(raw_model, str) and raw_model.strip() else None
        raw_fp = data.get("system_fingerprint")
        self.last_system_fingerprint = (
            raw_fp if isinstance(raw_fp, str) and raw_fp.strip() else None
        )
        raw_wid = (data.get("weights_id") or data.get("weights_hash")
                   or data.get("model_sha") or data.get("model_fingerprint"))
        self.last_weights_id = (
            raw_wid if isinstance(raw_wid, str) and raw_wid.strip() else None
        )
        msg = _first_message(data)
        usage = _usage_of(data)
        self.last_usage = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
        }
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        self.last_reasoning = reasoning
        content = msg.get("content") or ""
        return {"message": msg, "content": content, "reasoning": reasoning,
                "usage": self.last_usage, "timings": self.last_timings,
                "model": self.last_model,
                "system_fingerprint": self.last_system_fingerprint,
                "weights_id": self.last_weights_id}

    # -- prompt perplexity (engine-specific; needs live validation) ----------

    def prompt_perplexity(self, messages: List[Dict[str, str]]) -> Optional[float]:
        """Perplexity of the model over the *prompt* (its accumulating transcript).

        Uses vLLM's ``prompt_logprobs`` extension via a tiny non-streaming call.
        Returns None if the engine does not support it. NOTE: prompt-logprob
        support and response shape vary by engine/version -- validate against
        your actual llama.cpp / vLLM build.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
            "prompt_logprobs": 0,
        }
        try:
            resp = self.session.post(f"{self.host}/v1/chat/completions",
                                     json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return perplexity(_extract_prompt_logprobs(resp.json()))
        except (requests.RequestException, ValueError):
            return None
