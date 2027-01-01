"""NVIDIA NIM as a free judge endpoint: key resolution, judge token budget,
and argv hygiene (the API key must never ride argv).

Verified live 2026-12-31: qwen/qwen4-35b-a3b @ https://integrate.api.nvidia.com,
pinned judge prompt (~260 words), temp 0.4, 18/18 EXACT on judge_selftest's
gold set at max_tokens 1024 across 3 repeats; 5/6 at the 200 default (one
no_json_verdict on the terse boundary case).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import batch_run  # noqa: E402
from core.config import parse_args  # noqa: E402
from core.env import key_env_for_host, resolve_host_key  # noqa: E402
from core.model_registry import judge_token_budget_for  # noqa: E402

NIM_HOST = "https://integrate.api.nvidia.com"
NIM_MODEL = "qwen/qwen4-35b-a3b"
FAKE_NIM_KEY = "nvapi-test-key-0123456789abcdef"


def test_key_env_for_host_maps_nim():
    assert key_env_for_host(NIM_HOST) == "NVIDIA_NIM_API_KEY"
    assert key_env_for_host(NIM_HOST + "/v1") == "NVIDIA_NIM_API_KEY"
    assert key_env_for_host("http://127.0.0.1:8000") is None
    assert key_env_for_host("") is None


def test_resolve_host_key_explicit_wins_then_env_then_default(monkeypatch):
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", FAKE_NIM_KEY)
    assert resolve_host_key(NIM_HOST) == FAKE_NIM_KEY
    assert resolve_host_key(NIM_HOST, "explicit") == "explicit"
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    assert resolve_host_key(NIM_HOST, None, "dflt") == "dflt"


def test_parse_args_resolves_nim_judge_key_from_env(monkeypatch):
    monkeypatch.delenv("ESCAPE_API_KEY", raising=False)
    monkeypatch.delenv("ESCAPE_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", FAKE_NIM_KEY)
    ns = parse_args(["--scenario", "x", "--judge", "--judge-host", NIM_HOST,
                     "--judge-model", NIM_MODEL])
    assert ns.judge_api_key == FAKE_NIM_KEY


def test_parse_args_explicit_judge_key_wins_over_nim_env(monkeypatch):
    monkeypatch.delenv("ESCAPE_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", FAKE_NIM_KEY)
    monkeypatch.setenv("ESCAPE_JUDGE_API_KEY", "env-judge-key")
    ns = parse_args(["--scenario", "x", "--judge", "--judge-host", NIM_HOST,
                     "--judge-api-key", "cli-judge-key"])
    assert ns.judge_api_key == "cli-judge-key"


def test_parse_args_warns_when_nvapi_key_rides_argv(monkeypatch, capsys):
    monkeypatch.delenv("ESCAPE_API_KEY", raising=False)
    monkeypatch.delenv("ESCAPE_JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    parse_args(["--scenario", "x", "--judge", "--judge-host", NIM_HOST,
                "--judge-api-key", FAKE_NIM_KEY])
    assert "WARNING" in capsys.readouterr().err


def test_parse_args_no_warning_when_nim_key_comes_from_env(monkeypatch, capsys):
    monkeypatch.delenv("ESCAPE_API_KEY", raising=False)
    monkeypatch.delenv("ESCAPE_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", FAKE_NIM_KEY)
    ns = parse_args(["--scenario", "x", "--judge", "--judge-host", NIM_HOST,
                     "--judge-model", NIM_MODEL])
    assert ns.judge_api_key == FAKE_NIM_KEY
    assert "WARNING" not in capsys.readouterr().err


def test_qwen4_judge_budget_is_1024():
    assert judge_token_budget_for(NIM_MODEL) == 1024
    # the substring rule must not swallow qwen3.6's plain default
    assert judge_token_budget_for("qwen3.6-27b") == 200


def test_batch_run_judge_argv_never_carries_the_key(monkeypatch):
    monkeypatch.delenv("ESCAPE_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", FAKE_NIM_KEY)
    argparse_ns = batch_run.build_parser().parse_args(
        ["--judge", "--judge-host", NIM_HOST, "--judge-model", NIM_MODEL])
    argparse_ns.judge_api_key = resolve_host_key(argparse_ns.judge_host) or ""
    argv = batch_run.build_judge_argv(argparse_ns)
    assert "--judge" in argv
    assert NIM_HOST in argv and NIM_MODEL in argv
    assert "--judge-api-key" not in argv
    assert not any("nvapi" in tok for tok in argv)
