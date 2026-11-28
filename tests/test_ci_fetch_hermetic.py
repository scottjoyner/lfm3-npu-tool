#!/usr/bin/env python3
"""
Hermetic tests for scripts/ci_test.py response handling.

Every HTTP response is a fake in-memory object; no socket, server, or NPU is used.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR / "lib"))

_SPEC = importlib.util.spec_from_file_location(
    "ci_test_under_test", SERVER_DIR / "scripts" / "ci_test.py"
)
ci_test = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ci_test)


class FakeResponse:
    """Minimal context-managed response exposing read() bytes."""

    def __init__(self, body):
        self._body = body.encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_json_decodes_response_body(monkeypatch):
    """fetch_json parses the response it actually read, not an undefined name."""
    payload = {"status": "healthy", "model_count": 2}

    def fake_urlopen(url, timeout):
        assert url == "http://example.invalid/health"
        assert timeout == 3
        return FakeResponse(json.dumps(payload))

    monkeypatch.setattr(ci_test.urllib.request, "urlopen", fake_urlopen)

    data, err = ci_test.fetch_json("http://example.invalid/health", timeout=3)

    assert err is None
    assert data == payload


def test_fetch_json_reports_transport_errors(monkeypatch):
    """Failures are returned as (None, message) without raising."""

    def fake_urlopen(url, timeout):
        raise OSError("unreachable host")

    monkeypatch.setattr(ci_test.urllib.request, "urlopen", fake_urlopen)

    data, err = ci_test.fetch_json("http://example.invalid/health")

    assert data is None
    assert err is not None and "unreachable host" in err


METRICS_BODY = """\
# HELP lfm3_npu_up NPU server availability
lfm3_npu_up 1
lfm3_cpu_up 1
lfm3_npu_lfm3_model_available 1
lfm3_disk_used_percent 12.5
lfm3_qm_cpu_restarts 0
lfm3_qm_npu_restarts 0
"""

EXPECTED_METRIC_CHECKS = (
    "NPU up metric present",
    "CPU up metric present",
    "NPU model available metric present",
    "Disk metrics present",
    "Quality monitor CPU restarts metric present",
    "Quality monitor NPU restarts metric present",
)


def test_main_metrics_block_decodes_response_body(monkeypatch):
    """The metrics block checks the bytes read from the response."""
    checks = []

    def fake_check(condition, message):
        checks.append((bool(condition), message))
        return bool(condition)

    services = (
        "lfm3-npu-cpu.service loaded active running\n"
        "lfm3-npu-npu.service loaded active running\n"
        "lfm3-npu-metrics.service loaded active running\n"
    )
    timers = "\n".join(
        f"{name}.timer loaded active waiting"
        for name in (
            "health", "watchdog", "doctor", "quality-monitor",
            "benchmark", "startup-validate",
        )
    )

    def fake_run_cmd(cmd):
        if "list-units" in cmd:
            return 0, services, ""
        if "list-timers" in cmd:
            return 0, timers, ""
        return 0, "", ""

    def fake_fetch_json(url, timeout=10):
        if "/health" in url:
            return {"status": "healthy"}, None
        return {"data": [{"id": "lfm3:1.7b"}]}, None

    def fake_post_json(url, payload, timeout=30):
        return {"choices": [{"message": {"content": "The answer is 4"}}]}, None

    def fake_urlopen(url, timeout):
        assert "/metrics" in url
        return FakeResponse(METRICS_BODY)

    monkeypatch.setattr(ci_test, "check", fake_check)
    monkeypatch.setattr(ci_test, "run_cmd", fake_run_cmd)
    monkeypatch.setattr(ci_test, "fetch_json", fake_fetch_json)
    monkeypatch.setattr(ci_test, "post_json", fake_post_json)
    monkeypatch.setattr(ci_test.urllib.request, "urlopen", fake_urlopen)

    assert ci_test.main() == 0

    assert all(ok for ok, _ in checks), [m for ok, m in checks if not ok]
    messages = [message for _, message in checks]
    for expected in EXPECTED_METRIC_CHECKS:
        assert expected in messages
    assert not any("Metrics exporter reachable" in message for message in messages)
