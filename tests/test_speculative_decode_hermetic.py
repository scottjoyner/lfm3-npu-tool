#!/usr/bin/env python3
"""
Hermetic tests for lfm3_npu.speculative_decode.

No models, servers, or NPU hardware are involved: speculate() and verify()
are injected with fakes. Mirrors the canary_promotion hermetic tests and
guards every SpeculativeDecodingResult call site against the old keyword.
"""

import ast
import dataclasses
import sys
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR / "lib"))

from lfm3_npu.speculative_decode import (  # noqa: E402
    SpeculativeDecoder,
    SpeculativeDecodingResult,
)


@pytest.mark.parametrize(
    ("accepted", "main_token", "expected_accepted", "expected_rate"),
    [
        pytest.param(2, 5, 2, 1.0, id="all-accepted"),
        pytest.param(0, 9, 0, 0.0, id="all-declined"),
        pytest.param(1, 9, 2, 2 / 3, id="partially-accepted"),
    ],
)
def test_generate_constructs_result_with_injected_decoding(
    accepted, main_token, expected_accepted, expected_rate
):
    """generate() builds a valid result whether speculation is accepted or not."""
    decoder = SpeculativeDecoder(max_speculate_tokens=2)

    def fake_speculate(input_ids, num_tokens):
        return [5] * num_tokens

    def fake_verify(full_input, speculated_tokens):
        return accepted, main_token

    decoder.speculate = fake_speculate
    decoder.verify = fake_verify

    result = decoder.generate(prompt_tokens=[1, 2, 3], max_tokens=3)

    assert isinstance(result, SpeculativeDecodingResult)
    assert result.accepted_tokens == expected_accepted
    assert result.acceptance_rate == pytest.approx(expected_rate)
    assert result.total_tokens == len(result.tokens)
    assert result.total_tokens >= 3
    assert result.total_time_ms >= 0
    assert result.tokens_per_second > 0


def test_result_contract_declares_acceptance_rate():
    """The result dataclass defines acceptance_rate, not conversion_rate."""
    names = {field.name for field in dataclasses.fields(SpeculativeDecodingResult)}
    assert "acceptance_rate" in names
    assert "conversion_rate" not in names


@pytest.mark.parametrize("module_name", ["canary_promotion", "speculative_decode"])
def test_no_call_site_uses_conversion_rate_keyword(module_name):
    """No SpeculativeDecodingResult(...) call passes the removed keyword."""
    source_path = SERVER_DIR / "lib" / "lfm3_npu" / f"{module_name}.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    bad_lines = [
        call.lineno
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "SpeculativeDecodingResult"
        and any(kw.arg == "conversion_rate" for kw in call.keywords)
    ]
    assert bad_lines == [], f"{source_path.name} has conversion_rate= at {bad_lines}"


def test_generate_call_site_uses_acceptance_rate_keyword():
    """The result constructor is invoked with acceptance_rate explicitly."""
    source_path = SERVER_DIR / "lib" / "lfm3_npu" / "speculative_decode.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))

    calls = [
        call
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "SpeculativeDecodingResult"
    ]
    assert len(calls) == 1
    assert any(kw.arg == "acceptance_rate" for kw in calls[0].keywords)
