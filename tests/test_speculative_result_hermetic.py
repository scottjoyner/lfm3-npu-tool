#!/usr/bin/env python3
"""
Hermetic tests for SpeculativeDecodingResult construction.

Note: the module is named canary_promotion.py but currently contains the
speculative-decoding implementation; that naming mismatch is left untouched.
No models, servers, or NPU hardware are involved: decoding is injected.
"""

import dataclasses
import sys
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR / "lib"))

from lfm3_npu.canary_promotion import (  # noqa: E402
    SpeculativeDecoder,
    SpeculativeDecodingResult,
)


def test_result_contract_declares_acceptance_rate():
    """The result dataclass defines acceptance_rate, not conversion_rate."""
    names = {field.name for field in dataclasses.fields(SpeculativeDecodingResult)}
    assert "acceptance_rate" in names
    assert "conversion_rate" not in names


@pytest.mark.parametrize(
    ("accepted", "main_token", "expected_accepted", "expected_rate"),
    [
        pytest.param(2, 5, 2, 1.0, id="all-accepted"),
        pytest.param(0, 9, 0, 0.0, id="all-declined"),
        pytest.param(1, 9, 2, 2 / 3, id="partially-accepted"),
    ],
)
def test_generate_constructs_result_for_accepted_and_declined_tokens(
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
