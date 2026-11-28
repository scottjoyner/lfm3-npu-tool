#!/usr/bin/env python3
"""
Hermetic tests for auto-scaler configuration defaults and threshold decisions.

All state is confined to pytest tmp_path; metrics are synthetic and injected by
patching _collect_metrics, so no NPU, server, or host metrics are involved.
"""

import inspect
import sys
from pathlib import Path

import pytest

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR / "lib"))

from lfm3_npu.auto_scaler import (  # noqa: E402
    AutoScaler,
    ScalingAction,
    ScalingDecision,
    ScalingMetrics,
    ScalingPolicy,
)


MUTABLE_TYPES = (list, dict, set, bytearray)


def _assert_no_mutable_defaults(func):
    """Fail if any parameter default is a shared mutable object."""
    for name, param in inspect.signature(func).parameters.items():
        assert not isinstance(param.default, MUTABLE_TYPES), (
            f"{func.__name__} parameter {name!r} has mutable default {param.default!r}"
        )


def _scaler(tmp_path, name, policy=None):
    return AutoScaler(policy=policy, storage_path=str(tmp_path / name))


def _inject(scaler, **metrics):
    """Replace metric collection with a fixed synthetic sample."""
    sample = ScalingMetrics(**metrics)

    def collect():
        return sample

    scaler._collect_metrics = collect
    return sample


def test_scaling_policy_defaults_are_immutable(tmp_path):
    """No auto-scaler constructor uses a mutable default argument."""
    _assert_no_mutable_defaults(ScalingPolicy)
    _assert_no_mutable_defaults(ScalingMetrics)
    _assert_no_mutable_defaults(ScalingDecision)
    _assert_no_mutable_defaults(AutoScaler.__init__)

    policy = ScalingPolicy()
    assert policy.to_dict() == {
        "min_replicas": 1,
        "max_replicas": 10,
        "target_cpu_percent": 70.0,
        "target_memory_percent": 80.0,
        "target_queue_depth": 10,
        "target_latency_p95_ms": 1000.0,
        "max_error_rate": 0.05,
        "scale_up_cooldown_seconds": 60,
        "scale_down_cooldown_seconds": 300,
        "evaluation_interval_seconds": 30,
    }


def test_default_policies_and_timestamps_are_per_instance(tmp_path):
    """Defaults are created fresh; mutating one instance cannot affect another."""
    first = _scaler(tmp_path, "first.json")
    second = _scaler(tmp_path, "second.json")

    assert first.get_policy() is not second.get_policy()
    first.get_policy().target_cpu_percent = 12.5
    assert second.get_policy().target_cpu_percent == 70.0

    m1, m2 = ScalingMetrics(), ScalingMetrics()
    assert m1.timestamp != m2.timestamp  # default_factory, not a shared float


def test_queue_depth_over_target_triggers_scale_up(tmp_path):
    """A synthetic queue depth above target picks SCALE_UP once."""
    scaler = _scaler(tmp_path, "up.json")
    _inject(scaler, queue_depth=11)
    decision = scaler.evaluate()

    assert decision.action is ScalingAction.SCALE_UP
    assert decision.current_replicas == 2
    assert decision.target_replicas == 2
    assert "Queue depth 11 > 10" in decision.reason

    # Cooldown blocks an immediate second scale-up.
    again = scaler.evaluate()
    assert again.action is ScalingAction.NO_CHANGE
    assert again.target_replicas == 2


def test_error_rate_over_threshold_triggers_scale_up(tmp_path):
    """Error rate is compared against the configured threshold."""
    scaler = _scaler(tmp_path, "error.json")
    _inject(scaler, error_rate=0.06)
    decision = scaler.evaluate()
    assert decision.action is ScalingAction.SCALE_UP
    assert "Error rate" in decision.reason


def test_scale_down_requires_all_metrics_low(tmp_path):
    """One high metric prevents scale-down; uniformly low metrics allow it."""
    scaler = _scaler(tmp_path, "down.json")
    scaler.scale_up()
    scaler.scale_up()
    assert scaler.get_status()["current_replicas"] == 3

    _inject(scaler, latency_p95_ms=900.0)  # below 1000 but above 50% threshold
    assert scaler.evaluate().action is ScalingAction.NO_CHANGE
    assert scaler.get_status()["current_replicas"] == 3

    _inject(scaler, cpu_percent=1.0, memory_percent=2.0, queue_depth=0,
            latency_p95_ms=10.0, error_rate=0.0)
    decision = scaler.evaluate()
    assert decision.action is ScalingAction.SCALE_DOWN
    assert decision.target_replicas == 2
    assert "well below thresholds" in decision.reason


def test_scale_down_stops_at_min_replicas(tmp_path):
    """The min_replicas floor is respected."""
    scaler = _scaler(tmp_path, "floor.json", policy=ScalingPolicy(min_replicas=1, max_replicas=5))
    _inject(scaler, cpu_percent=0.0, memory_percent=0.0, queue_depth=0,
            latency_p95_ms=0.0, error_rate=0.0)
    assert scaler.evaluate().action is ScalingAction.NO_CHANGE
    assert scaler.get_status()["current_replicas"] == 1


def test_storage_is_confined_to_tmp_path(tmp_path):
    """Persistence round-trips within tmp_path without touching the home dir."""
    storage = tmp_path / "nested" / "autoscaler.json"
    scaler = AutoScaler(storage_path=str(storage))
    scaler.scale_up()

    assert storage.is_file()
    reloaded = AutoScaler(storage_path=str(storage))
    assert reloaded.get_status()["current_replicas"] == 2
