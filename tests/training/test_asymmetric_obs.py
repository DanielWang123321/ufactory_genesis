"""Unit tests for Asymmetric PPO actor-only observation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ufactory.training import (
    assert_actor_only_obs_group,
    assert_zero_privileged_leakage,
    find_forbidden_imports_in_tree,
)


def test_assert_actor_only_obs_group() -> None:
    pol = np.zeros((2, 33), dtype=np.float32)
    assert assert_actor_only_obs_group({"policy": pol}) is pol
    with pytest.raises(ValueError, match="missing required actor key"):
        assert_actor_only_obs_group({"obs": pol})
    with pytest.raises(ValueError, match="forbidden privileged keys"):
        assert_actor_only_obs_group({"policy": pol, "critic": np.zeros((2, 52))})


def test_assert_zero_privileged_leakage() -> None:
    pol = np.array([[1.0, 2.0]], dtype=np.float32)
    c_a = np.zeros((1, 4), dtype=np.float32)
    c_b = np.ones((1, 4), dtype=np.float32)

    assert_zero_privileged_leakage(lambda obs: obs["policy"] * 0.5, pol, critic_obs_a=c_a, critic_obs_b=c_b)
    with pytest.raises(AssertionError, match="leakage"):
        assert_zero_privileged_leakage(
            lambda obs: obs["policy"] + obs["critic"][:, :2],
            pol,
            critic_obs_a=c_a,
            critic_obs_b=c_b,
        )

    # Policy reusing a single float64 output buffer to leak critic obs must still be caught.
    reused_buf = np.empty(3, dtype=np.float64)

    def _reusing_leaker(obs: dict[str, np.ndarray]) -> np.ndarray:
        reused_buf[:] = obs["critic"][0, :3]
        return reused_buf

    with pytest.raises(AssertionError, match="leakage"):
        assert_zero_privileged_leakage(_reusing_leaker, pol, critic_obs_a=c_a, critic_obs_b=c_b)


def test_find_forbidden_imports_in_tree(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text("from examples.rl.sim2real_pick_place.box_geometry import X\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text(
        "import dev.rl.foo\nfrom examples.rl.other import Y\n",
        encoding="utf-8",
    )
    hits = find_forbidden_imports_in_tree(
        tmp_path,
        ("dev", "examples"),
        allowed_prefixes=("examples.rl.sim2real_pick_place",),
    )
    assert hits == [
        "bad.py:1: dev.rl.foo",
        "bad.py:2: examples.rl.other",
    ]
