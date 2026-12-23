"""Unit tests for G2 sim-to-real alignment primitives."""

from __future__ import annotations

import pytest

from ufactory.grippers import (
    G2_STAGE_A_MEASURED_CYCLE_S,
    G2_STATUS_CAUGHT,
    G2_STATUS_MOVING,
    G2_STATUS_STOPPED,
    GRIPPER_G2_OPEN_GAP_M,
    G2CommandDelayBuffer,
    decode_g2_status,
    is_g2_object_caught,
    quantize_g2_gap_mm,
)


def test_g2_status_decode_and_caught_gate() -> None:
    assert decode_g2_status(0x00) == G2_STATUS_STOPPED
    assert decode_g2_status(0x05) == G2_STATUS_MOVING
    assert decode_g2_status(0x0E) == G2_STATUS_CAUGHT
    assert is_g2_object_caught(0x02) is True
    assert is_g2_object_caught(0x02, 28.0, max_gap_mm=40.0) is True
    assert is_g2_object_caught(0x02, 62.0, max_gap_mm=40.0) is False
    assert is_g2_object_caught(0x01, 28.0, max_gap_mm=40.0) is False
    assert G2_STAGE_A_MEASURED_CYCLE_S == pytest.approx(1.755)


def test_quantize_g2_gap_mm() -> None:
    assert quantize_g2_gap_mm(-3.2) == 0.0
    assert quantize_g2_gap_mm(28.4) == 28.0
    assert quantize_g2_gap_mm(28.6) == 29.0
    assert quantize_g2_gap_mm(99.0) == 84.0
    assert quantize_g2_gap_mm(28.3, step_mm=0.5) == 28.5
    with pytest.raises(ValueError, match="step_mm"):
        quantize_g2_gap_mm(30.0, step_mm=0.0)


def test_g2_command_delay_buffer() -> None:
    buf = G2CommandDelayBuffer(delay_steps=2, pad_compression_bias_m=0.002)
    assert buf.push(0.050) == pytest.approx(GRIPPER_G2_OPEN_GAP_M)
    assert buf.push(0.040) == pytest.approx(GRIPPER_G2_OPEN_GAP_M)
    assert buf.push(0.030) == pytest.approx(0.050)
    assert buf.effective_gap_m(0.028) == pytest.approx(0.030)
    assert buf.effective_gap_m(0.083) == pytest.approx(GRIPPER_G2_OPEN_GAP_M)
    buf.reset(0.060)
    assert buf.push(0.020) == pytest.approx(0.060)
    with pytest.raises(ValueError, match="delay_steps"):
        G2CommandDelayBuffer(delay_steps=-1)
