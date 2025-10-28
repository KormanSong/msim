import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.modules.setdefault("pandas", SimpleNamespace(DataFrame=lambda data: data))

from msimlib.fopdt import FOPDTModel, PIDSettings, simulate_step_response


class _DummySeries:
    def __init__(self, data):
        self._data = np.array(data, dtype=float)

    def to_numpy(self):
        return np.array(self._data, dtype=float)

    def max(self):
        return float(self._data.max())

    def min(self):
        return float(self._data.min())


class _DummyFrame:
    def __init__(self, data):
        lengths = {len(v) for v in data.values()}
        if len(lengths) != 1:
            raise ValueError(f"Column lengths mismatch: {lengths}")
        self._data = {k: np.array(v, dtype=float) for k, v in data.items()}

    def __getitem__(self, key):
        return _DummySeries(self._data[key])


@pytest.fixture
def dummy_pd(monkeypatch):
    frames = []

    def _build_frame(mapping):
        frame = _DummyFrame(mapping)
        frames.append(frame)
        return frame

    monkeypatch.setattr(
        "msimlib.fopdt.pd",
        SimpleNamespace(DataFrame=lambda data: _build_frame(data)),
        raising=False,
    )
    return frames


def test_step_time_beyond_duration_clamps_index(dummy_pd):
    model = FOPDTModel.default()
    pid = PIDSettings(ki=0.0, kp=0.2, kd=0.0)

    df, metrics = simulate_step_response(
        model,
        pid,
        start_setpoint=10.0,
        target_setpoint=80.0,
        duration=1.0,
        step_time=5.0,
        dt=0.1,
    )

    frame = dummy_pd[-1]
    assert math.isfinite(metrics["steady_state_error"])
    assert frame._data["setpoint"][-1] == pytest.approx(80.0)
    assert metrics["response_time"] != math.inf
    assert np.allclose(frame._data["output"], frame._data["measured_output"])


@pytest.mark.parametrize("gain_low, gain_high", [(1.5, 1.5), (3.5, 3.5)])
def test_actual_flow_reflects_interpolated_gain(dummy_pd, gain_low, gain_high):
    model = FOPDTModel(
        name="test",
        gain=2.0,
        tau=0.3,
        theta=0.0,
        initial_output=20.0,
        initial_input=20.0,
        theta_flow_low=0.0,
        theta_offset_low=0.0,
        theta_flow_high=100.0,
        theta_offset_high=0.0,
        gain_flow_low=0.0,
        gain_low=gain_low,
        gain_flow_high=100.0,
        gain_high=gain_high,
    ).stabilized()

    pid = PIDSettings(ki=1.0, kp=0.2, kd=0.0)

    simulate_step_response(
        model,
        pid,
        start_setpoint=20.0,
        target_setpoint=60.0,
        duration=4.0,
        step_time=0.0,
        dt=0.1,
    )

    frame = dummy_pd[-1]
    actual_flow = frame._data["actual_flow"]
    control = frame._data["control"]
    measured = frame._data["measured_output"]
    assert not np.allclose(actual_flow, frame._data["output"])
    assert np.any(control > 20.0)
    assert np.allclose(frame._data["output"], measured)


def test_actual_flow_changes_with_gain_settings(dummy_pd):
    pid = PIDSettings(ki=1.0, kp=0.3, kd=0.0)

    def run_with_gain(gain_value):
        model = FOPDTModel(
            name="test",
            gain=1.0,
            tau=0.3,
            theta=0.0,
            initial_output=30.0,
            initial_input=30.0,
            theta_flow_low=0.0,
            theta_offset_low=0.0,
            theta_flow_high=100.0,
            theta_offset_high=0.0,
            gain_flow_low=0.0,
            gain_low=gain_value,
            gain_flow_high=100.0,
            gain_high=gain_value,
        ).stabilized()

        simulate_step_response(
            model,
            pid,
            start_setpoint=30.0,
            target_setpoint=70.0,
            duration=6.0,
            step_time=0.5,
            dt=0.1,
        )
        frame = dummy_pd[-1]
        return frame._data["actual_flow"].copy()

    low_gain_flow = run_with_gain(1.0)
    high_gain_flow = run_with_gain(4.0)

    assert not np.allclose(low_gain_flow, high_gain_flow)


def test_process_variable_can_exceed_output_limits(dummy_pd):
    model = FOPDTModel(
        name="test",
        gain=1.0,
        tau=0.2,
        theta=0.0,
        initial_output=20.0,
        initial_input=20.0,
        theta_flow_low=0.0,
        theta_offset_low=0.0,
        theta_flow_high=100.0,
        theta_offset_high=0.0,
        gain_flow_low=0.0,
        gain_low=5.0,
        gain_flow_high=100.0,
        gain_high=5.0,
    ).stabilized()

    pid = PIDSettings(ki=5.0, kp=0.0, kd=0.0)

    simulate_step_response(
        model,
        pid,
        start_setpoint=20.0,
        target_setpoint=80.0,
        duration=3.0,
        step_time=0.0,
        dt=0.05,
    )

    frame = dummy_pd[-1]
    actual_flow = frame._data["actual_flow"]
    output = frame._data["output"]
    measured = frame._data["measured_output"]
    control = frame._data["control"]

    assert actual_flow.max() > 100.0
    assert output.max() > 100.0
    assert measured.max() > 100.0
    assert (control >= 0.0).all() and (control <= 100.0).all()


def test_sensor_noise_influences_measurements(dummy_pd):
    model = FOPDTModel.default()
    pid = PIDSettings(ki=1.0, kp=0.4, kd=0.05)

    simulate_step_response(
        model,
        pid,
        start_setpoint=30.0,
        target_setpoint=70.0,
        duration=5.0,
        step_time=0.5,
        dt=0.1,
        measurement_noise_std=0.0,
    )
    frame_clean = dummy_pd[-1]

    simulate_step_response(
        model,
        pid,
        start_setpoint=30.0,
        target_setpoint=70.0,
        duration=5.0,
        step_time=0.5,
        dt=0.1,
        measurement_noise_std=4.0,
        measurement_noise_seed=42,
    )
    frame_noisy = dummy_pd[-1]

    assert np.allclose(
        frame_clean._data["output"], frame_clean._data["measured_output"]
    )
    assert not np.allclose(
        frame_noisy._data["output"], frame_noisy._data["measured_output"]
    )
    assert not np.allclose(
        frame_clean._data["control"], frame_noisy._data["control"]
    )
