"""FOPDT simulation helpers for the msim Streamlit demo."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd

PERCENT_MIN = 0.0
PERCENT_MAX = 100.0


def _clamp_percent(values: np.ndarray | float) -> np.ndarray | float:
    """Clamp values to the 0–100 % operating window."""

    return np.clip(values, PERCENT_MIN, PERCENT_MAX)


def _interpolate_dead_time(flow: float, model: FOPDTModel) -> float:
    flow_low = model.theta_flow_low
    flow_high = model.theta_flow_high
    theta_low = model.theta_offset_low
    theta_high = model.theta_offset_high
    if flow_high <= flow_low:
        return theta_low
    if flow <= flow_low:
        return theta_low
    if flow >= flow_high:
        return theta_high
    ratio = (flow - flow_low) / (flow_high - flow_low)
    return theta_low + ratio * (theta_high - theta_low)


def _interpolate_gain(flow: float, model: FOPDTModel) -> float:
    flow_low = model.gain_flow_low
    flow_high = model.gain_flow_high
    gain_low = model.gain_low
    gain_high = model.gain_high
    if flow_high <= flow_low:
        return gain_low if gain_low > 0 else model.gain
    if flow <= flow_low:
        return gain_low
    if flow >= flow_high:
        return gain_high
    ratio = (flow - flow_low) / (flow_high - flow_low)
    return gain_low + ratio * (gain_high - gain_low)


def _lookup_control_at(
    times: list[float],
    values: list[float],
    target_time: float,
) -> float:
    if target_time <= times[0]:
        return values[0]
    if target_time >= times[-1]:
        return values[-1]
    idx = bisect_left(times, target_time)
    if idx < len(times) and times[idx] == target_time:
        return values[idx]
    t1 = times[idx - 1]
    t2 = times[idx]
    u1 = values[idx - 1]
    u2 = values[idx]
    if t2 == t1:
        return u2
    weight = (target_time - t1) / (t2 - t1)
    return u1 + weight * (u2 - u1)


@dataclass
class FOPDTModel:
    """First-order plus dead-time model parameters."""

    name: str
    gain: float
    tau: float
    theta: float
    initial_output: float
    initial_input: float
    theta_flow_low: float = 0.0
    theta_offset_low: float = 0.0
    theta_flow_high: float = 100.0
    theta_offset_high: float = 0.0
    gain_flow_low: float = 0.0
    gain_low: float = 1.0
    gain_flow_high: float = 100.0
    gain_high: float = 1.0

    def stabilized(self) -> "FOPDTModel":
        """Return a sanitized copy with safe dynamics and clamped IO."""

        tau = max(self.tau, 1e-3)
        theta = max(self.theta, 0.0)
        flow_low = float(np.clip(self.theta_flow_low, 0.0, 100.0))
        flow_high = float(np.clip(self.theta_flow_high, 0.0, 100.0))
        if flow_high <= flow_low:
            flow_high = min(100.0, flow_low + 1.0)
        theta_offset_low = float(self.theta_offset_low)
        theta_offset_high = float(self.theta_offset_high)
        gain_flow_low = float(np.clip(self.gain_flow_low, 0.0, 100.0))
        gain_flow_high = float(np.clip(self.gain_flow_high, 0.0, 100.0))
        if gain_flow_high <= gain_flow_low:
            gain_flow_high = min(100.0, gain_flow_low + 1.0)
        gain_low = max(self.gain_low, 0.0)
        gain_high = max(self.gain_high, 0.0)
        return FOPDTModel(
            name=self.name,
            gain=self.gain,
            tau=tau,
            theta=theta,
            initial_output=float(self.initial_output),
            initial_input=float(_clamp_percent(self.initial_input)),
            theta_flow_low=flow_low,
            theta_offset_low=theta_offset_low,
            theta_flow_high=flow_high,
            theta_offset_high=theta_offset_high,
            gain_flow_low=gain_flow_low,
            gain_low=gain_low,
            gain_flow_high=gain_flow_high,
            gain_high=gain_high,
        )

    @classmethod
    def default(
        cls,
        *,
        name: str = "Default model",
        gain: float = 2.0,
        tau: float = 0.3,
        theta: float = 0.1,
        initial_output: float = 0.0,
        initial_input: float = 0.0,
        theta_flow_low: float = 10.0,
        theta_offset_low: float = 0.2,
        theta_flow_high: float = 80.0,
        theta_offset_high: float = 0.0,
        gain_flow_low: float = 10.0,
        gain_low: float = 2.0,
        gain_flow_high: float = 80.0,
        gain_high: float = 1.2,
    ) -> "FOPDTModel":
        """Convenience constructor for the default configuration."""

        return cls(
            name=name,
            gain=gain,
            tau=tau,
            theta=theta,
            initial_output=initial_output,
            initial_input=initial_input,
            theta_flow_low=theta_flow_low,
            theta_offset_low=theta_offset_low,
            theta_flow_high=theta_flow_high,
            theta_offset_high=theta_offset_high,
            gain_flow_low=gain_flow_low,
            gain_low=gain_low,
            gain_flow_high=gain_flow_high,
            gain_high=gain_high,
        ).stabilized()


@dataclass
class PIDSettings:
    """Gains for the I-PD controller (integral on error, P/D on PV)."""

    ki: float
    kp: float
    kd: float


def simulate_step_response(
    model: FOPDTModel,
    pid: PIDSettings,
    *,
    start_setpoint: float,
    target_setpoint: float,
    duration: float,
    step_time: float = 0.0,
    dt: float = 0.04,
    measurement_noise_std: float = 0.0,
    measurement_noise_seed: int | None = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Simulate a step response for the provided model and PID configuration.

    Sensor noise is applied as zero-mean Gaussian perturbation to the measured
    process variable; the controller reacts to the noisy signal while the
    underlying plant state remains noise-free.
    """

    duration = max(duration, dt)
    dt = max(dt, 1e-3)
    times = np.arange(0.0, duration + dt, dt)

    start_setpoint = float(start_setpoint)
    target_setpoint = float(target_setpoint)
    step_time = max(step_time, 0.0)

    measurement_noise_std = max(float(measurement_noise_std), 0.0)
    rng = np.random.default_rng(measurement_noise_seed) if measurement_noise_std > 0 else None

    setpoints = np.full_like(times, start_setpoint)
    step_index = int(np.searchsorted(times, step_time, side="left"))
    # Clamp index when the requested step time exceeds the simulated window
    clamped_step_index = min(step_index, len(times) - 1)
    setpoints[clamped_step_index:] = target_setpoint

    ki = max(pid.ki, 0.0)
    kp = max(pid.kp, 0.0)
    kd = max(pid.kd, 0.0)

    y = float(model.initial_output)
    u_ss = float(np.clip(model.initial_input, PERCENT_MIN, PERCENT_MAX))
    y_ss = y

    y_meas_prev = y
    y_meas_prev2 = y
    u_prev = u_ss

    outputs: list[float] = []
    measurements: list[float] = []
    controls: list[float] = []
    ideal_outputs: list[float] = []

    control_times: list[float] = [0.0]
    control_values: list[float] = [u_ss]
    max_offset = max(model.theta_offset_low, model.theta_offset_high)
    min_offset = min(model.theta_offset_low, model.theta_offset_high)
    max_theta = max(model.theta + max_offset, model.theta)
    min_theta = max(0.0, model.theta + min_offset)
    if max_theta < min_theta:
        max_theta = min_theta

    for t, sp in zip(times, setpoints):
        y_true_before = y

        theta_offset = _interpolate_dead_time(y_true_before, model)
        theta_effective = model.theta + theta_offset
        theta_effective = float(np.clip(theta_effective, min_theta, max_theta))
        target_time = t - theta_effective
        u_delayed = _lookup_control_at(control_times, control_values, target_time)

        gain_effective = _interpolate_gain(y_true_before, model)
        if gain_effective <= 0.0:
            gain_effective = model.gain

        noise = rng.normal(0.0, measurement_noise_std) if rng else 0.0
        y_meas = y_true_before + noise

        error = sp - y_meas
        pv_first_diff = y_meas - y_meas_prev
        pv_second_diff = y_meas - 2 * y_meas_prev + y_meas_prev2

        delta_u = ki * error * dt - kp * pv_first_diff - (kd / dt) * pv_second_diff
        u = u_prev + delta_u
        u = float(np.clip(u, PERCENT_MIN, PERCENT_MAX))

        control_times.append(t)
        control_values.append(u)
        # Trim control history older than maximum delay window
        min_allowed_time = t - (max_theta + dt)
        while len(control_times) > 2 and control_times[1] < min_allowed_time:
            control_times.pop(0)
            control_values.pop(0)

        dydt = (-(y_true_before - y_ss) + gain_effective * (u_delayed - u_ss)) / model.tau

        y = float(y + dydt * dt)
        y_meas_prev2 = y_meas_prev
        y_meas_prev = y_meas
        u_prev = u

        outputs.append(y_true_before)
        measurements.append(y_meas)
        controls.append(u)
        ideal_y = float(y_ss + gain_effective * (u - u_ss))
        ideal_outputs.append(ideal_y)

    df = pd.DataFrame(
        {
            "time": times,
            "setpoint": setpoints,
            "control": controls,
            "output": outputs,
            "measured_output": measurements,
            "actual_flow": ideal_outputs,
        }
    )

    metrics = _summarise_response(
        df,
        step_time=times[clamped_step_index],
        final_setpoint=target_setpoint,
    )
    return df, metrics


def _summarise_response(
    response: pd.DataFrame,
    *,
    step_time: float,
    final_setpoint: float,
) -> Dict[str, float]:
    output = response["output"].to_numpy()
    time = response["time"].to_numpy()
    initial = float(output[0])
    final_value = float(output[-1])
    delta = final_value - initial

    peak = float(output.max())
    trough = float(output.min())

    if delta > 0:
        overshoot = max(0.0, peak - final_value)
    else:
        overshoot = max(0.0, final_value - trough)

    tolerance = max(0.5, 0.02 * abs(delta) if delta != 0 else 1.0)
    settling_time = np.nan

    post_step_indices = np.where(time >= step_time)[0]
    for idx in post_step_indices:
        window = output[idx:]
        if np.all(np.abs(window - final_value) <= tolerance):
            settling_time = float(time[idx] - step_time)
            break

    response_time = np.nan
    if delta != 0:
        if delta > 0:
            threshold = 0.98 * final_setpoint
            candidates = np.where(output >= threshold)[0]
        else:
            threshold = 1.02 * final_setpoint
            candidates = np.where(output <= threshold)[0]
        candidates = candidates[time[candidates] >= step_time] if candidates.size else candidates
        if candidates.size:
            response_time = float(time[int(candidates[0])] - step_time)

    steady_state_error = float(final_setpoint - final_value)

    return {
        "final_output": final_value,
        "steady_state_error": steady_state_error,
        "overshoot": overshoot,
        "settling_time": settling_time,
        "response_time": response_time,
    }
