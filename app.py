from __future__ import annotations

from copy import deepcopy
import math

import altair as alt
import streamlit as st

from msimlib import FOPDTModel, PIDSettings, simulate_step_response
from msimlib.config import load_defaults, save_defaults


def _render_response_chart(df):
    base = alt.Chart(df).encode(x="time:Q")
    setpoint = base.mark_line(color="#1f77b4", strokeDash=[4, 2]).encode(y="setpoint:Q")
    measured = base.mark_line(color="#ff7f0e").encode(y="measured_output:Q")
    actual = base.mark_line(color="#d62728", strokeDash=[2, 1]).encode(y="output:Q")
    ideal = base.mark_line(color="#9467bd", strokeDash=[6, 3]).encode(y="actual_flow:Q")
    control = base.mark_line(color="#2ca02c", strokeDash=[2, 2]).encode(y="control:Q")
    chart = alt.layer(setpoint, measured, actual, ideal, control).properties(width="container", height=320)
    st.altair_chart(chart, use_container_width=True)


def _format_time(value: float | None) -> str:
    if value is None:
        return "–"
    if isinstance(value, float) and math.isnan(value):
        return "–"
    return f"{value:.2f}s"


def _render_metrics(metrics):
    st.subheader("Response Metrics")
    cols = st.columns(5)
    cols[0].metric("Final output", f"{metrics['final_output']:.2f}%")
    cols[1].metric("Steady-state error", f"{metrics['steady_state_error']:.2f}%")
    cols[2].metric("Settling time", _format_time(metrics.get("settling_time")))
    cols[3].metric("Response time", _format_time(metrics.get("response_time")))
    cols[4].metric("Overshoot", f"{metrics['overshoot']:.2f}%")


def main() -> None:
    st.set_page_config(page_title="msim PID Explorer", layout="wide")
    config_result = load_defaults()
    defaults = config_result.config

    flash = st.session_state.pop("config_flash", None)
    if flash:
        st.success(flash)

    if config_result.error:
        st.warning(
            "User defaults could not be applied; using built-in values instead. "
            f"Details: {config_result.error}"
        )

    st.title("FOPDT PID Explorer")
    base_tau = defaults["plant"]["tau"]
    base_theta = defaults["plant"]["theta"]
    st.write(
        "Interactively explore how a first-order plus dead-time plant with baseline "
        f"τ = {base_tau:.2f} s and θ = {base_theta:.2f} s reacts to step setpoint changes "
        "under different PID gains. Dead-time offsets adjust this baseline as the flow changes."
        
        "The process is assumed to be at steady state with the initial setpoint prior to the step change."
    )

    limits = defaults.get("limits", {})

    def slider_params(section: str, field: str, default_value: float) -> tuple[float, float, float, float]:
        section_limits = limits.get(section, {}) if isinstance(limits, dict) else {}
        field_limits = section_limits.get(field, {}) if isinstance(section_limits, dict) else {}
        min_val = float(field_limits.get("min", 0.0))
        max_val = float(field_limits.get("max", min_val + 1.0))
        if max_val < min_val:
            min_val, max_val = max_val, min_val
        span = max_val - min_val
        step = span / 50 if span > 0 else 1.0
        step = max(step, 1e-3)
        clamped_default = float(min(max(default_value, min_val), max_val))
        return min_val, max_val, step, clamped_default

    with st.sidebar:
        st.header("Plant Model")
        plant_defaults = defaults["plant"]
        sensor_defaults = defaults.get("sensor", {})
        base_gain_default = float(plant_defaults.get("gain", 1.0))
        tau_min, tau_max, tau_step, tau_default = slider_params(
            "plant", "tau", float(plant_defaults["tau"])
        )
        theta_min, theta_max, theta_step, theta_default = slider_params(
            "plant", "theta", float(plant_defaults["theta"])
        )
        tau = st.slider(
            "Time constant τ (s)",
            tau_min,
            tau_max,
            tau_default,
            step=tau_step,
            format="%.3f",
        )
        theta = st.slider(
            "Dead time θ (s)",
            theta_min,
            theta_max,
            theta_default,
            step=theta_step,
            format="%.3f",
        )
        theta_flow_low_min, theta_flow_low_max, theta_flow_low_step, theta_flow_low_default = slider_params(
            "plant", "theta_flow_low", float(plant_defaults.get("theta_flow_low", 10.0))
        )
        theta_flow_high_min, theta_flow_high_max, theta_flow_high_step, theta_flow_high_default = slider_params(
            "plant", "theta_flow_high", float(plant_defaults.get("theta_flow_high", 80.0))
        )
        theta_offset_low_min, theta_offset_low_max, theta_offset_low_step, theta_offset_low_default = slider_params(
            "plant", "theta_offset_low", float(plant_defaults.get("theta_offset_low", 0.2))
        )
        theta_offset_high_min, theta_offset_high_max, theta_offset_high_step, theta_offset_high_default = slider_params(
            "plant", "theta_offset_high", float(plant_defaults.get("theta_offset_high", 0.0))
        )
        theta_flow_low = st.slider(
            "Low-flow threshold (%)",
            theta_flow_low_min,
            theta_flow_low_max,
            theta_flow_low_default,
            step=theta_flow_low_step,
            format="%.3f",
        )
        theta_offset_low = st.slider(
            "Dead time offset at low flow (s)",
            theta_offset_low_min,
            theta_offset_low_max,
            theta_offset_low_default,
            step=theta_offset_low_step,
            format="%.3f",
        )
        theta_flow_high = st.slider(
            "High-flow threshold (%)",
            theta_flow_high_min,
            theta_flow_high_max,
            theta_flow_high_default,
            step=theta_flow_high_step,
            format="%.3f",
        )
        theta_offset_high = st.slider(
            "Dead time offset at high flow (s)",
            theta_offset_high_min,
            theta_offset_high_max,
            theta_offset_high_default,
            step=theta_offset_high_step,
            format="%.3f",
        )
        if theta_flow_high <= theta_flow_low:
            min_increment = max(theta_flow_high_step, 1e-3)
            theta_flow_high = min(theta_flow_high_max, theta_flow_low + min_increment)
        if theta_flow_high <= theta_flow_low:
            min_decrement = max(theta_flow_low_step, 1e-3)
            theta_flow_low = max(theta_flow_low_min, theta_flow_high - min_decrement)

        gain_flow_low_min, gain_flow_low_max, gain_flow_low_step, gain_flow_low_default = slider_params(
            "plant", "gain_flow_low", float(plant_defaults.get("gain_flow_low", 10.0))
        )
        gain_low_min, gain_low_max, gain_low_step, gain_low_default = slider_params(
            "plant", "gain_low", float(plant_defaults.get("gain_low", base_gain_default))
        )
        gain_flow_high_min, gain_flow_high_max, gain_flow_high_step, gain_flow_high_default = slider_params(
            "plant", "gain_flow_high", float(plant_defaults.get("gain_flow_high", 80.0))
        )
        gain_high_min, gain_high_max, gain_high_step, gain_high_default = slider_params(
            "plant", "gain_high", float(plant_defaults.get("gain_high", base_gain_default))
        )
        gain_flow_low = st.slider(
            "Gain low threshold (%)",
            gain_flow_low_min,
            gain_flow_low_max,
            gain_flow_low_default,
            step=gain_flow_low_step,
            format="%.3f",
        )
        gain_low_value = st.slider(
            "Gain at low flow",
            gain_low_min,
            gain_low_max,
            gain_low_default,
            step=gain_low_step,
            format="%.3f",
        )
        gain_flow_high = st.slider(
            "Gain high threshold (%)",
            gain_flow_high_min,
            gain_flow_high_max,
            gain_flow_high_default,
            step=gain_flow_high_step,
            format="%.3f",
        )
        gain_high_value = st.slider(
            "Gain at high flow",
            gain_high_min,
            gain_high_max,
            gain_high_default,
            step=gain_high_step,
            format="%.3f",
        )
        if gain_flow_high <= gain_flow_low:
            min_increment = max(gain_flow_high_step, 1e-3)
            gain_flow_high = min(gain_flow_high_max, gain_flow_low + min_increment)
        if gain_flow_high <= gain_flow_low:
            min_decrement = max(gain_flow_low_step, 1e-3)
            gain_flow_low = max(gain_flow_low_min, gain_flow_high - min_decrement)

        st.header("PID Controller")
        pid_defaults = defaults["pid"]
        ki_min, ki_max, ki_step, ki_default = slider_params(
            "pid", "ki", float(pid_defaults["ki"])
        )
        kp_min, kp_max, kp_step, kp_default = slider_params(
            "pid", "kp", float(pid_defaults["kp"])
        )
        kd_min, kd_max, kd_step, kd_default = slider_params(
            "pid", "kd", float(pid_defaults["kd"])
        )
        ki = st.slider(
            "Ki",
            ki_min,
            ki_max,
            ki_default,
            step=ki_step,
            format="%.3f",
        )
        kp = st.slider(
            "Kp (PV gain)",
            kp_min,
            kp_max,
            kp_default,
            step=kp_step,
            format="%.3f",
        )
        kd = st.slider(
            "Kd (PV derivative)",
            kd_min,
            kd_max,
            kd_default,
            step=kd_step,
            format="%.3f",
        )

        st.header("Step Test")
        step_defaults = defaults["step"]
        start_min, start_max, start_step, start_default = slider_params(
            "step", "start", float(step_defaults["start"])
        )
        target_min, target_max, target_step, target_default = slider_params(
            "step", "target", float(step_defaults["target"])
        )
        duration_min, duration_max, duration_step, duration_default = slider_params(
            "step", "duration", float(step_defaults["duration"])
        )
        step_time_min, step_time_max, step_time_step, step_time_default = slider_params(
            "step", "step_time", float(step_defaults["step_time"])
        )
        rate_min, rate_max, rate_step, rate_default = slider_params(
            "step", "sample_rate_hz", float(step_defaults["sample_rate_hz"])
        )
        start_set = st.slider(
            "Initial setpoint (%)",
            start_min,
            start_max,
            start_default,
            step=start_step,
            format="%.3f",
        )
        target_set = st.slider(
            "Target setpoint (%)",
            target_min,
            target_max,
            target_default,
            step=target_step,
            format="%.3f",
        )
        duration = st.slider(
            "Simulation horizon (s)",
            duration_min,
            duration_max,
            duration_default,
            step=duration_step,
            format="%.3f",
        )
        step_time = st.slider(
            "Step time (s)",
            step_time_min,
            step_time_max,
            step_time_default,
            step=step_time_step,
            format="%.3f",
        )
        sample_rate_hz = st.slider(
            "Sample rate (Hz)",
            rate_min,
            rate_max,
            rate_default,
            step=rate_step,
            format="%.3f",
        )
        dt = float(1.0 / sample_rate_hz)

        noise_min, noise_max, noise_step, noise_default = slider_params(
            "sensor", "noise_std", float(sensor_defaults.get("noise_std", 0.0))
        )
        sensor_noise_std = st.slider(
            "Sensor noise σ (%)",
            noise_min,
            noise_max,
            noise_default,
            step=noise_step,
            format="%.3f",
        )
        seed_default = sensor_defaults.get("noise_seed")
        seed_placeholder = "" if seed_default is None else str(int(seed_default))
        seed_input = st.text_input("Sensor noise seed (optional)", value=seed_placeholder)
        seed_stripped = seed_input.strip()
        if seed_stripped:
            try:
                noise_seed = int(seed_stripped)
            except ValueError:
                st.warning("Sensor noise seed must be an integer; ignoring input.")
                noise_seed = None
        else:
            noise_seed = None

        fallback_gain = float(
            max(
                float(plant_defaults.get("gain", 0.0)),
                gain_low_value,
                gain_high_value,
                1e-6,
            )
        )

        if st.button("Save as new defaults"):
            current_config = {
                "plant": {
                    "gain": float(fallback_gain),
                    "tau": float(tau),
                    "theta": float(theta),
                    "theta_flow_low": float(theta_flow_low),
                    "theta_offset_low": float(theta_offset_low),
                    "theta_flow_high": float(theta_flow_high),
                    "theta_offset_high": float(theta_offset_high),
                    "gain_flow_low": float(gain_flow_low),
                    "gain_low": float(gain_low_value),
                    "gain_flow_high": float(gain_flow_high),
                    "gain_high": float(gain_high_value),
                },
                "pid": {
                    "ki": float(ki),
                    "kp": float(kp),
                    "kd": float(kd),
                },
                "step": {
                    "start": float(start_set),
                    "target": float(target_set),
                    "duration": float(duration),
                    "step_time": float(step_time),
                    "sample_rate_hz": float(sample_rate_hz),
                },
                "sensor": {
                    "noise_std": float(sensor_noise_std),
                    "noise_seed": noise_seed,
                },
                "limits": deepcopy(defaults.get("limits", {})),
            }
            try:
                save_defaults(current_config)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to save defaults: {exc}")
            else:
                st.session_state["config_flash"] = "Defaults saved."
                st.rerun()

    def format_value(value: float) -> str:
        return f"{value:.3f}"

    def format_range(min_val: float, max_val: float) -> str:
        return f"{min_val:.3f} – {max_val:.3f}"

    def format_seed(seed: int | None) -> str:
        return "–" if seed is None else str(int(seed))

    st.subheader("Current Settings Snapshot")
    summary_rows = [
        {"Group": "Plant", "Parameter": "Tau", "Value": format_value(tau), "Range": format_range(tau_min, tau_max)},
        {"Group": "Plant", "Parameter": "Theta", "Value": format_value(theta), "Range": format_range(theta_min, theta_max)},
        {
            "Group": "Plant",
            "Parameter": "Low flow threshold",
            "Value": format_value(theta_flow_low) + " %",
            "Range": format_range(theta_flow_low_min, theta_flow_low_max) + " %",
        },
        {
            "Group": "Plant",
            "Parameter": "Dead time offset @ low flow",
            "Value": format_value(theta_offset_low) + " s",
            "Range": format_range(theta_offset_low_min, theta_offset_low_max) + " s",
        },
        {
            "Group": "Plant",
            "Parameter": "High flow threshold",
            "Value": format_value(theta_flow_high) + " %",
            "Range": format_range(theta_flow_high_min, theta_flow_high_max) + " %",
        },
        {
            "Group": "Plant",
            "Parameter": "Dead time offset @ high flow",
            "Value": format_value(theta_offset_high) + " s",
            "Range": format_range(theta_offset_high_min, theta_offset_high_max) + " s",
        },
        {
            "Group": "Plant",
            "Parameter": "Gain low threshold",
            "Value": format_value(gain_flow_low) + " %",
            "Range": format_range(gain_flow_low_min, gain_flow_low_max) + " %",
        },
        {
            "Group": "Plant",
            "Parameter": "Gain @ low flow",
            "Value": format_value(gain_low_value),
            "Range": format_range(gain_low_min, gain_low_max),
        },
        {
            "Group": "Plant",
            "Parameter": "Gain high threshold",
            "Value": format_value(gain_flow_high) + " %",
            "Range": format_range(gain_flow_high_min, gain_flow_high_max) + " %",
        },
        {
            "Group": "Plant",
            "Parameter": "Gain @ high flow",
            "Value": format_value(gain_high_value),
            "Range": format_range(gain_high_min, gain_high_max),
        },
        {"Group": "Controller", "Parameter": "Ki", "Value": format_value(ki), "Range": format_range(ki_min, ki_max)},
        {"Group": "Controller", "Parameter": "Kp", "Value": format_value(kp), "Range": format_range(kp_min, kp_max)},
        {"Group": "Controller", "Parameter": "Kd", "Value": format_value(kd), "Range": format_range(kd_min, kd_max)},
        {"Group": "Step", "Parameter": "Initial setpoint", "Value": format_value(start_set), "Range": format_range(start_min, start_max)},
        {"Group": "Step", "Parameter": "Target setpoint", "Value": format_value(target_set), "Range": format_range(target_min, target_max)},
        {"Group": "Step", "Parameter": "Duration", "Value": format_value(duration), "Range": format_range(duration_min, duration_max)},
        {"Group": "Step", "Parameter": "Step time", "Value": format_value(step_time), "Range": format_range(step_time_min, step_time_max)},
        {
            "Group": "Step",
            "Parameter": "Sample rate",
            "Value": format_value(sample_rate_hz) + " Hz",
            "Range": format_range(rate_min, rate_max) + " Hz",
        },
        {
            "Group": "Sensor",
            "Parameter": "Noise σ",
            "Value": format_value(sensor_noise_std),
            "Range": format_range(noise_min, noise_max),
        },
        {
            "Group": "Sensor",
            "Parameter": "Noise seed",
            "Value": format_seed(noise_seed),
            "Range": "–",
        },
    ]
    st.table(summary_rows)

    initial_level = float(start_set)
    model = FOPDTModel(
        name="User-defined",
        gain=fallback_gain,
        tau=tau,
        theta=theta,
        initial_output=initial_level,
        initial_input=initial_level,
        theta_flow_low=theta_flow_low,
        theta_offset_low=theta_offset_low,
        theta_flow_high=theta_flow_high,
        theta_offset_high=theta_offset_high,
        gain_flow_low=gain_flow_low,
        gain_low=gain_low_value,
        gain_flow_high=gain_flow_high,
        gain_high=gain_high_value,
    ).stabilized()
    pid = PIDSettings(ki=ki, kp=kp, kd=kd)

    response, metrics = simulate_step_response(
        model,
        pid,
        start_setpoint=start_set,
        target_setpoint=target_set,
        duration=duration,
        step_time=step_time,
        dt=dt,
        measurement_noise_std=sensor_noise_std,
        measurement_noise_seed=noise_seed,
    )

    st.subheader("Model Parameters")
    st.write(
        f"Process gain interpolates between {model.gain_low:.3f} and {model.gain_high:.3f}. "
        f"Tau: {model.tau:.3f}s, theta: {model.theta:.3f}s. "
        f"Initial steady state setpoint: {start_set:.1f}%"
    )

    _render_response_chart(response)
    _render_metrics(metrics)

    with st.expander("Sampled response (first 200 rows)"):
        st.dataframe(response.head(200), use_container_width=True)


if __name__ == "__main__":
    main()
