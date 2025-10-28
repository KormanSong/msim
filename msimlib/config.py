"""Configuration helpers for the Streamlit PID explorer."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import yaml

CONFIG_PATH = Path(__file__).with_name("default_config.yml")

HARD_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "plant": {
        "gain": 2.0,
        "tau": 0.1,
        "theta": 0.12,
        "theta_flow_low": 0.0,
        "theta_offset_low": 0.16,
        "theta_flow_high": 100.0,
        "theta_offset_high": -0.08,
        "gain_flow_low": 0.0,
        "gain_low": 1.2,
        "gain_flow_high": 100.0,
        "gain_high": 2.0,
    },
    "pid": {
        "ki": 1.6,
        "kp": 0.32,
        "kd": 0.012,
    },
    "step": {
        "start": 0.0,
        "target": 60.0,
        "duration": 10.0,
        "step_time": 1.0,
        "sample_rate_hz": 250.0,
    },
    "sensor": {
        "noise_std": 0.0,
        "noise_seed": None,
    },
    "limits": {
        "plant": {
            "gain": {"min": 0.0, "max": 100.0},
            "tau": {"min": 0.05, "max": 0.55},
            "theta": {"min": 0.0, "max": 1.0},
            "theta_flow_low": {"min": 0.0, "max": 30.0},
            "theta_offset_low": {"min": -1.0, "max": 1.0},
            "theta_flow_high": {"min": 30.0, "max": 100.0},
            "theta_offset_high": {"min": -1.0, "max": 1.0},
            "gain_flow_low": {"min": 0.0, "max": 100.0},
            "gain_low": {"min": 0.0, "max": 20.0},
            "gain_flow_high": {"min": 0.0, "max": 100.0},
            "gain_high": {"min": 0.0, "max": 20.0},
        },
        "pid": {
            "ki": {"min": 0.0, "max": 100},
            "kp": {"min": 0.0, "max": 100},
            "kd": {"min": 0.0, "max": 100},
        },
        "step": {
            "start": {"min": 0.0, "max": 100.0},
            "target": {"min": 0.0, "max": 100.0},
            "duration": {"min": 1.0, "max": 20.0},
            "step_time": {"min": 0.0, "max": 5.0},
            "sample_rate_hz": {"min": 100.0, "max": 1100.0},
        },
        "sensor": {
            "noise_std": {"min": 0.0, "max": 20.0},
        },
    },
}


@dataclass
class ConfigLoadResult:
    config: Dict[str, Dict[str, Any]]
    used_file: bool
    error: str | None = None


def load_defaults() -> ConfigLoadResult:
    """Load defaults from YAML, falling back to hard-coded values on error."""

    if not CONFIG_PATH.exists():
        return ConfigLoadResult(config=_clone_defaults(HARD_DEFAULTS), used_file=False)

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except Exception as exc:  # noqa: BLE001
        return ConfigLoadResult(
            config=_clone_defaults(HARD_DEFAULTS),
            used_file=False,
            error=f"Failed to read config: {exc}",
        )

    cleaned, errors = _merge_with_defaults(raw)
    if errors:
        return ConfigLoadResult(
            config=cleaned,
            used_file=False,
            error="; ".join(errors),
        )
    return ConfigLoadResult(config=cleaned, used_file=True)


def save_defaults(config: Mapping[str, Mapping[str, Any]]) -> None:
    """Persist sanitized defaults to YAML."""

    cleaned, _ = _merge_with_defaults(config)
    tmp_path = CONFIG_PATH.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cleaned, fh, sort_keys=True)
    tmp_path.replace(CONFIG_PATH)


def _clone_defaults(source: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return deepcopy(source)


def _merge_with_defaults(
    overrides: Mapping[str, Mapping[str, Any]] | None,
) -> Tuple[Dict[str, Dict[str, Any]], list[str]]:
    errors: list[str] = []
    merged = _clone_defaults(HARD_DEFAULTS)
    if not overrides:
        return merged, errors

    def section(name: str) -> Mapping[str, Any]:
        value = overrides.get(name, {}) if isinstance(overrides, Mapping) else {}
        return value if isinstance(value, Mapping) else {}

    plant = section("plant")
    merged["plant"].update(_sanitize_plant(plant, errors))
    pid = section("pid")
    merged["pid"].update(_sanitize_pid(pid, errors))
    step = section("step")
    merged["step"].update(_sanitize_step(step, errors))
    sensor = section("sensor")
    merged["sensor"].update(_sanitize_sensor(sensor, errors))
    limits = section("limits")
    merged["limits"] = _sanitize_limits(limits, errors)

    return merged, errors


def _sanitize_plant(data: Mapping[str, Any], errors: list[str]) -> Dict[str, Any]:
    defaults = HARD_DEFAULTS["plant"]
    result: Dict[str, Any] = {}
    result["gain"], gain_err = _coerce_positive(
        data.get("gain"), allow_zero=False, fallback=defaults["gain"]
    )
    result["tau"], tau_err = _coerce_positive(
        data.get("tau"), minimum=1e-3, fallback=defaults["tau"]
    )
    result["theta"], theta_err = _coerce_positive(
        data.get("theta"), allow_zero=True, fallback=defaults["theta"]
    )
    flow_low = float(data.get("theta_flow_low", defaults["theta_flow_low"]))
    flow_high = float(data.get("theta_flow_high", defaults["theta_flow_high"]))
    if flow_high <= flow_low:
        errors.append("plant.theta_flow_high: must exceed theta_flow_low; using defaults")
        flow_low = defaults["theta_flow_low"]
        flow_high = defaults["theta_flow_high"]
    result["theta_flow_low"] = max(0.0, min(100.0, flow_low))
    result["theta_flow_high"] = max(0.0, min(100.0, flow_high))
    result["theta_offset_low"], theta_offset_low_err = _coerce_value(
        data.get("theta_offset_low"), defaults["theta_offset_low"], minimum=-1.0, maximum=2.0
    )
    result["theta_offset_high"], theta_offset_high_err = _coerce_value(
        data.get("theta_offset_high"), defaults["theta_offset_high"], minimum=-1.0, maximum=2.0
    )
    gain_flow_low = float(data.get("gain_flow_low", defaults["gain_flow_low"]))
    gain_flow_high = float(data.get("gain_flow_high", defaults["gain_flow_high"]))
    if gain_flow_high <= gain_flow_low:
        errors.append("plant.gain_flow_high: must exceed gain_flow_low; using defaults")
        gain_flow_low = defaults["gain_flow_low"]
        gain_flow_high = defaults["gain_flow_high"]
    result["gain_flow_low"] = max(0.0, min(100.0, gain_flow_low))
    result["gain_flow_high"] = max(0.0, min(100.0, gain_flow_high))
    result["gain_low"], gain_low_err = _coerce_positive(
        data.get("gain_low"), minimum=0.0, fallback=defaults["gain_low"]
    )
    result["gain_high"], gain_high_err = _coerce_positive(
        data.get("gain_high"), minimum=0.0, fallback=defaults["gain_high"]
    )
    for label, err in (
        ("plant.gain", gain_err),
        ("plant.tau", tau_err),
        ("plant.theta", theta_err),
        ("plant.theta_offset_low", theta_offset_low_err),
        ("plant.theta_offset_high", theta_offset_high_err),
        ("plant.gain_low", gain_low_err),
        ("plant.gain_high", gain_high_err),
    ):
        if err:
            errors.append(f"{label}: {err}")
    return result


def _sanitize_pid(data: Mapping[str, Any], errors: list[str]) -> Dict[str, Any]:
    defaults = HARD_DEFAULTS["pid"]
    result: Dict[str, Any] = {}
    result["ki"], ki_err = _coerce_positive(
        data.get("ki"), minimum=0.0, allow_zero=True, fallback=defaults["ki"]
    )
    result["kp"], kp_err = _coerce_positive(
        data.get("kp"), minimum=0.0, allow_zero=True, fallback=defaults["kp"]
    )
    result["kd"], kd_err = _coerce_positive(
        data.get("kd"), minimum=0.0, allow_zero=True, fallback=defaults["kd"]
    )
    for label, err in (
        ("pid.ki", ki_err),
        ("pid.kp", kp_err),
        ("pid.kd", kd_err),
    ):
        if err:
            errors.append(f"{label}: {err}")
    return result


def _sanitize_sensor(data: Mapping[str, Any], errors: list[str]) -> Dict[str, Any]:
    defaults = HARD_DEFAULTS["sensor"]
    result: Dict[str, Any] = {}

    noise = data.get("noise_std", defaults["noise_std"])
    try:
        noise_val = float(noise)
    except (TypeError, ValueError):
        errors.append("sensor.noise_std: expected float; using default")
        noise_val = float(defaults["noise_std"])
    result["noise_std"] = max(0.0, noise_val)

    seed = data.get("noise_seed", defaults["noise_seed"])
    if seed is None:
        result["noise_seed"] = None
    else:
        try:
            seed_int = int(seed)
        except (TypeError, ValueError):
            errors.append("sensor.noise_seed: expected integer or null; using default")
            seed_int = defaults["noise_seed"]
        result["noise_seed"] = seed_int

    return result


def _sanitize_step(data: Mapping[str, Any], errors: list[str]) -> Dict[str, Any]:
    defaults = HARD_DEFAULTS["step"]
    result: Dict[str, Any] = {}
    result["start"], start_err = _coerce_percent(
        data.get("start"), fallback=defaults["start"]
    )
    result["target"], target_err = _coerce_percent(
        data.get("target"), fallback=defaults["target"]
    )
    result["duration"], duration_err = _coerce_positive(
        data.get("duration"), minimum=1.0, fallback=defaults["duration"]
    )
    result["step_time"], step_err = _coerce_positive(
        data.get("step_time"), minimum=0.0, allow_zero=True, fallback=defaults["step_time"]
    )
    result["sample_rate_hz"], rate_err = _coerce_positive(
        data.get("sample_rate_hz"), minimum=1.0, fallback=defaults["sample_rate_hz"]
    )
    for label, err in (
        ("step.start", start_err),
        ("step.target", target_err),
        ("step.duration", duration_err),
        ("step.step_time", step_err),
        ("step.sample_rate_hz", rate_err),
    ):
        if err:
            errors.append(f"{label}: {err}")
    return result


def _sanitize_limits(data: Mapping[str, Any], errors: list[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    defaults = HARD_DEFAULTS["limits"]
    result: Dict[str, Dict[str, Dict[str, float]]] = {}

    def coerce_bound(value: Any, fallback: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(fallback)

    for section, fields in defaults.items():
        raw_section = data.get(section, {}) if isinstance(data, Mapping) else {}
        section_result: Dict[str, Dict[str, float]] = {}
        for field, default_bounds in fields.items():
            raw_bounds = (
                raw_section.get(field, {})
                if isinstance(raw_section, Mapping)
                else {}
            )
            minimum = coerce_bound(raw_bounds.get("min"), default_bounds["min"])
            maximum = coerce_bound(raw_bounds.get("max"), default_bounds["max"])
            if maximum < minimum:
                errors.append(
                    f"limits.{section}.{field}: max below min; reverting to defaults"
                )
                minimum = default_bounds["min"]
                maximum = default_bounds["max"]
            section_result[field] = {"min": float(minimum), "max": float(maximum)}
        result[section] = section_result
    return result


def _coerce_positive(
    value: Any,
    *,
    minimum: float | None = None,
    allow_zero: bool = False,
    fallback: float | None = None,
) -> Tuple[float, str | None]:
    minimum = 0.0 if minimum is None else float(minimum)
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        if fallback is None:
            fallback = max(minimum, 0.0 if allow_zero else 1e-3)
        return fallback, "Not a number"

    if numeric < minimum:
        if fallback is None:
            fallback = minimum if (minimum > 0.0 or not allow_zero) else 0.0
        return fallback, "Below minimum"

    if not allow_zero and numeric == 0.0:
        if fallback is None:
            fallback = minimum if minimum > 0.0 else 1e-3
        return fallback, "Zero not allowed"

    return numeric, None


def _coerce_percent(value: Any, *, fallback: float | None = None) -> Tuple[float, str | None]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        if fallback is None:
            fallback = 0.0
        return fallback, "Not a number"

    if numeric < 0.0 or numeric > 100.0:
        clipped = float(min(max(numeric, 0.0), 100.0))
        if fallback is None:
            fallback = clipped
        return fallback, "Out of bounds"
    return numeric, None


def _coerce_value(
    value: Any,
    fallback: float,
    *,
    minimum: float,
    maximum: float,
) -> Tuple[float, str | None]:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float(fallback), "Not a number"

    if numeric < minimum:
        return float(minimum), "Below minimum"
    if numeric > maximum:
        return float(maximum), "Above maximum"
    return numeric, None
