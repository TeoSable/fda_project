"""External timing check on measured LBNL coaxial short-circuit echoes."""

from pathlib import Path

import numpy as np


LENGTHS = (5, 10, 20)
SOURCE = Path(__file__).resolve().parents[1] / "data"


def load_trace(length):
    """Read a TDR trace with time in microseconds and voltage in mV."""
    return np.loadtxt(SOURCE / f"tdr_{length}m.csv", delimiter=",", skiprows=1)


def echo_time(trace):
    """Locate the deepest negative reflection after the initial transient."""
    time, voltage = trace.T
    window = (time >= 0.145) & (time <= 1.15)
    return float(time[window][voltage[window].argmin()])


def teacher_phase_speed(teacher, dt, trained_grid):
    """Estimate the homogeneous long-wave speed of the frozen neural step."""
    cells = 192
    angle = 2 * np.pi * np.arange(cells) / cells
    wave = np.repeat(np.cos(angle)[:, None], 5, axis=1).astype(np.float32)
    state = np.stack((wave, np.zeros_like(wave), -wave))[None]
    material = np.stack((np.ones_like(wave), np.zeros_like(wave)))[None]
    after = teacher.predict(state, material, 1)[0, 0, 0, :, 0]
    mode = np.exp(-1j * angle)
    phase = np.angle((after @ mode) / (wave[:, 0] @ mode))
    return float(-phase * cells / (2 * np.pi * trained_grid * dt))


def predict_echo(offset, scale, length, speed):
    """Adjust the calibrated two-way travel time by a model's wave speed."""
    return float(offset + scale * length / speed)


def graph_speed(coefficients):
    """Return the homogeneous long-wave speed of the Maxwell DAG."""
    return float(np.sqrt(coefficients["ampere"] * coefficients["faraday"]))


def evaluate_sensor(models, teacher, dt, grid):
    """Calibrate the shared timing map on 5/10 m and extrapolate to 20 m."""
    times = {length: echo_time(load_trace(length)) for length in LENGTHS}
    offset, scale = np.linalg.solve(
        np.array(((1, 5), (1, 10))), np.array((times[5], times[10]))
    )
    speeds = {
        name: graph_speed(model["coefficients"])
        for name, model in models.items()
    }
    speeds["teacher"] = teacher_phase_speed(teacher, dt, grid)
    predictions = {
        name: predict_echo(offset, scale, LENGTHS[-1], speed)
        for name, speed in speeds.items()
    }
    predictions["constant_delay"] = times[10]
    return {
        "observed_echo_us": times,
        "calibration_offset_us": float(offset),
        "calibration_scale_us_per_m": float(scale),
        "predicted_echo_us": predictions,
        "absolute_error_ns": {
            name: 1000 * abs(predict - times[20])
            for name, predict in predictions.items()
        },
    }


def comparison_echo_errors(sensor, comparison):
    """Return held-out timing error for each saved comparison method.

    Use the native coefficients of the clean selections. Aggregate search
    repeats by the median absolute error across their predictions.
    """
    length = LENGTHS[-1]
    observed = sensor["observed_echo_us"][str(length)]
    offset = sensor["calibration_offset_us"]
    scale = sensor["calibration_scale_us_per_m"]

    def error(model):
        """Evaluate one saved DAG on the held-out cable length."""
        speed = graph_speed(model["coefficients"])
        prediction = predict_echo(offset, scale, length, speed)
        return 1000 * abs(prediction - observed)

    runs = comparison["runs"]
    errors = {
        name: float(np.median([error(run["models"][name]) for run in runs]))
        for name in runs[0]["models"]
    }
    errors.update({
        name: error(model)
        for name, model in comparison["regression_baselines"].items()
    })
    return errors
