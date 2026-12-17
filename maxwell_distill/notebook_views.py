"""Render saved experimental results for the notebook and the manuscript."""

import json
from itertools import cycle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

from .compare import ANNEALING_CONTROL, CASES
from .experiment import DISTILLED_INTERVENTIONAL as FOCUS
from .experiment import paired_interval
from .grammar_views import FORM_LABELS
from .graph import OPTIONAL
from .selection import COMPLEXITY_WEIGHT
from .sensor import comparison_echo_errors, load_trace


TITLES = ("Clean", "Calibration noise", "Calibration + validation noise")
PANEL_TITLES = (
    "Clean", "Calibration noise", "Calibration +\nvalidation noise",
)
MODEL_LABELS = {
    "vacuum_maxwell": "Vacuum Maxwell",
    "fixed_maxwell": "Fixed Maxwell with materials",
    "supervised": "Direct fit",
    "supervised_interventional": "Direct fit + interventions",
    "distilled": "Distillation",
    "distilled_interventional": "Distillation + interventions",
    "teacher_only_interventional": "Teacher only + interventions",
}
SEARCH_LABELS = {
    "annealing": "Annealing + penalty",
    ANNEALING_CONTROL: "Annealing, no penalty",
    "ubic": "UBIC", "discover": "DISCOVER",
    "uniform": "Uniform search",
}
REGRESSION_LABELS = {
    "strong": "Strong regression", "weak": "Weak regression",
    "ensemble_sindy": "Ensemble-SINDy",
    "ensemble_weak": "Ensemble-SINDy, weak form",
}
TEACHER_LABELS = {
    "persistence": "Persistence",
    "linear_r2": "Linear convolution",
    "cnn_r1": "CNN, radius 1",
    "cnn_r2": "CNN, radius 2",
    "cnn_material": "Material-aware CNN",
}

METHODS = (
    "supervised", "supervised_interventional", "distilled",
    "distilled_interventional", "teacher_only_interventional",
)
COLORS = ("#9bacbe", "#4f7091", "#ea9876", "#bd4d2d", "#557d60")
SUBFOLDERS = ("", *CASES[1:])
ROW_OFFSET = 0.18
ERROR_SERIES = (
    ("to_data", "Against data", "o", "#1f526d", -ROW_OFFSET),
    ("to_teacher", "Against teacher", "s", "#bd643e", ROW_OFFSET),
)
STYLE = {
    "figure.dpi": 110,
    "font.family": "DejaVu Serif",
    "font.size": 24,
    "lines.linewidth": 2,
    "lines.markersize": 12,
    "xtick.labelsize": 24,
    "ytick.labelsize": 24,
    "legend.fontsize": 22,
    "axes.titlesize": 34,
    "axes.labelsize": 24,
    "axes.titlepad": 12,
    "axes.labelpad": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.constrained_layout.h_pad": 0.18,
    "figure.constrained_layout.w_pad": 0.2,
    "figure.constrained_layout.wspace": 0.06,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


def finish_figure(fig, output, name):
    """Display a figure and write ``name.pdf`` if given an output directory."""
    if output is not None:
        fig.savefig(output / f"{name}.pdf", format="pdf")
    plt.show()


def plot_intervals(axis, rows, lower, upper, color):
    """Draw capped horizontal intervals where the endpoints differ."""
    rows, lower, upper = np.broadcast_arrays(rows, lower, upper)
    nonzero = upper > lower
    if not nonzero.any():
        return
    lower, upper = lower[nonzero], upper[nonzero]
    axis.errorbar(
        (lower + upper) / 2, rows[nonzero], xerr=(upper - lower) / 2,
        fmt="none", ecolor=color, capsize=5, capthick=1.5, elinewidth=2,
        zorder=1,
    )


class NotebookResults:
    """Load the three calibrations and the clean run's example trajectory.

    Pass ``figure_dir`` to send the notebook figures to a directory as PDFs.
    """

    def __init__(self, root="results", figure_dir=None):
        """Read the saved results and prepare the optional export directory."""
        self.root = Path(root)
        self.figure_dir = Path(figure_dir) if figure_dir is not None else None
        if self.figure_dir is not None:
            self.figure_dir.mkdir(parents=True, exist_ok=True)
        folder = self.root / "expressions"
        self.runs = [
            json.loads((folder / name / "summary.json").read_text(
                encoding="utf-8"
            ))
            for name in SUBFOLDERS
        ]
        self.clean = self.runs[0]
        with np.load(folder / "example.npz") as array:
            self.example = dict(array)


@plt.rc_context(STYLE)
def show_collection(results):
    """Display material maps and time-step convergence."""
    example, clean = results.example, results.clean
    fig, axes = plt.subplots(
        1, 3, figsize=(16, 6.1), sharey=True, layout="constrained"
    )
    material = example["material"]
    for ax, values, title in zip(
        axes, [1 / material[0], material[1], example["target"][-1, 0]],
        ["Permittivity ε", "Conductivity σ", "Final frame of D"],
    ):
        cmap = "coolwarm" if title.endswith("D") else "viridis"
        image = ax.imshow(
            values.T, origin="lower", extent=(0, 1, 0, 1), cmap=cmap
        )
        ax.set(title=title, xlabel="x")
        ax.set_xticks((0, 0.5, 1), labels=("0", "0.5", "1"))
        scale = fig.colorbar(
            image, ax=ax, location="bottom", shrink=0.8, aspect=18
        )
        scale.ax.tick_params(labelsize=20)
    axes[0].set_ylabel("y")
    axes[0].set_yticks((0, 0.5, 1), labels=("0", "0.5", "1"))
    axes[0].tick_params(axis="y", pad=7)
    finish_figure(fig, results.figure_dir, "material_fields")
    refinement = clean["time_refinement"]
    print(f"Relative change after doubling RK4 substeps: {refinement:.3g}")


@plt.rc_context(STYLE)
def show_teachers(results):
    """Compare frozen teachers and persistence."""
    clean = results.clean
    errors = clean["teacher_test"]
    validation = clean["teacher_validation"]
    selected = clean["selected_teacher"]
    rows = [
        "| Model | Validation, % | Test, % |",
        "| --- | ---: | ---: |",
    ]
    for name, label in TEACHER_LABELS.items():
        score = f"{100 * validation[name]:.3f}" if name in validation else "—"
        if name == selected:
            label = f"**{label}**"
        test_error = 100 * errors[name]["to_data"]
        rows.append(f"| {label} | {score} | {test_error:.3f} |")
    display(Markdown("\n".join(rows)))
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.barh(
        list(TEACHER_LABELS.values()),
        [100 * errors[name]["to_data"] for name in TEACHER_LABELS],
        color=["#657990"] * 4 + ["#c35e3b"],
    )
    ax.set(xscale="log", xlabel="Forecast error against data (%)",
           title="Frozen teacher")
    finish_figure(fig, results.figure_dir, "teacher_forecasts")


@plt.rc_context(STYLE)
def show_test_metrics(results):
    """Compare original student errors against data and teacher forecasts.

    Summarize the paired change from direct fitting with interventions.
    """
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 7), sharey=True, layout="constrained"
    )
    positions = np.arange(len(MODEL_LABELS))
    for axis, title, run in zip(axes, PANEL_TITLES, results.runs):
        metrics = [run["student"][key]["test"] for key in MODEL_LABELS]
        for metric, label, marker, color, offset in ERROR_SERIES:
            axis.scatter(
                [100 * item[metric] for item in metrics], positions + offset,
                label=label, marker=marker, color=color, s=105,
            )
        teacher = run["teacher_test"][run["selected_teacher"]]
        axis.axvline(100 * teacher["to_data"], ls=":", color="#555",
                     label="Teacher vs. data")
        axis.set(xscale="log", xlabel="Error (%)")
        axis.set_title(title, fontsize=30)
        axis.grid(axis="x", alpha=0.2)
    axes[0].set(yticks=positions, yticklabels=list(MODEL_LABELS.values()))
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    finish_figure(fig, results.figure_dir, "distillation_ablation")

    for title, run in zip(TITLES, results.runs):
        interval = run["paired_difference_ci"]["supervised_interventional"]
        lo, hi = np.array(interval) * 100
        print(
            f"{title} — 95% CI for the error difference "
            f"[{lo:+.3f}, {hi:+.3f}] pp"
        )


def comparison_methods(result):
    """Collect repeated searches and single regression selections by method."""
    methods = {
        name: [run["models"][name] for run in result["runs"]]
        for name in SEARCH_LABELS
    }
    methods.update({
        name: [result["regression_baselines"][name]]
        for name in REGRESSION_LABELS
    })
    return methods


def median_refit_errors(models):
    """Return median errors in percent for the native and common fits."""
    before = np.median([model["test"]["to_data"] for model in models])
    after = np.median([
        model["rollout_refit"]["test"]["to_data"] for model in models
    ])
    return 100 * before, 100 * after


def refit_table(labels, cases):
    """Show test error before and after refitting, with one column per case."""
    rows = [
        "| Method | Clean | Calibration noise | Both splits noisy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, label in labels.items():
        pairs = []
        for methods in cases:
            before, after = median_refit_errors(methods[name])
            pairs.append(f"{before:.3f} → {after:.3f}")
        rows.append(f"| {label} | " + " | ".join(pairs) + " |")
    display(Markdown("\n".join(rows)))


@plt.rc_context(STYLE)
def plot_refitted_methods(cases, labels, output=None):
    """Plot post-refit test errors against the data and teacher forecasts.

    Each marker shows the median. Its line spans the minimum and maximum
    across search seeds and has zero length for a single selection.
    """
    fig, axes = plt.subplots(
        1, 3, figsize=(19, 7), sharey=True, layout="constrained"
    )
    positions = np.arange(len(labels))
    for axis, title, methods in zip(axes, PANEL_TITLES, cases):
        for row, name in enumerate(labels):
            models = methods[name]
            for metric, label, marker, color, offset in ERROR_SERIES:
                errors = [
                    100 * model["rollout_refit"]["test"][metric]
                    for model in models
                ]
                level = row + offset
                plot_intervals(axis, level, min(errors), max(errors), color)
                axis.scatter(
                    np.median(errors), level, marker=marker, color=color,
                    s=90, label=label if row == 0 else None,
                )
        axis.set(xscale="log", xlabel="Error after refit (%)")
        axis.set_title(title, fontsize=27)
        axis.minorticks_off()
        axis.grid(axis="x", alpha=0.25)
    axes[0].set(yticks=positions, yticklabels=list(labels.values()))
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=2)
    finish_figure(fig, output, "post_refit_errors")


@plt.rc_context(STYLE)
def plot_refit_changes(cases, labels, output=None):
    """Connect original and RK4-refitted test errors on a shared log scale.

    Separate the markers vertically so both remain visible at equal errors.
    """
    fig, axes = plt.subplots(
        1, 3, figsize=(18, 7.5), sharex=True, sharey=True,
        layout="constrained",
    )
    positions = np.arange(len(labels))
    ticks = (0.02, 0.1, 0.5, 2, 10)
    before_rows = positions - ROW_OFFSET
    after_rows = positions + ROW_OFFSET

    for axis, title, methods in zip(axes, PANEL_TITLES, cases):
        before, after = np.array([
            median_refit_errors(methods[name]) for name in labels
        ]).T
        axis.plot(
            (before, after), (before_rows, after_rows),
            color="#9aa8b0", linewidth=1.5, zorder=1,
        )
        axis.scatter(
            before, before_rows, marker="o", facecolors="white",
            edgecolors="#a7492d", linewidths=2, s=115, label="Original",
        )
        axis.scatter(
            after, after_rows, marker="D", color="#23536b",
            s=60, label="Common RK4 refit",
        )
        axis.set(xscale="log", xlabel="Error against data (%)")
        axis.set_title(title, fontsize=27)
        axis.set_xticks(ticks, labels=list(map(str, ticks)))
        axis.minorticks_off()
        axis.grid(axis="x", alpha=0.25)

    axes[0].set(yticks=positions, yticklabels=list(labels.values()))
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=2)
    finish_figure(fig, output, "refit_comparison")


def show_search_comparison(root="results/comparisons", output=None):
    """Compare test errors before and after a common RK4 refit of each DAG."""
    root = Path(root)
    results = [
        json.loads((root / f"{case}.json").read_text(encoding="utf-8"))
        for case in CASES
    ]
    methods = [comparison_methods(result) for result in results]
    labels = SEARCH_LABELS | REGRESSION_LABELS
    refit_table(labels, methods)
    annealing_pair_table(results)
    plot_refitted_methods(methods, labels, output)

    display(Markdown(
        "**Original training protocols and prescribed Maxwell graphs**"
    ))
    original = [
        {name: [model] for name, model in result["original_dags"].items()}
        for result in results
    ]
    refit_table(MODEL_LABELS, original)
    for case, reference in zip(methods, original):
        case["fixed_maxwell"] = reference["fixed_maxwell"]
    plot_refit_changes(
        methods, labels | {"fixed_maxwell": "Fixed Maxwell"}, output
    )
    plot_validation_noise(*results[1:], output)


def annealing_pair_table(results):
    """Summarize graph and error changes from dropping the penalty."""
    rows = [
        "**Effect of dropping the annealing penalty**",
        "",
        "| Condition | DAGs changed | Unique DAGs without penalty | "
        "Median paired change after refit (pp) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for title, result in zip(TITLES, results):
        pairs = [(run["models"]["annealing"], run["models"][ANNEALING_CONTROL])
                 for run in result["runs"]]
        changes = sum(left["terms"] != right["terms"] for left, right in pairs)
        shifts = [100 * (right["rollout_refit"]["test"]["to_data"]
                         - left["rollout_refit"]["test"]["to_data"])
                  for left, right in pairs]
        budgets = [
            run["annealing_no_penalty_budget"] for run in result["runs"]
        ]
        rows.append(
            f"| {title} | {changes}/{len(pairs)} "
            f"| {min(budgets)}–{max(budgets)} "
            f"| {np.median(shifts):+.3f} |"
        )
    display(Markdown("\n".join(rows)))


def validation_pairs(reference, perturbed, method):
    """Pair selected graphs by seed or by the regression method."""
    if method in REGRESSION_LABELS:
        return [(reference["regression_baselines"][method],
                 perturbed["regression_baselines"][method])]

    clean = {run["seed"]: run["models"][method] for run in reference["runs"]}
    noisy = {run["seed"]: run["models"][method] for run in perturbed["runs"]}
    if clean.keys() != noisy.keys():
        raise ValueError("Validation comparisons require matching seeds")
    return [(model, noisy[seed]) for seed, model in clean.items()]


@plt.rc_context(STYLE)
def plot_validation_noise(reference, perturbed, output):
    """Show structure changes and paired RK4 error shifts on the same test."""
    fig, (structure, error) = plt.subplots(
        1, 2, figsize=(16, 7), sharey=True, layout="constrained"
    )
    labels = SEARCH_LABELS | REGRESSION_LABELS
    for row, method in enumerate(labels):
        pairs = validation_pairs(reference, perturbed, method)
        changed = sum(left["terms"] != right["terms"] for left, right in pairs)
        shift = [100 * (right["rollout_refit"]["test"]["to_data"]
                        - left["rollout_refit"]["test"]["to_data"])
                 for left, right in pairs]

        bars = structure.barh(row, changed / len(pairs), color="#4f7091")
        structure.bar_label(bars, [f"{changed}/{len(pairs)}"], padding=8)
        plot_intervals(error, row, min(shift), max(shift), "#4f7091")
        error.scatter(np.median(shift), row, color="#bd4d2d", s=100)

    structure.set(
        xlim=(0, 1.3), xticks=(0, 0.5, 1), xlabel="Graphs changed (fraction)",
        yticks=range(len(labels)), yticklabels=list(labels.values()),
    )
    structure.invert_yaxis()
    error.axvline(0, color="#777", linewidth=1, linestyle="--", zorder=0)
    error.margins(x=0.1)
    error.set_xlabel("Post-refit error change (pp)")
    finish_figure(fig, output, "validation_noise_effect")


def show_validation_selections(results):
    """Compare the single-seed ablation winners under validation noise."""
    rows = [
        "| Protocol | Calibration noise | Both splits noisy | Change, pp |",
        "| --- | --- | --- | ---: |",
    ]
    baseline, perturbed = results.runs[1:]
    seed = perturbed["config"]["seed"]
    for method in METHODS:
        cells = []
        before = baseline["student"][method]
        after = perturbed["student"][method]
        for model in (before, after):
            forms = ", ".join(FORM_LABELS[term] for term in model["terms"])
            error = 100 * model["test"]["to_data"]
            cells.append(f"{forms or 'Core only'} · {error:.3f}%")
        label = MODEL_LABELS[method]
        lo, hi = 100 * np.array(paired_interval(
            after["test"]["per_trajectory"], before["test"]["per_trajectory"],
            results.example["family"], seed,
        ))
        delta = 100 * (after["test"]["to_data"] - before["test"]["to_data"])
        cells.append(f"{delta:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rows.append("| " + " | ".join([label, *cells]) + " |")

    display(Markdown("\n".join(rows)))


@plt.rc_context(STYLE)
def show_test_curves(results):
    """Plot ten-frame errors and the clean per-frame error curves.

    Draw a single distillation curve when both variants have equal errors.
    Stagger the markers for curves that run close to one another.
    """
    runs, example = results.runs, results.example
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), layout="constrained")
    for i, (key, color) in enumerate(zip(METHODS, COLORS)):
        axes[0].bar(
            np.arange(3) + (i - 2) * 0.16,
            [100 * run["student"][key]["test"]["to_data"] for run in runs],
            0.15, color=color, label=MODEL_LABELS[key],
        )
    calibration_labels = ("Clean", "Calibration\nnoise", PANEL_TITLES[-1])
    axes[0].set_xticks(range(3), labels=calibration_labels)
    axes[0].set(yscale="log", ylabel="Error against data (%)")
    handles, labels = axes[0].get_legend_handles_labels()

    distillation_shared = np.array_equal(
        example["curve_distilled"], example["curve_distilled_interventional"]
    )
    distillation_color = COLORS[3] if distillation_shared else COLORS[2]
    curves = (
        ("distilled", distillation_color, "s", (1, 2)),
        ("supervised", COLORS[0], "o", (0, 2)),
        ("supervised_interventional", COLORS[1], None, None),
    )
    if not distillation_shared:
        curves += (("distilled_interventional", COLORS[3], "^", (2, 3)),)
    for key, color, marker, steps in curves:
        axes[1].plot(
            example["times"], example[f"curve_{key}"] * 100, color=color,
            linestyle="--" if key == "supervised" else "-",
            marker=marker, markevery=steps, markersize=8,
            markerfacecolor="white",
        )
    axes[1].set(xlabel="Time", ylabel="Per-frame error (%)",
                title="Clean calibration", yscale="log")
    fig.legend(
        handles, labels, loc="outside upper center", ncols=3, fontsize=19
    )
    finish_figure(fig, results.figure_dir, "forecast_horizon")


def plot_search_progress(axis, model):
    """Show the best objective reached from each starting graph."""
    candidates = {tuple(item["terms"]): item["score"]
                  for item in model["candidates"]}
    for start, label, trace, style in zip(
        (OPTIONAL, ()), ("All canonical branches", "Vacuum"),
        model["history"], ("-", "--"),
    ):
        scores = np.minimum.accumulate([
            candidates[start], *(step["proposal_score"] for step in trace),
        ])
        axis.step(range(len(scores)), scores, style, label=label, where="post")
    axis.set(xlabel="Proposal number", ylabel="Validation score")
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncols=2)


@plt.rc_context(STYLE)
def plot_intervention_summary(results, labels):
    """Plot bootstrap coefficient intervals and shifts at one noise level."""
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6), sharey=True, layout="constrained"
    )
    active = {name for trial in results.runs
              for name in trial["student"][FOCUS]["coefficients"]}
    names = [name for name in labels if name in active]
    positions = {name: i for i, name in enumerate(names)}
    for i, (title, trial) in enumerate(zip(TITLES, results.runs)):
        model = trial["student"][FOCUS]
        profile = model["validation"]["intervention"]
        dose = trial["intervention_levels"].index(2)
        rows = np.array([positions[name] for name in model["coefficients"]])
        rows = rows + (i - 1) * 0.23
        lower, upper = np.array(profile["baseline_ci"]).T
        color = COLORS[i + 1]
        plot_intervals(axes[0], rows, lower, upper, color)
        axes[0].scatter((lower + upper) / 2, rows, color=color, s=48)
        axes[1].barh(rows, profile["w1"][dose], height=0.2,
                     color=color, label=title)
    axes[0].set(
        yticks=range(len(names)),
        yticklabels=[labels[name] for name in names],
        xlabel="95% baseline bootstrap interval",
    )
    axes[0].invert_yaxis()
    axes[1].set(xlabel="W₁ distance at α = 2")
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=3)
    finish_figure(fig, results.figure_dir, "bootstrap_intervals")


@plt.rc_context(STYLE)
def show_interventions(results):
    """Display coefficient sensitivity and the annealing progress."""
    clean = results.clean
    model = clean["student"][FOCUS]
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.7), layout="constrained")
    labels = {
        "ampere": "Ampère", "faraday": "Faraday",
        "dielectric": "Dielectric correction", "ohmic": "Ohmic term",
        "diffusion_d": "D diffusion", "diffusion_h": "H diffusion",
    }

    profiles = model["validation"]["intervention"]
    styles = cycle((("o", "-"), ("s", "--"), ("^", "-."), ("D", ":")))
    levels = clean["intervention_levels"]
    for index, (name, values, (marker, line)) in enumerate(zip(
        model["coefficients"], np.array(profiles["w1"]).T, styles
    )):
        axes[0].plot(
            levels, values, linestyle=line, label=labels[name], marker=marker,
            markevery=(index + 1, len(levels)),
            markersize=8,
        )
    axes[0].set(xlabel="Noise scale α", ylabel="Mean W₁ distance")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncols=2)
    plot_search_progress(axes[1], model)
    finish_figure(fig, results.figure_dir, "intervention_sensitivity")

    visited, total = model["visited"], clean["search_space_size"]
    print(f"Evaluated {visited} of {total} graphs.")
    print("Coefficients")
    coefficients = model["coefficients"]
    print({name: round(value, 5) for name, value in coefficients.items()})
    plot_intervention_summary(results, labels)


@plt.rc_context(STYLE)
def plot_sensor_echo(sensor, output=None):
    """Plot measured cable traces and the held-out echo-time prediction.

    All trace panels use identical scales. The first two timing observations
    anchor the dashed line and the circle marks the prediction at 20 m.
    """
    observed = sensor["observed_echo_us"]
    prediction = sensor["predicted_echo_us"]

    fig = plt.figure(figsize=(16, 8.2), layout="constrained")
    grid = fig.add_gridspec(3, 2)
    first_trace = fig.add_subplot(grid[0, 0])
    trace_axes = [first_trace]
    for row in (1, 2):
        trace_axes.append(fig.add_subplot(
            grid[row, 0], sharex=first_trace, sharey=first_trace
        ))
    timing = fig.add_subplot(grid[:, 1])

    lengths = (5, 10, 20)
    for ax, length, color in zip(trace_axes, lengths, COLORS[1:4]):
        trace = load_trace(length)
        ax.plot(*trace.T, color=color)
        ax.axvline(observed[str(length)], color="#666", lw=1.3, ls=":")
        ax.set_title(f"{length} m", loc="left", fontsize=24, pad=6)
    first_trace.set(xlim=(0, 1.12), yticks=(-3000, 0, 2000))
    for ax in trace_axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)
    trace_axes[1].set_ylabel("Voltage (mV)")
    trace_axes[-1].set_xlabel("Time (µs)")

    measured = [observed[str(length)] for length in lengths]
    timing.plot(
        lengths, measured, linestyle="none", marker="*", markersize=12,
        color="#18222d", zorder=4, label="Measurements",
    )
    timing.plot(
        lengths, [*measured[:2], prediction[FOCUS]], "o--", markevery=[2],
        color=COLORS[3], markerfacecolor="none", markeredgewidth=1.5,
        markersize=13, zorder=3, label="Distilled DAG",
    )
    timing.set(xlabel="Cable length (m)", ylabel="Echo time (µs)",
               xticks=lengths)
    timing.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncols=2)
    finish_figure(fig, output, "cable_echo")


def show_sensor_check(results):
    """Display the echo figure and compare held-out timing errors."""
    sensor = results.clean["sensor_check"]
    plot_sensor_echo(sensor, results.figure_dir)

    rows = ["| Model | Echo-time error at 20 m (ns) |", "| --- | ---: |"]
    methods = ("constant_delay", "fixed_maxwell", "teacher",
               "supervised_interventional", FOCUS)
    labels = MODEL_LABELS | {
        "teacher": "Teacher", "constant_delay": "Constant delay",
    }

    for key in methods:
        label = labels[key]
        rows.append(f'| {label} | {sensor["absolute_error_ns"][key]:.1f} |')

    display(Markdown("\n".join(rows)))
    path = results.root / "comparisons" / "clean.json"
    comparison = json.loads(path.read_text(encoding="utf-8"))
    plot_sensor_baselines(sensor, comparison, results.figure_dir)


@plt.rc_context(STYLE)
def plot_sensor_baselines(sensor, comparison, output=None):
    """Compare original timing estimates against the held-out 20 m trace.

    Search methods are represented by the median error across their seeds.
    """
    errors = comparison_echo_errors(sensor, comparison)
    labels = {
        "teacher": "Neural teacher",
        "supervised_interventional": "Direct fit + interventions",
        FOCUS: "Distillation + interventions",
    } | SEARCH_LABELS | REGRESSION_LABELS
    errors = sensor["absolute_error_ns"] | errors
    positions = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(13, 7), layout="constrained")
    axis.scatter(
        [errors[name] for name in labels], positions, color="#23536b", s=110
    )
    reference = sensor["absolute_error_ns"]["fixed_maxwell"]
    axis.scatter(reference, len(labels), color="#a7492d", marker="D", s=110)
    axis.set(
        yticks=range(len(labels) + 1),
        yticklabels=[*labels.values(), "Fixed Maxwell"],
        xlabel="Absolute echo-time error (ns)",
        title="Held-out 20 m cable",
    )
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=0.25)
    finish_figure(fig, output, "cable_model_errors")


@plt.rc_context(STYLE)
def show_search_budgets(results):
    """Show how many graphs were evaluated and how many rewrites accepted."""
    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6.5), sharey=True, layout="constrained"
    )
    positions = np.arange(len(METHODS))
    for i, (title, run) in enumerate(zip(TITLES, results.runs)):
        models = [run["student"][key] for key in METHODS]
        visited = [model["visited"] for model in models]
        rewrites = [
            sum(
                move["edit"] == "rewrite" and move["accepted"]
                for trace in model["history"] for move in trace
            )
            for model in models
        ]
        for axis, values in zip(axes, (visited, rewrites)):
            axis.barh(positions + (i - 1) * 0.24, values, height=0.22,
                      color=COLORS[i + 1], label=title)
    axes[0].set(
        yticks=positions,
        yticklabels=[MODEL_LABELS[key] for key in METHODS],
        xlabel="Distinct DAGs evaluated\n(72 proposals)",
    )
    axes[0].invert_yaxis()
    axes[1].set(xlabel="Accepted expression rewrites")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    finish_figure(fig, results.figure_dir, "search_budget")


def show_complexity_sensitivity(results):
    """Re-rank saved candidates under alternative node penalties."""
    weights = (0, 0.00005, COMPLEXITY_WEIGHT)
    rows = [
        "| Calibration | DAG at γ = 0 | DAG at γ = 0.00005 "
        "| DAG at γ = 0.0002 |",
        "| --- | --- | --- | --- |",
    ]
    for title, run in zip(TITLES, results.runs):
        candidates = run["student"][FOCUS]["candidates"]
        winners = []
        for weight in weights:
            change = weight - COMPLEXITY_WEIGHT
            best = min(candidates, key=lambda item: item["score"]
                       + change * item["nodes"])
            winners.append(", ".join(best["terms"]))
        rows.append(f"| {title} | " + " | ".join(winners) + " |")
    display(Markdown("\n".join(rows)))

