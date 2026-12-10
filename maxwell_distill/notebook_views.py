"""Figures and result tables for the Maxwell distillation notebook."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

from .experiment import DISTILLED_INTERVENTIONAL as FOCUS
from .graph import OPTIONAL
from .selection import COMPLEXITY_WEIGHT
from .sensor import load_trace


TITLES = ("Чистая калибровка", "Шумная калибровка", "Шумная, повтор")
MODEL_LABELS = {
    "vacuum_maxwell": "Вакуумный Максвелл",
    "fixed_maxwell": "Максвелл с материалами, фикс.",
    "supervised": "Прямая подгонка",
    "supervised_interventional": "Прямая + интервенции",
    "distilled": "Дистилляция",
    "distilled_interventional": "Дистилляция + интервенции",
    "teacher_only_interventional": "Только учитель + интервенции",
}
TEACHER_LABELS = {
    "persistence": "Последний кадр",
    "linear_r2": "Линейная свёртка",
    "cnn_r1": "CNN, радиус 1",
    "cnn_r2": "CNN, радиус 2",
    "cnn_material": "CNN, связи со средой",
}

METHODS = (
    "supervised", "supervised_interventional", "distilled",
    "distilled_interventional", "teacher_only_interventional",
)
COLORS = ("#9bacbe", "#4f7091", "#ea9876", "#bd4d2d", "#557d60")
SUBFOLDERS = ("", "noisy", "noisy_replication")
STYLE = {
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
}


def subplots(*args, **kwargs):
    """Create a figure with the notebook's shared visual settings."""
    with plt.rc_context(STYLE):
        return plt.subplots(*args, **kwargs)


class NotebookResults:
    """Load the three runs of the expression-grammar experiment."""

    def __init__(self, root="results"):
        self.root = Path(root)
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


def show_collection(results):
    """Display material maps and time-step convergence."""
    example, clean = results.example, results.clean
    fig, axes = subplots(1, 3, figsize=(10, 3), layout="constrained")
    material = example["material"]
    for ax, values, title in zip(
        axes, [1 / material[0], material[1], example["target"][-1, 0]],
        ["Проницаемость ε", "Проводимость σ", "Последний кадр D"],
    ):
        cmap = "coolwarm" if title.endswith("D") else "viridis"
        image = ax.imshow(
            values.T, origin="lower", extent=(0, 1, 0, 1), cmap=cmap
        )
        ax.set(title=title, xlabel="x", ylabel="y")
        fig.colorbar(image, ax=ax, shrink=0.75)
    plt.show()
    refinement = clean["time_refinement"]
    print(f"Расхождение RK4 при удвоении числа подшагов: {refinement:.3g}")


def show_teachers(results):
    """Compare frozen teachers and persistence."""
    clean = results.clean
    errors = clean["teacher_test"]
    validation = clean["teacher_validation"]
    selected = clean["selected_teacher"]
    rows = [
        "| Модель | Валидация, % | Тест, % |",
        "| --- | ---: | ---: |",
    ]
    for name, label in TEACHER_LABELS.items():
        score = f"{100 * validation[name]:.3f}" if name in validation else "—"
        if name == selected:
            label = f"**{label}**"
        test_error = 100 * errors[name]["to_data"]
        rows.append(f"| {label} | {score} | {test_error:.3f} |")
    display(Markdown("\n".join(rows)))
    _, ax = subplots(figsize=(8, 3), layout="constrained")
    ax.barh(
        list(TEACHER_LABELS.values()),
        [100 * errors[name]["to_data"] for name in TEACHER_LABELS],
        color=["#657990"] * 4 + ["#c35e3b"],
    )
    ax.set(xscale="log", xlabel="Ошибка прогноза к данным, %",
           title="Замороженный учитель")
    plt.show()


def show_test_metrics(results):
    """Display trajectory errors and paired intervals."""
    runs = results.runs
    for title, run in zip(TITLES, runs):
        selected = run["selected_teacher"]
        teacher_error = run["teacher_test"][selected]["to_data"]
        rows = [
            f"### {title}",
            f"Учитель {TEACHER_LABELS[selected]}, "
            f"ошибка к данным {100 * teacher_error:.3f}%.",
            "| Метод | К данным, % | К учителю, % | Необязательные ветви |",
            "| --- | ---: | ---: | --- |",
        ]
        for key, label in MODEL_LABELS.items():
            model = run["student"][key]
            metrics = model["test"]
            terms = ", ".join(model["terms"]) or "—"
            rows.append(f'| {label} | {100 * metrics["to_data"]:.3f} '
                        f'| {100 * metrics["to_teacher"]:.3f} | {terms} |')
        interval = run["paired_difference_ci"]["supervised_interventional"]
        lo, hi = np.array(interval) * 100
        rows.append(
            "\nРазность дистилляции и прямой подгонки при интервенциях, "
            f"95% ДИ [{lo:+.3f}, {hi:+.3f}] п.п."
        )
        display(Markdown("\n".join(rows)))


def show_test_curves(results):
    """Plot pooled error and the forecast-time profile."""
    runs, example = results.runs, results.example
    fig, axes = subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    for i, (key, color) in enumerate(zip(METHODS, COLORS)):
        axes[0].bar(
            np.arange(3) + (i - 2) * 0.16,
            [100 * run["student"][key]["test"]["to_data"] for run in runs],
            0.15, color=color, label=MODEL_LABELS[key],
        )
    axes[0].set(xticks=range(3), xticklabels=TITLES, yscale="log",
                ylabel="Ошибка к данным, %")
    axes[0].tick_params(axis="x", rotation=15)
    handles, labels = axes[0].get_legend_handles_labels()

    for key, color in zip(METHODS[:4], COLORS):
        axes[1].plot(example["times"], example[f"curve_{key}"] * 100,
                     color=color, label=MODEL_LABELS[key],
                     linestyle="--" if key == "distilled" else "-")
    axes[1].set(xlabel="Время", ylabel="Покадровая ошибка, %",
                title="Чистая калибровка", yscale="log")
    fig.legend(
        handles, labels, loc="outside upper center", ncols=3, fontsize=8
    )
    plt.show()


def plot_search_progress(axis, model):
    """Show the best objective reached from each starting graph."""
    candidates = {tuple(item["terms"]): item["score"]
                  for item in model["candidates"]}
    for start, label, trace in zip(
        (OPTIONAL, ()), ("Все канонические ветви", "Вакуум"), model["history"]
    ):
        scores = np.minimum.accumulate([
            candidates[start], *(step["proposal_score"] for step in trace),
        ])
        axis.step(range(len(scores)), scores, label=label, where="post")
    axis.set(xlabel="Номер предложения", ylabel="Критерий на валидации")
    axis.legend(fontsize=8)


def show_intervention_table(results, labels):
    """Report bootstrap intervals, shifts and boundary frequencies."""
    rows = [
        "| Калибровка | Коэффициент | 95% исходного бутстрепа "
        "| W₁ при α = 2 | W₁ / SD при α = 2 | Доля на границе |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for title, trial in zip(TITLES, results.runs):
        model = trial["student"][FOCUS]
        profile = model["validation"]["intervention"]
        dose = trial["intervention_levels"].index(2)
        for i, name in enumerate(model["coefficients"]):
            lower, upper = profile["baseline_ci"][i]
            raw = profile["w1"][dose][i]
            scaled = profile["w1_scaled"][dose][i]
            scaled_label = "—" if scaled is None else f"{scaled:.2f}"
            boundary = 100 * profile["boundary_fraction"][i]
            rows.append(
                f"| {title} | {labels[name]} | [{lower:.5f}, {upper:.5f}] "
                f"| {raw:.5f} | {scaled_label} | {boundary:.1f}% |"
            )
    display(Markdown("\n".join(rows)))


def show_interventions(results):
    """Display coefficient sensitivity and the annealing progress."""
    clean = results.clean
    model = clean["student"][FOCUS]
    _, axes = subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    labels = {
        "ampere": "Ампер", "faraday": "Фарадей",
        "dielectric": "Диэлектрик", "ohmic": "Проводимость",
        "diffusion_d": "Диффузия D", "diffusion_h": "Диффузия H",
    }

    profiles = model["validation"]["intervention"]
    for name, values in zip(model["coefficients"], np.array(profiles["w1"]).T):
        axes[0].plot(clean["intervention_levels"], values, "o-",
                     label=labels[name])
    axes[0].set(xlabel="Масштаб шума α", ylabel="Среднее расстояние W₁")
    axes[0].legend(fontsize=8)
    plot_search_progress(axes[1], model)
    plt.show()

    visited, total = model["visited"], clean["search_space_size"]
    print(f"Посещено {visited} из {total} графов.")
    print("Коэффициенты:")
    coefficients = model["coefficients"]
    print({name: round(value, 5) for name, value in coefficients.items()})
    show_intervention_table(results, labels)


def plot_sensor_echo(sensor):
    """Draw the recorded signals and the echo timing comparison."""
    observed = sensor["observed_echo_us"]
    prediction = sensor["predicted_echo_us"]

    _, axes = subplots(1, 2, figsize=(11, 3.5), layout="constrained")
    lengths = (5, 10, 20)
    for length in lengths:
        trace = load_trace(length)
        axes[0].plot(*trace.T, label=f"{length} м")
        axes[0].axvline(
            observed[str(length)], color="#808080", lw=0.8, ls=":"
        )
    axes[0].set(xlim=(0, 1.12), xlabel="Время, мкс", ylabel="Напряжение, мВ")
    axes[0].legend()

    measured = [observed[str(length)] for length in lengths]
    axes[1].plot(
        lengths, measured, linestyle="none", marker="*", markersize=10,
        color="#18222d", zorder=4, label="Измерения",
    )
    axes[1].plot(
        lengths, [*measured[:2], prediction[FOCUS]], "o--",
        color=COLORS[3], markerfacecolor="none", markeredgewidth=1.5,
        markersize=13, zorder=3, label="Дистиллированный DAG",
    )
    axes[1].set(xlabel="Длина кабеля, м", ylabel="Время эха, мкс",
                xticks=lengths)
    axes[1].legend()
    plt.show()


def show_sensor_check(results):
    """Display the echo figure and tabulate the held-out timing errors."""
    sensor = results.clean["sensor_check"]
    plot_sensor_echo(sensor)

    rows = ["| Модель | Ошибка времени эха на 20 м, нс |", "| --- | ---: |"]
    methods = ("constant_delay", "fixed_maxwell", "teacher",
               "supervised_interventional", FOCUS)
    labels = MODEL_LABELS | {
        "teacher": "Учитель", "constant_delay": "Постоянная задержка",
    }

    for key in methods:
        label = labels[key]
        rows.append(f'| {label} | {sensor["absolute_error_ns"][key]:.1f} |')

    display(Markdown("\n".join(rows)))


def show_search_budgets(results):
    """Report the number and type of search moves in each run."""
    rows = [
        "| Калибровка | Метод | Предложено | Оценено DAG | Принято правок "
        "выражений | Узлов в победителе |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for title, run in zip(TITLES, results.runs):
        for key in METHODS:
            model = run["student"][key]
            accepted = sum(
                move["edit"] == "rewrite" and move["accepted"]
                for trace in model["history"] for move in trace
            )
            rows.append(
                f'| {title} | {MODEL_LABELS[key]} | {model["proposals"]} '
                f'| {model["visited"]} | {accepted} '
                f'| {model["validation"]["nodes"]} |'
            )
    display(Markdown("\n".join(rows)))


def show_complexity_sensitivity(results):
    """Re-rank saved candidates under alternative node penalties."""
    weights = (0, 0.00005, COMPLEXITY_WEIGHT)
    rows = [
        "| Калибровка | Граф при γ = 0 | Граф при γ = 0,00005 "
        "| Граф при γ = 0,0002 |",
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

