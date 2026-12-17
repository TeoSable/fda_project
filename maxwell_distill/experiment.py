"""Run the Maxwell distillation experiment and persist auditable results."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path

import numpy as np

from .graph import CORE, DEFAULTS, OPTIONAL, PHYSICAL, forecast, make_dag
from .interventions import LEVELS, ConditionalIntervention
from .physics import FAMILIES, make_collection, reference
from .rewrites import EXPRESSION_GRAPHS
from .selection import anneal, assess, fit_rollout
from .sensor import evaluate_sensor
from .teacher import Teacher, train_teacher

DISTILLED_INTERVENTIONAL = "distilled_interventional"


@dataclass(frozen=True)
class Config:
    """Sizes are counts per family; the splits use unrelated RNG streams."""

    grid: int = 18
    dt: float = 0.018
    frames: int = 10
    train: int = 25
    calibration: int = 3
    validation: int = 5
    test: int = 12
    seed: int = 2026
    calibration_noise: float = 0
    validation_noise: float = 0


def relative_errors(reference_values, prediction):
    """Return one relative L2 norm per trajectory over all future states."""
    actual = np.asarray(reference_values, dtype=float)
    estimate = np.asarray(prediction, dtype=float)
    if actual.shape != estimate.shape or not actual.size:
        raise ValueError("Expected matching nonempty trajectory arrays")
    if not np.isfinite(actual).all() or not np.isfinite(estimate).all():
        raise ValueError("Trajectories must be finite")
    errors = []
    for target, computed in zip(actual, estimate):
        norm = float(np.linalg.norm(target.ravel()))
        difference = float(np.linalg.norm((computed - target).ravel()))
        if norm:
            errors.append(difference / norm)
        else:
            errors.append(np.inf if difference else 0)
    return np.array(errors)


def score_prediction(prediction, teacher, data):
    """Keep per-trajectory errors to support paired comparisons."""
    truth = relative_errors(data.future, prediction)
    mimic = relative_errors(teacher, prediction)
    return {
        "to_data": float(np.mean(truth)),
        "to_teacher": float(np.mean(mimic)),
        "by_family": {
            name: float(np.mean(truth[data.family == name]))
            for name in FAMILIES
        },
        "per_trajectory": truth.tolist(),
    }


def perturb_labels(data, scale, seed):
    """Add persistent trajectory gain error and independent sensor noise."""
    rng = np.random.default_rng(seed)
    gain = rng.normal(0, scale, size=(len(data.initial), 1, 3, 1, 1))
    noise = rng.normal(0, scale / 2, size=data.future.shape)
    future = (data.future * (1 + gain) + noise).astype(np.float32)
    return replace(data, future=future)


def student_splits(calibration, validation, config):
    """Apply independent target noise after the teacher has been selected."""
    if config.calibration_noise:
        calibration = perturb_labels(
            calibration, config.calibration_noise, config.seed + 4
        )
    if config.validation_noise:
        validation = perturb_labels(
            validation, config.validation_noise, config.seed + 6
        )
    return calibration, validation


def paired_interval(first, second, family, seed):
    """Bootstrap the paired mean difference across complete trajectories."""
    rng = np.random.default_rng(seed)
    difference = np.asarray(first) - second
    runs = [
        rng.choice(difference[family == name],
                   size=(2000, np.count_nonzero(family == name)))
        for name in FAMILIES
    ]
    draws = np.concatenate(runs, axis=1).mean(axis=1)
    return np.percentile(draws, (2.5, 97.5)).tolist()


def make_splits(config):
    """Generate clean splits from independent trajectory seeds."""
    names = ("train", "calibration", "validation", "test")
    return {
        name: make_collection(
            config.seed + i, getattr(config, name), config.grid,
            config.dt, config.frames,
        )
        for i, name in enumerate(names)
    }


def export_collection(path, splits):
    """Save split-prefixed arrays and family labels."""
    arrays = {}
    for name, collection in splits.items():
        for field in ("initial", "material", "future", "family"):
            arrays[f"{name}_{field}"] = getattr(collection, field)
    np.savez_compressed(path, **arrays)


def select_teacher(train, validation, config):
    """Fit candidate teachers and select by the validation rollout."""
    architectures = (
        ("linear_r2", 2, 0, False),
        ("cnn_r1", 1, 24, False),
        ("cnn_r2", 2, 24, False),
        ("cnn_material", 2, 24, True),
    )
    teachers = {
        name: train_teacher(train, radius, width, config.seed, conditioned)
        for name, radius, width, conditioned in architectures
    }

    errors = {}
    for name, model in teachers.items():
        prediction = model.predict(
            validation.initial, validation.material, config.frames
        )
        validation_errors = relative_errors(validation.future, prediction)
        errors[name] = float(validation_errors.mean())

    cnn_names = (name for name in teachers if name.startswith("cnn"))
    selected = min(cnn_names, key=errors.get)
    print(f"Teachers: {errors}; selected {selected}", flush=True)
    return teachers, selected, errors


def candidate_evaluator(config, calibration, validation, proxy_cal, proxy_val,
                        trust):
    """Fit and score each candidate once for a given teacher trust level."""
    dt = config.dt
    target = (1 - trust) * calibration.future + trust * proxy_cal
    probe = ConditionalIntervention.prepare(
        proxy_cal, proxy_val - validation.future, calibration.family,
        config.calibration_noise, trust, config.seed + 5,
    )
    candidates = {}

    def evaluate(terms):
        """Return the cached fit and diagnostics for one graph structure."""
        if terms not in candidates:
            coefficients = fit_rollout(
                terms, calibration, proxy_cal, trust, dt
            )
            intervention = probe.assess(
                terms, coefficients, calibration, target, dt
            )
            candidates[terms] = assess(
                terms, coefficients, validation, proxy_val, intervention,
                trust, dt,
            )
        return candidates[terms]

    return evaluate


def search_graphs(evaluate, seed, trust, weight):
    """Run both annealing chains and retain their best visited candidate."""
    restarts = [
        anneal(evaluate, start, seed + offset, weight)
        for offset, start in enumerate((OPTIONAL, ()))
    ]
    visited = sorted(set().union(*(restart[2] for restart in restarts)))

    def objective(terms):
        """Score a visited graph at the intervention weight of this search."""
        return evaluate(terms).score(weight)

    best = min(visited, key=objective)
    winner = evaluate(best)

    return {
        "terms": best,
        "coefficients": winner.coefficients,
        "trust": trust,
        "intervention_weight": weight,
        "validation": asdict(winner),
        "visited": len(visited),
        "proposals": sum(len(trace) for _, trace, _ in restarts),
        "history": [trace for _, trace, _ in restarts],
        "candidates": [
            {"terms": terms, **asdict(evaluate(terms)),
             "score": objective(terms)}
            for terms in visited
        ],
    }


def fit_graph_models(teacher, calibration, validation, config):
    """Set up the physics baselines and search each student protocol."""
    frames = config.frames
    proxy_cal = teacher.predict(
        calibration.initial, calibration.material, frames
    )
    proxy_val = teacher.predict(
        validation.initial, validation.material, frames
    )

    calibration, validation = student_splits(calibration, validation, config)

    models = {
        "vacuum_maxwell": {
            "terms": (),
            "coefficients": {key: DEFAULTS[key] for key in CORE},
        },
        "fixed_maxwell": {
            "terms": PHYSICAL,
            "coefficients": {key: DEFAULTS[key] for key in CORE + PHYSICAL},
        },
    }
    protocols = (
        ("supervised", 0, 0),
        ("supervised_interventional", 0, 0.02),
        ("distilled", 0.5, 0),
        (DISTILLED_INTERVENTIONAL, 0.5, 0.02),
        ("teacher_only_interventional", 1, 0.02),
    )

    evaluators = {}
    for name, trust, weight in protocols:
        if trust not in evaluators:
            evaluators[trust] = candidate_evaluator(
                config, calibration, validation, proxy_cal, proxy_val, trust
            )
        model = search_graphs(evaluators[trust], config.seed, trust, weight)
        models[name] = model
        print(f'{name}: {model["terms"]} ({model["visited"]} visited)',
              flush=True)

    return models


def score_teachers(teachers, proxy, test, frames):
    """Compare each teacher and persistence on the test trajectories."""
    scores = {}
    for name, model in teachers.items():
        prediction = model.predict(test.initial, test.material, frames)
        scores[name] = score_prediction(prediction, proxy, test)

    persistence = np.broadcast_to(test.initial[:, None], test.future.shape)
    scores["persistence"] = score_prediction(persistence, proxy, test)
    return scores


def score_graphs(models, proxy, test, dt, frames):
    """Attach test metrics and collect the plotted fields and error curves."""
    example = int(np.flatnonzero(test.family == "conductive")[0])
    fields = {
        "target": test.future[example],
        "teacher": proxy[example],
        "material": test.material[example],
        "times": dt * np.arange(1, frames + 1),
        "family": test.family,
    }

    for name, model in models.items():
        terms, coefficients = model["terms"], model["coefficients"]
        prediction = forecast(terms, coefficients, test, dt, frames)
        model["test"] = score_prediction(prediction, proxy, test)
        model["dag"] = make_dag(terms)

        fields[name] = prediction[example]
        fields[f"curve_{name}"] = np.array([
            relative_errors(
                test.future[:, t:t + 1], prediction[:, t:t + 1]
            ).mean()
            for t in range(frames)
        ])

    return fields


def student_intervals(models, test, seed):
    """Compute paired intervals for the main distilled model."""
    distilled = models[DISTILLED_INTERVENTIONAL]["test"]["per_trajectory"]
    return {
        name: paired_interval(
            distilled, models[name]["test"]["per_trajectory"],
            test.family, seed,
        )
        for name in ("supervised", "supervised_interventional", "distilled")
    }


def save_results(output, summary, fields, teachers):
    """Write the report data, plotted arrays and teacher checkpoints."""
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(output / "example.npz", **fields)

    weights = {
        f"{name}_{key}": value
        for name, model in teachers.items()
        for key, value in asdict(model).items()
    }
    np.savez_compressed(output / "teachers.npz", **weights)


def load_teacher_weights(path, names):
    """Reconstruct the requested teachers from a saved NumPy archive."""
    with np.load(path, allow_pickle=False) as weights:
        return {
            name: Teacher(
                int(weights[f"{name}_radius"]),
                bool(weights[f"{name}_conditioned"]),
                weights[f"{name}_hidden"],
                weights[f"{name}_coefficients"],
            )
            for name in names
        }


def restore_teachers(folder, config):
    """Reuse the saved teacher candidates and clean model selection."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    saved = Config(**summary["config"])
    if replace(saved, calibration_noise=config.calibration_noise,
               validation_noise=config.validation_noise) != config:
        raise ValueError("The teacher source must use the same clean splits")

    validation = summary["teacher_validation"]
    teachers = load_teacher_weights(folder / "teachers.npz", validation)
    return teachers, summary["selected_teacher"], validation


def run(output, config=Config(), save_collection=False, teacher_source=None):
    """Prepare data, fit models, evaluate the test split and save results."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dt, frames = config.dt, config.frames

    splits = make_splits(config)
    train, calibration, validation, test = splits.values()
    if save_collection:
        export_collection(output / "collection.npz", splits)

    if teacher_source is None:
        teachers, teacher_name, teacher_validation = select_teacher(
            train, validation, config
        )
    else:
        teachers, teacher_name, teacher_validation = restore_teachers(
            Path(teacher_source), config
        )
    teacher = teachers[teacher_name]
    models = fit_graph_models(teacher, calibration, validation, config)

    proxy_test = teacher.predict(test.initial, test.material, frames)
    teacher_metrics = score_teachers(teachers, proxy_test, test, frames)
    fields = score_graphs(models, proxy_test, test, dt, frames)
    converged = reference(test.initial, test.material, dt, frames, substeps=6)

    summary = {
        "config": asdict(config),
        "selected_teacher": teacher_name,
        "teacher_validation": teacher_validation,
        "teacher_test": teacher_metrics,
        "student": models,
        "search_space_size": len(EXPRESSION_GRAPHS),
        "intervention_levels": LEVELS,
        "paired_difference_ci": student_intervals(models, test, config.seed),
        "time_refinement": float(
            relative_errors(test.future, converged).mean()
        ),
        "sensor_check": evaluate_sensor(models, teacher, dt, config.grid),
    }
    save_results(output, summary, fields, teachers)
    return summary


def main():
    """Read the experiment configuration and run it from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("results/expressions"))
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--calibration-noise", type=float, default=0)
    parser.add_argument("--validation-noise", type=float, default=0)
    parser.add_argument("--teacher-from", type=Path,
                        help="reuse the teacher from a matching saved run")
    parser.add_argument("--save-collection", action="store_true")
    options = parser.parse_args()
    if options.calibration_noise < 0:
        parser.error("--calibration-noise must be nonnegative")
    if options.validation_noise < 0:
        parser.error("--validation-noise must be nonnegative")
    config = Config(
        seed=options.seed, calibration_noise=options.calibration_noise,
        validation_noise=options.validation_noise,
    )
    run(options.output, config, save_collection=options.save_collection,
        teacher_source=options.teacher_from)


if __name__ == "__main__":
    main()
