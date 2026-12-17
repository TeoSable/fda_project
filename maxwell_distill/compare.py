"""Run paired UBIC, DISCOVER and annealing comparisons on Maxwell data."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .discover import discover
from .ensemble_sindy import REPLICATES, select_ensemble
from .experiment import (
    Config,
    candidate_evaluator,
    load_teacher_weights,
    make_splits,
    paired_interval,
    score_prediction,
    search_graphs,
    student_splits,
)
from .graph import forecast
from .interventions import ConditionalIntervention
from .regression import select_regression
from .rewrites import EXPRESSION_GRAPHS, OPTIONAL
from .selection import assess, fit_rollout
from .ubic import rank_ubic, ubic_statistics


TRUST = 0.5
INTERVENTION_WEIGHT = 0.02
ANNEALING_CONTROL = "annealing_no_penalty"
STARTS = (OPTIONAL, ())
CASES = ("clean", "noisy", "noisy_validation")


def load_run(root, case):
    """Restore the original data configuration and the frozen teacher."""
    path = root if case == "clean" else root / case
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    name = summary["selected_teacher"]
    teacher = load_teacher_weights(path / "teachers.npz", (name,))[name]
    return Config(**summary["config"]), name, teacher


def describe(
    terms, candidate, test, proxy, config, weight=INTERVENTION_WEIGHT
):
    """Report the objective, graph and held-out trajectory metrics."""
    prediction = forecast(
        terms, candidate.coefficients, test, config.dt, config.frames
    )
    return {
        "terms": terms,
        "coefficients": candidate.coefficients,
        "validation_objective": candidate.score(weight),
        "validation_loss": candidate.loss,
        "nodes": candidate.nodes,
        "test": score_prediction(prediction, proxy, test),
    }


def prepare_comparison(config, teacher):
    """Restore the student splits and the frozen teacher's forecasts."""
    # The training split is reproduced only to keep the original split setup.
    split = make_splits(config)
    calibration, validation, test = (
        split[name] for name in ("calibration", "validation", "test")
    )
    frames = config.frames
    proxy_cal = teacher.predict(
        calibration.initial, calibration.material, frames
    )
    proxy_val = teacher.predict(
        validation.initial, validation.material, frames
    )
    proxy_test = teacher.predict(test.initial, test.material, frames)
    calibration, validation = student_splits(calibration, validation, config)
    return calibration, validation, test, proxy_cal, proxy_val, proxy_test


def record_annealing_control(run, evaluate, test, proxy_test, config):
    """Add a zero-penalty search with the same seed and proposal count."""
    seed = run["seed"]
    search = search_graphs(evaluate, seed, TRUST, weight=0)
    terms = search["terms"]
    model = describe(
        terms, evaluate(terms), test, proxy_test, config, weight=0
    )
    run["models"][ANNEALING_CONTROL] = model
    run["annealing_no_penalty_proposals"] = search["proposals"]
    run["annealing_no_penalty_budget"] = search["visited"]
    run["annealing_no_penalty_pool"] = [
        {"terms": item["terms"], "score": item["score"]}
        for item in search["candidates"]
    ]
    run["difference_to_annealing_ci"][ANNEALING_CONTROL] = paired_interval(
        model["test"]["per_trajectory"],
        run["models"]["annealing"]["test"]["per_trajectory"],
        test.family, seed,
    )
    print(f"  annealing without penalty {seed}: {terms} "
          f"({search['visited']} distinct graphs)", flush=True)


def add_annealing_control(result, config, teacher):
    """Add zero-penalty searches to a saved set of paired comparisons."""
    if Config(**result["config"]) != config:
        raise ValueError("The comparisons and original experiment disagree")
    calibration, validation, test, proxy_cal, proxy_val, proxy_test = (
        prepare_comparison(config, teacher)
    )
    evaluate = candidate_evaluator(
        config, calibration, validation, proxy_cal, proxy_val, TRUST
    )
    for run in result["runs"]:
        record_annealing_control(run, evaluate, test, proxy_test, config)
    return result


def compare_run(config, teacher_name, teacher, repeats):
    """Repeat the paired searches on a fixed split and noise realization."""
    calibration, validation, test, proxy_cal, proxy_val, proxy_test = (
        prepare_comparison(config, teacher)
    )
    evaluate = candidate_evaluator(
        config, calibration, validation, proxy_cal, proxy_val, TRUST
    )
    scale = ConditionalIntervention.prepare(
        proxy_cal, proxy_val - validation.future, calibration.family,
        config.calibration_noise, TRUST, config.seed + 5,
    ).scale
    target = (1 - TRUST) * calibration.future + TRUST * proxy_cal
    statistics = {}
    runs = []

    def validation_loss(terms):
        """Tune the UBIC uncertainty weight without looking at the test set."""
        return evaluate(terms).loss

    for repeat in range(repeats):
        seed = config.seed + 101 * repeat
        annealing = search_graphs(evaluate, seed, TRUST, INTERVENTION_WEIGHT)
        pool = tuple(item["terms"] for item in annealing["candidates"])
        budget = len(pool)
        discover_terms, discover_scores, discover_trace = discover(
            evaluate, STARTS, seed, INTERVENTION_WEIGHT, budget
        )

        for terms in pool:
            if terms not in statistics:
                statistics[terms] = ubic_statistics(
                    terms, evaluate(terms).coefficients, calibration,
                    target, scale, config.dt,
                )

        ubic_terms, weight, scores = rank_ubic(
            {terms: statistics[terms] for terms in pool},
            validation_loss, len(calibration.initial),
        )

        terms_by_method = {
            "annealing": annealing["terms"], "ubic": ubic_terms,
            "discover": discover_terms,
        }
        models = {
            name: describe(terms, evaluate(terms), test, proxy_test, config)
            for name, terms in terms_by_method.items()
        }
        intervals = {
            name: paired_interval(
                model["test"]["per_trajectory"],
                models["annealing"]["test"]["per_trajectory"],
                test.family, seed,
            )
            for name, model in models.items() if name != "annealing"
        }

        runs.append({
            "seed": seed,
            "evaluation_budget": budget,
            "annealing_proposals": annealing["proposals"],
            "discover_proposals": len(discover_trace),
            "common_pool": [
                {"terms": terms, "annealing_score": evaluate(terms).score(
                    INTERVENTION_WEIGHT
                ), "ubic_score": scores[terms], **asdict(statistics[terms])}
                for terms in pool
            ],
            "discover_pool": [
                {"terms": terms, "score": score}
                for terms, score in discover_scores.items()
            ],
            "ubic_weight": weight,
            "models": models,
            "difference_to_annealing_ci": intervals,
        })
        record_annealing_control(runs[-1], evaluate, test, proxy_test, config)
        print(f"  seed {seed}: budget {budget}, {terms_by_method}", flush=True)

    return {
        "config": asdict(config),
        "teacher": teacher_name,
        "trust": TRUST,
        "intervention_weight": INTERVENTION_WEIGHT,
        "runs": runs,
    }


def uniform_search(evaluate, seed, budget):
    """Score uniform draws without replacement after the common two starts."""
    available = [terms for terms in EXPRESSION_GRAPHS if terms not in STARTS]
    if not len(STARTS) <= budget <= len(EXPRESSION_GRAPHS):
        raise ValueError("The budget must accommodate the starts and grammar")
    indices = np.random.default_rng(seed).choice(
        len(available), budget - len(STARTS), replace=False
    )
    visits = (*STARTS, *(available[i] for i in indices))
    scores = {
        terms: evaluate(terms).score(INTERVENTION_WEIGHT) for terms in visits
    }
    return min(scores, key=scores.get), scores


def add_baselines(result, config, teacher):
    """Extend the saved runs with uniform and grouped regression baselines."""
    if Config(**result["config"]) != config:
        raise ValueError("The comparisons and original experiment disagree")
    calibration, validation, test, proxy_cal, proxy_val, proxy_test = (
        prepare_comparison(config, teacher)
    )
    evaluate = candidate_evaluator(
        config, calibration, validation, proxy_cal, proxy_val, TRUST
    )
    target = (1 - TRUST) * calibration.future + TRUST * proxy_cal
    probe = ConditionalIntervention.prepare(
        proxy_cal, proxy_val - validation.future, calibration.family,
        config.calibration_noise, TRUST, config.seed + 5,
    )

    regressions = {}
    for name, spans in (("strong", ()), ("weak", (4, 6, 8))):
        terms, coefficients, span, loss = select_regression(
            calibration, target, validation, proxy_val, TRUST, config.dt, spans
        )
        intervention = probe.assess(
            terms, coefficients, calibration, target, config.dt
        )
        candidate = assess(
            terms, coefficients, validation, proxy_val, intervention,
            TRUST, config.dt,
        )
        regressions[name] = {
            **describe(terms, candidate, test, proxy_test, config),
            "weak_span": span,
            "selection_mse": loss,
        }
        print(f"  {name}: {terms}, span {span}", flush=True)

    result["regression_baselines"] = regressions
    for run in result["runs"]:
        seed = run["seed"]
        budget = run["evaluation_budget"]
        terms, scores = uniform_search(evaluate, seed, budget)
        model = describe(terms, evaluate(terms), test, proxy_test, config)
        run["models"]["uniform"] = model
        run["uniform_pool"] = [
            {"terms": graph, "score": score} for graph, score in scores.items()
        ]
        run["difference_to_annealing_ci"]["uniform"] = paired_interval(
            model["test"]["per_trajectory"],
            run["models"]["annealing"]["test"]["per_trajectory"],
            test.family, seed,
        )
        print(f"  uniform {seed}: {terms}", flush=True)

    return result


def add_ensembles(result, config, teacher):
    """Evaluate the bagged strong and weak fits on the original test split."""
    if Config(**result["config"]) != config:
        raise ValueError("The comparisons and original experiment disagree")
    calibration, validation, test, proxy_cal, proxy_val, proxy_test = (
        prepare_comparison(config, teacher)
    )
    target = (1 - TRUST) * calibration.future + TRUST * proxy_cal
    probe = ConditionalIntervention.prepare(
        proxy_cal, proxy_val - validation.future, calibration.family,
        config.calibration_noise, TRUST, config.seed + 5,
    )
    seed = config.seed + 800
    for name, spans in (("ensemble_sindy", ()), ("ensemble_weak", (4, 6, 8))):
        fit = select_ensemble(
            calibration, target, validation, proxy_val, TRUST, config.dt,
            seed, spans,
        )
        intervention = probe.assess(
            fit.terms, fit.coefficients, calibration, target, config.dt
        )
        candidate = assess(
            fit.terms, fit.coefficients, validation, proxy_val, intervention,
            TRUST, config.dt,
        )
        result["regression_baselines"][name] = {
            **describe(fit.terms, candidate, test, proxy_test, config),
            "weak_span": fit.span,
            "selection_mse": fit.loss,
            "inclusion_probability": fit.probabilities,
            "threshold": fit.threshold,
            "base_size": fit.base_size,
            "bootstrap_seed": seed,
            "bootstrap_replicates": REPLICATES,
        }
        print(f"  {name}: {fit.terms}, span {fit.span}, "
              f"threshold {fit.threshold}", flush=True)
    return result


def refit_models(models, calibration, test, proxy_cal, proxy_test, config):
    """Attach one shared RK4 refit per distinct graph to the supplied models.

    Add a rollout_refit entry with coefficients and test metrics to each
    model. Return the number of unique graphs fitted on this calibration.
    """
    refits = {}
    for model in models:
        terms = tuple(model["terms"])
        if terms not in refits:
            coefficients = fit_rollout(
                terms, calibration, proxy_cal, TRUST, config.dt
            )
            prediction = forecast(
                terms, coefficients, test, config.dt, config.frames
            )
            refits[terms] = {
                "coefficients": coefficients,
                "test": score_prediction(prediction, proxy_test, test),
            }
        model["rollout_refit"] = refits[terms]
    return len(refits)


def refit_comparison(result, original, config, teacher):
    """Apply the same RK4 fit to the searched and predefined structures."""
    if (Config(**result["config"]) != config
            or Config(**original["config"]) != config):
        raise ValueError("The comparisons and original experiment disagree")
    if result["teacher"] != original["selected_teacher"]:
        raise ValueError(
            "The comparisons and original experiment use different teachers"
        )

    calibration, _, test, proxy_cal, _, proxy_test = prepare_comparison(
        config, teacher
    )
    fields = ("terms", "coefficients", "test")
    original_dags = {
        name: {field: model[field] for field in fields}
        for name, model in original["student"].items()
    }
    models = [
        model for run in result["runs"] for model in run["models"].values()
    ]
    models.extend(result["regression_baselines"].values())
    models.extend(original_dags.values())
    count = refit_models(
        models, calibration, test, proxy_cal, proxy_test, config
    )
    result["original_dags"] = original_dags
    result["common_refit"] = {
        "solver": "RK4 / damped Gauss–Newton",
        "trust": TRUST,
        "trajectories": len(calibration.initial),
        "unique_graphs": count,
    }
    print(f"  RK4: refitted {count} distinct DAGs", flush=True)
    return result


def main():
    """Reproduce requested comparison cases and save one JSON per case."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("results/expressions"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/comparisons"))
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--repeats", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--additional", action="store_true",
                       help="update the uniform and regression comparisons")
    modes.add_argument("--ensemble", action="store_true",
                       help="update only the ensemble comparisons")
    modes.add_argument("--refit", action="store_true",
                       help="refit coefficients on the saved graph selections")
    modes.add_argument("--annealing-control", action="store_true",
                       help="add zero-penalty annealing to saved comparisons")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    for case in args.case or CASES:
        print(case, flush=True)
        config, name, teacher = load_run(args.root, case)
        path = args.output / f"{case}.json"
        update = (args.additional or args.ensemble or args.refit
                  or args.annealing_control)
        if update:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if args.refit:
                result = previous
            elif args.annealing_control:
                result = add_annealing_control(previous, config, teacher)
            elif args.ensemble:
                result = add_ensembles(previous, config, teacher)
            else:
                result = add_ensembles(
                    add_baselines(previous, config, teacher), config, teacher
                )
        else:
            original = compare_run(config, name, teacher, args.repeats)
            result = add_ensembles(
                add_baselines(original, config, teacher), config, teacher
            )
        source = args.root if case == "clean" else args.root / case
        summary_path = source / "summary.json"
        original_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        result = refit_comparison(result, original_summary, config, teacher)
        pending = path.with_suffix(".json.tmp")
        pending.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
            + "\n", encoding="utf-8",
        )
        pending.replace(path)


if __name__ == "__main__":
    main()
