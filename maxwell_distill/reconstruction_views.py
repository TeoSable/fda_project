"""Compare saved field forecasts for one held-out Maxwell trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np

from .experiment import DISTILLED_INTERVENTIONAL


TEMPLATE = Path(__file__).with_name("reconstruction_explorer.html")
SERIES = ("target", "teacher", "student")


def load_initial_frame(archive_path, example):
    """Match the saved forecasts to their original test trajectory."""
    with np.load(archive_path, allow_pickle=False) as archive:
        sequence = np.flatnonzero(archive["test_family"] == "conductive")
        if not sequence.size:
            raise ValueError("The collection has no conductive test case")

        index = int(sequence[0])
        initial = archive["test_initial"][index]
        target = archive["test_future"][index]
        material = archive["test_material"][index]
        if not (np.array_equal(example["target"], target)
                and np.array_equal(example["material"], material)):
            raise ValueError("The example does not match the collection")
    return initial, index


def field_diagnostics(fields):
    """Compute relative frame errors and common color limits."""
    differences = fields[1:] - fields[0]
    space_axes = (3, 4)
    norm = np.sqrt(np.sum(fields[0] ** 2, axis=(2, 3), dtype=np.float64))
    magnitude = np.sqrt(np.sum(differences ** 2, axis=space_axes,
                               dtype=np.float64))
    relative = np.divide(
        100 * magnitude, norm, out=np.full_like(magnitude, np.nan),
        where=norm != 0,
    )
    errors = relative.astype(object)
    errors[~np.isfinite(relative)] = None
    return {
        "frameErrors": dict(zip(SERIES[1:], errors.tolist())),
        "fieldLimits": np.max(np.abs(fields), axis=(0, 1, 3, 4)).tolist(),
        "errorLimits": np.max(np.abs(differences), axis=(0, 1, 3, 4)).tolist(),
    }


def prepare_reconstruction(root):
    """Pair the archived initial frame with the three stored rollouts."""
    folder = Path(root) / "expressions"
    summary = json.loads(
        (folder / "summary.json").read_text(encoding="utf-8")
    )
    with np.load(folder / "example.npz", allow_pickle=False) as example:
        initial, index = load_initial_frame(folder / "collection.npz", example)
        fields = np.stack([
            np.concatenate((initial[None], example[key]), axis=0)
            for key in ("target", "teacher", DISTILLED_INTERVENTIONAL)
        ])
        times = np.r_[0, example["times"]].tolist()
        conductivity = example["material"][1]

    probe = np.unravel_index(np.argmax(conductivity), conductivity.shape)
    return {
        "series": dict(zip(SERIES, fields.tolist())),
        "times": times,
        "probe": list(map(int, probe)),
        **field_diagnostics(fields),
        "grid": list(initial.shape[-2:]),
        "seed": summary["config"]["seed"],
        "teacher": summary["selected_teacher"],
        "terms": summary["student"][DISTILLED_INTERVENTIONAL]["terms"],
        "testIndex": index,
    }


def reconstruction_html(data):
    """Embed trajectories in an offline HTML player."""
    payload = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    template = TEMPLATE.read_text(encoding="utf-8")
    return template.replace("__FIELD_DATA__", payload)


def main():
    """Write the offline comparison viewer from saved test forecasts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.results / "expressions/reconstruction.html"
    payload = reconstruction_html(prepare_reconstruction(args.results))
    output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
