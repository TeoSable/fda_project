# Distilling neural forecasts into graphs of Maxwell's equations

A convolutional network forecasts ten electromagnetic field frames from one
initial frame and two material maps. The student is a computational graph that
defines a system of differential equations. The experiments compare methods for
selecting graph structures, fitting their coefficients, and transferring
simulated wave speeds to a measured cable echo.

- [Experiment notebook](maxwell_distillation.ipynb) describes the protocol,
  loads the saved results, and exports the plots as PDFs to
  [`report/img`](report/img). Run all cells from the project root to refresh the
  manuscript figures.
- [LaTeX manuscript](report/main.tex) ·
  [Compiled PDF](report/FDA_Project_Report.pdf) ·
  [Elsevier LaTeX template](https://www.elsevier.com/researcher/author/policies-and-guidelines/latex-instructions).
  The manuscript uses Elsevier's `elsarticle` class and is prepared for
  *Journal of Computational Physics*.
- [Data sources and checksums](data/README.md) ·
  [Use of AI in code development](AI_USAGE.md) · [MIT license](LICENSE).

## Run the project

Run the commands from the project root with Python 3.10 or later.
The repository includes the saved results and three voltage traces.
Open `maxwell_distillation.ipynb` in a Jupyter-compatible editor to explore the
results with the Python environment you set up below.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The following commands compare clean targets, noisy calibration targets, and
noisy targets in both calibration and student validation. All three runs share
one clean test split and one frozen teacher. The two noisy runs share the
calibration noise realization.

```sh
python -m maxwell_distill.experiment --save-collection
python -m maxwell_distill.experiment --calibration-noise 0.12 --teacher-from results/expressions --output results/expressions/noisy
python -m maxwell_distill.experiment --calibration-noise 0.12 --validation-noise 0.12 --teacher-from results/expressions/noisy --output results/expressions/noisy_validation
python -m maxwell_distill.compare
```

Run `python -m maxwell_distill.compare --refit` to repeat the common RK4
coefficient fit on the saved graph selections.
Use `python -m maxwell_distill.compare --annealing-control` to add or rerun
the paired zero-penalty annealing searches using the seeds in a saved comparison.
Use `python -m maxwell_distill.compare --case noisy_validation` to rerun just
the comparison with noise in both splits.

## Code map

| Module | Purpose |
| --- | --- |
| `physics.py`, `teacher.py` | Trajectory generation, RK4, and convolutional forecasting |
| `graph.py`, `rewrites.py` | DAG compilation, grammar, and legal rewrites |
| `selection.py`, `interventions.py` | Distillation, coefficient fitting, conditional perturbations, and annealing |
| `compare.py`, `discover.py`, `ubic.py`, `regression.py`, `ensemble_sindy.py` | Comparison methods and common coefficient refitting |
| `sensor.py` | Echo detection and wave-speed transfer |
| `notebook_views.py`, `*_views.py` | Notebook plots and standalone HTML viewers |
| `tests/` | Unit and regression tests |
