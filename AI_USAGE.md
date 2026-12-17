# Use of AI in code development

Codex contributed to the Python modules in `maxwell_distill/`, the tests,
and the notebook code. Checks covered the equations, DAG structure,
time-step convergence, reproducibility, and consistency between the plots
and saved results.

The development context included the computational experiment and final
project instructions, four local lab assignments, the paper by Grabovoy
and Strijov, and the LBNL voltage traces. The prompts below are English
translations of the relevant excerpts.

## Initial assignment

> Use the results of lab assignments 1–4, in the corresponding folders, to
> conduct a computational experiment on distilling neural network models into
> mathematical models represented by computational graphs of differential
> equations.
>
> 1. Build a collection of processes governed by Maxwell's equations.
> 2. Select and train a neural network to forecast those processes from one or
>    more initial frames.
> 3. Define a search space of differential equation DAGs with adjustable
>    coefficients around the Maxwell graph. Use the earlier assignments for
>    examples, and consider the solver from lab 2 for coefficient fitting.
> 4. Distil the network with graph search and interventions. Use the loss
>    from Grabovoy and Strijov's *Probabilistic Interpretation of the
>    Distillation Problem*.
> 5. Evaluate distillation using the metrics specified in the assignment.
> 6. Organize the experiment in a Jupyter notebook and put reusable code in
>    separate Python files. Document the code and follow PEP 8.
>
> Limit data downloads to 1 GB, write code comments in English, and try
> multiple approaches.

## Grammar, interventions, and interactive viewers

> Extend the Maxwell grammar so that annealing can rewrite the expressions
> inside branches as well as toggle the branches. Repeat the experiment and
> compare it with the original 16 graphs.

> Visualize the sequence of graphs proposed during annealing for one process.
> Put the visualization code in separate modules and call it from the
> notebook.

> Build a similar HTML viewer for a process and its reconstruction by the
> neural network and the graph model.

> Visualize the largest graph allowed by the grammar and use different
> colours for the branches that are added or removed as a unit. Remove the
> original experiment with the smaller grammar from the code and notebook.

> Make the grammar viewer cover all 1,344 variants. Let readers toggle
> branches and switch between legal forms to see the DAG update immediately.

> Link to the standalone HTML versions from the notebook.

> Adapt the intervention method from lab 2, where a parameter is perturbed
> with noise that depends on its conditional distribution.

The intervention implementation drew on the methods section of
`lab2/notebooks/lab2_interventions.ipynb` and its residual bootstrap and
conditional perturbation code. This project implements the procedure for
field trajectories.

## Method comparisons and common coefficient fitting

| AI-assisted code | Context and checks |
| --- | --- |
| `physics.py`, `teacher.py`, `graph.py`, `rewrites.py`, `selection.py`, `interventions.py` | Maxwell's equations, earlier lab graphs, the lab 2 intervention method, and Eq. (18) of Grabovoy and Strijov. Unit tests cover physical and structural properties. |
| `compare.py`, `discover.py`, `ubic.py`, `regression.py`, `ensemble_sindy.py` | The UBIC, DISCOVER, PDE-FIND, Weak SINDy, and Ensemble-SINDy papers informed the comparison. Candidate pools and search budgets were checked, and selected structures received a common coefficient fit. |
| `notebook_views.py`, the HTML viewers, `sensor.py`, and notebook code | The inputs are saved simulations, trajectory archives, and WISE-CASING voltage traces. The notebook calls plotting functions from Python modules. The HTML viewers run independently. |

> Give the measurements on the cable length versus echo time plot distinct
> markers, such as stars, so they can be distinguished from predictions.
> Break up long sections of code with blank lines and add docstrings.

> Find methods from the research literature to use as comparators, including
> newer methods.

> Compare against UBIC and DISCOVER. Give UBIC the same graphs and give
> DISCOVER the same grammar, objective, and budget as annealing. Run the
> comparisons on clean and noisy data and add the results to the notebook.

> Add more comparators, including Ensemble-SINDy.

> Refit all selected graphs with the same RK4 procedure on the same
> calibration data so that we can compare graph selection quality. Show
> errors before and after refitting and replace oversized notebook tables
> with plots where appropriate.

> Organize the notebook so that the experiments follow a readable sequence.
> Add docstrings and clean up the style of the new code. Format the code
> according to the assignment requirements.

## Visualization code

Codex translated the interfaces of the three standalone HTML viewers,
including labels, dynamic messages, and accessibility descriptions.
Playback, navigation, branch selection, and grid-cell selection were checked.

> Translate the interactive HTML visualizations linked from the notebook
> into English. Translate the labels, controls, and tooltips and preserve
> interactivity.

In `notebook_views.py`, Codex configured DejaVu Serif, label and marker sizes,
plot layouts, and PDF export. Checks covered notebook execution and collisions
between plot labels.

> Adjust the plot layout so that elements do not overlap. Review the code
> again, clean it up, and document anything that still needs documentation.

Codex added independent validation-target noise and checkpoint reuse for a
paired comparison at fixed calibration targets. A regression test checks
that calibration frames, teacher forecasts and clean test frames match.

> Replace the different-seed replication with a run that perturbs both
> calibration and validation and keeps the test clean. Compare the selected
> graphs and test errors against the run with clean validation.

Codex added a paired 50/50 annealing control that disables the sensitivity
penalty and uses the same seeds. The comparison records its search budget,
selected graph, and errors before and after the shared RK4 fit.
