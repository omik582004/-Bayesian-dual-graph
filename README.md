# Bayesian Dual-Graph Modeling of Information Loss in Spatio-Temporal Monitoring Networks

**Omid Karimi and Fatemeh Hosseini** · Department of Statistics, Semnan University, Iran

This repository accompanies the manuscript. One graph describes dependence between pollution measurements. A second graph describes which stations tend to stop reporting together. The analysis asks how much predictive information is lost when observations are unavailable and how well that loss can be forecast.

All computations are in [dual_graph.py](dual_graph.py). The [data guide](data/README.md) describes the simulation outputs, aggregate evaluation tables and inputs for the Tehran study. The public simulations run without access to the monitoring records.

## Run the simulations

Use Python 3.12 from the repository root. The following commands create an isolated environment on Linux or macOS. On Windows, activate it with `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python dual_graph.py exact
python dual_graph.py simulations --work run
python dual_graph.py verify-simulations --work run
```

The exact calculation prints the finite example. The simulations generate ten CSV files in `run/results/`. The verification command checks every released table, including replicate scores and chain diagnostics. Use `python dual_graph.py --help` to see individual stages.

## Reproduce the Tehran evaluation with authorized inputs

Obtain the three files described in the [input specification](data/README.md#authorized-inputs) and keep them in a private directory outside the checkout. Use a new private work directory for each run. Substitute your own absolute paths below.

```bash
python dual_graph.py tehran --data /private/inputs --work /private/analysis
python dual_graph.py verify-tehran --work /private/analysis
```

The second command checks 14 aggregate tables. The analysis also creates private station-level files, fitted draws and forecast records under `results/`, manuscript figures under `figures/`, and a spatial atlas in the work directory. Keep these outputs private. The released summary tables alone cannot reconstruct the station-level analysis or maps.

## Workflow guide

| Manuscript topic | Stages in execution order | Principal outputs |
| --- | --- | --- |
| Controlled simulations | `exact`, `small`, `blocks`, `ring` | Exact probabilities, reporting groups, persistence at two network sizes, misspecification |
| Monitoring network and model fitting | `eda`, `train` | Reporting summaries, training folds and candidate filters |
| Information loss | `risk`, `report`, `backup`, `noise` | Loss distributions, calibration, paired comparisons, backup information and noise sensitivity |
| Primary subindex | `prepare`, `predict` | Retrospective forecasts and controlled withdrawals |
| Spatial evaluation | `spatial`, `plots`, `issue` | Held-out station errors, six figures, atlas and forecast records |
| Sensitivity and diagnostics | `s6`, `audit`, `check` | Graph-constrained fit, scale comparison, chain and forecast checks |

Use `all` to run both workflows in order. To continue an interrupted Tehran run, append, for example, `--start predict` to the Tehran command with the same data and work directories. This reruns that stage and all subsequent stages. It requires the complete outputs of all earlier stages. Individual stage names run just that stage. Existing files in a work directory may be overwritten.

The code fixes simulation seeds and limits numerical-library threads. Run with assertions enabled. Both verification commands compare CSV entries with relative tolerance 1e-6 and absolute tolerance 1e-8. Different numerical libraries can change optimization and Monte Carlo trajectories. Investigate discrepancies before interpreting a new run.

## Citation and access

Please cite the manuscript by Karimi and Hosseini using the title above. For questions about the study inputs, contact the corresponding author at omid.karimi@semnan.ac.ir. Permission to use the original records must be obtained from the relevant data providers.
