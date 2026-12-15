# Graduated Optimization in Matrix Factorization

This project investigates whether graduated optimization reduces the work needed to solve an unconstrained $2\times 2$ matrix factorization problem. We ask whether centering, a bound on the distance between minimizers at successive smoothing levels, predicts when this approach helps.

[Read the full research report](report.pdf)

## Key findings

- Both targets required the same number of gradient steps at all 201 stopping points, even though only one satisfied the centering inequality.
- Solving the first problem more accurately can slow down the second stage. At an exact first-stage minimum, gradient descent can leave a newly active component at zero indefinitely.
- For balanced, aligned factors under the conditions of Theorem 1, the time to recover a suppressed component from a positive entry grows linearly with the number of first-stage steps.
- After 200 preliminary steps, adding Gaussian noise reduced the mean total from 419 to 273 steps. Direct training took 30 steps.

![The smaller product entry reaches 0.324 after 33 second-stage steps with direct training and 127 after 100 preliminary steps. From an exact first-stage solution it stays at zero.](figures/recovery_paths.png)

*Figure 1 tracks recovery of one component. The total training costs above count both stages until the full objective reaches the loss tolerance.*

## Installation and usage

Use Python 3.12 with NumPy and Matplotlib. From the repository root, install the dependencies and run all experiments.

```bash
python -m pip install -r requirements.txt
python run_experiments.py
```

Run the automated tests.

```bash
python -m unittest discover -s tests -v
```

## Repository structure

| File                                              | Purpose                                                                                              |
| ------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| [run_experiments.py](run_experiments.py)           | Runs all experiments and exports the results.                                                        |
| [src/gradient_descent.py](src/gradient_descent.py) | Computes the loss and gradients and updates both factors simultaneously.                             |
| [src/centering.py](src/centering.py)               | Computes optimal product singular values, minimum losses and distances between optimal factor pairs. |
| [src/recovery.py](src/recovery.py)                 | Defines the shared parameters, training procedure and stopping rules.                                |
| [src/figures.py](src/figures.py)                   | Generates the two figures in the report.                                                             |
| [experiments/](experiments/)                       | Implements the four experiments listed below.                                                        |
| [tests/](tests/)                                   | Checks the mathematical implementation and reported results.                                         |

## Parameters

The shared defaults are defined in [src/recovery.py](src/recovery.py).

| Parameter  | Default         | Description                                                |
| ---------- | --------------- | ---------------------------------------------------------- |
| `M1`     | diag(2, 0.65)   | Target that satisfies the centering inequality             |
| `M2`     | diag(1.2, 0.65) | Target that violates the centering inequality              |
| `LAMBDA` | 1.0             | First-stage regularization penalty                         |
| `MU`     | 0.25            | Second-stage regularization penalty                        |
| `ETA`    | 0.1             | Learning rate for both stages                              |
| `RHO`    | 0.9             | Fraction of the optimal factor entry required for recovery |
| `TOL`    | 0.01            | Maximum gap between the second-stage loss and its minimum  |
| `CAP`    | 1,000           | Maximum number of second-stage steps                       |

The first stage runs for $N$ steps. The second stage starts from the resulting factors and tracks two quantities independently.

- $T$ counts steps until the smaller product entry reaches 81% of its new optimum. This corresponds to 90% in each balanced factor.
- $S$ counts steps until the full loss gap is at most 0.01. Total training cost is $N+S$. Direct training uses $N=0$.

[experiments/perturbations.py](experiments/perturbations.py) defines the noise level, random seeds and the value used to restore the two suppressed entries in the targeted experiment.

## Experiments

| Script                                                        | Report section | Question                                                                 |
| ------------------------------------------------------------- | -------------- | ------------------------------------------------------------------------ |
| [recovery_delay.py](experiments/recovery_delay.py)             | 4.2–4.3       | How does first-stage accuracy affect recovery time?                      |
| [centering_comparison.py](experiments/centering_comparison.py) | 5.1–5.2       | Does satisfying the centering inequality predict computational savings?  |
| [perturbations.py](experiments/perturbations.py)               | 5.3            | Can a targeted change or Gaussian noise reduce the recovery delay?       |
| [initialization.py](experiments/initialization.py)             | 5.4            | How do the results change when the larger component also needs training? |

## Generated outputs

Running `python run_experiments.py` creates or updates two directories.

- `results/` contains CSV files with the optimal products, centering distances, recovery trajectories, step counts, individual randomized trials and summary statistics.
- `figures/` contains `recovery_paths.pdf` and `total_steps.pdf` for the report, plus `recovery_paths.png`.

The runner computes every output from the initial factors and experiment settings. It does not read previously generated CSVs.

## Reproducibility

The Gaussian perturbation experiment uses seeds 1000 through 1999. Each seed generates one pair of noise matrices, reused after 25 and 200 first-stage steps. This gives 1,000 paired comparisons across 2,000 runs.

The tests check gradients against finite differences, compare scalar and full matrix updates across 402 deterministic runs, and verify the results reported in the paper. The numerical checks use the default experimental parameters.
