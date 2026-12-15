"""Reproduce the numerical results in the paper without reading saved results."""

import argparse
import csv
from pathlib import Path

from experiments import centering_comparison, initialization, perturbations, recovery_delay
from src.figures import recovery_plot, total_plot


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output):
    results = output / "results"
    figures = output / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    paths = recovery_delay.paths()
    stopping = recovery_delay.stopping_accuracy()
    geometry, steps = centering_comparison.run()
    summary, trials, targeted = perturbations.run()
    sensitivity = initialization.run()
    for name, rows in [
        ("recovery", paths), ("stopping", stopping),
        ("centering", geometry), ("step_counts", steps),
        ("perturbations", summary), ("noise_trials", trials),
        ("targeted", targeted), ("initialization", sensitivity),
    ]:
        write_csv(results / f"{name}.csv", rows)
    recovery_plot(paths, figures)
    total_plot(steps, figures)

    print(f"Theorem 1: predicted slope = {recovery_delay.predicted_slope():.6f}")
    for row in stopping:
        print("First-stage tolerance {tolerance:g}: N={N}, T={T}".format(**row))
    for row in geometry:
        print("{target}: distance={distance:.6f}, passes={passes}".format(**row))
    print("\nTarget    N    T    S    N+S")
    for row in steps:
        if row["N"] in (0, 100, 200):
            print("{target:6} {N:4} {T:4} {S:4} {total:6}".format(**row))
    print("\nOne-time Gaussian perturbation")
    for row in summary:
        print("N={N}: S={S} without noise, {noisy_S_mean:.1f} +/- {noisy_S_sd:.1f} "
              "with noise ({runs} trials)".format(**row))
    print("\nTargeted change at N={N}: T goes from {T} to {changed_T}".format(**targeted[0]))
    for row in sensitivity:
        print("Alternative initialization: N={N}, T={T}, S={S}, total={total}".format(**row))
    print(f"\nWrote results and figures under {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Parent directory for results/ and figures/ (default: project root)")
    run(parser.parse_args().output_dir)
