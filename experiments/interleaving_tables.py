"""Appendix on the interleaving process: widths, rotary against learned positions, six generators, and the readout over
training, from the readouts of experiments/interleaving.py (run it without --last for the readout over training).

Every number is the mean R² of a group of cells (generator that comes next, generator read), shared probe:
    next             the generator that comes next in the fixed order
    can emit         the other generators that can still emit next (only for λ > 0: not shown yet in this round)
    cannot emit      the generators that cannot emit next

    uv run python -m experiments.interleaving_tables

writes results/interleaving_tables.md and results/figures/interleaving_by_step_<schedule>.png. Conditions without
readouts are left out.
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import excess_losses_of, saved_step_of
from experiments.interleaving import (
    SCHEDULES,
    SHARED_PROBE,
    Condition,
    conditions_of,
    readouts_directory_of,
    run_directory_of,
)

GROUP_COLOURS = {"next": "#482374", "can emit": "#21958b", "cannot emit": "#f9a074"}
PANELS_PER_ROW = 5


def group_of(row: dict) -> str:
    if row["generator"] == row["position_class"]:
        return "next"
    return "can emit" if row["can_emit_next"] else "cannot emit"


def group_means(rows: list[dict], strength: float) -> dict[str, float]:
    """{group: mean R²} at one readout λ; groups without cells are left out (λ = 0: "can emit")."""
    values_of_group = {group: [] for group in GROUP_COLOURS}
    for row in rows:
        if row["probe"] == SHARED_PROBE and row["readout_strength"] == strength:
            values_of_group[group_of(row)].append(row["r_squared"])
    return {group: float(np.mean(values)) for group, values in values_of_group.items() if values}


def readouts_by_step(schedule_name: str, condition: Condition) -> dict[int, list[dict]]:
    """{step: rows} of every readout there is, in the order of the steps."""
    paths = sorted(readouts_directory_of(schedule_name, condition).glob("step_*.json"))
    return {saved_step_of(path): json.loads(path.read_text()) for path in paths}


def curves_of(schedule_name: str) -> list[tuple[Condition, float, dict[int, dict[str, float]]]]:
    """(condition, readout λ, {step: group means}) of every condition with readouts."""
    curves = []
    for condition in conditions_of(schedule_name):
        readouts = readouts_by_step(schedule_name, condition)
        if not readouts:
            continue
        for strength in condition.told_strengths:
            means = {step: group_means(rows, strength) for step, rows in readouts.items()}
            curves.append((condition, strength, means))
    return curves


def final_table(schedule_name: str) -> list[str]:
    last_step = SCHEDULES[schedule_name].steps
    lines = [f"## {schedule_name}: step {last_step}", "",
             "| model | told λ | excess loss (nats per token) | next | can emit | cannot emit |", "|---|---|---|---|---|---|"]
    for condition, strength, means_of_step in curves_of(schedule_name):
        if last_step not in means_of_step:
            continue
        means = means_of_step[last_step]
        cells = [f"{means[group]:.3f}" if group in means else "–" for group in GROUP_COLOURS]
        excess_loss = excess_losses_of(run_directory_of(schedule_name, condition))[last_step]
        lines.append(f"| {condition.name} | {strength:g} | {excess_loss:.1e} | {' | '.join(cells)} |")
    return lines + [""]


def by_step_figure(schedule_name: str) -> None:
    """One panel per model and readout λ: the group means against the training step (step 0 left out: log axis)."""
    curves = curves_of(schedule_name)
    if not curves:
        return
    number_of_rows = -(-len(curves) // PANELS_PER_ROW)
    figure, all_axes = plt.subplots(number_of_rows, PANELS_PER_ROW, figsize=(15, 2.6 * number_of_rows), sharex=True,
                                    sharey=True, squeeze=False, layout="constrained")
    for axes in all_axes.flat[len(curves):]:
        axes.axis("off")
    for axes, (condition, strength, means_of_step) in zip(all_axes.flat, curves):
        for group, colour in GROUP_COLOURS.items():
            steps = [step for step, means in means_of_step.items() if step > 0 and group in means]
            axes.plot(steps, [means_of_step[step][group] for step in steps], color=colour, label=group)
        axes.set_xscale("log")
        axes.set_ylim(-0.05, 1.02)
        title = condition.name + (f", told λ = {strength:g}" if condition.announced else "")
        axes.set_title(title, size=8.5)
    for axes in all_axes[:, 0]:
        axes.set_ylabel("belief $R^2$")
    figure.supxlabel("training step")
    handles = [plt.Line2D([], [], color=colour) for colour in GROUP_COLOURS.values()]
    figure.legend(handles, list(GROUP_COLOURS), loc="outside upper center", ncol=3, frameon=False)
    path = RESULTS_DIRECTORY / "figures" / f"interleaving_by_step_{schedule_name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)


def main() -> None:
    lines = []
    for schedule_name in SCHEDULES:
        lines += final_table(schedule_name)
        by_step_figure(schedule_name)
    path = RESULTS_DIRECTORY / "interleaving_tables.md"
    path.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
