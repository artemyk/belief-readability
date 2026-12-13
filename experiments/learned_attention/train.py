"""Train random networks with fixed attention (network.py) on next-token loss: only the token embedding, the output
layer and, for the learned rule, alpha.

Adam, learning rate 0.01, batch 256. The excess loss is measured every 500 steps. Once the best value has not fallen by
1% in 2000 steps, the learning rate drops to 0.001; once that happens again, training ends.

    uv run python -m experiments.learned_attention.train dice "learned" 0
    uv run python -m experiments.learned_attention.train --all

writes runs/learned-attention/<process>-<rule>-seed-<seed>.pt and .json. Runs that are finished are skipped.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from belief_readability.settings import RUNS_DIRECTORY
from belief_readability.training import choose_device, excess_loss, update_weights
from experiments.learned_attention.network import RULES, FixedAttentionNetwork
from experiments.learned_attention.processes import PROCESSES, process_named

TRAINED_NETWORKS = RUNS_DIRECTORY / "learned-attention"
SEEDS = [0, 1]
LEARNING_RATES = [0.01, 0.001]
EVALUATION_INTERVAL = 500
PATIENCE_STEPS = 2000
SMALLEST_IMPROVEMENT = 0.01  # relative


def path_of(process: str, rule: str, seed: int) -> Path:
    """E.g. ("dice", "covariance rule", 0) -> .../dice-covariance-rule-seed-0.json. The weights are next to it, .pt."""
    rule_part = rule.replace(",", "").replace(" ", "-")
    return TRAINED_NETWORKS / f"{process}-{rule_part}-seed-{seed}.json"


def new_network(process: str, rule: str, seed: int, device: str) -> FixedAttentionNetwork:
    model_config = process_named(process).task.model_config
    covariance_rule_alpha = process_named(process).null_model.attention
    return FixedAttentionNetwork(rule, model_config["n_ctx"], model_config["d_vocab"], seed, device,
                                 covariance_rule_alpha)


def load_trained(process: str, rule: str, seed: int, device: str) -> FixedAttentionNetwork:
    network = new_network(process, rule, seed, device)
    network.load_state_dict(torch.load(path_of(process, rule, seed).with_suffix(".pt"), map_location=device))
    return network.eval()


def train_network(process: str, rule: str, seed: int, device: str) -> None:
    task = process_named(process).task
    network = new_network(process, rule, seed, device)
    optimizer = torch.optim.Adam(network.trainable_parameters(), lr=LEARNING_RATES[0])
    start_time = time.perf_counter()
    history = []
    learning_rate_index = 0
    best_loss = float("inf")
    step_of_best_loss = 0
    step = 0
    while learning_rate_index < len(LEARNING_RATES):
        step += 1
        update_weights(network, optimizer, LEARNING_RATES[learning_rate_index], task.batch(step), device)
        if step % EVALUATION_INTERVAL != 0:
            continue
        excess = excess_loss(network, task.evaluation_inputs, task.evaluation_exact, device)
        history.append({"step": step, "excess_loss": excess, "learning_rate": LEARNING_RATES[learning_rate_index]})
        print(f"{process}, {rule}, seed {seed}, step {step}: excess loss {excess:.5f} "
              f"({time.perf_counter() - start_time:.0f} s)", flush=True)
        if excess < best_loss * (1 - SMALLEST_IMPROVEMENT):
            best_loss = excess
            step_of_best_loss = step
        if step - step_of_best_loss >= PATIENCE_STEPS:
            learning_rate_index += 1
            step_of_best_loss = step
    path = path_of(process, rule, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), path.with_suffix(".pt"))
    record = {"process": process, "rule": rule, "seed": seed, "final_step": step,
              "excess_loss": history[-1]["excess_loss"], "history": history}
    path.write_text(json.dumps(record, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("process", nargs="?", choices=PROCESSES)
    parser.add_argument("rule", nargs="?", choices=RULES)
    parser.add_argument("seed", nargs="?", type=int)
    parser.add_argument("--all", action="store_true", help="both processes, every rule, seeds 0 and 1")
    arguments = parser.parse_args()
    if arguments.all:
        runs = [(process, rule, seed) for seed in SEEDS for process in PROCESSES for rule in RULES]
    elif arguments.seed is not None:
        runs = [(arguments.process, arguments.rule, arguments.seed)]
    else:
        parser.error("name a process, a rule and a seed, or use --all")
    device = choose_device()
    for process, rule, seed in runs:
        if not path_of(process, rule, seed).exists():
            train_network(process, rule, seed, device)


if __name__ == "__main__":
    main()
