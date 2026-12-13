"""The training loop: what is written, and early stopping."""

import json
from dataclasses import replace

import torch

from belief_readability import training
from belief_readability.training import Schedule
from experiments.interleaving import Condition, task_of

TINY_SCHEDULE = Schedule(steps=6, cooldown_steps=2, evaluation_steps=[0, 6], snapshot_steps=[0, 6])


def tiny_task(tmp_path, schedule: Schedule) -> training.TrainingTask:
    """An interleaving model of width 64, evaluated on 16 sequences."""
    task = task_of("big-run", Condition(3, 0.1, 64))
    return replace(task, run_directory=tmp_path / "run", schedule=schedule, evaluation_inputs=task.evaluation_inputs[:16],
                   evaluation_exact=task.evaluation_exact[:16])


def test_the_saved_weights_are_those_of_the_single_steps(tmp_path):
    number_of_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # with several threads even two identical CPU runs differ by rounding
    task = tiny_task(tmp_path, TINY_SCHEDULE)
    training.train(task, "cpu")
    assert training.final_step_of(task.run_directory) == 6
    assert set(training.excess_losses_of(task.run_directory)) == {0, 6}

    model = training.new_model(task.model_config, "cpu")
    optimizer = training.new_optimizer(model)
    for step in range(1, 7):
        training.training_step(model, optimizer, task, step, "cpu")
    saved = training.load_model(task.model_config, task.run_directory / "checkpoints", 6, "cpu").state_dict()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved[name]), name
    torch.set_num_threads(number_of_threads)


def test_training_stops_at_the_first_good_enough_evaluation(tmp_path):
    schedule = replace(TINY_SCHEDULE, evaluation_steps=[2, 4], snapshot_steps=[], stop_below=100.0)
    task = tiny_task(tmp_path, schedule)
    training.train(task, "cpu")
    finished = json.loads((task.run_directory / "FINISHED").read_text())
    assert finished["final_step"] == 2
    assert "below" in finished["reason"]
    loaded = training.load_model(task.model_config, task.run_directory / "checkpoints", 2, "cpu")
    assert loaded.cfg.d_model == 64
