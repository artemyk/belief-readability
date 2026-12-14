"""The training loop: what is written, and early stopping."""

import json
from dataclasses import replace

import pytest
import torch

from belief_readability import training
from belief_readability.training import Schedule
from experiments import interleaving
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


@pytest.mark.parametrize("rotary", [False, True])
def test_fast_forward_matches_transformer_lens_logits_and_gradients(rotary):
    # Double precision avoids comparing different ReLU branches at nearly zero preactivations.
    config = Condition(3, None, width=32, rotary_positions=rotary).model_config
    model = training.new_model({**config, "dtype": torch.float64}, "cpu")
    tokens = torch.randint(0, 8, (5, 16))
    targets = torch.randint(0, 6, (5, 16))
    reference = model(tokens)
    fast = training.fast_logits(model, tokens)
    torch.testing.assert_close(fast, reference, rtol=1e-10, atol=1e-12)

    def gradients(logits):
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return torch.autograd.grad(loss, tuple(model.parameters()))

    torch.testing.assert_close(gradients(fast), gradients(reference), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("flags, fast", [([], True), (["--no-fast"], False)])
def test_interleaving_training_saves_transformer_lens_weights(tmp_path, monkeypatch, flags, fast):
    # Trace the full graph without requiring a platform compiler in the test suite.
    compile_model = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compile_model(fn, backend="eager", **kw))
    task = tiny_task(tmp_path, Schedule(2, 1, [0, 2], [2]))
    monkeypatch.setattr(interleaving, "task_of", lambda schedule, condition: task)
    monkeypatch.setattr(interleaving, "choose_device", lambda: "cpu")
    monkeypatch.setattr("sys.argv", ["interleaving", "train", "big-run", "n3-lambda-0.1-width-64-rope", *flags])
    interleaving.main()

    config = json.loads((task.run_directory / "config.json").read_text())
    assert config["fast"] is fast
    assert config["optimizer_defaults"]["fused"] is (True if fast else None)
    initial = training.load_model(task.model_config, task.run_directory / "checkpoints", 0, "cpu")
    final = training.load_model(task.model_config, task.run_directory / "checkpoints", 2, "cpu")
    snapshot = training.load_model(task.model_config, task.run_directory / "snapshots", 2, "cpu")
    assert not torch.equal(initial.W_E, final.W_E)
    torch.testing.assert_close(snapshot.W_E, final.W_E.half().float(), rtol=0, atol=0)
    measured = training.excess_loss(final, task.evaluation_inputs, task.evaluation_exact, "cpu")
    assert measured == pytest.approx(training.excess_losses_of(task.run_directory)[2])
