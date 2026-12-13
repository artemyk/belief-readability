"""The fixed-attention network: alpha's shape and rules, what is trained, and that the history enters only through alpha."""

import numpy as np
import pytest
import torch

from experiments.learned_attention.network import (
    COVARIANCE_RULE,
    LEARNED,
    LEARNED_FROZEN_EMBEDDINGS,
    RULES,
    UNIFORM,
    FixedAttentionNetwork,
)
from experiments.learned_attention.processes import PROCESSES, process_named
from experiments.learned_attention.report import history_free_excess_loss

POSITIONS = 6
VOCABULARY = 3


def network_with(rule: str) -> FixedAttentionNetwork:
    own_position_only = np.eye(POSITIONS)
    return FixedAttentionNetwork(rule, POSITIONS, VOCABULARY, 0, "cpu", own_position_only)


def test_uniform_and_untrained_learned_alpha_weight_every_earlier_input_equally():
    for rule in [UNIFORM, LEARNED]:
        alpha = network_with(rule).alpha().detach()
        torch.testing.assert_close(alpha[2], torch.tensor([1 / 3, 1 / 3, 1 / 3, 0, 0, 0]))


def test_the_history_enters_only_through_alpha():
    """Alpha = own position only: the prediction at t depends on the token at t alone."""
    network = network_with(COVARIANCE_RULE)
    first = torch.tensor([[2, 0, 1, 0, 1, 1]])
    second = torch.tensor([[2, 1, 0, 1, 0, 1]])  # same last token
    torch.testing.assert_close(network(first)[0, -1], network(second)[0, -1])
    uniform = network_with(UNIFORM)
    third = torch.tensor([[2, 1, 1, 1, 1, 1]])
    assert (uniform(first)[0, -1] - uniform(third)[0, -1]).abs().max() > 1e-4


@pytest.mark.parametrize("rule", RULES)
def test_one_step_changes_only_the_trainable_parts(rule):
    network = network_with(rule)
    before = {name: parameter.detach().clone() for name, parameter in network.named_parameters()}
    optimizer = torch.optim.Adam(network.trainable_parameters(), lr=0.01)
    inputs = torch.randint(0, VOCABULARY, (8, POSITIONS))
    torch.nn.functional.cross_entropy(network(inputs).flatten(0, 1), inputs.flatten()).backward()
    optimizer.step()
    changed = {name for name, parameter in network.named_parameters() if not torch.equal(parameter, before[name])}
    expected = {"transformer.unembed.W_U", "transformer.unembed.b_U"}
    if rule != LEARNED_FROZEN_EMBEDDINGS:
        expected.add("transformer.embed.W_E")
    if rule in [LEARNED, LEARNED_FROZEN_EMBEDDINGS]:
        expected.add("logits")
    assert changed == expected


@pytest.mark.parametrize("process", PROCESSES)
def test_covariance_rule_and_exact_predictions_fit_together(process):
    exact = process_named(process).task.evaluation_exact[:50]
    alpha = process_named(process).null_model.attention
    assert alpha.shape == (exact.shape[1], exact.shape[1])
    np.testing.assert_allclose(np.tril(alpha, -1), 0)  # no weight on a later key
    np.testing.assert_allclose(exact.sum(axis=-1), 1)
    assert history_free_excess_loss(exact) > 0
