"""The ring of four agents (processes/agents.py): the exact beliefs and next-token distribution against an
enumeration of the hidden states, and against the sampler."""

import itertools

import numpy as np

from belief_readability.processes.agents import (
    FIRST_TOKEN,
    NUMBER_OF_AGENTS,
    agent_kernel,
    exact_filter,
    last_step_beliefs,
    sample_sequences,
)
from belief_readability.processes.mess3 import STATES, SYMBOLS

PREFIX_TOKENS = 6  # one and a half rounds


def brute_force_prefix(outputs: list[int]) -> tuple[float, np.ndarray]:
    """P(the first outputs) and the posterior of every agent's state after them [agent, state], by summing over the
    hidden first input, every initial joint state and every state path of the agents that acted."""
    kernel = agent_kernel()  # [input, output, next state, state]
    total_weight = 0.0
    marginals = np.zeros((NUMBER_OF_AGENTS, STATES))
    for first_input in range(SYMBOLS):
        inputs = [first_input, *outputs]  # every agent reads the output before its own
        for initial_states in itertools.product(range(STATES), repeat=NUMBER_OF_AGENTS):
            for next_states in itertools.product(range(STATES), repeat=len(outputs)):
                states = list(initial_states)
                weight = 1 / SYMBOLS / STATES**NUMBER_OF_AGENTS
                for step, (output, next_state) in enumerate(zip(outputs, next_states)):
                    agent = step % NUMBER_OF_AGENTS
                    weight *= kernel[inputs[step], output, next_state, states[agent]]
                    states[agent] = next_state
                total_weight += weight
                for agent in range(NUMBER_OF_AGENTS):
                    marginals[agent, states[agent]] += weight
    return total_weight, marginals / total_weight


def test_kernel():
    kernel = agent_kernel()
    np.testing.assert_allclose(kernel.sum(axis=(1, 2)), 1)
    np.testing.assert_allclose(kernel[0, 0, 0, 0], 0.9 * 0.9)
    np.testing.assert_allclose(kernel[1, 0, 1, 0], 0.3 * 0.025)


def test_exact_filter_against_brute_force():
    tokens = sample_sequences(1, np.random.default_rng(7))
    beliefs, next_token = exact_filter(tokens)
    outputs = [int(token % SYMBOLS) for token in tokens[0, 1:]]
    for prefix_length in range(PREFIX_TOKENS):
        prefix_probability, marginals = brute_force_prefix(outputs[:prefix_length])
        np.testing.assert_allclose(beliefs[0, prefix_length], marginals, atol=1e-12)
        extended_probability, _ = brute_force_prefix(outputs[:prefix_length + 1])
        np.testing.assert_allclose(next_token[0, prefix_length, tokens[0, 1 + prefix_length]],
                                   extended_probability / prefix_probability, atol=1e-12)
    np.testing.assert_allclose(next_token.sum(axis=2), 1)


def test_next_token_distributions_match_the_sampler():
    """Frequencies against the mean prediction, over all sequences with a given token at the same agent's last turn."""
    tokens = sample_sequences(20000, np.random.default_rng(2))
    _, next_token = exact_filter(tokens)
    assert (tokens[:, 0] == FIRST_TOKEN).all()
    for position in [4, 41, 150]:
        for past_token in np.unique(tokens[:, position - 3]):
            selected = tokens[:, position - 3] == past_token
            predicted = next_token[selected, position].mean(axis=0)  # [token]
            observed = np.bincount(tokens[selected, position + 1], minlength=next_token.shape[2]) / selected.sum()
            tolerance = 5 * np.sqrt(predicted * (1 - predicted) / selected.sum()) + 1e-12
            assert (np.abs(observed - predicted) <= tolerance).all(), (position, past_token)


def test_latest_step_reference_equals_the_exact_belief_after_one_step():
    """With the uniform start as the prior, the reference is exact until an agent has acted twice."""
    tokens = sample_sequences(5, np.random.default_rng(3))
    beliefs, _ = exact_filter(tokens)
    reference = last_step_beliefs(tokens, np.full((NUMBER_OF_AGENTS, STATES), 1 / STATES))
    np.testing.assert_allclose(reference[:, :5], beliefs[:, :5], atol=1e-12)
    assert np.abs(reference[:, 5, 0] - beliefs[:, 5, 0]).max() > 1e-3
