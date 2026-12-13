"""Three Mess3 speakers (processes/mess3.py): the kernel, the tokens, and the exact beliefs and next-token
distribution against an enumeration of the hidden states and against the sampler."""

import itertools

import numpy as np

from belief_readability.processes.mess3 import (
    NUMBER_OF_SPEAKERS,
    ROUNDS,
    STATES,
    SYMBOLS,
    exact_filter,
    last_token_beliefs,
    mess3_kernel,
    sample_sequences,
    tokens_from,
)
from belief_readability.processes.orders import all_orders
from tests.test_orders import order_probabilities

PREFIX_TOKENS = 6  # two rounds: 27 initial states × 3^6 state paths


def test_kernel_is_normalized_and_moves_then_emits():
    kernel = mess3_kernel()
    np.testing.assert_allclose(kernel.sum(axis=(0, 1)), 1)
    np.testing.assert_allclose(kernel[0, 0, 0], 0.94 * 0.85)
    np.testing.assert_allclose(kernel[1, 0, 0], 0.94 * 0.075)
    np.testing.assert_allclose(kernel[0, 1, 0], 0.03 * 0.075)


def test_tokens_from():
    symbols = np.zeros((1, ROUNDS, NUMBER_OF_SPEAKERS), dtype=np.int64)
    symbols[0, 0] = [2, 0, 1]
    orders = np.tile(np.arange(NUMBER_OF_SPEAKERS), (1, ROUNDS, 1))
    assert tokens_from(symbols, orders, np.array([0.0]))[0, :4].tolist() == [9, 2, 3, 7]
    orders[0, 0] = [2, 0, 1]
    assert tokens_from(symbols, orders, np.array([0.1]))[0, :4].tolist() == [10, 7, 2, 3]


def brute_force_prefix(prefix: np.ndarray, kernel: np.ndarray) -> tuple[float, np.ndarray]:
    """P(the prefix's emissions) and the posterior of every speaker's state after it [speaker, state], by summing over
    every initial joint state and every state path of the emitting speakers."""
    total_weight = 0.0
    marginals = np.zeros((NUMBER_OF_SPEAKERS, STATES))
    speakers, symbols = np.divmod(prefix, SYMBOLS)
    for initial_states in itertools.product(range(STATES), repeat=NUMBER_OF_SPEAKERS):
        for next_states in itertools.product(range(STATES), repeat=len(prefix)):
            states = list(initial_states)
            weight = 1 / STATES**NUMBER_OF_SPEAKERS
            for speaker, symbol, next_state in zip(speakers, symbols, next_states):
                weight *= kernel[symbol, next_state, states[speaker]]
                states[speaker] = next_state
            total_weight += weight
            for speaker in range(NUMBER_OF_SPEAKERS):
                marginals[speaker, states[speaker]] += weight
    return total_weight, marginals / total_weight


def order_prefix_probability(speakers: np.ndarray, strength: float) -> float:
    """P(the speakers of the first tokens of a sequence), summed over the orders of every round."""
    probability = 1.0
    for round_start in range(0, len(speakers), NUMBER_OF_SPEAKERS):
        shown = speakers[round_start: round_start + NUMBER_OF_SPEAKERS]
        consistent = (all_orders(NUMBER_OF_SPEAKERS)[:, : len(shown)] == shown).all(axis=1)
        probability *= order_probabilities(NUMBER_OF_SPEAKERS, strength)[consistent].sum()
    return probability


def test_exact_filter_against_brute_force():
    kernel = mess3_kernel()
    strengths = np.array([0.1, 0.1, 0.0])
    tokens = sample_sequences(strengths, np.random.default_rng(1))
    tokens[0, 1:4] = [3 * 2 + 1, 3 * 0 + 0, 3 * 1 + 2]  # the first round out of order: speakers 2, 0, 1
    beliefs, next_token = exact_filter(tokens)
    for sequence, strength in enumerate(strengths):
        for prefix_length in range(PREFIX_TOKENS + 1):
            prefix = tokens[sequence, 1: 1 + prefix_length]
            prefix_probability, marginals = brute_force_prefix(prefix, kernel)
            np.testing.assert_allclose(beliefs[sequence, prefix_length], marginals, atol=1e-12)
            if prefix_length == PREFIX_TOKENS:
                continue
            extended = tokens[sequence, 1: 2 + prefix_length]
            extended_probability, _ = brute_force_prefix(extended, kernel)
            expected = (extended_probability * order_prefix_probability(extended // SYMBOLS, strength)
                        / (prefix_probability * order_prefix_probability(prefix // SYMBOLS, strength)))
            np.testing.assert_allclose(next_token[sequence, prefix_length, extended[-1]], expected, atol=1e-12)
    np.testing.assert_allclose(next_token.sum(axis=2), 1)


def test_next_token_distributions_match_the_sampler():
    """Frequencies against the mean prediction, over all sequences with a given token two positions earlier."""
    tokens = sample_sequences(np.full(20000, 0.1), np.random.default_rng(2))
    _, next_token = exact_filter(tokens)
    for position in [3, 31, 60]:
        for past_token in range(NUMBER_OF_SPEAKERS * SYMBOLS):
            selected = tokens[:, position - 2] == past_token
            predicted = next_token[selected, position].mean(axis=0)  # [token]
            observed = np.bincount(tokens[selected, position + 1], minlength=next_token.shape[2]) / selected.sum()
            tolerance = 5 * np.sqrt(predicted * (1 - predicted) / selected.sum()) + 1e-12
            assert (np.abs(observed - predicted) <= tolerance).all(), (position, past_token)


def test_last_token_beliefs():
    tokens = sample_sequences(np.zeros(2), np.random.default_rng(3))
    beliefs = last_token_beliefs(tokens)
    np.testing.assert_allclose(beliefs[:, 0], 1 / 3)
    expected = np.full(STATES, 0.075)
    expected[tokens[0, 1] % SYMBOLS] = 0.85
    np.testing.assert_allclose(beliefs[0, 1, 0], expected)
    np.testing.assert_allclose(beliefs[0, 1, 1], 1 / 3)
