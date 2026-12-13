"""Artemy's covariance rule for the null model's attention (null_model.covariance_attention), checked against the original
two-letter formula, computed here without the code under test."""

import itertools

import numpy as np
import torch

from belief_readability.null_model.null_model import (
    covariance_attention,
    log_prefix_probabilities,
    probability_log_probability_covariance,
)
from belief_readability.processes.interleaving import Interleaving, exact_next_token_of_inputs, transition_tensor
from belief_readability.third_party.belief_state import mrrxor

BOS = 2


def mrrxor_next_token(inputs: np.ndarray) -> np.ndarray:
    return exact_next_token_of_inputs(Interleaving(number_of_generators=1, strength=0.0), inputs)
LENGTH = 6  # input positions: BOS and 5 tokens
ALTERNATIVES = np.array([[1], [0], [-1]])  # of token 0, token 1 and BOS


def logit(probability: float) -> float:
    return np.log(probability / (1 - probability))


def prefix_probability(tokens: list[int]) -> float:
    """P(tokens) under MRRXOR, by summing the forward recursion over its hidden states."""
    transition = transition_tensor().numpy()  # [token, state, next state]
    forward = mrrxor.stationary_distribution(transition_tensor()).numpy()
    for token in tokens:
        forward = forward @ transition[token]
    return float(forward.sum())


def artemys_term(prefix: list[int], source: int) -> tuple[float, float]:
    """(P(Z = z), pi_0 pi_1 (p_1 - p_0)(logit p_1 - logit p_0)): z is the prefix with prefix[source] hidden."""
    letter_probabilities = []
    next_one_probabilities = []
    for letter in [0, 1]:
        completed = prefix.copy()
        completed[source] = letter
        probability = prefix_probability(completed)
        letter_probabilities.append(probability)
        next_one_probabilities.append(prefix_probability(completed + [1]) / probability)
    probability_of_z = sum(letter_probabilities)
    pi_0, pi_1 = np.array(letter_probabilities) / probability_of_z
    p_0, p_1 = next_one_probabilities
    return probability_of_z, pi_0 * pi_1 * (p_1 - p_0) * (logit(p_1) - logit(p_0))


def test_two_letters_equal_artemys_formula_history_by_history():
    """On the same 7 histories, every column of alpha is the mean of the terms, divided by its sum."""
    random_generator = np.random.default_rng(0)
    tokens = random_generator.integers(0, 2, size=(7, LENGTH - 1))
    inputs = np.concatenate([np.full((7, 1), BOS), tokens], axis=1)
    alpha = covariance_attention(inputs, mrrxor_next_token, ALTERNATIVES)
    expected = np.zeros((LENGTH, LENGTH))
    for query in range(2, LENGTH):  # after one bit the next one is 1/2 whatever the bit was: no weight at query 1
        for key in range(1, query + 1):
            terms = [artemys_term(history[:query].tolist(), key - 1)[1] for history in tokens]
            expected[key, query] = np.mean(terms)
        expected[:, query] /= expected[:, query].sum()
    np.testing.assert_allclose(alpha, expected, rtol=1e-9, atol=1e-12)


def test_sampled_histories_approach_the_exact_sum_over_z():
    """alpha from histories sampled from the process approaches the sum over every z weighted by P(Z = z)."""
    number_of_histories = 40000
    tokens = mrrxor.sample(transition_tensor(), number_of_histories, LENGTH - 1, torch.Generator().manual_seed(1)).numpy()
    inputs = np.concatenate([np.full((number_of_histories, 1), BOS), tokens], axis=1)
    alpha = covariance_attention(inputs, mrrxor_next_token, ALTERNATIVES)
    query = LENGTH - 1
    exact = np.zeros(LENGTH)
    for key in range(1, query + 1):
        source = key - 1
        for others in itertools.product([0, 1], repeat=query - 1):
            prefix = list(others[:source]) + [0] + list(others[source:])  # the hidden token's letter does not matter
            probability_of_z, term = artemys_term(prefix, source)
            exact[key] += probability_of_z * term
    np.testing.assert_allclose(alpha[:, query], exact / exact.sum(), atol=0.01)


def test_more_letters_equal_the_trace_of_the_covariance():
    """Three letters, five next tokens: the pairwise formula equals sum_y Cov(p(y), log p(y))."""
    random_generator = np.random.default_rng(2)
    weights = random_generator.dirichlet(np.ones(3))  # [letter]
    predictions = random_generator.dirichlet(np.ones(5), size=3)  # [letter, next token]
    logs = np.log(predictions)
    mean_of_product = np.einsum("b,by,by->", weights, predictions, logs)
    product_of_means = np.einsum("y,y->", weights @ predictions, weights @ logs)
    computed = probability_log_probability_covariance(weights[:, None], predictions[:, None])
    np.testing.assert_allclose(computed, [mean_of_product - product_of_means], rtol=1e-12)


def test_two_letter_example_and_identical_predictions():
    weights = np.array([[0.5], [0.5]])
    predictions = np.array([[[0.8, 0.2]], [[0.2, 0.8]]])
    expected = 0.25 * (0.8 - 0.2) * (logit(0.8) - logit(0.2))
    np.testing.assert_allclose(probability_log_probability_covariance(weights, predictions), [expected], rtol=1e-12)
    same = np.array([[[0.3, 0.7]], [[0.3, 0.7]]])
    assert probability_log_probability_covariance(weights, same)[0] == 0.0


def test_log_prefix_probabilities_example():
    inputs = np.array([[BOS, 0, 1]])
    next_token = np.array([[[0.5, 0.5], [0.9, 0.1], [0.5, 0.5]]])
    np.testing.assert_allclose(log_prefix_probabilities(inputs, next_token), [[0.0, np.log(0.5), np.log(0.05)]])


def test_bos_and_later_tokens_get_no_weight():
    inputs = np.concatenate([np.full((20, 1), BOS), np.random.default_rng(3).integers(0, 2, size=(20, 5))], axis=1)
    alpha = covariance_attention(inputs, mrrxor_next_token, ALTERNATIVES)
    assert (alpha[0] == 0).all()
    assert np.abs(np.tril(alpha, -1)).max() == 0


def test_a_first_bit_that_changes_nothing_gets_exactly_no_weight():
    """After MRRXOR's first bit the next bit is 1/2 whatever the bit was, up to rounding: the column is exactly 0."""
    inputs = np.array([[BOS, 0, 0], [BOS, 1, 0]])
    alpha = covariance_attention(inputs, mrrxor_next_token, ALTERNATIVES)
    assert (alpha[:, 1] == 0).all()
