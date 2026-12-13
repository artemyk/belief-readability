"""The order rule (processes/orders.py): probabilities, sampler, and the generator-by-generator form of the rule."""

import numpy as np

from belief_readability.processes.orders import all_orders, next_generator_probabilities, sample_orders


def order_probabilities(number_of_generators: int, strength: float) -> np.ndarray:
    """P(each order of a round) [order], in the order of all_orders.
    E.g. 3 generators, λ = 0.1 -> (0.9, 0.02, 0.02, 0.02, 0.02, 0.02)."""
    number_of_orders = len(all_orders(number_of_generators))
    probabilities = np.full(number_of_orders, strength / (number_of_orders - 1))
    probabilities[0] = 1 - strength
    return probabilities


def chained_order_probability(order: np.ndarray, strength: float) -> float:
    """The probability of a whole order, multiplied up from next_generator_probabilities one generator at a time."""
    number_of_generators = len(order)
    probability = 1.0
    for number_shown in range(number_of_generators):
        shown = order[None, :number_shown]
        next_generator = next_generator_probabilities(shown, number_shown, np.array([strength]), number_of_generators)
        probability *= next_generator[0, order[number_shown]]
    return probability


def test_order_probabilities_three_and_four_generators():
    for number_of_generators, other in [(3, 0.02), (4, 0.1 / 23)]:
        expected = np.full(len(all_orders(number_of_generators)), other)
        expected[0] = 0.9
        np.testing.assert_allclose(order_probabilities(number_of_generators, 0.1), expected, atol=1e-15)
        chained = [chained_order_probability(order, 0.1) for order in all_orders(number_of_generators)]
        np.testing.assert_allclose(chained, expected, atol=1e-15)


def test_lambda_zero_is_the_fixed_order():
    orders = sample_orders(np.zeros(100), np.random.default_rng(0), 4, 5)
    assert (orders == np.arange(4)).all()
    for number_shown in range(4):
        shown = np.arange(number_shown)[None, :]
        next_generator = next_generator_probabilities(shown, number_shown, np.array([0.0]), 4)
        np.testing.assert_allclose(next_generator[0], np.eye(4)[number_shown])


def test_sampler_order_frequencies():
    for number_of_generators in [3, 4]:
        orders = sample_orders(np.full(100000, 0.1), np.random.default_rng(1), number_of_generators, 2)
        rounds = orders.reshape(-1, number_of_generators)
        frequencies = [(rounds == order).all(axis=1).mean() for order in all_orders(number_of_generators)]
        np.testing.assert_allclose(frequencies, order_probabilities(number_of_generators, 0.1), atol=0.003)
