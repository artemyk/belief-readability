"""The dice process: exact predictions against brute force, the sampler, the fixed pool, the seeds and the schedule."""

import itertools
from collections.abc import Callable

import numpy as np
from scipy.special import gammaln, logsumexp

from belief_readability.processes.dice import (
    DIRICHLET_CONCENTRATION,
    FACES,
    INFINITELY_MANY,
    POOL_SEED,
    counts_seen,
    dice_pool,
    exact_next_roll,
    log_beliefs,
    sample_rolls,
)
from belief_readability.settings import LEARNING_RATE
from belief_readability.training import learning_rate_at
from experiments.dice import SEED_OF_DICE_COUNT, Condition, all_conditions

LENGTH = 4


def brute_force_next_roll(sequence_probability: Callable[[np.ndarray], float], rolls: np.ndarray) -> np.ndarray:
    """From the probability of every complete sequence of LENGTH rolls alone: P(roll p | rolls 0..p-1) by summing the
    table over the later rolls. rolls [sequence, LENGTH] -> [sequence, LENGTH, face]."""
    table = np.zeros((FACES,) * LENGTH)
    for sequence in itertools.product(range(FACES), repeat=LENGTH):
        table[sequence] = sequence_probability(np.array(sequence))
    assert abs(table.sum() - 1) < 1e-12
    result = np.zeros(rolls.shape + (FACES,))
    for position in range(LENGTH):
        later_rolls = tuple(range(position + 1, LENGTH))
        prefix_table = table.sum(axis=later_rolls)  # [face] * (position + 1)
        for sequence_index, sequence in enumerate(rolls):
            joint = prefix_table[tuple(sequence[:position])]  # [face]
            result[sequence_index, position] = joint / joint.sum()
    return result


def test_finitely_many_dice_against_brute_force():
    for number_of_dice in [2, 5]:
        dice = dice_pool()[:number_of_dice]

        def sequence_probability(sequence):
            return np.mean([np.prod(die[sequence]) for die in dice])

        rolls = sample_rolls(number_of_dice, 30, 0)[:, :LENGTH]
        np.testing.assert_allclose(exact_next_roll(rolls, number_of_dice),
                                   brute_force_next_roll(sequence_probability, rolls), atol=1e-12)


def test_infinitely_many_dice_against_brute_force():
    """The probability of a sequence under the Dirichlet mixture (Dirichlet-multinomial, one particular order)."""
    alpha = np.full(FACES, DIRICHLET_CONCENTRATION)

    def sequence_probability(sequence):
        counts = np.bincount(sequence, minlength=FACES)
        log_probability = (gammaln(alpha.sum()) - gammaln(alpha.sum() + len(sequence))
                           + (gammaln(alpha + counts) - gammaln(alpha)).sum())
        return np.exp(log_probability)

    rolls = sample_rolls(INFINITELY_MANY, 30, 0)[:, :LENGTH]
    np.testing.assert_allclose(exact_next_roll(rolls, INFINITELY_MANY),
                               brute_force_next_roll(sequence_probability, rolls), atol=1e-12)


def test_log_beliefs_are_bayes_rule():
    rolls = sample_rolls(5, 10, 3)[:, :LENGTH]
    computed = log_beliefs(counts_seen(rolls), 5)  # [sequence, position, die]
    for sequence_index, sequence in enumerate(rolls):
        for position in range(LENGTH):
            likelihoods = np.array([np.prod(die[sequence[:position]]) for die in dice_pool()[:5]])
            expected = likelihoods / likelihoods.sum()
            log_belief = computed[sequence_index, position]
            np.testing.assert_allclose(np.exp(log_belief - logsumexp(log_belief)), expected, atol=1e-12)


def test_sampler_matches_the_exact_prediction():
    """Frequency of the second roll given the first, against the exact prediction, K = 2, 200000 sequences."""
    rolls = sample_rolls(2, 200000, 1)[:, :2]
    exact = exact_next_roll(rolls, 2)
    for first_face in range(FACES):
        members = rolls[:, 0] == first_face
        frequencies = np.bincount(rolls[members, 1], minlength=FACES) / members.sum()
        np.testing.assert_allclose(frequencies, exact[members, 1][0], atol=0.015)


def test_counts_seen_example():
    counts = counts_seen(np.array([[3, 0, 3]]))
    np.testing.assert_array_equal(counts[0, 0], np.zeros(FACES))
    np.testing.assert_array_equal(counts[0, 1], [0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(counts[0, 2], [1, 0, 0, 1, 0, 0])


def test_the_first_dice_do_not_depend_on_the_size_of_the_pool():
    smaller_pool = np.random.default_rng(POOL_SEED).dirichlet(np.full(FACES, DIRICHLET_CONCENTRATION), size=50)
    np.testing.assert_array_equal(dice_pool()[:50], smaller_pool)
    assert len(dice_pool()) == 1000


def test_seeds_and_models():
    """The seeds are those of the saved readouts; changing one changes every sequence of that process."""
    assert len(set(SEED_OF_DICE_COUNT.values())) == len(SEED_OF_DICE_COUNT) == 15
    assert SEED_OF_DICE_COUNT[4] == 2 and SEED_OF_DICE_COUNT[INFINITELY_MANY] == 11 and SEED_OF_DICE_COUNT[1000] == 15
    assert len({condition.name for condition in all_conditions()}) == 21
    assert Condition(500, 512).model_config["d_head"] == 128
    assert Condition(500, 512).model_config["d_mlp"] == 2048


def test_schedule():
    schedule = Condition(50).schedule
    assert schedule.steps == 50000 and schedule.stop_below == 1e-4
    for step, share in [(1, 1.0), (45000, 1.0), (45001, 1.0), (47501, 0.5), (50000, 1 / 5000)]:
        assert abs(learning_rate_at(step, schedule) - LEARNING_RATE * share) < 1e-15
    assert Condition(100).schedule.steps == 100000
    assert Condition(INFINITELY_MANY).schedule.steps == 50000
