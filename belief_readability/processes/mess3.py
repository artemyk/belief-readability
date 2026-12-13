"""Three independent Mess3 speakers that each emit one symbol per round, 40 rounds, in the order rule of
processes/orders.py (λ = 0 or 0.1): sampling, exact beliefs, exact next-token distribution. The control that the
interleaving result does not depend on MRRXOR.

Mess3 ("move, then emit"): T[y, r', r] = P(y, r' | r) = move[r', r] × emission[y, r'], with move[r', r] = 1 - 2x for
r' = r and x otherwise, emission[y, r'] = α for y = r' and (1 - α)/2 otherwise. Here x = 0.03, α = 0.85. The stationary
distribution is uniform, and every speaker starts there.

Tokens: speaker s shows its symbol y as token 3 s + y (0-8). Every sequence starts with a regime token that names λ:
9 for λ = 0, 10 for λ = 0.1. A sequence has 1 + 3 × 40 = 121 tokens; the model reads tokens 0-119 and predicts tokens
1-120. At input position p it has seen tokens 0, ..., p.
"""

import numpy as np
from einops import einsum, rearrange

from belief_readability.processes.orders import next_generator_probabilities, sample_orders

X = 0.03
ALPHA = 0.85
NUMBER_OF_SPEAKERS = 3
STATES = 3
SYMBOLS = 3
ROUNDS = 40
SEQUENCE_LENGTH = 1 + NUMBER_OF_SPEAKERS * ROUNDS  # 121
NUMBER_OF_POSITIONS = SEQUENCE_LENGTH - 1  # input positions
REGIME_TOKENS = {0.0: 9, 0.1: 10}
VOCABULARY_SIZE = NUMBER_OF_SPEAKERS * SYMBOLS + len(REGIME_TOKENS)  # 11


def move_and_emission(x: float = X, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """move[next state r', state r] = P(r' | r) and emission[symbol y, next state r'] = P(y | r').
    E.g. x = 0.03: move[0, 0] = 0.94, move[1, 0] = 0.03; α = 0.85: emission[0, 0] = 0.85, emission[1, 0] = 0.075."""
    move = np.full((STATES, STATES), x)
    np.fill_diagonal(move, 1 - 2 * x)
    emission = np.full((SYMBOLS, STATES), (1 - alpha) / 2)
    np.fill_diagonal(emission, alpha)
    return move, emission


def mess3_kernel(x: float = X, alpha: float = ALPHA) -> np.ndarray:
    """T[symbol y, next state r', state r] = P(y, r' | r), move then emit.
    E.g. x = 0.03, α = 0.85: T[0, 0, 0] = 0.94 × 0.85 = 0.799 and T[1, 0, 0] = 0.94 × 0.075 = 0.0705."""
    move, emission = move_and_emission(x, alpha)
    return einsum(move, emission, "next_state state, symbol next_state -> symbol next_state state")


def sample_categorical(probabilities: np.ndarray, random_generator: np.random.Generator) -> np.ndarray:
    """probabilities[sample, outcome] -> one outcome per sample.
    E.g. (0.2, 0.8) and the uniform draw 0.5 -> outcome 1, because 0.5 lies above the cumulative 0.2."""
    cumulative = probabilities.cumsum(axis=1)
    draws = random_generator.random((len(probabilities), 1))
    return (draws >= cumulative[:, :-1]).sum(axis=1)


def sample_symbols(number_of_sequences: int, random_generator: np.random.Generator) -> np.ndarray:
    """symbols[sequence, round, speaker]: every speaker's own emissions, one per round. The order within the rounds
    does not change them."""
    move, emission = move_and_emission()
    states = random_generator.integers(STATES, size=(number_of_sequences, NUMBER_OF_SPEAKERS))
    symbols = np.empty((number_of_sequences, ROUNDS, NUMBER_OF_SPEAKERS), dtype=np.int64)
    for round_index in range(ROUNDS):
        flat_states = rearrange(states, "sequence speaker -> (sequence speaker)")
        next_states = sample_categorical(move[:, flat_states].T, random_generator)
        flat_symbols = sample_categorical(emission[:, next_states].T, random_generator)
        states = rearrange(next_states, "(sequence speaker) -> sequence speaker", speaker=NUMBER_OF_SPEAKERS)
        symbols[:, round_index] = rearrange(flat_symbols, "(sequence speaker) -> sequence speaker",
                                            speaker=NUMBER_OF_SPEAKERS)
    return symbols


def tokens_from(symbols: np.ndarray, orders: np.ndarray, strengths: np.ndarray) -> np.ndarray:
    """tokens[sequence, 121]: the regime token of every sequence's λ, then the rounds' tokens 3 s + y in their order.
    E.g. λ = 0, symbols of round 0 (speaker 0: 2, speaker 1: 0, speaker 2: 1) -> tokens 9, 2, 3, 7, ..."""
    shown_symbols = np.take_along_axis(symbols, orders, axis=2)  # [sequence, round, place]
    round_tokens = SYMBOLS * orders + shown_symbols
    tokens = np.empty((len(strengths), SEQUENCE_LENGTH), dtype=np.int64)
    tokens[:, 0] = [REGIME_TOKENS[float(strength)] for strength in strengths]
    tokens[:, 1:] = rearrange(round_tokens, "sequence round place -> sequence (round place)")
    return tokens


def sample_sequences(strengths: np.ndarray, random_generator: np.random.Generator) -> np.ndarray:
    """tokens[sequence, 121], every sequence with its own λ (strengths[sequence], 0 or 0.1)."""
    symbols = sample_symbols(len(strengths), random_generator)
    orders = sample_orders(strengths, random_generator, NUMBER_OF_SPEAKERS, ROUNDS)
    return tokens_from(symbols, orders, strengths)


def strengths_of(tokens: np.ndarray) -> np.ndarray:
    """λ of every sequence, read from its regime token."""
    strength_of_token = {token: strength for strength, token in REGIME_TOKENS.items()}
    return np.array([strength_of_token[int(token)] for token in tokens[:, 0]])


def exact_filter(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The exact beliefs [sequence, input position, speaker, state] about every speaker's current state, and the exact
    next-token distributions [sequence, input position, token], at input positions 0, ..., 119.

    A speaker's belief changes only when its token is shown: b ← T[y] b / (1ᵀ T[y] b). The next token is speaker s's
    symbol y with probability P(s is next | this round so far, λ) × 1ᵀ T[y] b_s.
    E.g. position 0, λ = 0: every belief is uniform, and tokens 0, 1, 2 have probability 1/3 each."""
    kernel = mess3_kernel()
    symbol_given_state = kernel.sum(axis=1)  # [symbol, state]
    number_of_sequences = len(tokens)
    sequence_numbers = np.arange(number_of_sequences)
    strengths = strengths_of(tokens)
    speakers_of_tokens = tokens // SYMBOLS
    beliefs = np.empty((number_of_sequences, NUMBER_OF_POSITIONS, NUMBER_OF_SPEAKERS, STATES))
    next_token = np.zeros((number_of_sequences, NUMBER_OF_POSITIONS, VOCABULARY_SIZE))
    current_beliefs = np.full((number_of_sequences, NUMBER_OF_SPEAKERS, STATES), 1 / STATES)
    for position in range(NUMBER_OF_POSITIONS):
        if position > 0:
            speakers, symbols = np.divmod(tokens[:, position], SYMBOLS)
            old_beliefs = current_beliefs[sequence_numbers, speakers]
            unnormalised = einsum(kernel[symbols], old_beliefs,
                                  "sequence next_state state, sequence state -> sequence next_state")
            current_beliefs[sequence_numbers, speakers] = unnormalised / unnormalised.sum(axis=1, keepdims=True)
        beliefs[:, position] = current_beliefs
        number_shown = position % NUMBER_OF_SPEAKERS  # speakers shown so far in the round of the next token
        shown = speakers_of_tokens[:, position - number_shown + 1: position + 1]
        next_speaker = next_generator_probabilities(shown, number_shown, strengths, NUMBER_OF_SPEAKERS)
        next_symbol = einsum(current_beliefs, symbol_given_state,
                             "sequence speaker state, symbol state -> sequence speaker symbol")
        joint = einsum(next_speaker, next_symbol, "sequence speaker, sequence speaker symbol -> sequence speaker symbol")
        next_token[:, position, :NUMBER_OF_SPEAKERS * SYMBOLS] = rearrange(
            joint, "sequence speaker symbol -> sequence (speaker symbol)")
    return beliefs, next_token


def last_token_beliefs(tokens: np.ndarray) -> np.ndarray:
    """The reference "latest token only" [sequence, input position, speaker, state]: every speaker's belief from the
    uniform distribution and its latest symbol alone. E.g. latest symbol 0 -> (0.85, 0.075, 0.075)."""
    _, emission = move_and_emission()
    belief_after_symbol = emission / emission.sum(axis=1, keepdims=True)  # [symbol, state]
    sequence_numbers = np.arange(len(tokens))
    current_beliefs = np.full((len(tokens), NUMBER_OF_SPEAKERS, STATES), 1 / STATES)
    beliefs = np.empty((len(tokens), NUMBER_OF_POSITIONS, NUMBER_OF_SPEAKERS, STATES))
    for position in range(NUMBER_OF_POSITIONS):
        if position > 0:
            speakers, symbols = np.divmod(tokens[:, position], SYMBOLS)
            current_beliefs[sequence_numbers, speakers] = belief_after_symbol[symbols]
        beliefs[:, position] = current_beliefs
    return beliefs
