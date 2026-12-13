"""Four agents A, B, C, D in a ring (0, 1, 2, 3 in the code) that act in this order every round, 40 rounds. Every agent
reads the output of the agent before it: B reads A's, C reads B's, D reads C's, and A reads D's of the previous round.
Sampling, exact beliefs, exact next-token distribution, for the fixed order (λ = 0).

Every agent runs a Mess3 whose parameters are picked by the symbol it reads:
    input 0: x = 0.05, α = 0.90      input 1: x = 0.30, α = 0.95      input 2: x = 0.05, α = 0.40
with Mess3(x, α) as in processes/mess3.py: move with x, then emit with α. So what an agent does depends on its
neighbour's output, and every output also tells something about the next agent's step.

Tokens: agent s shows its output y as token 3 s + y (0-11); every sequence starts with token 12. (The vocabulary has
16 tokens because the trained model reserved 13-15 for other values of λ; they never occur here.) 1 + 4 × 40 = 161
tokens; the model reads tokens 0-159 and predicts tokens 1-160. The four states start independent and uniform; A's
input in the first round is uniform and not shown.

Because every output is shown as soon as it is made, the beliefs of the four agents stay independent given the tokens,
and each can be tracked on its own: after agent s reads x and emits y,
    b ← K[x, y] b / (1ᵀ K[x, y] b),   K[x, y, r', r] = P(y, r' | r, x).
"""

import numpy as np
from einops import einsum, rearrange

from belief_readability.processes.mess3 import STATES, SYMBOLS, mess3_kernel, sample_categorical

MOVE_PARAMETERS = [0.05, 0.30, 0.05]  # x, per input symbol
EMISSION_PARAMETERS = [0.90, 0.95, 0.40]  # α, per input symbol
NUMBER_OF_AGENTS = 4
ROUNDS = 40
SEQUENCE_LENGTH = 1 + NUMBER_OF_AGENTS * ROUNDS  # 161
NUMBER_OF_POSITIONS = SEQUENCE_LENGTH - 1  # input positions
FIRST_TOKEN = 12
VOCABULARY_SIZE = 16


def agent_kernel() -> np.ndarray:
    """kernel[input x, output y, next state r', state r] = P(y, r' | r, x).
    E.g. kernel[0, 0, 0, 0] = 0.9 × 0.9 = 0.81; kernel[1, 0, 1, 0] = 0.3 × 0.025 = 0.0075."""
    return np.stack([mess3_kernel(x, alpha) for x, alpha in zip(MOVE_PARAMETERS, EMISSION_PARAMETERS)])


def sample_outputs(number_of_sequences: int, random_generator: np.random.Generator) -> np.ndarray:
    """outputs[sequence, round, agent]."""
    outcome_probabilities = rearrange(agent_kernel(), "input output next_state state -> input state (output next_state)")
    states = random_generator.integers(STATES, size=(number_of_sequences, NUMBER_OF_AGENTS))
    agent_input = random_generator.integers(SYMBOLS, size=number_of_sequences)  # A's, in the first round
    outputs = np.empty((number_of_sequences, ROUNDS, NUMBER_OF_AGENTS), dtype=np.int64)
    for round_index in range(ROUNDS):
        for agent in range(NUMBER_OF_AGENTS):
            outcomes = sample_categorical(outcome_probabilities[agent_input, states[:, agent]], random_generator)
            output, next_state = np.divmod(outcomes, STATES)
            states[:, agent] = next_state
            outputs[:, round_index, agent] = output
            agent_input = output
    return outputs


def sample_sequences(number_of_sequences: int, random_generator: np.random.Generator) -> np.ndarray:
    """tokens[sequence, 161]. E.g. the first round's outputs 2, 0, 1, 1 -> tokens 12, 2, 3, 7, 10, ..."""
    outputs = sample_outputs(number_of_sequences, random_generator)
    round_tokens = SYMBOLS * np.arange(NUMBER_OF_AGENTS) + outputs  # [sequence, round, agent]
    tokens = np.empty((number_of_sequences, SEQUENCE_LENGTH), dtype=np.int64)
    tokens[:, 0] = FIRST_TOKEN
    tokens[:, 1:] = rearrange(round_tokens, "sequence round agent -> sequence (round agent)")
    return tokens


def step_kernels(tokens: np.ndarray, position: int) -> np.ndarray:
    """P(output, next state | state) [sequence, output, next state, state] of the agent whose output is the token at
    `position` (>= 1), given the output it read, the token before. A's first input is not shown: the average over the
    three inputs."""
    kernel = agent_kernel()
    if position == 1:
        return np.broadcast_to(kernel.mean(axis=0), (len(tokens), SYMBOLS, STATES, STATES))
    agent_input = tokens[:, position - 1] % SYMBOLS
    return kernel[agent_input]


def updated_belief(step_kernel: np.ndarray, output: np.ndarray, belief: np.ndarray) -> np.ndarray:
    """The belief [sequence, state] after an agent with `belief` emitted `output`."""
    of_the_output = step_kernel[np.arange(len(output)), output]  # [sequence, next state, state]
    unnormalised = einsum(of_the_output, belief, "sequence next_state state, sequence state -> sequence next_state")
    return unnormalised / unnormalised.sum(axis=1, keepdims=True)


def exact_filter(tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The exact beliefs [sequence, input position, agent, state] about every agent's current state, and the exact
    next-token distributions [sequence, input position, token]."""
    number_of_sequences = len(tokens)
    beliefs = np.empty((number_of_sequences, NUMBER_OF_POSITIONS, NUMBER_OF_AGENTS, STATES))
    next_token = np.zeros((number_of_sequences, NUMBER_OF_POSITIONS, VOCABULARY_SIZE))
    current_beliefs = np.full((number_of_sequences, NUMBER_OF_AGENTS, STATES), 1 / STATES)
    for position in range(NUMBER_OF_POSITIONS):
        beliefs[:, position] = current_beliefs
        agent = position % NUMBER_OF_AGENTS  # the agent that acts next
        step_kernel = step_kernels(tokens, position + 1)
        first_token_of_agent = SYMBOLS * agent
        next_token[:, position, first_token_of_agent: first_token_of_agent + SYMBOLS] = einsum(
            step_kernel, current_beliefs[:, agent],
            "sequence output next_state state, sequence state -> sequence output")
        output = tokens[:, position + 1] % SYMBOLS
        current_beliefs[:, agent] = updated_belief(step_kernel, output, current_beliefs[:, agent])
    return beliefs, next_token


def last_step_beliefs(tokens: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """The reference "latest step only" [sequence, input position, agent, state]: every agent's belief from
    prior[agent, state] and its latest input and output alone; the prior before its first step."""
    current_beliefs = np.tile(prior, (len(tokens), 1, 1))
    beliefs = np.empty((len(tokens), NUMBER_OF_POSITIONS, NUMBER_OF_AGENTS, STATES))
    for position in range(NUMBER_OF_POSITIONS):
        beliefs[:, position] = current_beliefs
        agent = position % NUMBER_OF_AGENTS
        output = tokens[:, position + 1] % SYMBOLS
        agent_prior = np.tile(prior[agent], (len(tokens), 1))
        current_beliefs[:, agent] = updated_belief(step_kernels(tokens, position + 1), output, agent_prior)
    return beliefs
