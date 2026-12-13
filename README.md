# Belief readability

When can the exact Bayesian beliefs about a process be read linearly from a transformer's residual stream?

We train small transformers to predict the next token of processes whose hidden states are known. Linear probes then try
to read the exact beliefs about these hidden states from the residual stream after the last block.

## Experiments

| | |
|---|---|
| `experiments/interleaving.py` | Independent MRRXOR generators take turns, in a fixed order or sometimes in another one. |
| `experiments/dice.py` | Every sequence is rolled with one of K biased dice; the belief is over the dice. |
| `experiments/mess3.py` | The interleaving experiment with Mess3 processes. |
| `experiments/agents.py` | A ring of four agents that read each other's outputs. |
| `experiments/learned_attention` | Random networks in which only the attention weights are learned (exploratory). |
| `belief_readability/null_model` | Artemy Kolchinsky's null model, our implementation: an untrained transformer with the exact prediction and fixed attention weights (covariance rule) put in by hand. |

The docstring at the top of each script explains the experiment and its commands; the hyperparameters follow below it.
The processes, the training loop and the probes are in `belief_readability`.

## Set up

With [uv](https://docs.astral.sh/uv/):

    uv sync
    uv run pytest

## Run

Train a model, read it out, and read out the null model:

    uv run python -m experiments.dice train K-4
    uv run python -m experiments.dice readout K-4
    uv run python -m experiments.dice null-model

`uv run python -m experiments.dice list` prints all models; the other experiments have similar commands. Models are
written to `runs`, readouts to `results`. Trained models are not included; the long interleaving runs take hours on a GPU.

The figures are drawn from the saved readouts in `figures/readouts`, so they need no training:

    uv run python figures/interleaving_figure.py
    uv run python figures/dice_figure.py
    uv run python figures/figure1.py                  # a schematic

## Model

All trained models are TransformerLens transformers with 4 layers, 4 heads, width d = 128 unless stated otherwise, MLP
width 4d, ReLU and pre-LayerNorm. Initialisation is the TransformerLens default: all weight matrices normal with standard
deviation 0.8 / √d, biases 0. Training uses AdamW with learning rate 5e-4 and batches of 256 new sequences.

`uv.lock` is the Mac environment that reproduces the saved readouts (torch 2.10.0). The models were trained on GPUs with
torch 2.8.0, so retraining gives slightly different weights.

## Credits

`belief_readability/third_party/belief_state` is Artemy Kolchinsky's code, unchanged (MIT license). `NOTICE` lists
everything that comes from or follows other people's work.
