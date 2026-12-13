# Belief readability

Code for our paper on when a transformer's residual stream holds its exact Bayesian beliefs in linearly readable form.
Small transformers are trained on processes whose hidden states are known; linear probes then read the exact beliefs
from the residual stream after the last block.

| experiment | folder | in the paper |
|---|---|---|
| Interleaved MRRXOR: several independent generators take turns, in a fixed order or sometimes in another one | `experiments/interleaving.py` | main text |
| Dice: every sequence is rolled with one of K biased dice, K = 2, ..., 1000 or ∞ | `experiments/dice.py` | main text |
| Artemy Kolchinsky's null model, our implementation | `belief_readability/null_model` | main text |
| Figures | `figures` | Figure 1, interleaving figure, dice figure |
| Widths, rotary or learned positions, six generators, readouts during training | `experiments/interleaving_tables.py` | appendix |
| Interleaved Mess3 | `experiments/mess3.py` | appendix |
| A ring of four agents that read each other's outputs | `experiments/agents.py` | appendix |
| Random networks with learned attention (exploratory) | `experiments/learned_attention` | not decided |

Each experiment is a script (or a folder) with its hyperparameters at the top. They share the package
`belief_readability`:

| module | contents |
|---|---|
| `settings.py` | hyperparameters of every trained model, folders of runs and results |
| `training.py` | the transformer, the training loop, loading saved models |
| `probes.py` | activations, the shared, affine and per-position probes, held-out R², directions used |
| `processes/interleaving.py`, `dice.py`, `mess3.py`, `agents.py` | sampling, exact beliefs and exact predictions of each process |
| `processes/orders.py` | the order of the generators within a round |
| `null_model/null_model.py` | the null model |
| `third_party/belief_state` | Artemy Kolchinsky's code, unchanged |

## Set up

    uv sync
    uv run pytest

[uv](https://docs.astral.sh/uv/) installs Python 3.13 and the exact versions in `uv.lock` (torch 2.10.0, transformer-lens
2.15.4, transformers 4.57.3, numpy 2.4.1). This is the Mac environment that reproduces the paper's readouts. The models
were trained on GPU servers with torch 2.8.0 (CUDA 12.8) and the same transformer-lens and transformers. Retraining gives
slightly different weights: the torch version differs, and training on a GPU is not deterministic.

## Draw the figures

These are the scripts that drew the paper's figures. Their numbers are in the repository, so no training is needed:

    uv run python figures/figure1.py
    uv run python figures/interleaving_figure.py
    uv run python figures/dice_figure.py

Each writes a PNG into the current folder, or to the path given as argument. Figure 1 is a schematic and shows no data.
`figures/extract_figure_data.py` collects the numbers of the other two from the readouts in `figures/readouts`. The
null model uses the covariance rule everywhere (see `belief_readability/null_model/README.md`).

## Recompute the numbers

Trained models are not part of the repository. Training writes to `runs`, readouts to `results`; the environment variable
`BELIEF_READABILITY_RUNS` sets another folder for the runs. Training one interleaving model takes hours on a GPU.

Interleaving figure (five models):

    for condition in n3-lambda-0-width-128-rope n3-announced-width-128-rope; do
        uv run python -m experiments.interleaving train big-run $condition
        uv run python -m experiments.interleaving readout big-run $condition --last
    done
    for condition in n3-lambda-0.03-width-128-rope n3-lambda-0.05-width-128-rope n3-lambda-0.1-width-128-rope; do
        uv run python -m experiments.interleaving train big-run-long $condition
        uv run python -m experiments.interleaving readout big-run-long $condition --last
    done
    uv run python -m experiments.interleaving null-model

Dice figure (21 models; `list` prints their names):

    uv run python -m experiments.dice list | while read condition; do
        uv run python -m experiments.dice train $condition
    done
    uv run python -m experiments.dice readout --all
    uv run python -m experiments.dice null-model

Then, for both figures:

    uv run python figures/extract_figure_data.py results
    uv run python figures/interleaving_figure.py
    uv run python figures/dice_figure.py

Appendix:

    # widths, positions, six generators, readouts during training: train every model of
    #     uv run python -m experiments.interleaving list
    # and read it out without --last, then
    uv run python -m experiments.interleaving_tables

    uv run python -m experiments.mess3 train lambda-0
    uv run python -m experiments.mess3 train lambda-0.1-per-round
    uv run python -m experiments.mess3 readout

    uv run python -m experiments.agents train
    uv run python -m experiments.agents readout

## Hyperparameters

**Architecture**, the same for every trained model (TransformerLens `HookedTransformer`):

| | |
|---|---|
| layers | 4 |
| attention heads per layer | 4 |
| width d | 128 (also 64 and 256 for interleaving, 256 and 512 for dice) |
| head width, MLP width | d / 4, 4 d |
| activation, normalisation | ReLU, LayerNorm before each sublayer and before the output layer |
| positions | interleaving: rotary (learned as a control); dice, Mess3, agents: learned |
| initialisation | TransformerLens default: all weights normal with standard deviation 0.8 / √d, biases 0, LayerNorm weights 1; seed 0 |

**First token (BOS).** Every sequence starts with a token of its own, which is an input but never a target. The model
reads this token and all but the last token of the sequence, and predicts every token, the first included.
Interleaving: token 2N; in the announced condition token 2N says λ = 0 and token 2N + 1 says λ = 0.1. Dice: token 6. Mess3: token 9
(λ = 0) or 10 (λ = 0.1). Agents: token 12.

**Optimiser.** AdamW with PyTorch's defaults (betas 0.9 and 0.999, weight decay 0.01), learning rate 5e-4, batches of 256 new
sequences per step, mean cross entropy over all positions. No gradient clipping, no warmup. At the end the learning rate
falls linearly to 0.

| experiment | tokens per sequence | steps | of them cooldown |
|---|---|---|---|
| interleaving, `big-run` | 32 N | 100,000 | 10,000 |
| interleaving, `big-run-long` | 32 N | 300,000 | 30,000 |
| dice, K < 100 and K = ∞ | 64 | at most 50,000 | 5,000 |
| dice, K ≥ 100 | 64 | at most 100,000 | 10,000 |
| Mess3 | 120 | 100,000 | 10,000 |
| agents | 160 | 240,000 | 24,000 |

Dice training ends at the first evaluation (every 1000 steps) whose excess loss is below 1e-4 nats per roll. Excess loss =
KL(exact next-token distribution ‖ model), averaged over 2048 fixed sequences and all positions.

**Processes.**
- *Interleaving.* N = 3 or 6 independent MRRXOR generators (5 hidden states, 2 symbols, mixing ε = 0.05), 32 rounds, every
  generator emits once per round and has its own two tokens. Order of a round: 0, 1, ..., N-1 with probability 1 - λ, each of the N! - 1 other
  orders with probability λ / (N! - 1). λ = 0, 0.001, 0.01, 0.1 (100k steps), 0.03, 0.05, 0.1 (300k steps). Announced
  condition: λ is 0 or 0.1 with probability 1/2, drawn per sequence and named by the first token.
- *Dice.* 1000 fixed dice drawn from Dirichlet(3, 3, 3, 3, 3, 3); K uses the first K. Each sequence is 64 rolls of one
  die. K = ∞: a new die per sequence.
- *Mess3.* Three generators with x = 0.03, α = 0.85, 40 rounds, λ = 0 or 0.1 with the same order rule.
- *Agents.* Four agents in a fixed order, 40 rounds. Each runs a Mess3 whose parameters are picked by the symbol the
  previous agent has just shown (`processes/agents.py`).

**Readouts**, from the residual stream after the last block (`blocks.3.hook_resid_post`, before the final LayerNorm); every probe is
fitted on 80% of the sequences and scored by R² on the other 20%:

| experiment | sequences | positions | probe |
|---|---|---|---|
| interleaving | 8192, in the fixed order | rounds 2-32, split by which generator comes next | shared and per position |
| dice | 2000 | 8 to 63 rolls seen, only where no die has a belief above 0.99 | affine |
| Mess3, agents | 2000, in the fixed order | rounds 11-40, split by which generator comes next | affine |

- *shared probe*: one ridge map for all positions of the class; the penalty is chosen per belief by leaving out one position
  at a time (19 values from 1e-8 to 10). Artemy Kolchinsky's code.
- *per-position probe*: one least-squares map per position, one R² over all positions together.
- *affine probe*: one least-squares map for all positions.
- Least squares has a ridge penalty of 1e-8 times the mean variance of the features, for numerical reasons only.
- *Directions used* (dice): the number of principal components that hold 95% of the residual stream's variance, after
  the mean at every position is removed.
- Dice references: *counts only* is the affine probe from the six exact face counts; *exact log belief* is the number of
  directions of the centred exact log belief.

## Origin of the code

`belief_readability/third_party/belief_state` is Artemy Kolchinsky's code, unchanged (MIT license). `NOTICE` lists
everything that comes from or follows other people's work. This repository has no license of its own yet.
