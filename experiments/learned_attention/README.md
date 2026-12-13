# Learned attention (exploratory)

**Exploratory: these runs are not part of the paper's main results.**

Question: how much belief readability does a random network get if only its attention weights are learned? Attention is one
matrix α, the same for every sequence and in every layer, so it cannot depend on the tokens. Trained are α, the token
embedding and the output layer; everything else stays random (`network.py`). References: α from the null model's covariance
rule, uniform α, learned α with frozen embeddings, the fully trained model, the untrained one and the null model.

Processes: dice with K = 4, and one MRRXOR generator on its own (`processes.py`).

    uv run python -m experiments.dice train K-4                       # fully trained model, dice
    uv run python -m experiments.learned_attention.processes         # fully trained model, MRRXOR
    uv run python -m experiments.learned_attention.train --all       # 2 processes x 4 rules x 2 seeds
    uv run python -m experiments.learned_attention.report

Settings: Adam, batches of 256, learning rate 0.01 and then 0.001; the rate drops, and later training ends, when the
excess loss has not fallen by 1% in 2000 steps. Seeds 0 and 1.
