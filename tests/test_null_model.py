"""The null model's attention weights, injection and hooks agree with direct computations on small examples."""

import numpy as np
import torch

from belief_readability.null_model.null_model import (
    alternatives_by_generator,
    centred_log_prediction,
    injection_matrices,
    null_model_hooks,
    random_network,
)


def test_small_helpers():
    alternatives = alternatives_by_generator([[0, 1, 2], [3, 4, 5]], 7)
    assert alternatives[1].tolist() == [2, 0] and alternatives[6].tolist() == [-1, -1]
    np.testing.assert_allclose(centred_log_prediction(np.array([1.0, 0.0])), [6.907755, -6.907755], atol=1e-6)


def test_hooks_replace_attention_and_add_the_injection():
    config = {"d_model": 8, "d_head": 4, "n_heads": 2, "n_layers": 2, "d_mlp": 16, "act_fn": "relu",
              "normalization_type": "LN", "n_ctx": 5, "d_vocab": 3}
    model = random_network(config, seed=3, device="cpu")
    inputs = np.random.default_rng(1).integers(0, 3, size=(4, 5))
    predictions = centred_log_prediction(np.random.default_rng(2).dirichlet(np.ones(3), size=(4, 5)))
    alpha = np.triu(np.random.default_rng(3).random((5, 5)))
    alpha[:, 2] = 0.0  # a column of zeros: no attention output at query 2
    alpha = alpha / np.where(alpha.sum(axis=0) > 0, alpha.sum(axis=0), 1.0)
    injections = injection_matrices(model, 5, predictions)
    hooks = null_model_hooks(alpha, injections, predictions, "cpu")(slice(0, 4))
    saved = {}

    def save(tensor, hook):
        saved[hook.name] = tensor.detach().double().numpy()

    names = ["blocks.0.ln1.hook_normalized", "blocks.0.hook_attn_out", "blocks.0.hook_resid_post",
             "blocks.1.hook_resid_pre"]
    model.run_with_hooks(torch.tensor(inputs), fwd_hooks=hooks + [(name, save) for name in names])
    parameters = {name: parameter.detach().double().numpy() for name, parameter in model.named_parameters()}
    expected = np.zeros((4, 5, 8)) + parameters["blocks.0.attn.b_O"]
    for head in range(2):
        values = saved["blocks.0.ln1.hook_normalized"] @ parameters["blocks.0.attn.W_V"][head]
        values = values + parameters["blocks.0.attn.b_V"][head]
        expected += np.einsum("smh,mn,hd->snd", values, alpha, parameters["blocks.0.attn.W_O"][head])
    np.testing.assert_allclose(saved["blocks.0.hook_attn_out"], expected, atol=1e-5)
    injected = np.einsum("snv,dv->snd", predictions, injections[1].numpy())
    difference = saved["blocks.1.hook_resid_pre"] - saved["blocks.0.hook_resid_post"]
    np.testing.assert_allclose(difference, injected, atol=1e-5)
    embedding_length = np.linalg.norm(parameters["embed.W_E"], axis=-1).mean()
    np.testing.assert_allclose(np.linalg.norm(injected, axis=-1).mean(), embedding_length, rtol=1e-6)
    assert (injections[0] == 0).all()
