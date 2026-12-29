import importlib.util
from pathlib import Path

import torch

MODEL_PATH = Path(__file__).resolve().parents[1] / "text" / "llama3-8B" / "model.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("llama3_8b_model", MODEL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_model(module):
    torch.manual_seed(0)
    return module.LLAMA3Model(
        vocab_size=1000,
        embed_dim=64,
        num_heads=4,
        num_groups=2,
        seq_len=16,
        transformer_layers=2,
    )


def test_forward_shape_with_grouped_query_attention():
    module = _load_module()
    model = _build_model(module).eval()

    input_ids = torch.randint(0, 1000, (2, 8))
    with torch.no_grad():
        logits = model(input_ids)

    assert logits.shape == (2, 8, 1000)
    # A fully-masked softmax row (e.g. from an inverted causal mask)
    # would produce NaN that propagates through the residual stream.
    assert torch.isfinite(logits).all()


def test_rope_uses_head_dim_and_token_positions():
    module = _load_module()
    model = _build_model(module)

    rope = model.transformer_blocks[0].grp_attn.rope_embed
    head_dim = model.transformer_blocks[0].grp_attn.head_dim
    assert rope.cos.shape == (16, head_dim)

    # RoPE is applied before the head transpose, on
    # (batch, seq, heads, head_dim) tensors.
    x = torch.ones(1, 8, 4, head_dim)
    out = rope(x)
    assert out.shape == x.shape

    # Positional encoding is shared across heads...
    assert torch.allclose(out[:, :, 0, :], out[:, :, 1, :])
    # ...and depends on the token position, not the head index.
    assert not torch.allclose(out[:, 0, 0, :], out[:, 1, 0, :])


def test_causal_prefix_consistency():
    module = _load_module()
    model = _build_model(module).eval()

    torch.manual_seed(1)
    input_ids = torch.randint(0, 1000, (1, 8))

    with torch.no_grad():
        full_logits = model(input_ids)
        assert torch.isfinite(full_logits).all()

        for prefix_len in range(1, input_ids.size(1) + 1):
            prefix_logits = model(input_ids[:, :prefix_len])
            assert torch.isfinite(prefix_logits).all()
            assert torch.allclose(prefix_logits, full_logits[:, :prefix_len], atol=1e-4, rtol=1e-4)


def test_training_backpropagates_through_attention_biases():
    model = _build_model(_load_module()).train()
    input_ids = torch.randint(0, 1000, (2, 8))
    logits = model(input_ids)
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 1000), input_ids[:, 1:].reshape(-1)
    )
    loss.backward()

    for block in model.transformer_blocks:
        attention = block.grp_attn
        for projection in (attention.w_q, attention.w_k, attention.w_v, attention.w_o):
            assert projection.bias is not None
            assert projection.bias.grad is not None
            assert torch.isfinite(projection.bias.grad).all()
