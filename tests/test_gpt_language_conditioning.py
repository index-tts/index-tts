"""CPU regression for IndexTTS-2.5 language conditioning in UnifiedVoice.forward."""

from unittest.mock import patch

import torch

from indextts.gpt.model_v2 import UnifiedVoice


def test_campplus_forward_matches_inference_text_embeddings():
    model = UnifiedVoice(
        layers=1, model_dim=16, heads=2, checkpointing=False, spk_cond_mode="campplus",
        emo_condition_module={
            "output_size": 16, "linear_units": 16, "attention_heads": 2,
            "num_blocks": 1, "input_layer": "linear", "perceiver_mult": 1,
        },
    ).eval()
    text = torch.tensor([[2, 3], [2, 3]])
    lengths = torch.tensor([2, 2])
    langs = torch.tensor([1, 2])

    with patch.object(model, "get_logits", wraps=model.get_logits) as get_logits:
        latents = model(
            torch.zeros(2, 1, 16), text, lengths, text.clone(), lengths, None,
            emo_vec=torch.zeros(2, 16), langs=langs,
        )
        conditioning, forward_text = get_logits.call_args.args[:2]

    _, prefix, _ = model.prepare_gpt_inputs(conditioning, text, langs)
    torch.testing.assert_close(forward_text, prefix[:, conditioning.size(1):])
    latents[:, :, 0].sum().backward()
    assert model.lang_embedding.weight.grad[langs].abs().sum(dim=1).gt(0).all()
