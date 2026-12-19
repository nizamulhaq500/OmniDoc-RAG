"""Regression tests covering fixes from the codebase audit."""

import os

import pytest
import torch
from PIL import Image

from data.docvqa_dataset import DocVQADataset, OmniDocCollate, _deterministic_token_id
from data.pdf_processor import PDFProcessor
from losses.contrastive_loss import SymmetricPatchInfoNCELoss
from models.perceiver import PerceiverResampler
from models.rope2d import RotaryEmbedding2D
from models.scaled_omni_encoder import ScaledOmniDocDualEncoder


def test_perceiver_zero_dropout_is_deterministic_in_train_mode():
    resampler = PerceiverResampler(dim=32, depth=1, num_latents=4, heads=2, head_dim=16, dropout=0.0)
    resampler.train()
    x = torch.randn(2, 16, 32)
    out1 = resampler(x, grid_hw=(4, 4))
    out2 = resampler(x, grid_hw=(4, 4))
    assert torch.allclose(out1, out2)


def test_perceiver_raises_on_nonsquare_without_grid_hw():
    resampler = PerceiverResampler(dim=32, depth=1, num_latents=4, heads=2, head_dim=16, use_rope2d=True)
    x = torch.randn(1, 12, 32)
    with pytest.raises(ValueError, match="grid_hw must be provided"):
        resampler(x)


def test_pdf_processor_handles_grayscale_and_nonsquare_canvas():
    processor = PDFProcessor(target_size=(256, 128))
    gray_img = Image.new("L", (400, 200), color=180)
    padded, meta = processor.preprocess_image(gray_img)
    assert padded.mode == "RGB"
    assert padded.size == (256, 128)
    assert meta["scaled_size"] == (256, 128)
    t = processor.image_to_tensor(padded)
    assert t.shape == (3, 128, 256)


def test_docvqa_dataset_uppercase_image_extension(tmp_path):
    img_path = tmp_path / "sample.JPG"
    Image.new("L", (100, 100), color=200).save(img_path)
    ds = DocVQADataset([{"image": str(img_path), "question": "Test?"}], target_size=(64, 64))
    item = ds[0]
    assert item["image"].shape == (3, 64, 64)


def test_deterministic_fallback_tokenizer():
    assert _deterministic_token_id("revenue") == _deterministic_token_id("revenue")
    assert 1000 <= _deterministic_token_id("revenue") < 30000
    collate = OmniDocCollate(max_query_len=16)
    batch = collate([{"image": torch.zeros(3, 32, 32), "question": "Total revenue?", "answers": [], "doc_id": "d1"}])
    assert batch["input_ids"][0, 0].item() == 101
    assert batch["attention_mask"].sum().item() == 3.0


def test_contrastive_loss_doc_id_false_negative_masking():
    criterion = SymmetricPatchInfoNCELoss(init_temperature=0.07, parameterization="log_inv_tau")
    q = torch.randn(4, 5, 16)
    d = torch.randn(4, 6, 16)
    loss_plain, _ = criterion(q, d)
    loss_masked, _ = criterion(q, d, doc_ids=["a", "a", "b", "c"])
    assert not torch.allclose(loss_plain, loss_masked)
    assert torch.isfinite(loss_masked)


def test_rope2d_rejects_mismatched_shapes():
    rope = RotaryEmbedding2D(dim=16)
    q = torch.randn(1, 2, 4, 16)
    k = torch.randn(1, 2, 4, 8)
    with pytest.raises(ValueError, match="must match"):
        rope(q, k, height=2, width=2)


def test_checkpoint_12k_loads_strictly():
    ckpt = "checkpoints/omnidoc_step_12000.pt"
    if not os.path.exists(ckpt):
        pytest.skip("12k checkpoint not present")
    model, meta = ScaledOmniDocDualEncoder.from_checkpoint(ckpt, device="cpu")
    assert meta["arch"] == "resampler_v1"
    assert meta["step"] == 12000
    assert meta["num_latents"] == 64
    assert model.patch_size == 32
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        lat = model.encode_document(x)
    assert lat.shape == (1, 64, 768)
    assert torch.allclose(lat.norm(dim=-1), torch.ones(1, 64), atol=1e-4)
