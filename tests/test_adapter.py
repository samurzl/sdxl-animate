import unittest

import torch
from torch import nn

from sdxl_animate.checkpoint import freeze_module
from sdxl_animate.config import AdapterConfig, OptimizerConfig
from sdxl_animate.framepack import FramePackHistory, PackedFeatureRecord
from sdxl_animate.optim import HybridOptimizer, build_optimizer, split_muon_parameters
from sdxl_animate.temporal_adapter import TemporalAdapter
from sdxl_animate.unet_wrapper import TemporalAdapterUNetWrapper


class FakeUNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.mid_block = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x, timestep=None, **kwargs):
        return type("Out", (), {"sample": self.mid_block(x)})


class AdapterTests(unittest.TestCase):
    def tiny_config(self):
        return AdapterConfig(
            token_dim=16,
            min_compression=32,
            max_tokens=32,
            patch_size=2,
            extractor_depth=1,
            extractor_heads=4,
            temporal_depth=1,
            temporal_heads=4,
            kv_latent_dim=8,
            history_max_tokens=64,
        )

    def test_zero_init_residual_is_zero(self):
        torch.manual_seed(0)
        adapter = TemporalAdapter(32, self.tiny_config())
        features = torch.randn(2, 32, 8, 8)
        out = adapter(features, timestep=torch.tensor([1, 2]))
        self.assertTrue(torch.allclose(out.residual, torch.zeros_like(out.residual)))

    def test_adapter_returns_input_dtype_residual(self):
        adapter = TemporalAdapter(32, self.tiny_config())
        features = torch.randn(1, 32, 8, 8).half()
        out = adapter(features, timestep=torch.tensor([1]))
        self.assertEqual(out.residual.dtype, torch.float16)

    def test_extractor_enforces_element_budget(self):
        adapter = TemporalAdapter(64, self.tiny_config())
        features = torch.randn(1, 64, 8, 8)
        tokens, _positions = adapter.extractor(features)
        original_elements = 64 * 8 * 8
        compressed_elements = tokens.shape[1] * tokens.shape[2]
        self.assertLessEqual(compressed_elements, original_elements // 32)
        self.assertGreaterEqual(tokens.shape[1], 1)

    def test_adapter_handles_mismatched_cross_attention_lengths(self):
        config = AdapterConfig(
            token_dim=32,
            min_compression=32,
            max_tokens=64,
            patch_size=2,
            extractor_depth=2,
            extractor_heads=4,
            temporal_depth=2,
            temporal_heads=4,
            kv_latent_dim=16,
            history_max_tokens=128,
        )
        adapter = TemporalAdapter(64, config)
        features = torch.randn(1, 64, 16, 16)
        out = adapter(features, timestep=torch.tensor([10]), frame_index=3, diffusion_step_index=2)
        self.assertEqual(out.residual.shape, features.shape)
        self.assertEqual(out.record.frame_index, 3)
        self.assertEqual(out.record.diffusion_step_index, 2)

    def test_attention_qk_norm_does_not_add_checkpoint_parameters(self):
        adapter = TemporalAdapter(32, self.tiny_config())
        state_keys = adapter.state_dict().keys()
        self.assertFalse(any("q_norm" in key or "k_norm" in key for key in state_keys))

    def test_muon_optimizer_splits_matrix_weights_only(self):
        adapter = TemporalAdapter(32, self.tiny_config())
        muon_params, adamw_params = split_muon_parameters(adapter)
        self.assertGreater(len(muon_params), 0)
        self.assertGreater(len(adamw_params), 0)
        self.assertTrue(any(parameter is adapter.extractor.summary_queries for parameter in adamw_params))
        self.assertFalse(any(parameter is adapter.extractor.patch.weight for parameter in muon_params))

    @unittest.skipUnless(hasattr(torch.optim, "Muon"), "torch.optim.Muon is unavailable")
    def test_build_muon_optimizer(self):
        adapter = TemporalAdapter(32, self.tiny_config())
        optimizer = build_optimizer(adapter, OptimizerConfig(name="muon"))
        self.assertIsInstance(optimizer, HybridOptimizer)

    def test_framepack_history_is_fixed_size(self):
        history = FramePackHistory(max_tokens=64, recent_frames=2)
        for frame in range(100):
            tokens = torch.randn(1, 8, 16)
            positions = torch.randn(1, 8, 3)
            history.add(PackedFeatureRecord(tokens, positions, frame, frame % 4, timestep=frame))
        self.assertLessEqual(history.total_tokens(), 64)
        packed, positions = history.pack(batch_size=1, device="cpu", dtype=torch.float32, token_dim=16)
        self.assertIsNotNone(packed)
        self.assertLessEqual(packed.shape[1], 64)
        self.assertEqual(positions.shape[-1], 3)

    def test_unet_wrapper_zero_init_matches_base(self):
        torch.manual_seed(0)
        unet = FakeUNet(16)
        x = torch.randn(1, 16, 8, 8)
        base = unet(x, timestep=torch.tensor(1)).sample
        adapter = TemporalAdapter(16, self.tiny_config())
        wrapped = TemporalAdapterUNetWrapper(unet, adapter)
        wrapped_out = wrapped(x, torch.tensor(1)).sample
        self.assertTrue(torch.allclose(base, wrapped_out, atol=1e-6))

    def test_freeze_module(self):
        module = nn.Linear(4, 4)
        freeze_module(module)
        self.assertFalse(any(parameter.requires_grad for parameter in module.parameters()))
        self.assertFalse(module.training)


if __name__ == "__main__":
    unittest.main()
