import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache import kv_cache_configurator as config


class TestBudget(unittest.TestCase):
    def profile(self, hybrid, available):
        runner = MagicMock()
        runner.mambaish_config = object() if hybrid else None
        runner.post_capture_kv_active = False
        runner._handle_max_mamba_cache.side_effect = lambda budget: budget - 10
        runner._dflash_draft_kv_ring_bytes.return_value = 0
        with patch.multiple(
            config,
            get_available_gpu_memory=MagicMock(return_value=available),
            get_schedule=MagicMock(return_value=MagicMock(mem_fraction_static=0.6)),
            get_memory=MagicMock(return_value=MagicMock(enable_unified_memory=False)),
            get_exec=MagicMock(),
            get_parallel=MagicMock(),
            get_disagg=MagicMock(),
            get_mm=MagicMock(),
            mm_runtime_reservation_gb=MagicMock(return_value=0),
        ):
            return config.KVCacheConfigurator._profile_available_bytes(runner, 100)

    def test_hybrid_deficit(self):
        with self.assertRaisesRegex(ValueError, "-3.000 GiB remaining after Mamba"):
            self.profile(True, 47)

    def test_dense_hint(self):
        with self.assertRaisesRegex(ValueError, "above 0.700"):
            self.profile(False, 30)

    def test_positive_budget(self):
        self.assertEqual(self.profile(True, 51), 1 << 30)


if __name__ == "__main__":
    unittest.main()
