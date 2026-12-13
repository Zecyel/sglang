import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization import unquant
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import publish


class Dispatch(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
        self.head = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
        self.head.requires_grad_(False)
        self.hidden = torch.ones(1, 4, dtype=torch.bfloat16)

    def project(self, enabled, fp32=False, out=None):
        config = SimpleNamespace(vocab_size=8, enable_lm_head_output_fp32=fp32)
        with envs.SGLANG_OPT_SM12X_BF16_LM_HEAD.override(enabled):
            processor = LogitsProcessor(config, skip_all_gather=True)
            return processor._compute_lm_head(self.hidden, self.head, out=out)

    def test_ineligible(self):
        torch.testing.assert_close(self.project(True), self.head(self.hidden))

    @patch.object(unquant, "sm12x_bf16_lm_head_applies", return_value=True)
    @patch.object(unquant, "sm12x_bf16_lm_head")
    def test_dispatch(self, kernel, eligible):
        expected = self.head(self.hidden)
        buffer = torch.empty_like(expected)
        torch.testing.assert_close(self.project(False), expected)
        torch.testing.assert_close(self.project(True, fp32=True), expected)
        self.assertIs(self.project(True, out=buffer), buffer)
        torch.testing.assert_close(buffer, expected)
        eligible.assert_not_called()
        kernel.assert_not_called()
        self.assertIs(self.project(True), kernel.return_value)
        kernel.assert_called_once_with(self.hidden, self.head.weight)


if __name__ == "__main__":
    unittest.main()
