"""Run with python -m unittest discover -s tests."""
import os
import unittest
from unittest.mock import patch

import torch

from hy3dgen.attention_precision import attention_mode, use_fp32_attention


class AttentionPrecisionTests(unittest.TestCase):
    def test_modes(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(attention_mode("TEST_MODE"), "auto")
            for value in ("0", "1", "auto"):
                os.environ["TEST_MODE"] = value
                self.assertEqual(attention_mode("TEST_MODE"), value)
            os.environ["TEST_MODE"] = "typo"
            with self.assertRaisesRegex(ValueError, "TEST_MODE"):
                attention_mode("TEST_MODE")

    @patch.object(torch.version, "hip", None)
    @patch.object(torch.cuda, "is_available", return_value=True)
    def test_device_selection(self, available):
        for capability in [(3, 5), (5, 2), (6, 0), (6, 1), (7, 5), (8, 9), (12, 0)]:
            with self.subTest(capability=capability), patch.object(
                    torch.cuda, "get_device_capability", return_value=capability):
                self.assertEqual(use_fp32_attention("auto", "cuda"), capability[0] in (5, 6))
                self.assertTrue(use_fp32_attention("1", "cuda"))
                self.assertFalse(use_fp32_attention("0", "cuda"))
        self.assertFalse(use_fp32_attention("1", "cpu"))
        available.return_value = False
        self.assertFalse(use_fp32_attention("auto", "cuda"))

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.hip is None, "needs CUDA")
    def test_stage_dispatch(self):
        from hy3dgen.shapegen.models import shape_attention
        from hy3dgen.text2image import _text_attention
        from hy3dgen.texgen.pipelines import _paint_attention

        f = torch.nn.functional.scaled_dot_product_attention
        for width, context in [(88, lambda: _text_attention("cuda")), (64, _paint_attention)]:
            q = torch.randn(2, 5, 32, width, device="cuda", dtype=torch.float16)
            native = f(q, q, q)
            promoted = f(q.float(), q.float(), q.float()).half()
            for mode in ("auto", "0", "1"):
                enabled = use_fp32_attention(mode, q.device)
                expected = promoted if enabled else native
                env = {"HY3D_TEXT_FP32_ATTENTION": mode, "HY3D_PAINT_FP32_ATTENTION": mode}
                with patch.dict(os.environ, env), context() as active:
                    self.assertEqual(active is not None, enabled)
                    torch.testing.assert_close(f(q, q, q), expected)
                with patch.object(shape_attention, "_MODE", mode):
                    torch.testing.assert_close(shape_attention.scaled_dot_product_attention(q, q, q), expected)
