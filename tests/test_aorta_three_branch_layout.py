import io
import subprocess
import sys
import unittest
from importlib import import_module
from pathlib import Path

import torch


OLD_PACKAGE = "examples.navier_stokes_aorta"
NEW_PACKAGE = "examples.aorta_three_branch_pinn"


class ThreeBranchLayoutTest(unittest.TestCase):
    def test_class_identity_across_packages(self):
        for module, name in (
            ("neural_pinn.field", "FullField"),
            ("neural_pinn.decoder", "NodeDecoder"),
            ("neural10_slabs", "SlabFlow"),
        ):
            with self.subTest(name=name):
                legacy = import_module(f"{OLD_PACKAGE}.{module}")
                canonical = import_module(f"{NEW_PACKAGE}.{module}")
                self.assertIs(getattr(legacy, name), getattr(canonical, name))

    def test_decoder_initializes_at_full_output_rank(self):
        from examples.aorta_three_branch_pinn.neural_pinn.decoder import NodeDecoder

        target = torch.tensor([[2.0, -1.0], [0.0, 3.0], [-2.0, -2.0]])
        decoder = NodeDecoder.initialize(target, rank=2, hidden=4)
        torch.testing.assert_close(decoder(), target)

    def test_decoder_reads_legacy_weights(self):
        # The paired SiLU units produce SiLU(x) - SiLU(-x) = x.
        checkpoint = io.BytesIO()
        torch.save({
            "code.weight": torch.tensor([[1.0], [2.0], [-3.0]]),
            "net.0.weight": torch.tensor([[1.0], [-1.0]]),
            "net.0.bias": torch.zeros(2),
            "net.2.weight": torch.tensor([[1.0, -1.0], [-1.0, 1.0]]),
            "net.2.bias": torch.zeros(2),
            "center": torch.tensor([0.5, -1.0]),
            "scale": torch.tensor([2.0, 3.0]),
        }, checkpoint)
        expected = torch.tensor([[2.5, -4.0], [4.5, -7.0], [-5.5, 8.0]])
        ids = torch.tensor([2, 0, 2])
        for package in (OLD_PACKAGE, NEW_PACKAGE):
            with self.subTest(package=package), torch.inference_mode():
                checkpoint.seek(0)
                cls = import_module(f"{package}.neural_pinn.decoder").NodeDecoder
                decoder = cls(n_nodes=3, rank=1, hidden=2, shape=(2,))
                decoder.load_state_dict(torch.load(checkpoint, weights_only=True))
                torch.testing.assert_close(decoder(), expected)
                torch.testing.assert_close(decoder(ids), expected[ids])

    def assert_cli_option(self, module, option):
        cli = subprocess.run(
            [sys.executable, "-B", "-m", module, "--help"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=True,
        )
        self.assertIn(option, cli.stdout)

    def test_evaluator_uses_original_protocol(self):
        self.assert_cli_option(f"{NEW_PACKAGE}.neural10_eval", "--reference-only")
        repo = Path(__file__).resolve().parents[1]
        protocol = repo / "examples" / "navier_stokes_aorta" / "neural10_protocol.json"
        self.assertTrue(import_module(f"{NEW_PACKAGE}.neural10_eval").PROTOCOL.samefile(protocol))

    def test_inference_entry_points(self):
        for package in (OLD_PACKAGE, NEW_PACKAGE):
            with self.subTest(package=package):
                loader = import_module(f"{package}.neural_pinn.field").load_model
                self.assertTrue(callable(loader))
                self.assert_cli_option(f"{package}.neural10_infer", "--verify-autonomy")


if __name__ == "__main__":
    unittest.main()
