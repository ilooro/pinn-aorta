"""Evaluate one frozen checkpoint on every registered frame and control population."""
import argparse
from pathlib import Path

from .. import neural10_eval as scoring


def evaluate(checkpoint, out, *, config=None, original=False, device="cpu"):
    package = "examples.aorta_three_branch_pinn."
    loader = "neural_pinn.eval_geometry:load_model" if original else "simplified.field:load_evaluator"
    scoring.run(argparse.Namespace(
        name="Original" if original else "Direct", checkpoint=checkpoint,
        config=config or checkpoint.with_name("config.json"), out=out,
        frames=range(410,421), device=device, batch_size=2048, cache=scoring.EVAL_CACHE,
        loader=package+loader, dependency=[], primary_only=False, reference_only=False, rerun_c=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--original", action="store_true", help="Evaluate the published three-decoder PINN")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    evaluate(a.checkpoint, a.out, config=a.config, original=a.original, device=a.device)
