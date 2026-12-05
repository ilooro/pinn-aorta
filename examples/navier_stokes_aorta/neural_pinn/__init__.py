"""Compatibility namespace for archived trainers and older three-branch imports."""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[2] / "aorta_three_branch_pinn" / "neural_pinn"))
