"""Original aorta examples and compatibility with their historical module names."""
from pathlib import Path

# Old experiment commands and archived trainers import the relocated modules here.
__path__.append(str(Path(__file__).resolve().parent.parent / "aorta_three_branch_pinn"))
