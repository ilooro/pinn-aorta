"""Source locations shared with the original aorta example and frozen runs."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ORIGINAL_EXAMPLE = PACKAGE.parent / "navier_stokes_aorta"
PROTOCOL = ORIGINAL_EXAMPLE / "neural10_protocol.json"


def resolve_source(path):
    """Find the implementation recorded at a historical example path."""
    path = Path(path).resolve()
    if path.suffix != ".py" or path.name == "__init__.py" or not path.is_relative_to(ORIGINAL_EXAMPLE):
        return path
    relocated = PACKAGE / path.relative_to(ORIGINAL_EXAMPLE)
    return relocated if relocated.is_file() else path
