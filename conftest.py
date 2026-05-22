"""Pytest bootstrap: ensure project modules are importable from tests/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
