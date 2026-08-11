import sys
from pathlib import Path

# src layout: make `phone_ctmc` importable without requiring an install, so the
# suite runs from a bare checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
