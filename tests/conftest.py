import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# src/ has no packages yet; put the module folders on the path directly.
for sub in ("src/preprocessing", "src/classification"):
    sys.path.insert(0, str(ROOT / sub))
