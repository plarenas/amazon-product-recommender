"""Reproducible educational explicit-rating recommendation experiments."""
import os
from pathlib import Path

# Surprise initializes its dataset directory at import; keep it local by default.
os.environ.setdefault('SURPRISE_DATA_FOLDER', str(Path('runs/.surprise').resolve()))
