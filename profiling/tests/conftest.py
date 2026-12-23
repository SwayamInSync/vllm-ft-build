import os
import sys

# Make the profiling package and scripts importable in tests.
_HERE = os.path.dirname(__file__)
_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Use the build's HF cache so the tokenizer is found offline if present.
os.environ.setdefault("HF_HOME", str(__import__("pathlib").Path(__file__).resolve().parents[2] / "cache"))
