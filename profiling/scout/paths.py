"""Where the two environments, the model cache and the fork are. repro/build_stock.sh and repro/build_ft.sh put them in env/."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STOCK_DIR, FT_DIR = Path(os.environ.get("STOCK_DIR", REPO / "env/stock")), Path(os.environ.get("FT_DIR", REPO / "env/ft"))
STOCK_PY, FT_PY = str(STOCK_DIR / ".venv/bin/python"), str(FT_DIR / ".venv/bin/python")
HF_HOME = os.environ.get("HF_HOME", str(REPO / "cache"))


def small_model():
    """SmolLM2-360M-Instruct from the cache, for checks that need any real model and no speed."""
    p = sorted(Path(HF_HOME, "hub/models--HuggingFaceTB--SmolLM2-360M-Instruct/snapshots").glob("*/config.json"))
    if not p: raise SystemExit(f"HuggingFaceTB/SmolLM2-360M-Instruct is not in {HF_HOME}. Fetch it with: HF_HOME={HF_HOME} {FT_DIR}/.venv/bin/hf download HuggingFaceTB/SmolLM2-360M-Instruct")
    return str(p[0].parent)


CHECK_MODELS = Path(HF_HOME) / "check_models"  # written by profiling/checks/make_models.py
