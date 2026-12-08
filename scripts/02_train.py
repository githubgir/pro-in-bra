"""Train the 8 prediction models (sparse/nonsparse x linear/nonlinear x with/without factor hindsight).

usage: python scripts/02_train.py [spec_name ...] [--paper]
  --paper  use the full Table A1 tuning budget (20 trials x 3 inits, 10-model ensemble, yearly re-tuning);
           default is NNConfig.fast() (4 trials x 1 init, 5-model ensemble, re-tune every 3 years).
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfactor.characteristics import ALL_CHARS, SPARSE_CHARS  # noqa: E402
from mlfactor.config import CACHE_DIR, Config, NNConfig  # noqa: E402
from mlfactor.training import ALL_SPECS, run_spec  # noqa: E402

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cfg = Config(nn=NNConfig() if "--paper" in sys.argv else NNConfig.fast())
    specs = [s for s in ALL_SPECS if not args or s.name in args]
    for spec in specs:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                            handlers=[logging.FileHandler(CACHE_DIR / f"train_{spec.name}.log"),
                                      logging.StreamHandler()], force=True)
        chars = SPARSE_CHARS if spec.info == "sparse" else ALL_CHARS
        meta = pd.read_parquet(CACHE_DIR / "panel.parquet", columns=["permno", "ym", "mi", "target"])
        M = np.empty((len(meta), len(chars)), dtype=np.float32)
        for j, c in enumerate(chars):   # column by column: keeps peak memory ~ one float32 matrix
            M[:, j] = pd.read_parquet(CACHE_DIR / "panel.parquet", columns=[c])[c].to_numpy(np.float32)
        run_spec(meta, M, chars, spec, cfg)
        del M
