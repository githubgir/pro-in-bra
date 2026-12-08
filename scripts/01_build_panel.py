"""Download (if needed) the Gu-Kelly-Xiu characteristics and build the modelling panel."""
import logging
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlfactor.config import CACHE_DIR, DATA_DIR, GKX_PARQUET, GKX_URL, Config  # noqa: E402
from mlfactor.data import build_panel  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def ensure_parquet():
    if GKX_PARQUET.exists():
        return
    import pyarrow as pa
    import pyarrow.compute as pcc
    import pyarrow.csv as pc
    import pyarrow.parquet as pq

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    z = DATA_DIR / "datashare.zip"
    if not z.exists():
        logging.info("downloading %s (1.5 GB)", GKX_URL)
        subprocess.run(["curl", "-sSfL", "-o", str(z), GKX_URL], check=True)
    with zipfile.ZipFile(z) as f:
        f.extract("datashare.csv", DATA_DIR)
    t = pc.read_csv(DATA_DIR / "datashare.csv",
                    convert_options=pc.ConvertOptions(column_types={"permno": pa.int32(), "DATE": pa.int32()}))
    cols = [t[n] if n in ("permno", "DATE") else pcc.cast(t[n], pa.float32()) for n in t.column_names]
    pq.write_table(pa.table(cols, names=t.column_names), GKX_PARQUET)
    (DATA_DIR / "datashare.csv").unlink()


if __name__ == "__main__":
    ensure_parquet()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    panel = build_panel(Config())
    panel.to_parquet(CACHE_DIR / "panel.parquet")
    logging.info("panel: %d rows, %d cols", *panel.shape)
