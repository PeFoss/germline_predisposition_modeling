"""Stream observation-level values to compressed Parquet instead of discarding them."""

from pathlib import Path
import hashlib
from germline_ablation.utils.serialization import write_json, digest


class ObservationWriter:
    def __init__(self, path, columns, flush_every=10000):
        self.path = Path(path)
        self.columns = list(columns)
        self.buffer = []
        self.writer = None
        self.flush_every = flush_every
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, rows):
        self.buffer.extend(rows)
        if len(self.buffer) >= self.flush_every:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(
            pd.DataFrame(self.buffer, columns=self.columns), preserve_index=False
        )
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        else:
            table = table.cast(self.writer.schema)
        self.writer.write_table(table)
        self.buffer.clear()

    def close(self):
        self.flush()
        if self.writer is not None:
            self.writer.close()
        else:
            import pandas as pd

            pd.DataFrame(columns=self.columns).to_parquet(self.path, index=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def source_hash():
    base = Path(__file__).resolve().parents[2]
    paths = [
        *base.glob("germline_interpretability/**/*.py"),
        *base.glob("germline_ablation/**/*.py"),
        base / "run_all_interpretability.py",
    ]
    return digest({str(p.relative_to(base)): file_hash(p) for p in sorted(paths)})
