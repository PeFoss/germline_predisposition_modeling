"""Read external Parquet files with optional BigQuery pandas dtype metadata."""

import re
import pandas as pd


def read_parquet_compatible(path, columns=None):
    """Keep normal pandas conversion; bypass unavailable dbdate/dbtime metadata.

    The Arrow physical values and selected columns are preserved. In particular,
    malignancy dates are still parsed and validated by the cohort loader.
    Source files are never rewritten and unrelated read errors still propagate.
    """
    try:
        return pd.read_parquet(path, columns=columns)
    except (TypeError, ValueError) as error:
        if not re.search(r"data type ['\"](?:dbdate|dbtime)['\"] not understood", str(error)):
            raise
        import pyarrow.parquet as pq

        return pq.read_table(path, columns=columns).to_pandas(ignore_metadata=True)
