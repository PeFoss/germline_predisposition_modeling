"""Save exact figure inputs alongside a machine-readable plot catalogue."""

from pathlib import Path
import json
import pandas as pd
from ..utils.io import write_json


def save_plot_data(figure, tables, metadata=None):
    figure = Path(figure)
    destination = figure.parent / "plot_data" / figure.stem
    destination.mkdir(parents=True, exist_ok=True)
    names = []
    for name, frame in tables.items():
        filename = name + (".csv.gz" if name in ("points", "observations") else ".csv")
        frame.to_csv(destination / filename, index=False)
        names.append(filename)
    write_json(destination / "metadata.json", {
        "figure": "../../" + figure.name,
        "tables": names,
        "format": "CSV; .csv.gz tables use gzip compression. Missing values remain missing.",
        **(metadata or {}),
    })


def write_plot_catalogue(root):
    root = Path(root)
    rows = []
    for path in sorted(root.rglob("plot_data/*/metadata.json")):
        metadata = json.loads(path.read_text())
        figure = (path.parent / metadata["figure"]).resolve()
        rows.append({
            "figure": str(figure.relative_to(root.resolve())),
            "data_directory": str(path.parent.relative_to(root)),
            "data_files": ";".join(metadata["tables"]),
            "metadata": str(path.relative_to(root)),
        })
    pd.DataFrame(rows, columns=["figure", "data_directory", "data_files", "metadata"]).to_csv(
        root / "plot_data_index.csv", index=False)
    return rows
