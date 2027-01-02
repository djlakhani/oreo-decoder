"""Read the cleaned GTSQA one-hop dataset. Every method should load its data from here."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
ONEHOP_DIR = WORKSPACE / "processed" / "v1" / "gtsqa-1hop"
SPLITS = ("train", "val", "test")


def load_questions(split: str | None = None, root: Path = ONEHOP_DIR) -> list[dict]:
    rows = pq.read_table(root / "questions.parquet").to_pylist()
    return [row for row in rows if split in (None, row["split"])]


def load_vocab(kind: str, root: Path = ONEHOP_DIR) -> tuple[list[str], list[str]]:
    """Wikidata ids and labels of the "entities" or "relations"; the position is the integer code."""
    table = pq.read_table(root / f"{kind}.parquet")
    return table["wikidata_id"].to_pylist(), table["label"].to_pylist()


def graph_files(split: str, root: Path = ONEHOP_DIR) -> list[Path]:
    return sorted((root / "graphs").glob(f"{split}-*.parquet"))


def read_graphs(path: Path):
    """Yield (question id, edges), where edges is an n x 3 array of head, relation and tail codes."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=64):
        columns = [batch.column(name) for name in ("head", "relation", "tail")]
        for i, key in enumerate(batch.column("id").to_pylist()):
            yield key, np.stack([c[i].values.to_numpy() for c in columns], axis=1)
