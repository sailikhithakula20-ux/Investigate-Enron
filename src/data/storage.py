"""Parquet batch storage utilities for extracted and cleaned email datasets."""

from pathlib import Path
from typing import Iterator, List, Optional
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.utils.helpers import get_logger

logger = get_logger(__name__)


def write_parquet_batch(
    records: List[dict],
    output_dir: Path,
    batch_index: int,
    prefix: str = "emails",
) -> Path:
    """Write a batch of records to a numbered Parquet file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{prefix}_{batch_index:04d}.parquet"
    df = pd.DataFrame(records)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, file_path, compression="snappy")
    logger.info("Saved batch %d (%d rows) -> %s", batch_index, len(df), file_path)
    return file_path


def list_parquet_files(directory: Path, prefix: str = "emails") -> List[Path]:
    """Return sorted list of Parquet batch files matching prefix in directory."""
    if not directory.exists():
        return []
    return sorted(directory.glob(f"{prefix}_*.parquet"))


def iter_parquet_batches(
    directory: Path,
    prefix: str = "emails",
    columns: Optional[List[str]] = None,
) -> Iterator[pd.DataFrame]:
    """Yield DataFrames one Parquet batch file at a time to keep RAM usage low."""
    files = list_parquet_files(directory, prefix=prefix)
    for file_path in files:
        yield pd.read_parquet(file_path, columns=columns)


def load_parquet_dataset(
    directory: Path,
    prefix: str = "emails",
    columns: Optional[List[str]] = None,
    max_files: Optional[int] = None,
) -> pd.DataFrame:
    """Load multiple Parquet batch files into a single DataFrame."""
    files = list_parquet_files(directory, prefix=prefix)
    if max_files is not None:
        files = files[:max_files]
    if not files:
        return pd.DataFrame()
    frames = [pd.read_parquet(fp, columns=columns) for fp in files]
    return pd.concat(frames, ignore_index=True)
