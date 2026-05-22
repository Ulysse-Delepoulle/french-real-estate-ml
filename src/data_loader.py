"""Load the raw DVF dataset from disk."""
import pandas as pd


def load_raw_data(path: str) -> pd.DataFrame:
    """Read the pipe-delimited DVF file into a DataFrame.

    Args:
        path: Path to the .txt file (e.g. 'data/valeursfoncieres-2022.txt').

    Returns:
        Raw DataFrame with all 43 original columns intact.
    """
    return pd.read_csv(
        path,
        delimiter="|",
        decimal=",",
        encoding="utf-8",
        low_memory=False,
    )
