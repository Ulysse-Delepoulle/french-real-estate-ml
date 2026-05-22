"""Cleaning and feature-engineering steps for the DVF dataset.

Each public function takes a DataFrame and returns a transformed copy,
making them composable and individually testable. Call `clean_pipeline()`
to run all steps in order.
"""
import pandas as pd
import numpy as np

# Administrative columns that carry no predictive signal or are >95 % empty.
_COLS_TO_DROP = [
    "Identifiant de document", "Reference document",
    "1 Articles CGI", "2 Articles CGI", "3 Articles CGI",
    "4 Articles CGI", "5 Articles CGI",
    "No voie", "Type de voie", "Code voie", "Voie", "B/T/Q",
    "Prefixe de section", "No disposition", "No Volume", "No plan",
    "Code type local", "Identifiant local",
    "1er lot", "2eme lot", "3eme lot", "4eme lot", "5eme lot",
    "Nature culture", "Nature culture speciale", "Section",
]

_NATURE_MAP = {
    "Vente": 1,
    "Vente en l'état futur d'achèvement": 2,
    "Echange": 3,
    "Vente terrain à bâtir": 4,
    "Adjudication": 5,
    "Expropriation": 6,
}

_TYPE_LOCAL_MAP = {
    "Maison": 1,
    "Local industriel. commercial ou assimilé": 2,
    "Appartement": 3,
    "Dépendance": 4,
}

# Inverse maps, useful for labelling plots without modifying the working df.
TYPE_LOCAL_LABELS = {v: k for k, v in _TYPE_LOCAL_MAP.items()}
NATURE_LABELS = {v: k for k, v in _NATURE_MAP.items()}


def drop_irrelevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop administrative and near-empty columns."""
    cols = [c for c in _COLS_TO_DROP if c in df.columns]
    return df.drop(columns=cols)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows, keeping the first occurrence."""
    return df.drop_duplicates(keep="first")


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute or drop missing values.

    Strategy:
    - Drop rows where the target (Valeur fonciere), postal code, or property
      type is missing: those cannot be usefully imputed.
    - Fill numeric surfaces with 0 (missing = that lot/parcel does not exist).
    - Fill built surface with column mean (small share of rows, neutral proxy).
    - Fill room count with 0 (land-only transactions have no rooms).
    - Drop rows where ALL surface columns are zero (no area information at all).
    """
    df = df.dropna(axis=1, how="all")
    df = df.dropna(subset=["Valeur fonciere", "Code postal", "Type local"])

    df["Nombre pieces principales"] = df["Nombre pieces principales"].fillna(0)
    df["Surface reelle bati"] = df["Surface reelle bati"].fillna(
        df["Surface reelle bati"].mean()
    )
    df["Commune"] = df["Commune"].fillna("Unknown")

    carrez_cols = [c for c in df.columns if "Surface Carrez" in c]
    for col in carrez_cols + ["Surface terrain"]:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    surface_cols = carrez_cols + (["Surface terrain"] if "Surface terrain" in df.columns else [])
    if surface_cols:
        mask_no_area = (df[surface_cols] == 0).all(axis=1)
        df = df[~mask_no_area]

    return df


def fix_department_codes(df: pd.DataFrame) -> pd.DataFrame:
    """Map Corsican letter codes (2A, 2B) to 20 and cast column to int."""
    df = df.copy()
    df["Code departement"] = df["Code departement"].replace({"2A": "20", "2B": "20"})
    df["Code departement"] = df["Code departement"].astype(int)
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-encode Nature mutation and Type local.

    Note: this is a simplification. These are nominal categories, so ordinal
    encoding imposes a spurious numeric order. For linear models, one-hot
    encoding via ColumnTransformer would be more rigorous. Tree-based and
    distance-based models are less sensitive to this choice.
    """
    df = df.copy()
    df["Nature mutation"] = df["Nature mutation"].map(_NATURE_MAP).astype(int)
    df["Type local"] = df["Type local"].map(_TYPE_LOCAL_MAP).astype(int)
    return df


def add_price_per_sqm(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Prix_m2 = Valeur fonciere / (Carrez total + 0.2 × terrain).

    The 0.2 coefficient is a heuristic: land contributes to value at roughly
    20 % of the per-m² weight of built floor space. This avoids ignoring
    land entirely while not over-weighting it relative to built area.
    """
    df = df.copy()
    carrez_cols = [c for c in df.columns if "Surface Carrez" in c]
    total_surface = df[carrez_cols].sum(axis=1) + df.get("Surface terrain", 0) * 0.2
    df["Prix_m2"] = df["Valeur fonciere"] / total_surface
    return df


def remove_outliers(df: pd.DataFrame, cap: float = 25_000) -> pd.DataFrame:
    """Drop rows where Prix_m2 exceeds cap (default 25,000 €/m²).

    This removes data-entry errors and atypical transactions (demolition sales,
    tiny lots sold for commercial reasons) while keeping all Paris luxury prices.
    """
    return df[df["Prix_m2"] <= cap].copy()


def clean_pipeline(df: pd.DataFrame, outlier_cap: float = 25_000) -> pd.DataFrame:
    """Run all cleaning and feature-engineering steps in order.

    Args:
        df: Raw DataFrame from load_raw_data().
        outlier_cap: Maximum allowed Prix_m2 value.

    Returns:
        Clean, feature-engineered DataFrame ready for EDA and modelling.
    """
    df = drop_irrelevant_columns(df)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = fix_department_codes(df)
    df = encode_categoricals(df)
    df = add_price_per_sqm(df)
    df = remove_outliers(df, cap=outlier_cap)
    return df
