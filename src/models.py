"""Model training and evaluation for the Paris apartment price prediction task."""
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


def prepare_paris_apartments(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to Paris (dept 75) apartments and drop non-feature columns.

    Returns a DataFrame with only the columns usable as model features plus
    the target 'Valeur fonciere'. Date and commune are dropped because they
    are too granular or non-numeric for this baseline.
    """
    mask = (df["Code departement"] == 75) & (df["Type local"] == 3)
    return (
        df[mask]
        .drop(columns=["Date mutation", "Commune"], errors="ignore")
        .copy()
    )


def split_and_scale(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Split data then scale, in that order, to prevent data leakage.

    Fitting the scaler before the split would expose test-set statistics
    (median, IQR) to the training process, making test metrics optimistic.

    Returns:
        (X_train_scaled, X_test_scaled, y_train, y_test, fitted_scaler)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def get_default_models() -> dict:
    """Return a dict of model name → unfitted sklearn estimator."""
    return {
        "Linear Regression": LinearRegression(),
        "Lasso":             Lasso(),
        "Ridge":             Ridge(),
        "Decision Tree":     DecisionTreeRegressor(random_state=42),
        "KNN":               KNeighborsRegressor(n_neighbors=3, weights="distance"),
    }


def train_all_models(models: dict, X_train: np.ndarray, y_train: pd.Series) -> dict:
    """Fit every model in the dict on the training data.

    Args:
        models: dict of name → estimator (from get_default_models or custom).
        X_train: Scaled training features.
        y_train: Training target values.

    Returns:
        The same dict with all estimators now fitted.
    """
    for name, model in models.items():
        model.fit(X_train, y_train)
    return models


def evaluate_models(
    models: dict, X_test: np.ndarray, y_test: pd.Series
) -> pd.DataFrame:
    """Compute RMSE, MAE, and R² for every model on the test set.

    Returns:
        DataFrame sorted by R² descending, one row per model.
    """
    rows = []
    for name, model in models.items():
        pred = model.predict(X_test)
        rows.append({
            "Model":    name,
            "RMSE (€)": int(np.sqrt(mean_squared_error(y_test, pred))),
            "MAE (€)":  int(mean_absolute_error(y_test, pred)),
            "R²":       round(r2_score(y_test, pred), 4),
        })
    return (
        pd.DataFrame(rows)
        .sort_values("R²", ascending=False)
        .reset_index(drop=True)
    )
