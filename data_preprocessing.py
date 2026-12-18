"""Data preprocessing pipeline for the Heart Disease Prediction dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

TARGET_COLUMN = "HeartDisease"
NUMERIC_FEATURES = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
BINARY_FEATURES = ["FastingBS"]
# Binary and genuinely ordered categories: a single integer column is correct.
# ST_Slope is clinically ordered (Up -> Flat -> Down = increasing concern).
ORDINAL_MAPPINGS: dict[str, dict[str, int]] = {
    "Sex": {"M": 0, "F": 1},
    "ExerciseAngina": {"N": 0, "Y": 1},
    "ST_Slope": {"Up": 0, "Flat": 1, "Down": 2},
}
# Nominal categories with no natural order: one-hot encoded so distance-based
# models (SVM, KNN) and linear models do not learn a fake ranking.
NOMINAL_CATEGORIES: dict[str, list[str]] = {
    "ChestPainType": ["ATA", "NAP", "ASY", "TA"],
    "RestingECG": ["Normal", "ST", "LVH"],
}
ORDINAL_FEATURES = list(ORDINAL_MAPPINGS.keys())
NOMINAL_FEATURES = list(NOMINAL_CATEGORIES.keys())
CATEGORICAL_FEATURES = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
ZERO_AS_MISSING_COLUMNS = ["RestingBP", "Cholesterol"]


def load_data(filepath: str | Path = "heart.csv") -> pd.DataFrame:
    """Load the heart disease CSV dataset from disk."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path.resolve()}")
    return pd.read_csv(path)


def inspect_dataset(
    df: pd.DataFrame,
    title: str = "Dataset",
    sample_size: int = 5,
    random_state: int = 42,
) -> None:
    """Print info, random samples, summary stats, null counts, and duplicate count."""
    print(f"\n================ {title} ================")
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print("\n--- info() ---")
        df.info()

        n = min(sample_size, len(df))
        print(f"\n--- sample({n}) ---")
        print(df.sample(n=n, random_state=random_state))

        print("\n--- describe() ---")
        print(df.describe())

        print("\n--- isnull().sum() ---")
        print(df.isnull().sum())

        print("\n--- duplicated().sum() ---")
        print(df.duplicated().sum())


def replace_invalid_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physiologically invalid 0 values in RestingBP and Cholesterol with NaN."""
    cleaned = df.copy()
    for col in ZERO_AS_MISSING_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(0, np.nan)
    return cleaned


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates and mark physiologically invalid zeros as NaN."""
    return replace_invalid_zeros(df.drop_duplicates())


def build_preprocessor(n_neighbors: int = 5) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric, binary, and categorical features."""
    # Scale before KNNImputer so all numeric features contribute equally to neighbor distance.
    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=n_neighbors)),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    ordered_categories = [
        [label for label, _ in sorted(mapping.items(), key=lambda item: item[1])]
        for mapping in ORDINAL_MAPPINGS.values()
    ]
    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=ordered_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=int,
                ),
            ),
        ]
    )
    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=list(NOMINAL_CATEGORIES.values()),
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=int,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("bin", binary_pipeline, BINARY_FEATURES),
            ("ord", ordinal_pipeline, ORDINAL_FEATURES),
            ("nom", nominal_pipeline, NOMINAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def preprocess_data(
    filepath: str | Path = "heart.csv",
    test_size: float = 0.2,
    random_state: int = 42,
    output_dir: str | Path | None = None,
    n_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer]:
    """Load, clean, split, and preprocess the heart disease dataset without leakage."""
    raw_df = load_data(filepath)
    cleaned_df = clean_data(raw_df)

    if TARGET_COLUMN not in cleaned_df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    X = cleaned_df.drop(columns=[TARGET_COLUMN])
    y = cleaned_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor(n_neighbors=n_neighbors)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        train_df = X_train_processed.copy()
        train_df[TARGET_COLUMN] = y_train
        test_df = X_test_processed.copy()
        test_df[TARGET_COLUMN] = y_test

        train_df.to_csv(out_path / "train_processed.csv", index=False)
        test_df.to_csv(out_path / "test_processed.csv", index=False)
        joblib.dump(preprocessor, out_path / "preprocessor.joblib")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for running preprocessing standalone."""
    parser = argparse.ArgumentParser(
        description="Preprocess the Heart Disease Prediction dataset."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="heart.csv",
        help="Path to the raw CSV dataset (default: heart.csv).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of samples to allocate to the test split (default: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible train/test splitting (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional directory to save train_processed.csv, test_processed.csv, and preprocessor.joblib.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the preprocessing pipeline and print dataset inspection summaries."""
    args = parse_args()
    raw_df = load_data(args.input)
    inspect_dataset(raw_df, title="Raw Dataset", random_state=args.random_state)

    X_train, X_test, y_train, y_test, _ = preprocess_data(
        filepath=args.input,
        test_size=args.test_size,
        random_state=args.random_state,
        output_dir=args.output_dir,
    )
    inspect_dataset(
        X_train, title="Preprocessed Train Features", random_state=args.random_state
    )

    print(f"\nTrain features shape: {X_train.shape}")
    print(f"Test features shape:  {X_test.shape}")
    print(f"Train target balance: {y_train.mean():.4f}")
    print(f"Test target balance:  {y_test.mean():.4f}")
    print(f"Missing values (train/test): {X_train.isna().sum().sum()} / {X_test.isna().sum().sum()}")
    print(f"Processed columns ({len(X_train.columns)}): {list(X_train.columns)}")
    if args.output_dir is not None:
        print(f"Saved processed artifacts to: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
