#!/usr/bin/env python3

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib
import sqlite3
from typing import Optional, Sequence

from rich.console import Console
from rich.table import Table
from rich import box

console = Console()

def print_banner(message: str, emoji: str = "🔷"):
    console.print()
    console.print(f"{emoji}  [bold cyan]{message}[/bold cyan]")


def show_table(df: pd.DataFrame, title: str = "", max_rows: int = 10):
    """
    Display dataframe as a rich Table. Shows up to max_rows rows.
    """
    df_to_show = df.head(max_rows).copy()
    table = Table(title=title, show_header=True, header_style="bold white on dark_blue", box=box.SIMPLE_HEAVY)

    # Add columns
    for col in df_to_show.columns:
        table.add_column(str(col))

    # Add rows
    for _, row in df_to_show.iterrows():
        # convert values to string for stable printing (preserve NaN as empty string or 'nan')
        row_vals = []
        for v in row.values:
            # keep nicer formatting for floats
            if pd.isna(v):
                row_vals.append("NaN")
            else:
                row_vals.append(str(v))
        table.add_row(*row_vals)

    console.print(table)


def generate_sample(path: Path = Path("data/sample_data.csv"), n: int = 500) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(0)
    df = pd.DataFrame({
        "A": rng.normal(10, 2, n),
        "B": rng.normal(5, 1, n),
        "color": rng.choice(["red", "blue", "green", None], size=n, p=[0.3, 0.3, 0.3, 0.1]),
        "size": rng.choice(["S", "M", "L", None], size=n, p=[0.3, 0.3, 0.3, 0.1]),
    })
    mask = rng.rand(n) < 0.05
    df.loc[mask, "A"] = np.nan
    df["target"] = (df["A"].fillna(df["A"].mean()) + rng.normal(scale=1, size=n) > 10).astype(int)
    df.to_csv(path, index=False)
    return path


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    s = path.suffix.lower()
    if s in [".csv", ".txt"]:
        return pd.read_csv(path)
    if s in [".parquet"]:
        return pd.read_parquet(path)
    if s in [".xlsx", ".xls"]:
        return pd.read_excel(path)
    return pd.read_csv(path)


def detect_column_types(df: pd.DataFrame,
                        target: Optional[str] = None,
                        override_numeric: Optional[Sequence[str]] = None,
                        override_categorical: Optional[Sequence[str]] = None):
    """
    Return (numeric_cols, categorical_cols), excluding the target column if provided.
    """
    cols = df.columns.tolist()
    if target and target in cols:
        cols.remove(target)

    numeric = [c for c in df.select_dtypes(include=[np.number]).columns.tolist() if c != target]
    categorical = [c for c in cols if c not in numeric]

    if override_numeric:
        for c in override_numeric:
            if c in df.columns and c not in numeric and c != target:
                numeric.append(c)
                if c in categorical:
                    categorical.remove(c)

    if override_categorical:
        for c in override_categorical:
            if c in df.columns and c not in categorical and c != target:
                categorical.append(c)
                if c in numeric:
                    numeric.remove(c)

    return sorted(numeric), sorted(categorical)


def add_custom_features(df: pd.DataFrame) -> pd.DataFrame:
    # Example feature: safe ratio A/B
    if {"A", "B"}.issubset(df.columns):
        df["A_over_B"] = df["A"] / df["B"].replace({0: np.nan})
    return df


def build_preprocessor(numeric_features, categorical_features,
                       numeric_impute_strategy='median',
                       categorical_impute_strategy='most_frequent',
                       scale_numeric=True) -> ColumnTransformer:
    transformers = []

    if numeric_features:
        num_steps = [("imputer", SimpleImputer(strategy=numeric_impute_strategy))]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        num_pipeline = Pipeline(num_steps)
        transformers.append(("num", num_pipeline, numeric_features))

    if categorical_features:
        try:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy=categorical_impute_strategy, fill_value="__MISSING__")),
            ("ohe", ohe)
        ])
        transformers.append(("cat", cat_pipeline, categorical_features))

    if not transformers:
        return ColumnTransformer([], remainder='drop')

    preprocessor = ColumnTransformer(transformers, remainder='drop')
    return preprocessor


def save_processed_data(df: pd.DataFrame, out_dir: Path, basename='processed') -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{basename}.csv"
    df.to_csv(csv_path, index=False)
    try:
        pq_path = out_dir / f"{basename}.parquet"
        df.to_parquet(pq_path, index=False)
    except Exception:
        pass
    return str(csv_path)


def write_sqlite(df: pd.DataFrame, out_dir: Path, db_name='etl_output.db', table_name='processed_data') -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / db_name
    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists='replace', index=False)
    conn.close()
    return str(db_path)


def run_etl(input_path: Optional[str], out_dir: Path, target_col: Optional[str] = None,
            test_size: float = 0.2, save_sql: bool = False):
    # load or generate sample
    if input_path is None:
        input_path = str(generate_sample(Path("data/sample_data.csv")))
        console.print(f"Generated sample dataset at: {input_path}")

    # -------------------------
    # LOAD
    # -------------------------
    df = load_data(Path(input_path))
    print_banner("Data Loaded Successfully!", "✅")
    show_table(df, title="Raw Input Preview")

    # -------------------------
    # CLEAN
    # -------------------------
    console.print("\n🧹 [bold]Cleaning data...[/bold]")
    df = df.drop_duplicates().reset_index(drop=True)

    # strip whitespace for string/object columns and aggressively convert pandas string dtype -> object
    for c in df.select_dtypes(include=['object', 'string']).columns:
        s = df[c].astype("string").str.strip()
        df[c] = s.where(s.notna(), np.nan).astype(object)

    # Final safety: replace any remaining pd.NA anywhere in the frame with np.nan
    df = df.replace({pd.NA: np.nan})

    # Debug checks
    console.print("\n📋 [bold]Dtype summary (first 10):[/bold]")
    console.print(df.dtypes.head(10).to_string())

    # detect pd.NA presence in dataframe (if any)
    has_pd_na = df.isin([pd.NA]).any().any()
    console.print(f"\n❓ Any pd.NA left in DataFrame? [bold]{has_pd_na}[/bold]")

    console.print("\n📉 [bold]Missing value counts (top 10):[/bold]")
    console.print(df.isnull().sum().sort_values(ascending=False).head(10).to_string())

    show_table(df, title="After Cleaning (Preview)")

    # -------------------------
    # FEATURE ENGINEERING
    # -------------------------
    console.print("\n🔧 [bold]Adding custom features...[/bold]")
    df = add_custom_features(df)
    show_table(df, title="After Feature Engineering (Preview)")

    # detect columns
    numeric_cols, categorical_cols = detect_column_types(df, target=target_col)
    console.print(f"\n🔎 [bold]Detected numeric columns:[/bold] {numeric_cols}")
    console.print(f"🔎 [bold]Detected categorical columns:[/bold] {categorical_cols}")

    # -------------------------
    # SPLIT X/y
    # -------------------------
    if target_col and target_col in df.columns:
        y = df[target_col].reset_index(drop=True)
        X = df.drop(columns=[target_col])
    else:
        y = None
        X = df.copy()

    # ensure we only include available columns
    available = set(X.columns)
    numeric_cols = [c for c in numeric_cols if c in available]
    categorical_cols = [c for c in categorical_cols if c in available]

    # -------------------------
    # SHOW BEFORE SCALING
    # -------------------------
    if numeric_cols:
        console.print("\n📊 [bold yellow]BEFORE SCALING:[/bold yellow]")
        # show numeric columns from X (untransformed)
        num_before = X[numeric_cols].reset_index(drop=True)
        show_table(num_before, title="Numeric Columns - Before Scaling")

    # -------------------------
    # BUILD & FIT PREPROCESSOR
    # -------------------------
    console.print("\n⚙️ [bold]Building and fitting preprocessor...[/bold]")
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    X_trans = preprocessor.fit_transform(X) if hasattr(preprocessor, "fit_transform") else X.values

    # -------------------------
    # SHOW AFTER SCALING (if scaler exists)
    # -------------------------
    try:
        if numeric_cols and hasattr(preprocessor, "named_transformers_") and 'num' in preprocessor.named_transformers_:
            num_transformer = preprocessor.named_transformers_['num']
            # After imputer and scaler (if scaler exists)
            if hasattr(num_transformer.named_steps.get('scaler', None), 'transform'):
                scaler = num_transformer.named_steps.get('scaler')
                num_pipeline = Pipeline([
                    ("imputer", num_transformer.named_steps.get('imputer'))
                ])
                # get imputed values first
                imputed_vals = num_pipeline.fit_transform(X[numeric_cols])
                # if scaler present, apply it
                scaled_vals = scaler.transform(imputed_vals) if scaler is not None else imputed_vals
                # Put into DataFrame for display
                df_scaled = pd.DataFrame(scaled_vals, columns=numeric_cols)
                console.print("\n📈 [bold magenta]AFTER SCALING (numeric columns):[/bold magenta]")
                show_table(df_scaled, title="Numeric Columns - After Scaling")
            else:
                console.print("\n📈 [bold magenta]No scaler found in numeric pipeline; skipping 'after scaling' display.[/bold magenta]")
    except Exception as e:
        console.print(f"[red]Warning while trying to display scaled values:[/red] {e}")

    # -------------------------
    # Construct feature names
    # -------------------------
    feature_names = []
    try:
        if numeric_cols:
            feature_names.extend(numeric_cols)

        if categorical_cols:
            named_transformers = getattr(preprocessor, "named_transformers_", {})
            if 'cat' in named_transformers and named_transformers['cat'] is not None:
                ohe = named_transformers['cat'].named_steps.get('ohe')
                if ohe is not None:
                    if hasattr(ohe, 'get_feature_names_out'):
                        cat_names = ohe.get_feature_names_out(categorical_cols).tolist()
                    else:
                        cat_names = []
                        for i, feat in enumerate(categorical_cols):
                            cats = ohe.categories_[i]
                            cat_names.extend([f"{feat}__{c}" for c in cats])
                    feature_names.extend(cat_names)
    except Exception:
        feature_names = [f"f_{i}" for i in range(X_trans.shape[1] if hasattr(X_trans, 'shape') else X.shape[1])]

    # -------------------------
    # Build processed DataFrame
    # -------------------------
    if hasattr(X_trans, "shape") and len(X_trans.shape) == 2 and X_trans.shape[1] > 0:
        processed_df = pd.DataFrame(X_trans, columns=feature_names)
    else:
        processed_df = pd.DataFrame(index=range(len(X)))

    if y is not None:
        processed_df[target_col] = y

    console.print("\n📦 [bold green]Processed shape:[/bold green] " + str(processed_df.shape))
    show_table(processed_df, title="Processed Data (Preview)")

  
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_csv = save_processed_data(processed_df, out_dir)
    console.print(f"\n💾 [bold]Saved processed CSV to:[/bold] {saved_csv}")

    if save_sql:
        db_path = write_sqlite(processed_df, out_dir)
        console.print(f"\n🗄️  [bold]Saved to SQLite:[/bold] {db_path}")

    joblib.dump(preprocessor, out_dir / "preprocessor.joblib")
    console.print(f"\n🔁 [bold]Saved preprocessor to:[/bold] {out_dir / 'preprocessor.joblib'}")

    console.print("\n🎉 [bold green]Pipeline executed successfully![/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default=None,
                        help="Path to input file (csv/parquet/xlsx). If omitted, a sample is generated.")
    parser.add_argument("--out_dir", type=str, default="output", help="Directory to save processed files.")
    parser.add_argument("--target", type=str, default="target", help="Target column name (optional).")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split size (not used in this simple script).")
    parser.add_argument("--save_sql", action="store_true", help="Also write processed data to sqlite DB.")
    args = parser.parse_args()

    run_etl(args.input, Path(args.out_dir), target_col=args.target, test_size=args.test_size, save_sql=args.save_sql)
