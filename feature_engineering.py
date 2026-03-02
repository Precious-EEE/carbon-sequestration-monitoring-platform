"""
CarbonIQ - Feature Engineering Pipeline
========================================
Handles:
  - Categorical encoding (One-Hot + Label)
  - Numerical normalization
  - Spatial feature creation
  - Interaction terms derived from domain knowledge
  - Missing value imputation
  - Outlier capping (IQR-based)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")


# ── Constants ─────────────────────────────────────────────────────────────────
CATEGORICAL_COLS = ["climate_zone", "land_cover", "geology"]
DROP_COLS        = ["site_id", "best_method"]   # targets, not features
TARGET_MULTI     = [
    "seq_afforestation", "seq_soil_carbon", "seq_wetland_restoration",
    "seq_blue_carbon", "seq_direct_air_capture", "seq_biochar"
]
TARGET_SCORE     = "suitability_score"
TARGET_CLASS     = "best_method"

FEATURE_COLS = [
    "latitude", "longitude",
    "rainfall_mm", "soc_pct", "temp_c",
    "ndvi", "albedo", "biomass_tha",
    "restoration_potential", "geology_score",
    "seasonality", "frost_days",
    "dist_coast_km", "slope_deg", "pop_density",
]


class CarbonFeatureEngineer:
    """
    Full preprocessing pipeline for carbon sequestration ML.

    Usage:
        fe = CarbonFeatureEngineer()
        X_train, y = fe.fit_transform(df_train)
        X_test     = fe.transform(df_test)
        fe.save("models/feature_engineer.pkl")
    """

    def __init__(self):
        self.scaler      = StandardScaler()
        self.imputer     = SimpleImputer(strategy="median")
        self.label_encoders = {}
        self.feature_names_out = []
        self.fitted = False

    # ── Outlier capping ────────────────────────────────────────────────────────
    def _cap_outliers(self, df: pd.DataFrame, cols: list, factor: float = 3.0) -> pd.DataFrame:
        df = df.copy()
        for c in cols:
            if c not in df.columns:
                continue
            q1, q3 = df[c].quantile(0.01), df[c].quantile(0.99)
            iqr = q3 - q1
            df[c] = df[c].clip(lower=q1 - factor * iqr, upper=q3 + factor * iqr)
        return df

    # ── Interaction features (domain-knowledge) ────────────────────────────────
    def _add_interactions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # Rainfall × SOC: soil carbon uptake driver
        df["rainfall_x_soc"]   = df["rainfall_mm"] * df["soc_pct"] / 1000

        # NDVI × restoration potential: vegetation recovery signal
        df["ndvi_x_restpot"]   = df["ndvi"] * df["restoration_potential"]

        # Temperature stress index: penalise extremes
        df["temp_stress"]      = (df["temp_c"] - 15).abs() / 30

        # Coastal proximity × NDVI: blue carbon proxy
        df["coastal_ndvi"]     = df["ndvi"] / (df["dist_coast_km"] / 100 + 1)

        # Aridity index proxy (Thornthwaite): rainfall / (temp+10)
        df["aridity_index"]    = df["rainfall_mm"] / (df["temp_c"].clip(-5) + 10 + 1e-6)

        # Biomass gap: difference from theoretical maximum (used in afforestation)
        df["biomass_gap"]      = np.clip(200 - df["biomass_tha"], 0, 200)

        # Frost risk for tree planting
        df["frost_risk"]       = np.log1p(df["frost_days"]) / 6

        # Slope penalty (erosion risk)
        df["slope_penalty"]    = 1 / (1 + np.exp(df["slope_deg"] - 15))

        # Population pressure (human impact index)
        df["human_pressure"]   = np.log1p(df["pop_density"]) / 10

        return df

    # ── Categorical encoding ───────────────────────────────────────────────────
    def _encode_categoricals(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        df = df.copy()
        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le:
                    # Handle unseen labels gracefully
                    df[f"{col}_enc"] = df[col].astype(str).map(
                        lambda x, le=le: le.transform([x])[0] if x in le.classes_ else -1
                    )
        df = df.drop(columns=[c for c in CATEGORICAL_COLS if c in df.columns])
        return df

    # ── Main fit-transform ─────────────────────────────────────────────────────
    def fit_transform(self, df: pd.DataFrame):
        """Fit on training data, return (X_array, feature_names)."""
        df = df.copy()

        # Cap outliers on numerical cols
        num_cols = [c for c in FEATURE_COLS if c in df.columns]
        df = self._cap_outliers(df, num_cols)

        # Add interaction features
        df = self._add_interactions(df)

        # Encode categoricals
        df = self._encode_categoricals(df, fit=True)

        # Select all engineered features
        base = [c for c in FEATURE_COLS if c in df.columns]
        interaction = [
            "rainfall_x_soc","ndvi_x_restpot","temp_stress","coastal_ndvi",
            "aridity_index","biomass_gap","frost_risk","slope_penalty","human_pressure"
        ]
        encoded = [f"{c}_enc" for c in CATEGORICAL_COLS]
        all_feats = base + interaction + [e for e in encoded if e in df.columns]

        # Remove any accidental duplicates
        all_feats = list(dict.fromkeys(all_feats))
        self.feature_names_out = all_feats

        X = df[all_feats].values
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)
        self.fitted = True

        print(f"[FeatureEng] {len(all_feats)} features constructed")
        return X, all_feats

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform new data using fitted parameters."""
        assert self.fitted, "Call fit_transform first"
        df = df.copy()

        num_cols = [c for c in FEATURE_COLS if c in df.columns]
        df = self._cap_outliers(df, num_cols)
        df = self._add_interactions(df)
        df = self._encode_categoricals(df, fit=False)

        # Fill any missing engineered columns
        for c in self.feature_names_out:
            if c not in df.columns:
                df[c] = 0

        X = df[self.feature_names_out].values
        X = self.imputer.transform(X)
        X = self.scaler.transform(X)
        return X

    def save(self, path: str):
        joblib.dump(self, path)
        print(f"[FeatureEng] Saved → {path}")

    @staticmethod
    def load(path: str) -> "CarbonFeatureEngineer":
        return joblib.load(path)


# ── Target extraction helpers ─────────────────────────────────────────────────

def get_targets(df: pd.DataFrame):
    """Extract all target arrays from a dataset."""
    y_seq    = df[[c for c in TARGET_MULTI if c in df.columns]].values
    y_score  = df[TARGET_SCORE].values if TARGET_SCORE in df.columns else None
    y_class  = df[TARGET_CLASS].values if TARGET_CLASS in df.columns else None
    return y_seq, y_score, y_class


def get_cost_columns(df: pd.DataFrame) -> pd.DataFrame:
    cost_cols = [c for c in df.columns if c.startswith("cost_")]
    return df[cost_cols]


def get_bio_columns(df: pd.DataFrame) -> pd.DataFrame:
    bio_cols = [c for c in df.columns if c.startswith("bio_")]
    return df[bio_cols]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data_generator import generate_dataset

    df = generate_dataset(n_samples=500, save=False)
    fe = CarbonFeatureEngineer()
    X, feat_names = fe.fit_transform(df)
    y_seq, y_score, y_class = get_targets(df)

    print(f"\nX shape: {X.shape}")
    print(f"y_seq shape: {y_seq.shape}")
    print(f"y_score shape: {y_score.shape}")
    print(f"y_class distribution: {pd.Series(y_class).value_counts().to_dict()}")
    print(f"\nFeature names ({len(feat_names)}):")
    for i, f in enumerate(feat_names):
        print(f"  {i+1:2d}. {f}")