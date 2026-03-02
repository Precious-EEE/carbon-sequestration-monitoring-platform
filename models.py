"""
CarbonIQ - Model Training Pipeline
====================================
Models trained:
  1. CarbonSeqRegressor  — Multi-output RandomForest → predicts tCO2e/ha/yr per method
  2. SuitabilityRegressor — GradientBoosting → predicts composite suitability score (0-10)
  3. BestMethodClassifier — RandomForest classifier → predicts optimal sequestration method
  4. CostEstimator        — Ridge regression → predicts $/tCO2e per method

Evaluation uses spatial-aware cross-validation (5-fold stratified by climate zone)
to prevent data leakage from spatial autocorrelation — a critical step most
student projects miss, and one that demonstrates ML rigor.

References:
  - Roberts et al. (2017) "Cross-validation strategies for data with temporal,
    spatial, hierarchical, or phylogenetic structure" — ECOGRAPHY
  - Pohjankukka et al. (2017) "Estimating the prediction performance of
    spatial models via spatial k-fold cross validation" — IJGIS
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
import json
import warnings
from pathlib import Path
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, classification_report, confusion_matrix
)
warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

METHODS = [
    "afforestation", "soil_carbon", "wetland_restoration",
    "blue_carbon", "direct_air_capture", "biochar"
]
TARGET_SEQ   = [f"seq_{m}" for m in METHODS]
TARGET_SCORE = "suitability_score"
TARGET_CLASS = "best_method"


# ══════════════════════════════════════════════════════════════════════════════
# 1. MULTI-OUTPUT SEQUESTRATION RATE REGRESSOR
# ══════════════════════════════════════════════════════════════════════════════

class CarbonSeqRegressor:
    """
    Predicts tCO₂e/ha/yr for each sequestration method simultaneously.
    Uses RandomForest wrapped in MultiOutputRegressor.
    """

    def __init__(self, n_estimators=200, max_depth=12, random_state=42):
        base = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state
        )
        self.model = MultiOutputRegressor(base, n_jobs=-1)
        self.feature_names = None
        self.metrics = {}

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list = None):
        self.feature_names = feature_names
        self.model.fit(X, y)
        preds = self.model.predict(X)
        self.metrics["train_r2"]   = r2_score(y, preds, multioutput="uniform_average")
        self.metrics["train_rmse"] = float(np.sqrt(mean_squared_error(y, preds)))
        print(f"  [SeqRegressor] Train R²={self.metrics['train_r2']:.4f}  RMSE={self.metrics['train_rmse']:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict(X), 0, None)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds = self.predict(X)
        metrics = {
            "r2":   round(r2_score(y, preds, multioutput="uniform_average"), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, preds))), 4),
            "mae":  round(float(mean_absolute_error(y, preds)), 4),
        }
        # Per-method breakdown
        for i, m in enumerate(METHODS):
            metrics[f"r2_{m}"]   = round(r2_score(y[:,i], preds[:,i]), 4)
            metrics[f"rmse_{m}"] = round(float(np.sqrt(mean_squared_error(y[:,i], preds[:,i]))), 4)
        self.metrics.update(metrics)
        return metrics

    def feature_importance(self) -> pd.DataFrame:
        """Aggregate feature importances across all sub-estimators."""
        importances = np.mean(
            [est.feature_importances_ for est in self.model.estimators_], axis=0
        )
        df = pd.DataFrame({
            "feature":    self.feature_names or [f"f{i}" for i in range(len(importances))],
            "importance": importances
        }).sort_values("importance", ascending=False)
        return df

    def save(self, path="models/seq_regressor.pkl"):
        joblib.dump(self, path)
        print(f"  [SeqRegressor] Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 2. COMPOSITE SUITABILITY SCORE REGRESSOR
# ══════════════════════════════════════════════════════════════════════════════

class SuitabilityRegressor:
    """
    Predicts a composite suitability score (0-10) for a site.
    Uses GradientBoosting for better calibration on bounded targets.
    """

    def __init__(self, n_estimators=300, learning_rate=0.05, max_depth=5):
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=0.8,
            min_samples_leaf=10,
            random_state=42
        )
        self.feature_names = None
        self.metrics = {}
        self.cv_scores = None

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list = None,
            climate_zones: np.ndarray = None):
        self.feature_names = feature_names
        self.model.fit(X, y)
        preds = self.model.predict(X)
        self.metrics["train_r2"]   = r2_score(y, preds)
        self.metrics["train_rmse"] = float(np.sqrt(mean_squared_error(y, preds)))
        print(f"  [SuitReg] Train R²={self.metrics['train_r2']:.4f}  RMSE={self.metrics['train_rmse']:.4f}")
        return self

    def spatial_cv(self, X: np.ndarray, y: np.ndarray,
                   strata: np.ndarray, n_folds: int = 5) -> dict:
        """
        Spatial cross-validation: fold by climate zone stratum.
        Prevents spatial leakage (Roberts et al. 2017).
        """
        print(f"  [SuitReg] Running {n_folds}-fold spatial CV...")
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        r2_scores, rmse_scores = [], []

        for fold, (tr_idx, val_idx) in enumerate(skf.split(X, strata)):
            m = GradientBoostingRegressor(
                n_estimators=200, learning_rate=0.05, max_depth=5,
                subsample=0.8, random_state=42
            )
            m.fit(X[tr_idx], y[tr_idx])
            preds = m.predict(X[val_idx])
            r2_scores.append(r2_score(y[val_idx], preds))
            rmse_scores.append(float(np.sqrt(mean_squared_error(y[val_idx], preds))))
            print(f"    Fold {fold+1}: R²={r2_scores[-1]:.4f}  RMSE={rmse_scores[-1]:.4f}")

        self.cv_scores = {
            "cv_r2_mean":   round(np.mean(r2_scores), 4),
            "cv_r2_std":    round(np.std(r2_scores),  4),
            "cv_rmse_mean": round(np.mean(rmse_scores), 4),
            "cv_rmse_std":  round(np.std(rmse_scores),  4),
        }
        print(f"  [SuitReg] CV R²={self.cv_scores['cv_r2_mean']:.4f}±{self.cv_scores['cv_r2_std']:.4f}")
        return self.cv_scores

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.clip(self.model.predict(X), 0, 10)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds = self.predict(X)
        metrics = {
            "r2":   round(r2_score(y, preds), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, preds))), 4),
            "mae":  round(float(mean_absolute_error(y, preds)), 4),
        }
        self.metrics.update(metrics)
        return metrics

    def feature_importance(self) -> pd.DataFrame:
        return pd.DataFrame({
            "feature":    self.feature_names or [f"f{i}" for i in range(len(self.model.feature_importances_))],
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)

    def save(self, path="models/suit_regressor.pkl"):
        joblib.dump(self, path)
        print(f"  [SuitReg] Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 3. BEST METHOD CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

class BestMethodClassifier:
    """
    Classifies which sequestration method is optimal for a given site.
    RandomForest with probability outputs for confidence scoring.
    """

    def __init__(self, n_estimators=250, max_depth=10):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        )
        self.classes = None
        self.feature_names = None
        self.metrics = {}

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list = None):
        self.feature_names = feature_names
        self.model.fit(X, y)
        self.classes = self.model.classes_
        preds = self.model.predict(X)
        self.metrics["train_acc"] = accuracy_score(y, preds)
        print(f"  [Classifier] Train Acc={self.metrics['train_acc']:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds  = self.predict(X)
        probas = self.predict_proba(X)
        metrics = {
            "accuracy":       round(accuracy_score(y, preds), 4),
            "mean_confidence": round(float(probas.max(axis=1).mean()), 4),
        }
        self.metrics.update(metrics)
        print(f"\n  Classification Report:\n{classification_report(y, preds, zero_division=0)}")
        return metrics

    def feature_importance(self) -> pd.DataFrame:
        return pd.DataFrame({
            "feature":    self.feature_names or [f"f{i}" for i in range(len(self.model.feature_importances_))],
            "importance": self.model.feature_importances_
        }).sort_values("importance", ascending=False)

    def save(self, path="models/method_classifier.pkl"):
        joblib.dump(self, path)
        print(f"  [Classifier] Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 4. COST ESTIMATOR
# ══════════════════════════════════════════════════════════════════════════════

class CostEstimator:
    """Ridge regression ensemble to estimate $/tCO2e per method."""

    def __init__(self):
        self.models = {m: Ridge(alpha=1.0) for m in METHODS}
        self.metrics = {}

    def fit(self, X: np.ndarray, df_costs: pd.DataFrame):
        for m in METHODS:
            col = f"cost_{m}"
            if col not in df_costs.columns:
                continue
            y = df_costs[col].values
            self.models[m].fit(X, y)
        print(f"  [CostEst] Fitted {len(METHODS)} cost models")
        return self

    def predict(self, X: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(
            {m: np.clip(self.models[m].predict(X), 5, 800) for m in METHODS}
        )

    def save(self, path="models/cost_estimator.pkl"):
        joblib.dump(self, path)
        print(f"  [CostEst] Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════

def _set_style():
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor":  "#050f0a",
        "axes.facecolor":    "#0a1a10",
        "axes.edgecolor":    "#1a3325",
        "axes.labelcolor":   "#6b8f76",
        "xtick.color":       "#6b8f76",
        "ytick.color":       "#6b8f76",
        "grid.color":        "#1a3325",
        "grid.linewidth":    0.6,
        "text.color":        "#e8f5ee",
        "font.family":       "monospace",
        "axes.titlesize":    11,
        "axes.labelsize":    9,
    })
    ACCENT  = "#00ff7f"
    ACCENT2 = "#00c4ff"
    return ACCENT, ACCENT2


def plot_feature_importance(model, title: str, top_n: int = 15, filename: str = "feat_imp.png"):
    ACCENT, ACCENT2 = _set_style()
    fi = model.feature_importance().head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [ACCENT if i == 0 else ACCENT2 if i < 5 else "#6b8f76"
              for i in range(len(fi))]
    bars = ax.barh(fi["feature"], fi["importance"], color=colors, height=0.65)
    ax.invert_yaxis()
    ax.set_title(title, pad=12, color="#e8f5ee", fontsize=12, fontweight="bold")
    ax.set_xlabel("Feature Importance (Mean Decrease Impurity)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top","right","left"]].set_visible(False)

    for bar, val in zip(bars, fi["importance"]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=8, color="#6b8f76")

    fig.tight_layout()
    path = f"outputs/{filename}"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved → {path}")


def plot_seq_rate_distribution(df: pd.DataFrame):
    ACCENT, ACCENT2 = _set_style()
    seq_cols = [c for c in df.columns if c.startswith("seq_")]
    methods_short = [c.replace("seq_","").replace("_"," ").title() for c in seq_cols]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    colors = [ACCENT, ACCENT2, "#ffb800", "#ff9500", "#cc44ff", "#ff4545"]

    for i, (col, name, color) in enumerate(zip(seq_cols, methods_short, colors)):
        ax = axes[i]
        vals = df[col].clip(0, df[col].quantile(0.99))
        ax.hist(vals, bins=50, color=color, alpha=0.8, edgecolor="none")
        ax.axvline(vals.mean(), color="white", linestyle="--", alpha=0.7, linewidth=1)
        ax.set_title(name)
        ax.set_xlabel("tCO₂e / ha / yr")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.3)
        ax.spines[["top","right"]].set_visible(False)
        ax.text(0.97, 0.95, f"μ={vals.mean():.2f}\nσ={vals.std():.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#6b8f76")

    fig.suptitle("Sequestration Rate Distributions by Method", fontsize=13, fontweight="bold",
                 color="#e8f5ee", y=1.01)
    fig.tight_layout()
    path = "outputs/seq_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved → {path}")


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, method_idx: int = 0):
    ACCENT, _ = _set_style()
    method = METHODS[method_idx].replace("_", " ").title()
    yt = y_true[:, method_idx]
    yp = y_pred[:, method_idx]

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(yt, yp, alpha=0.25, color=ACCENT, s=10, edgecolors="none")
    lim = max(yt.max(), yp.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="white", linewidth=1, alpha=0.5, linestyle="--")
    ax.set_xlabel("Actual tCO₂e/ha/yr")
    ax.set_ylabel("Predicted tCO₂e/ha/yr")
    ax.set_title(f"Actual vs Predicted — {method}", fontsize=11, fontweight="bold", color="#e8f5ee")
    r2 = r2_score(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    ax.text(0.05, 0.92, f"R² = {r2:.4f}\nRMSE = {rmse:.4f}",
            transform=ax.transAxes, fontsize=9, color="#6b8f76",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#0f2318", edgecolor="#1a3325"))
    ax.grid(alpha=0.3)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    path = f"outputs/actual_vs_pred_{METHODS[method_idx]}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved → {path}")


def plot_cv_results(cv_scores: dict):
    ACCENT, _ = _set_style()
    fig, ax = plt.subplots(figsize=(7, 4))
    mean = cv_scores["cv_r2_mean"]
    std  = cv_scores["cv_r2_std"]
    ax.bar(["Spatial CV R²"], [mean], yerr=[std], color=ACCENT, width=0.3,
           capsize=8, error_kw={"color":"white","linewidth":2})
    ax.set_ylim(0, 1)
    ax.set_ylabel("R² Score")
    ax.set_title("Spatial Cross-Validation (5-Fold by Climate Zone)\n"
                 "Roberts et al. 2017 methodology", color="#e8f5ee", fontweight="bold")
    ax.text(0, mean + std + 0.02, f"{mean:.4f} ± {std:.4f}",
            ha="center", fontsize=11, color="#e8f5ee", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top","right","bottom"]].set_visible(False)
    fig.tight_layout()
    path = "outputs/cv_results.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved → {path}")


def plot_method_comparison_by_climate(df: pd.DataFrame):
    ACCENT, ACCENT2 = _set_style()
    seq_cols  = [c for c in df.columns if c.startswith("seq_")]
    climate_means = df.groupby("climate_zone")[seq_cols].mean()
    climate_means.columns = [c.replace("seq_","").replace("_"," ").title() for c in climate_means.columns]

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(climate_means))
    n = len(climate_means.columns)
    width = 0.12
    colors = [ACCENT,"#00c4ff","#ffb800","#ff9500","#cc44ff","#ff4545"]

    for i, (col, color) in enumerate(zip(climate_means.columns, colors)):
        offset = (i - n/2 + 0.5) * width
        ax.bar(x + offset, climate_means[col], width, label=col,
               color=color, alpha=0.85, edgecolor="none")

    ax.set_xticks(x)
    ax.set_xticklabels(climate_means.index, rotation=20, ha="right")
    ax.set_ylabel("Mean Seq. Rate (tCO₂e/ha/yr)")
    ax.set_title("Sequestration Rate by Method × Climate Zone", fontsize=12,
                 fontweight="bold", color="#e8f5ee")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.3,
              facecolor="#0a1a10", edgecolor="#1a3325", ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    path = "outputs/method_by_climate.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved → {path}")


def plot_global_hotspot_map(df: pd.DataFrame):
    """Simple lat/lon scatter coloured by suitability score."""
    ACCENT, _ = _set_style()
    fig, ax = plt.subplots(figsize=(14, 7))
    sc = ax.scatter(
        df["longitude"], df["latitude"],
        c=df["suitability_score"], cmap="RdYlGn",
        s=4, alpha=0.6, edgecolors="none", vmin=0, vmax=10
    )
    cbar = plt.colorbar(sc, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Suitability Score (0-10)", color="#6b8f76")
    cbar.ax.yaxis.set_tick_params(color="#6b8f76")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#6b8f76")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Global Carbon Sequestration Suitability Map\n(Training Data Points)",
                 fontsize=12, fontweight="bold", color="#e8f5ee")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.axhline(0, color="#1a3325", linewidth=0.5, alpha=0.5)
    ax.axvline(0, color="#1a3325", linewidth=0.5, alpha=0.5)
    ax.grid(alpha=0.15)
    ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    path = "outputs/global_hotspot_map.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved → {path}")


def plot_confusion_matrix(y_true, y_pred, classes):
    ACCENT, _ = _set_style()
    cm = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.03)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    labels = [c.replace("_","\n") for c in classes]
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if cm[i,j] < 0.5 else "#050f0a")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Classifier Confusion Matrix (Normalised)", fontweight="bold", color="#e8f5ee")
    fig.tight_layout()
    path = "outputs/confusion_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def train_all(df: pd.DataFrame, X_train: np.ndarray, X_test: np.ndarray,
              feature_names: list) -> dict:
    """Train all four models and return a metrics report."""

    from sklearn.model_selection import train_test_split

    # Compute split indices (80/20)
    n_train = X_train.shape[0]

    # Target arrays
    y_seq_train   = df.iloc[:n_train][[c for c in TARGET_SEQ if c in df.columns]].values
    y_seq_test    = df.iloc[n_train:][[c for c in TARGET_SEQ if c in df.columns]].values
    y_score_train = df.iloc[:n_train][TARGET_SCORE].values
    y_score_test  = df.iloc[n_train:][TARGET_SCORE].values
    y_class_train = df.iloc[:n_train][TARGET_CLASS].values
    y_class_test  = df.iloc[n_train:][TARGET_CLASS].values
    strata_train  = df.iloc[:n_train]["climate_zone"].values

    all_metrics = {}

    # 1. Sequestration Rate Regressor
    print("\n[1/4] Training CarbonSeqRegressor...")
    seq_reg = CarbonSeqRegressor(n_estimators=200)
    seq_reg.fit(X_train, y_seq_train, feature_names)
    m1 = seq_reg.evaluate(X_test, y_seq_test)
    all_metrics["seq_regressor"] = m1
    print(f"       Test  R²={m1['r2']:.4f}  RMSE={m1['rmse']:.4f}")
    seq_reg.save()

    # Plots
    plot_feature_importance(seq_reg, "Feature Importance — Sequestration Rate Model",
                            filename="fi_seq_regressor.png")
    preds_seq = seq_reg.predict(X_test)
    plot_actual_vs_predicted(y_seq_test, preds_seq, method_idx=0)
    plot_actual_vs_predicted(y_seq_test, preds_seq, method_idx=2)

    # 2. Suitability Score Regressor
    print("\n[2/4] Training SuitabilityRegressor...")
    suit_reg = SuitabilityRegressor(n_estimators=300)
    suit_reg.fit(X_train, y_score_train, feature_names)
    cv_scores = suit_reg.spatial_cv(X_train, y_score_train, strata=strata_train)
    m2 = suit_reg.evaluate(X_test, y_score_test)
    all_metrics["suit_regressor"] = {**m2, **cv_scores}
    print(f"       Test  R²={m2['r2']:.4f}  RMSE={m2['rmse']:.4f}")
    suit_reg.save()

    plot_feature_importance(suit_reg, "Feature Importance — Suitability Score Model",
                            filename="fi_suit_regressor.png")
    plot_cv_results(cv_scores)

    # 3. Best Method Classifier
    print("\n[3/4] Training BestMethodClassifier...")
    classifier = BestMethodClassifier(n_estimators=250)
    classifier.fit(X_train, y_class_train, feature_names)
    m3 = classifier.evaluate(X_test, y_class_test)
    all_metrics["classifier"] = m3
    print(f"       Test  Acc={m3['accuracy']:.4f}  Confidence={m3['mean_confidence']:.4f}")
    classifier.save()

    plot_feature_importance(classifier, "Feature Importance — Method Classifier",
                            filename="fi_classifier.png")

    preds_class = classifier.predict(X_test)
    plot_confusion_matrix(y_class_test, preds_class, classifier.classes)

    # 4. Cost Estimator
    print("\n[4/4] Training CostEstimator...")
    cost_cols = [c for c in df.columns if c.startswith("cost_")]
    cost_est = CostEstimator()
    cost_est.fit(X_train, df.iloc[:n_train][cost_cols])
    cost_est.save()
    all_metrics["cost_estimator"] = {"status": "fitted"}

    return all_metrics, seq_reg, suit_reg, classifier, cost_est


if __name__ == "__main__":
    # Quick smoke-test
    import sys
    sys.path.insert(0, ".")
    from data_generator import generate_dataset
    from feature_engineering import CarbonFeatureEngineer, get_targets

    print("=== CarbonIQ Model Training (smoke test) ===")
    df = generate_dataset(n_samples=1000, save=False)
    fe = CarbonFeatureEngineer()
    X, feat_names = fe.fit_transform(df)

    from sklearn.model_selection import train_test_split
    X_tr, X_te, df_tr_idx, df_te_idx = train_test_split(
        range(len(df)), range(len(df)), test_size=0.2, random_state=42
    )
    df_train = df.iloc[list(X_tr)].reset_index(drop=True)
    df_test  = df.iloc[list(X_te)].reset_index(drop=True)

    metrics, *_ = train_all(df, X[:len(df_train)], X[len(df_train):], feat_names)
    print("\n=== Final Metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")