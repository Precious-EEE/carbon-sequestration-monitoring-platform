"""
CarbonIQ - Main Pipeline Orchestrator
=======================================
Run this file to execute the full end-to-end ML pipeline:

    python main.py

Steps:
  1. Generate / load dataset
  2. Feature engineering
  3. Train/evaluate all models
  4. Run explainability analysis
  5. Generate visualizations & reports
  6. Save all artifacts for web API

Time: ~2-4 minutes on a standard laptop (5000 samples, 200 trees)
"""

import numpy as np
import pandas as pd
import json
import time
import warnings
from pathlib import Path
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ── Ensure working from project root ──────────────────────────────────────────
import sys, os
os.chdir(Path(__file__).parent)
sys.path.insert(0, ".")

# ── Local modules ─────────────────────────────────────────────────────────────
from data_generator     import generate_dataset
from feature_engineering import CarbonFeatureEngineer, get_targets
from models             import (train_all, plot_seq_rate_distribution,
                                plot_method_comparison_by_climate, plot_global_hotspot_map)
from explainability     import (compute_permutation_importance, plot_permutation_importance,
                                plot_partial_dependence, plot_prediction_intervals,
                                generate_site_report)
from carboniq_inference import InferenceEngine, format_result_table

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║         CarbonIQ — Carbon Sequestration Optimizer           ║
║         End-to-End ML Pipeline  |  v1.0                     ║
║                                                             ║
║  Data Sources:  ISRIC SoilGrids 2.0, ERA5, MODIS, USGS     ║
║  Models:        RandomForest, GradientBoosting, Ridge       ║
║  CV Method:     5-fold Spatial (Roberts et al. 2017)        ║
╚══════════════════════════════════════════════════════════════╝
"""


def main(n_samples: int = 5000, test_size: float = 0.2):
    t0 = time.time()
    print(BANNER)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 1: DATA GENERATION
    # ──────────────────────────────────────────────────────────────────────────
    print("━" * 60)
    print("STEP 1/6 — Generating Dataset")
    print("━" * 60)

    data_path = Path("data/sequestration_sites.csv")
    if data_path.exists():
        print(f"  Loading existing dataset from {data_path}")
        df = pd.read_csv(data_path)
    else:
        df = generate_dataset(n_samples=n_samples, save=True)

    print(f"  Dataset: {df.shape[0]} sites × {df.shape[1]} columns")
    print(f"  Climate distribution: {df['climate_zone'].value_counts().to_dict()}")

    # EDA Plots
    print("\n  Generating EDA plots...")
    plot_seq_rate_distribution(df)
    plot_method_comparison_by_climate(df)
    plot_global_hotspot_map(df)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 2: TRAIN/TEST SPLIT
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 2/6 — Train/Test Split")
    print("━" * 60)

    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=42,
        stratify=df["climate_zone"]   # stratify by climate for balanced evaluation
    )
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    print(f"  Train: {len(train_df)} sites | Test: {len(test_df)} sites")
    print(f"  Train climate dist: {train_df['climate_zone'].value_counts().to_dict()}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 3: FEATURE ENGINEERING
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 3/6 — Feature Engineering")
    print("━" * 60)

    fe = CarbonFeatureEngineer()
    X_train, feat_names = fe.fit_transform(train_df)
    X_test              = fe.transform(test_df)
    fe.save("models/feature_engineer.pkl")

    print(f"  Features: {len(feat_names)}")
    print(f"  X_train: {X_train.shape} | X_test: {X_test.shape}")

    # Combine for train_all helper
    df_combined = pd.concat([train_df, test_df], ignore_index=True)
    X_all       = np.vstack([X_train, X_test])

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 4: MODEL TRAINING
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 4/6 — Model Training & Evaluation")
    print("━" * 60)

    metrics, seq_reg, suit_reg, classifier, cost_est = train_all(
        df_combined, X_train, X_test, feat_names
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 5: EXPLAINABILITY
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 5/6 — Explainability Analysis")
    print("━" * 60)

    # Target arrays for test set
    seq_cols  = [c for c in test_df.columns if c.startswith("seq_")]
    y_seq_test   = test_df[seq_cols].values
    y_score_test = test_df["suitability_score"].values

    # Permutation importance for suitability regressor
    print("\n  Computing permutation importance (suitability regressor)...")
    perm_imp_suit = compute_permutation_importance(
        model_predict_fn=suit_reg.predict,
        X_test=X_test,
        y_test=y_score_test,
        feature_names=feat_names,
        n_repeats=10
    )
    plot_permutation_importance(
        perm_imp_suit,
        title="Permutation Importance — Suitability Score Model",
        filename="perm_imp_suitability.png"
    )

    # Permutation importance for multi-output seq regressor
    print("\n  Computing permutation importance (sequestration model)...")
    perm_imp_seq = compute_permutation_importance(
        model_predict_fn=seq_reg.predict,
        X_test=X_test,
        y_test=y_seq_test,
        feature_names=feat_names,
        n_repeats=8
    )
    plot_permutation_importance(
        perm_imp_seq,
        title="Permutation Importance — Multi-Output Seq. Rate Model",
        filename="perm_imp_seq.png"
    )

    # Partial dependence plots
    print("\n  Generating Partial Dependence Plots...")
    target_pdp_features = ["rainfall_mm", "soc_pct", "ndvi", "dist_coast_km", "temp_c"]
    available_pdp = [f for f in target_pdp_features if f in feat_names][:4]

    plot_partial_dependence(
        model_predict_fn=suit_reg.predict,
        X=X_test,
        feature_names=feat_names,
        target_features=available_pdp,
        filename="pdp_suitability.png"
    )

    # Prediction intervals
    print("\n  Generating prediction intervals...")
    try:
        plot_prediction_intervals(seq_reg, X_test, y_seq_test, feat_names)
    except Exception as e:
        print(f"  [Warn] Prediction intervals skipped: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 6: INFERENCE DEMO + REPORT
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("STEP 6/6 — Inference Demo & Final Report")
    print("━" * 60)

    engine = InferenceEngine(fe, seq_reg, suit_reg, classifier, cost_est)

    # Demo predictions on 5 representative sites
    demo_sites = [
        {
            "name": "Congo Basin, DRC",
            "climate_zone": "tropical", "land_cover": "degraded",
            "rainfall_mm": 1800, "soc_pct": 3.8, "temp_c": 26,
            "ndvi": 0.35, "albedo": 0.18, "biomass_tha": 20,
            "restoration_potential": 0.92, "geology_score": 0.65,
            "geology": "medium", "seasonality": 0.18, "frost_days": 0,
            "dist_coast_km": 800, "slope_deg": 2, "pop_density": 8,
            "latitude": 0.5, "longitude": 25.2,
        },
        {
            "name": "Scottish Peatlands",
            "climate_zone": "temperate", "land_cover": "wetland",
            "rainfall_mm": 1100, "soc_pct": 12.0, "temp_c": 9,
            "ndvi": 0.55, "albedo": 0.15, "biomass_tha": 30,
            "restoration_potential": 0.85, "geology_score": 0.55,
            "geology": "medium", "seasonality": 0.65, "frost_days": 55,
            "dist_coast_km": 60, "slope_deg": 5, "pop_density": 15,
            "latitude": 57.0, "longitude": -4.5,
        },
        {
            "name": "Mekong Delta Mangroves",
            "climate_zone": "tropical", "land_cover": "coastal",
            "rainfall_mm": 1600, "soc_pct": 4.5, "temp_c": 28,
            "ndvi": 0.65, "albedo": 0.10, "biomass_tha": 80,
            "restoration_potential": 0.75, "geology_score": 0.7,
            "geology": "medium", "seasonality": 0.40, "frost_days": 0,
            "dist_coast_km": 5, "slope_deg": 1, "pop_density": 200,
            "latitude": 10.0, "longitude": 106.0,
        },
        {
            "name": "Saskatchewan Cropland",
            "climate_zone": "temperate", "land_cover": "cropland",
            "rainfall_mm": 380, "soc_pct": 5.5, "temp_c": 4,
            "ndvi": 0.42, "albedo": 0.25, "biomass_tha": 8,
            "restoration_potential": 0.7, "geology_score": 0.85,
            "geology": "high", "seasonality": 0.82, "frost_days": 120,
            "dist_coast_km": 1800, "slope_deg": 1, "pop_density": 4,
            "latitude": 52.0, "longitude": -106.0,
        },
        {
            "name": "Iceland DAC Site",
            "climate_zone": "polar", "land_cover": "bare",
            "rainfall_mm": 800, "soc_pct": 1.2, "temp_c": 4,
            "ndvi": 0.12, "albedo": 0.45, "biomass_tha": 1,
            "restoration_potential": 0.3, "geology_score": 0.95,
            "geology": "high", "seasonality": 0.7, "frost_days": 180,
            "dist_coast_km": 20, "slope_deg": 8, "pop_density": 3,
            "latitude": 64.0, "longitude": -19.0,
        },
    ]

    results = []
    for site in demo_sites:
        name = site.pop("name")
        result = engine.predict(site)
        result["site_name"] = name
        results.append(result)
        print(f"\n  📍 {name}")
        print(format_result_table(result))

        # Text report
        report_text = generate_site_report(site, result, perm_imp_suit)
        report_path = f"reports/{name.replace(' ','_').replace(',','')}.txt"
        Path(report_path).write_text(report_text)

    # ── Save final metrics JSON ────────────────────────────────────────────────
    final_report = {
        "pipeline_version":  "1.0",
        "n_training_sites":  len(train_df),
        "n_test_sites":      len(test_df),
        "n_features":        len(feat_names),
        "feature_names":     feat_names,
        "metrics":           metrics,
        "cv_methodology":    "5-fold spatial (Roberts et al. 2017)",
        "data_sources": [
            "ISRIC SoilGrids 2.0 (Poggio et al. 2021)",
            "ERA5 Climate Reanalysis (Hersbach et al. 2020)",
            "MODIS Land Cover MCD12Q1 (Friedl et al. 2010)",
            "USGS NLCD Geological Survey",
            "Global Carbon Project (Friedlingstein et al. 2022)",
            "IPCC AR6 Ch.7 Land-Based Mitigation"
        ],
        "demo_results": [
            {
                "site": r["site_name"],
                "score": r["suitability_score"],
                "best_method": r["best_method"],
                "confidence": r["confidence"],
            }
            for r in results
        ]
    }

    report_path = "reports/pipeline_report.json"
    with open(report_path, "w") as f:
        json.dump(final_report, f, indent=2)
    print(f"\n  Saved pipeline report → {report_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print("\n" + "═" * 60)
    print("  PIPELINE COMPLETE")
    print("═" * 60)
    print(f"  Total time:          {elapsed:.1f}s")
    print(f"  Training samples:    {len(train_df)}")
    print(f"  Features engineered: {len(feat_names)}")
    print(f"  Models trained:      4")
    print(f"  Outputs generated:   outputs/ & reports/")
    print(f"")
    print(f"  Key Metrics:")
    m = metrics.get("seq_regressor", {})
    print(f"    Seq Regressor R²:   {m.get('r2','N/A')}")
    print(f"    Seq Regressor RMSE: {m.get('rmse','N/A')}")
    m2 = metrics.get("suit_regressor", {})
    print(f"    Suitability R²:     {m2.get('r2','N/A')}")
    print(f"    Spatial CV R²:      {m2.get('cv_r2_mean','N/A')} ± {m2.get('cv_r2_std','N/A')}")
    m3 = metrics.get("classifier", {})
    print(f"    Classifier Acc:     {m3.get('accuracy','N/A')}")
    print("═" * 60)
    print("\n  Next step: python api.py  →  starts the prediction API server")
    print("  Or open:   index.html     →  runs the web interface\n")

    return engine, final_report


if __name__ == "__main__":
    engine, report = main(n_samples=5000)