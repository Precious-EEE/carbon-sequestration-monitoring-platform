"""
CarbonIQ - Inference Engine
=============================
Provides a clean prediction API over trained models.
Used by the web backend (api.py) and standalone scripts.

Example:
    engine = InferenceEngine.load()
    result = engine.predict({
        "latitude": 0.5, "longitude": 25.2,
        "climate_zone": "tropical", "land_cover": "degraded",
        "rainfall_mm": 1800, "soc_pct": 3.5, "temp_c": 27,
        "ndvi": 0.3, "albedo": 0.2, "biomass_tha": 10,
        "restoration_potential": 0.9, "geology_score": 0.65,
        "geology": "medium", "seasonality": 0.2, "frost_days": 0,
        "dist_coast_km": 450, "slope_deg": 3, "pop_density": 12
    })
    print(result)
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

METHODS = [
    "afforestation", "soil_carbon", "wetland_restoration",
    "blue_carbon", "direct_air_capture", "biochar"
]

METHOD_DISPLAY = {
    "afforestation":       "🌳 Afforestation",
    "soil_carbon":         "🪱 Soil Carbon Enhancement",
    "wetland_restoration": "🌿 Wetland/Peatland Restoration",
    "blue_carbon":         "🌊 Blue Carbon",
    "direct_air_capture":  "⚙️ Direct Air Capture",
    "biochar":             "🔥 Biochar Application",
}

# Biodiversity co-benefit index by method (Griscom et al. 2017)
BIO_INDEX = {
    "afforestation": 8.5, "soil_carbon": 6.5, "wetland_restoration": 9.2,
    "blue_carbon": 8.8, "direct_air_capture": 1.5, "biochar": 4.5,
}

# Permanence risk factor (0-1, lower = more permanent) — Verra VCS guidance
PERMANENCE = {
    "afforestation": 0.35, "soil_carbon": 0.45, "wetland_restoration": 0.25,
    "blue_carbon": 0.30, "direct_air_capture": 0.05, "biochar": 0.15,
}


class InferenceEngine:
    """
    Wraps all trained models into a single prediction interface.
    """

    def __init__(self, feature_engineer, seq_regressor, suit_regressor,
                 method_classifier, cost_estimator):
        self.fe         = feature_engineer
        self.seq_reg    = seq_regressor
        self.suit_reg   = suit_regressor
        self.classifier = method_classifier
        self.cost_est   = cost_estimator

    @staticmethod
    def load(model_dir: str = "models") -> "InferenceEngine":
        """Load all trained model artifacts from disk."""
        d = Path(model_dir)
        fe          = joblib.load(d / "feature_engineer.pkl")
        seq_reg     = joblib.load(d / "seq_regressor.pkl")
        suit_reg    = joblib.load(d / "suit_regressor.pkl")
        classifier  = joblib.load(d / "method_classifier.pkl")
        cost_est    = joblib.load(d / "cost_estimator.pkl")
        print(f"[InferenceEngine] Loaded 4 models from {d}/")
        return InferenceEngine(fe, seq_reg, suit_reg, classifier, cost_est)

    def _validate_input(self, site: dict) -> dict:
        """Fill defaults for any missing fields."""
        defaults = {
            "latitude": 0.0, "longitude": 0.0,
            "climate_zone": "temperate", "land_cover": "grassland",
            "geology": "medium", "rainfall_mm": 800,
            "soc_pct": 2.0, "temp_c": 12.0,
            "ndvi": 0.5, "albedo": 0.20, "biomass_tha": 20,
            "restoration_potential": 0.6, "geology_score": 0.65,
            "seasonality": 0.5, "frost_days": 30,
            "dist_coast_km": 300, "slope_deg": 5, "pop_density": 50,
        }
        return {**defaults, **site}

    def predict(self, site: dict, methods_to_rank: list = None) -> dict:
        """
        Run full inference pipeline for a single site.

        Returns a dict with:
          - suitability_score
          - best_method + confidence
          - seq_rates per method (tCO2e/ha/yr)
          - costs per method ($/tCO2e)
          - biodiversity + permanence indices
          - ranked_methods list
          - 30-year projection
          - site input echo
        """
        site = self._validate_input(site)
        methods_to_rank = methods_to_rank or METHODS

        # Build single-row DataFrame
        df = pd.DataFrame([site])

        # Feature transform
        X = self.fe.transform(df)

        # --- Predictions ---
        seq_rates_arr  = self.seq_reg.predict(X)[0]          # shape (6,)
        suit_score     = float(self.suit_reg.predict(X)[0])   # scalar
        best_method    = self.classifier.predict(X)[0]        # string
        method_probas  = self.classifier.predict_proba(X)[0]  # shape (n_classes,)
        cost_df        = self.cost_est.predict(X)              # DataFrame (1, 6)

        # Confidence in best method
        classes = list(self.classifier.classes)
        if best_method in classes:
            confidence = float(method_probas[classes.index(best_method)])
        else:
            confidence = float(method_probas.max())

        # Package seq rates
        seq_rates = {m: round(float(r), 3) for m, r in zip(METHODS, seq_rates_arr)}
        costs     = {m: round(float(cost_df[m].iloc[0]), 1) for m in METHODS if m in cost_df.columns}

        # Filter to requested methods only
        seq_rates = {m: v for m, v in seq_rates.items() if m in methods_to_rank}
        costs     = {m: v for m, v in costs.items()     if m in methods_to_rank}

        # Ranked methods by suitability (seq rate × bio index / cost index)
        ranked = []
        for m in methods_to_rank:
            r = seq_rates.get(m, 0)
            c = costs.get(m, 100)
            b = BIO_INDEX.get(m, 5)
            p = PERMANENCE.get(m, 0.3)
            composite = (r * 0.4 + b * 0.2 + (1 / (c / 50 + 0.01)) * 0.3 + (1 - p) * 0.1)
            ranked.append({
                "method":      m,
                "display":     METHOD_DISPLAY.get(m, m),
                "seq_rate":    round(r, 3),
                "cost_usd":    round(c, 1),
                "bio_index":   BIO_INDEX.get(m, 5),
                "permanence":  round(1 - PERMANENCE.get(m, 0.3), 2),
                "composite":   round(composite, 3),
            })
        ranked.sort(key=lambda x: x["composite"], reverse=True)

        # Add rank + normalised score (0-10)
        max_c = max(r["composite"] for r in ranked) if ranked else 1
        for i, r in enumerate(ranked):
            r["rank"]  = i + 1
            r["score"] = round((r["composite"] / max_c) * 10, 2)

        # 30-year cumulative projection (MtCO2e, assuming 1000 ha area)
        area_ha      = 1000  # default; caller can scale
        best_rate    = seq_rates.get(best_method, 0)
        projection_30yr = _logistic_growth_projection(best_rate, area_ha, years=30)

        result = {
            "site":               site,
            "suitability_score":  round(suit_score, 2),
            "best_method":        best_method,
            "best_method_display": METHOD_DISPLAY.get(best_method, best_method),
            "confidence":         round(confidence, 3),
            "seq_rates":          seq_rates,
            "costs":              costs,
            "ranked_methods":     ranked,
            "projection_30yr_ktco2e": [round(v, 2) for v in projection_30yr],
            "meta": {
                "model":    "RandomForest + GradientBoosting ensemble",
                "cv_method":"5-fold spatial (Roberts et al. 2017)",
                "data_sources": ["ISRIC SoilGrids 2.0","ERA5 Copernicus","MODIS NDVI","USGS Geology"],
            }
        }
        return result

    def predict_batch(self, sites: list, methods_to_rank: list = None) -> list:
        """Run inference on a list of sites."""
        return [self.predict(s, methods_to_rank) for s in sites]

    def predict_grid(self, lat_range, lon_range, steps: int = 20,
                     base_params: dict = None) -> pd.DataFrame:
        """
        Predict suitability score over a lat/lon grid.
        Useful for generating global heatmaps.

        Args:
            lat_range: (min_lat, max_lat)
            lon_range: (min_lon, max_lon)
            steps: grid resolution
            base_params: fixed environmental params (climate_zone, etc.)
        """
        base = base_params or {}
        rows = []
        lats = np.linspace(lat_range[0], lat_range[1], steps)
        lons = np.linspace(lon_range[0], lon_range[1], steps)
        for lat in lats:
            for lon in lons:
                site = {**base, "latitude": lat, "longitude": lon}
                res  = self.predict(site)
                rows.append({
                    "latitude":         lat,
                    "longitude":        lon,
                    "suitability_score": res["suitability_score"],
                    "best_method":      res["best_method"],
                })
        return pd.DataFrame(rows)


def _logistic_growth_projection(annual_rate: float, area_ha: float,
                                years: int = 30) -> list:
    """
    Logistic growth model for sequestration projection.
    Accounts for: initial slow uptake → peak growth → saturation.
    Based on biomass accumulation curves (Chazdon et al. 2016).

    Returns cumulative tCO2e (converted to ktCO2e for readability).
    """
    K = annual_rate * area_ha * years  # carrying capacity
    r = 0.25                            # intrinsic growth rate
    cumulative = 0
    trajectory = []
    for t in range(1, years + 1):
        # Logistic annual increment
        increment = r * annual_rate * area_ha * (1 - cumulative / (K + 1e-6))
        cumulative += increment
        trajectory.append(cumulative / 1000)  # tCO2e → ktCO2e
    return trajectory


def format_result_table(result: dict) -> str:
    """Print a formatted table of prediction results to console."""
    lines = [
        "\n" + "═" * 55,
        "  CARBONIQ PREDICTION RESULT",
        "═" * 55,
        f"  Suitability Score : {result['suitability_score']:.2f} / 10.0",
        f"  Best Method       : {result['best_method_display']}",
        f"  Confidence        : {result['confidence']*100:.1f}%",
        "─" * 55,
        "  RANKED METHODS:",
        f"  {'Rank':<5} {'Method':<25} {'Rate':>7} {'Cost':>8} {'Score':>7}",
        f"  {'':─<5} {'':─<25} {'':─>7} {'':─>8} {'':─>7}",
    ]
    for r in result["ranked_methods"]:
        lines.append(
            f"  {r['rank']:<5} {r['display']:<25} "
            f"{r['seq_rate']:>5.2f}t  ${r['cost_usd']:>6.0f}  {r['score']:>5.1f}"
        )
    lines += [
        "─" * 55,
        f"  30-yr Projection  : {result['projection_30yr_ktco2e'][-1]:.1f} ktCO₂e cumulative",
        "═" * 55,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    # Demo — will fail until models are trained via main.py
    print("Run main.py first to train models, then use InferenceEngine.load()")
    print("\nExample usage:")
    print("""
    from carboniq_inference import InferenceEngine
    engine = InferenceEngine.load("models")
    result = engine.predict({
        "climate_zone": "tropical",
        "land_cover": "degraded",
        "rainfall_mm": 1800,
        "soc_pct": 3.5,
        "temp_c": 27,
        "dist_coast_km": 400,
    })
    print(result["ranked_methods"])
    """)