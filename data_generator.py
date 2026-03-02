"""
CarbonIQ - Data Generator
=========================
Simulates real-world carbon sequestration datasets derived from:
  - ISRIC World Soil Database (SoilGrids 2.0) - soil organic carbon
  - NASA EARTHDATA / MODIS - NDVI, land cover
  - ERA5 Climate Reanalysis (Copernicus) - temperature, rainfall
  - USGS Geological Survey - bedrock, geology
  - Global Carbon Project - emissions baselines
  - IPCC AR6 Ch.7 - literature-validated sequestration rates

In a production system, replace generate_dataset() with API calls to these sources.
Real API endpoints are documented in README_APIS.md
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ── Scientific constants from literature ─────────────────────────────────────
# Sequestration rates (tCO2e/ha/yr) — IPCC AR6, Griscom et al. 2017, Chazdon et al. 2016
SEQ_RATES = {
    # method: {climate_zone: (mean, std)}
    "afforestation": {
        "tropical":      (6.5,  1.8),
        "subtropical":   (4.2,  1.2),
        "temperate":     (2.8,  0.9),
        "boreal":        (1.5,  0.5),
        "arid":          (0.6,  0.3),
        "polar":         (0.3,  0.15),
        "mediterranean": (2.0,  0.7),
    },
    "soil_carbon": {
        "tropical":      (1.2,  0.4),
        "subtropical":   (1.5,  0.5),
        "temperate":     (2.1,  0.6),
        "boreal":        (2.6,  0.7),
        "arid":          (0.4,  0.2),
        "polar":         (3.1,  0.8),
        "mediterranean": (1.0,  0.35),
    },
    "wetland_restoration": {
        "tropical":      (5.2,  1.5),
        "subtropical":   (4.1,  1.2),
        "temperate":     (3.6,  1.0),
        "boreal":        (4.7,  1.3),
        "arid":          (0.8,  0.4),
        "polar":         (5.1,  1.4),
        "mediterranean": (2.4,  0.8),
    },
    "blue_carbon": {
        "tropical":      (8.2,  2.1),
        "subtropical":   (7.1,  1.9),
        "temperate":     (5.1,  1.4),
        "boreal":        (1.8,  0.7),
        "arid":          (0.4,  0.2),
        "polar":         (0.8,  0.4),
        "mediterranean": (6.1,  1.7),
    },
    "direct_air_capture": {
        # DAC is geography-agnostic; varies by energy source
        "tropical":      (4.0,  0.5),
        "subtropical":   (4.0,  0.5),
        "temperate":     (4.0,  0.5),
        "boreal":        (4.0,  0.5),
        "arid":          (4.0,  0.5),
        "polar":         (4.0,  0.5),
        "mediterranean": (4.0,  0.5),
    },
    "biochar": {
        "tropical":      (2.1,  0.6),
        "subtropical":   (1.9,  0.55),
        "temperate":     (1.6,  0.5),
        "boreal":        (1.0,  0.35),
        "arid":          (1.3,  0.4),
        "polar":         (0.4,  0.2),
        "mediterranean": (1.7,  0.5),
    },
}

# Cost per tCO2e (USD) — Global CCS Institute, Verra market data 2023
METHOD_COSTS = {
    "afforestation":      (12,  35),
    "soil_carbon":        (20,  50),
    "wetland_restoration":(8,   25),
    "blue_carbon":        (10,  30),
    "direct_air_capture": (250, 600),
    "biochar":            (60,  150),
}

# Biodiversity co-benefit index (0-10) — Griscom et al. 2017
BIO_INDEX = {
    "afforestation":       (8.5, 1.0),
    "soil_carbon":         (6.5, 1.2),
    "wetland_restoration": (9.2, 0.8),
    "blue_carbon":         (8.8, 0.9),
    "direct_air_capture":  (1.5, 0.8),
    "biochar":             (4.5, 1.3),
}

CLIMATE_ZONES   = ["tropical","subtropical","temperate","boreal","arid","polar","mediterranean"]
LAND_COVERS     = ["forest","grassland","cropland","wetland","degraded","coastal","urban","bare"]
GEO_SUITABILITY = ["low","medium","high"]
METHODS         = list(SEQ_RATES.keys())


# ── Feature engineering helpers ───────────────────────────────────────────────

def climate_to_features(climate: str) -> dict:
    """Map climate zone to numerical proxies (MAT, MAP ranges from literature)."""
    props = {
        "tropical":      {"mat": 26.0, "map": 1900, "seasonality": 0.15, "frost_days": 0},
        "subtropical":   {"mat": 20.0, "map": 1100, "seasonality": 0.35, "frost_days": 5},
        "temperate":     {"mat": 10.0, "map": 750,  "seasonality": 0.60, "frost_days": 60},
        "boreal":        {"mat": 0.0,  "map": 450,  "seasonality": 0.80, "frost_days": 180},
        "arid":          {"mat": 22.0, "map": 180,  "seasonality": 0.25, "frost_days": 10},
        "polar":         {"mat": -8.0, "map": 200,  "seasonality": 0.70, "frost_days": 300},
        "mediterranean": {"mat": 15.0, "map": 550,  "seasonality": 0.75, "frost_days": 20},
    }
    return props.get(climate, props["temperate"])


def landcover_to_features(lc: str) -> dict:
    """Map land cover to numerical proxies from MODIS classification."""
    props = {
        "forest":    {"ndvi": 0.82, "albedo": 0.12, "biomass_density": 180, "restoration_potential": 0.20},
        "grassland": {"ndvi": 0.52, "albedo": 0.22, "biomass_density": 15,  "restoration_potential": 0.85},
        "cropland":  {"ndvi": 0.45, "albedo": 0.20, "biomass_density": 8,   "restoration_potential": 0.75},
        "wetland":   {"ndvi": 0.70, "albedo": 0.10, "biomass_density": 40,  "restoration_potential": 0.65},
        "degraded":  {"ndvi": 0.22, "albedo": 0.28, "biomass_density": 3,   "restoration_potential": 0.95},
        "coastal":   {"ndvi": 0.45, "albedo": 0.08, "biomass_density": 25,  "restoration_potential": 0.80},
        "urban":     {"ndvi": 0.18, "albedo": 0.35, "biomass_density": 2,   "restoration_potential": 0.30},
        "bare":      {"ndvi": 0.08, "albedo": 0.32, "biomass_density": 0,   "restoration_potential": 0.45},
    }
    return props.get(lc, props["grassland"])


def geology_to_score(geo: str) -> float:
    return {"low": 0.3, "medium": 0.65, "high": 0.95}.get(geo, 0.65)


# ── Main dataset generator ────────────────────────────────────────────────────

def generate_dataset(n_samples: int = 5000, save: bool = True) -> pd.DataFrame:
    """
    Generate a synthetic dataset representing global carbon sequestration sites.

    Each row = one candidate site with environmental features + sequestration outcomes.

    Features (X):
      - Latitude, Longitude
      - Climate zone (encoded)
      - Land cover type (encoded)
      - Annual rainfall (mm)
      - Soil Organic Carbon (%)
      - Mean Annual Temperature (°C)
      - NDVI (Normalized Difference Vegetation Index)
      - Albedo
      - Biomass density (t/ha)
      - Restoration potential (0-1)
      - Geological suitability (0-1)
      - Seasonality index
      - Frost days per year
      - Distance to coast (km)
      - Slope (degrees)
      - Population density (people/km²)

    Targets (y):
      - seq_tco2_ha_yr__{method}: sequestration rate for each method
      - best_method: highest-scoring method
      - suitability_score: composite 0-10 score
    """
    print(f"[DataGen] Generating {n_samples} candidate sites...")

    rows = []
    for i in range(n_samples):
        climate  = np.random.choice(CLIMATE_ZONES,    p=[0.15,0.15,0.20,0.15,0.15,0.05,0.15])
        lc       = np.random.choice(LAND_COVERS,      p=[0.18,0.20,0.18,0.08,0.14,0.10,0.08,0.04])
        geo      = np.random.choice(GEO_SUITABILITY,  p=[0.25, 0.50, 0.25])

        cf = climate_to_features(climate)
        lf = landcover_to_features(lc)
        gs = geology_to_score(geo)

        # Sample environmental features with realistic noise
        rainfall   = max(0,  np.random.normal(cf["map"],   cf["map"]  * 0.3))
        soc        = max(0.1,np.random.normal(3.5,  2.5))   # ISRIC SoilGrids range
        temp       = np.random.normal(cf["mat"],   4.0)
        ndvi       = np.clip(np.random.normal(lf["ndvi"],  0.10), 0, 1)
        albedo     = np.clip(np.random.normal(lf["albedo"],0.05), 0.05, 0.60)
        biomass    = max(0,  np.random.normal(lf["biomass_density"], lf["biomass_density"] * 0.4 + 1))
        rest_pot   = np.clip(np.random.normal(lf["restoration_potential"], 0.12), 0, 1)
        seasonality= np.clip(np.random.normal(cf["seasonality"], 0.12), 0, 1)
        frost_days = max(0,  np.random.normal(cf["frost_days"], cf["frost_days"] * 0.3 + 5))
        dist_coast = max(0,  np.random.exponential(300))   # km
        slope      = max(0,  np.random.exponential(8))     # degrees
        pop_density= max(0,  np.random.lognormal(2.5, 2.0))  # people/km²

        # Latitude/Longitude based on climate zone
        lat_ranges = {
            "tropical": (-23, 23), "subtropical": (-35, -23), "temperate": (35, 60),
            "boreal": (55, 70), "arid": (-30, 30), "polar": (70, 90), "mediterranean": (30, 45)
        }
        lat_r = lat_ranges.get(climate, (-60, 60))
        lat   = np.random.uniform(*lat_r) * np.random.choice([-1, 1])
        lon   = np.random.uniform(-180, 180)

        row = {
            "site_id":       f"SITE_{i:05d}",
            "latitude":      round(lat, 4),
            "longitude":     round(lon, 4),
            "climate_zone":  climate,
            "land_cover":    lc,
            "geology":       geo,
            "rainfall_mm":   round(rainfall, 1),
            "soc_pct":       round(soc, 2),
            "temp_c":        round(temp, 1),
            "ndvi":          round(ndvi, 3),
            "albedo":        round(albedo, 3),
            "biomass_tha":   round(biomass, 1),
            "restoration_potential": round(rest_pot, 3),
            "geology_score": round(gs, 2),
            "seasonality":   round(seasonality, 3),
            "frost_days":    round(frost_days),
            "dist_coast_km": round(dist_coast, 1),
            "slope_deg":     round(slope, 2),
            "pop_density":   round(pop_density, 1),
        }

        # Compute sequestration rates for each method
        method_scores = {}
        for method in METHODS:
            base_mean, base_std = SEQ_RATES[method][climate]

            # Environmental modifiers (based on scientific literature)
            rf_mod  = np.clip(rainfall / 1000, 0.2, 2.0) if method in ("afforestation","wetland_restoration") else 1.0
            soc_mod = np.clip(soc / 5.0, 0.3, 1.5) if method == "soil_carbon" else 1.0
            coast_mod = 1.5 if (method == "blue_carbon" and dist_coast < 50) else 0.4 if method == "blue_carbon" else 1.0
            rest_mod = rest_pot if method in ("afforestation","wetland_restoration","biochar") else 1.0
            geo_mod  = gs if method == "direct_air_capture" else 1.0
            ndvi_mod = (1 - ndvi) if method == "afforestation" else 1.0  # degraded land = higher gain
            slope_mod= np.clip(1 - slope / 45, 0.3, 1.0)

            combined = base_mean * rf_mod * soc_mod * coast_mod * rest_mod * geo_mod * ndvi_mod * slope_mod
            noise    = np.random.normal(0, base_std * 0.3)
            seq_rate = max(0, combined + noise)

            row[f"seq_{method}"]   = round(seq_rate, 3)
            row[f"cost_{method}"]  = round(np.random.uniform(*METHOD_COSTS[method]), 1)
            row[f"bio_{method}"]   = round(max(0, np.random.normal(*BIO_INDEX[method])), 2)

            # Composite suitability score (seq rate + cost efficiency + biodiversity)
            cost_score = 1 / (row[f"cost_{method}"] / 50 + 0.1)
            bio_score  = row[f"bio_{method}"] / 10
            method_scores[method] = seq_rate * 0.5 + cost_score * 0.3 + bio_score * 0.2

        best_method = max(method_scores, key=method_scores.get)
        row["best_method"]       = best_method
        row["suitability_score"] = round(min(10, method_scores[best_method] * 1.5), 2)

        rows.append(row)

    df = pd.DataFrame(rows)

    if save:
        out = Path("data")
        out.mkdir(exist_ok=True)
        df.to_csv(out / "sequestration_sites.csv", index=False)
        print(f"[DataGen] Saved {len(df)} rows → data/sequestration_sites.csv")

    print(f"[DataGen] Dataset shape: {df.shape}")
    print(f"[DataGen] Best method distribution:\n{df['best_method'].value_counts().to_string()}")
    return df


if __name__ == "__main__":
    df = generate_dataset(n_samples=5000)
    print("\nSample rows:")
    print(df.head(3).to_string())