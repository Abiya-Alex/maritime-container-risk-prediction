import numpy as np
import pandas as pd

np.random.seed(42)
n_samples = 25000

print("Generating improved maritime inspection dataset...")

# =========================
# 1. CATEGORIES
# =========================

countries = ["China","Singapore","India","UAE","Germany",
             "Brazil","Nigeria","Pakistan","Turkey","Indonesia"]

cargo_types = ["Electronics","Chemicals","Food","Textiles",
               "Machinery","Pharmaceuticals","Mixed Cargo"]

vessel_flags = ["Panama","Liberia","Marshall Islands",
                "Singapore","UAE","Malta","Bahamas"]

companies = ["MSC","Maersk","CMA CGM","COSCO",
             "Evergreen","Hapag-Lloyd","OOCL"]

# =========================
# 2. BASE DATA
# =========================

df = pd.DataFrame()

df["origin_country"] = np.random.choice(countries, n_samples)
df["cargo_type"] = np.random.choice(cargo_types, n_samples)
df["vessel_flag"] = np.random.choice(vessel_flags, n_samples)

df["shipping_company"] = np.where(
    np.random.rand(n_samples) < 0.10,
    "Unknown Operator",
    np.random.choice(companies, n_samples)
)

# =========================
# 3. SOFT RISK FACTORS (realistic but not deterministic)
# =========================

cargo_risk = df["cargo_type"].map({
    "Electronics": 0.55,
    "Chemicals": 0.80,
    "Pharmaceuticals": 0.85,
    "Food": 0.35,
    "Textiles": 0.30,
    "Machinery": 0.50,
    "Mixed Cargo": 0.65
})

df["declared_weight_tons"] = np.random.normal(20, 7, n_samples).clip(1, 85)

df["weight_anomaly"] = (
    np.random.exponential(0.18, n_samples)
    * (0.6 + cargo_risk)
).clip(0, 1)

df["route_deviation"] = np.random.beta(2, 5, n_samples)

df["port_congestion"] = np.random.uniform(0.1, 0.9, n_samples)

df["transshipment_count"] = np.random.poisson(1.2, n_samples).clip(0, 6)

df["container_age_days"] = np.random.gamma(2.2, 500, n_samples).clip(30, 2200)

df["container_seal_broken"] = np.random.choice(
    [0,1], n_samples, p=[0.94,0.06]
)

df["documentation_issue"] = np.random.choice(
    [0,1], n_samples, p=[0.92,0.08]
)

# =========================
# 4. LATENT RISK (HIDDEN TRUE SIGNAL)
# =========================

noise = np.random.normal(0, 0.08, n_samples)

latent_risk = (
    0.18 * df["weight_anomaly"] +
    0.15 * df["route_deviation"] +
    0.12 * df["port_congestion"] +
    0.20 * df["container_seal_broken"] +
    0.15 * df["documentation_issue"] +
    0.10 * cargo_risk +
    0.05 * (df["container_age_days"] / 2200)
    + noise
)
# normalize
latent_risk = (latent_risk - latent_risk.min()) / (latent_risk.max() - latent_risk.min())
df["risk_probability"] = latent_risk

def label(prob):
    if prob < 0.40:
        return "Low"
    elif prob < 0.70:
        return "Medium"
    else:
        return "High"

df["risk_label"] = df["risk_probability"].apply(label) 
 
# =========================
# 6. CLEANUP (NO LEAKAGE)
# =========================

df.drop(columns=[], inplace=True)

df.to_csv("maritime_dataset_final.csv", index=False)

print("FINAL DATASET READY")
print(df["risk_label"].value_counts(normalize=True))
print(df.head())