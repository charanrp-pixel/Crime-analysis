"""
Generates a synthetic crime dataset simulating Kaggle-style data.
Covers 5 crime types × 15 records each across major Indian cities.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)

CRIME_TYPES = ["Cybercrime", "Robbery", "Kidnap", "Assault", "Murder"]

# Major Indian city coordinates (lat, lon)
CITY_COORDS = {
    "Mumbai":     (19.0760, 72.8777),
    "Delhi":      (28.6139, 77.2090),
    "Bengaluru":  (12.9716, 77.5946),
    "Hyderabad":  (17.3850, 78.4867),
    "Chennai":    (13.0827, 80.2707),
    "Kolkata":    (22.5726, 88.3639),
    "Pune":       (18.5204, 73.8567),
    "Ahmedabad":  (23.0225, 72.5714),
    "Jaipur":     (26.9124, 75.7873),
    "Lucknow":    (26.8467, 80.9462),
    "Surat":      (21.1702, 72.8311),
    "Kanpur":     (26.4499, 80.3319),
    "Nagpur":     (21.1458, 79.0882),
    "Patna":      (25.5941, 85.1376),
    "Bhopal":     (23.2599, 77.4126),
}

CITY_NAMES = list(CITY_COORDS.keys())

MONTHS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

SEVERITY_LEVELS = ["Low", "Medium", "High", "Critical"]

# Crime-specific parameter tuning
CRIME_PARAMS = {
    "Cybercrime": {
        "base_cases":     dict(zip(CITY_NAMES, [120,180,200,155,130,90,110,140,85,95,75,60,55,45,50])),
        "severity_weights": [0.15, 0.45, 0.30, 0.10],
        "avg_loss_range": (5000, 800000),
        "arrested_ratio": 0.35,
    },
    "Robbery": {
        "base_cases":     dict(zip(CITY_NAMES, [200,320,180,160,210,280,150,190,220,170,130,160,120,140,100])),
        "severity_weights": [0.10, 0.35, 0.40, 0.15],
        "avg_loss_range": (2000, 500000),
        "arrested_ratio": 0.55,
    },
    "Kidnap": {
        "base_cases":     dict(zip(CITY_NAMES, [45,80,30,55,40,65,35,50,90,110,60,75,40,95,55])),
        "severity_weights": [0.05, 0.25, 0.45, 0.25],
        "avg_loss_range": (50000, 5000000),
        "arrested_ratio": 0.60,
    },
    "Assault": {
        "base_cases":     dict(zip(CITY_NAMES, [340,500,280,310,360,450,250,290,370,330,200,280,230,260,190])),
        "severity_weights": [0.20, 0.40, 0.30, 0.10],
        "avg_loss_range": (0, 50000),
        "arrested_ratio": 0.65,
    },
    "Murder": {
        "base_cases":     dict(zip(CITY_NAMES, [55,120,40,65,50,90,35,45,75,95,30,80,45,100,60])),
        "severity_weights": [0.02, 0.10, 0.38, 0.50],
        "avg_loss_range": (0, 100000),
        "arrested_ratio": 0.72,
    },
}


def jitter(lat, lon, radius=0.08):
    """Add small random noise to coordinates to simulate street-level variation."""
    return (
        lat + np.random.uniform(-radius, radius),
        lon + np.random.uniform(-radius, radius),
    )


def generate_records():
    records = []
    record_id = 1001

    for crime in CRIME_TYPES:
        params = CRIME_PARAMS[crime]

        for city in CITY_NAMES:
            base_lat, base_lon = CITY_COORDS[city]
            n_records = 15  # 15 records per city per crime

            for _ in range(n_records):
                year = np.random.choice([2022, 2023, 2024])
                month = np.random.choice(MONTHS)
                severity = np.random.choice(SEVERITY_LEVELS, p=params["severity_weights"])
                base_count = params["base_cases"][city]
                monthly_cases = max(1, int(np.random.normal(base_count / 12, base_count * 0.05)))
                arrested = int(monthly_cases * params["arrested_ratio"] * np.random.uniform(0.8, 1.2))
                arrested = min(arrested, monthly_cases)
                loss = np.random.randint(*params["avg_loss_range"]) if params["avg_loss_range"][1] > 0 else 0
                lat, lon = jitter(base_lat, base_lon)

                records.append({
                    "Record_ID":       record_id,
                    "Crime_Type":      crime,
                    "City":            city,
                    "Year":            year,
                    "Month":           month,
                    "Monthly_Cases":   monthly_cases,
                    "Arrested":        arrested,
                    "Severity":        severity,
                    "Financial_Loss":  loss,
                    "Latitude":        round(lat, 6),
                    "Longitude":       round(lon, 6),
                    "Solved":          "Yes" if np.random.random() < params["arrested_ratio"] else "No",
                })
                record_id += 1

    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate_records()
    df.to_csv("data/crime_data.csv", index=False)
    print(f"✅ Dataset generated: {len(df)} records")
    print(df.head())
    print("\nCrime type distribution:")
    print(df["Crime_Type"].value_counts())
