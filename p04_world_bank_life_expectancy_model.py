"""Project 04: Predict life expectancy with World Bank data.

Run with:

    python p04_world_bank_life_expectancy_model.py
"""

from functools import reduce
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_URL = "https://api.worldbank.org/v2"
DATE_RANGE = "2000:2022"
RANDOM_STATE = 42
OUTPUT_DIR = Path("output")
FIGURE_DIR = Path("figures")

INDICATORS = {
    "life_expectancy": "SP.DYN.LE00.IN",
    "gdp_per_capita": "NY.GDP.PCAP.KD",
    "urban_population_pct": "SP.URB.TOTL.IN.ZS",
    "fertility_rate": "SP.DYN.TFRT.IN",
    "infant_mortality": "SP.DYN.IMRT.IN",
    "population_growth": "SP.POP.GROW",
}

FEATURES = [
    "log_gdp_per_capita",
    "urban_population_pct",
    "fertility_rate",
    "infant_mortality",
    "population_growth",
    "region",
    "income_level",
]
TARGET = "life_expectancy"


def fetch_world_bank_pages(endpoint, params=None):
    params = dict(params or {})
    params.update({"format": "json", "per_page": 20000})
    page = 1
    rows = []

    while True:
        params["page"] = page
        response = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=60)
        response.raise_for_status()
        payload = response.json()
        if len(payload) < 2 or payload[1] is None:
            break
        rows.extend(payload[1])
        if page >= payload[0]["pages"]:
            break
        page += 1

    return rows


def fetch_country_metadata():
    rows = fetch_world_bank_pages("country", {"per_page": 400})
    countries = []
    for row in rows:
        if row["region"]["id"] == "NA":
            continue
        countries.append(
            {
                "iso3": row["id"],
                "country": row["name"],
                "region": row["region"]["value"],
                "income_level": row["incomeLevel"]["value"],
            }
        )
    return pd.DataFrame(countries)


def fetch_indicator(name, code):
    rows = fetch_world_bank_pages(
        f"country/all/indicator/{code}",
        {"date": DATE_RANGE},
    )
    return pd.DataFrame(
        [
            {
                "iso3": row["countryiso3code"],
                "year": int(row["date"]),
                name: row["value"],
            }
            for row in rows
            if row.get("countryiso3code")
        ]
    )


def pull_and_clean_data():
    country_metadata = fetch_country_metadata()
    frames = [fetch_indicator(name, code) for name, code in INDICATORS.items()]
    wide = reduce(lambda left, right: pd.merge(left, right, on=["iso3", "year"], how="outer"), frames)
    wide = wide.merge(country_metadata, on="iso3", how="inner")

    required_columns = list(INDICATORS.keys()) + ["region", "income_level"]
    clean = wide.dropna(subset=required_columns).copy()
    clean["log_gdp_per_capita"] = np.log(clean["gdp_per_capita"])
    clean = clean.sort_values(["country", "year"]).reset_index(drop=True)
    return clean


def make_preprocessor(X):
    numeric_cols = X.select_dtypes(exclude="object").columns.tolist()
    categorical_cols = X.select_dtypes(include="object").columns.tolist()

    numeric_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric_cols),
            ("categorical", categorical_pipe, categorical_cols),
        ]
    )


def score_model(name, pipe, X_train, X_test, y_train, y_test):
    scores = {"model": name}
    for split_name, X, y in [
        ("train", X_train, y_train),
        ("test", X_test, y_test),
    ]:
        predictions = pipe.predict(X)
        scores[f"{split_name}_r2"] = r2_score(y, predictions)
        scores[f"{split_name}_mae"] = mean_absolute_error(y, predictions)
    return scores


def train_models(data):
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
    )

    models = {
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    fitted = {}
    scores = []
    for name, model in models.items():
        pipe = Pipeline(
            [
                ("preprocess", make_preprocessor(X_train)),
                ("model", model),
            ]
        )
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        scores.append(score_model(name, pipe, X_train, X_test, y_train, y_test))

    test_predictions = X_test.copy()
    test_predictions["actual_life_expectancy"] = y_test
    test_predictions["predicted_life_expectancy"] = fitted["Random forest"].predict(X_test)
    return fitted, pd.DataFrame(scores), test_predictions


def save_prediction_plot(test_predictions, scores):
    rf_score = scores.loc[scores["model"] == "Random forest"].iloc[0]
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.scatter(
        test_predictions["actual_life_expectancy"],
        test_predictions["predicted_life_expectancy"],
        alpha=0.55,
        s=22,
        color="#2c7fb8",
        edgecolor="none",
    )
    low = min(test_predictions["actual_life_expectancy"].min(), test_predictions["predicted_life_expectancy"].min())
    high = max(test_predictions["actual_life_expectancy"].max(), test_predictions["predicted_life_expectancy"].max())
    ax.plot([low, high], [low, high], color="#333333", linestyle="--", linewidth=1)
    ax.set_title("Random Forest Predictions on the Test Set")
    ax.set_xlabel("Actual life expectancy")
    ax.set_ylabel("Predicted life expectancy")
    ax.text(
        0.03,
        0.95,
        f"Test R2 = {rf_score['test_r2']:.3f}\nTest MAE = {rf_score['test_mae']:.2f} years",
        transform=ax.transAxes,
        va="top",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#cccccc"},
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "predicted_vs_actual.png", dpi=300)
    plt.close(fig)


def save_feature_importance_plot(fitted_model):
    preprocessor = fitted_model.named_steps["preprocess"]
    model = fitted_model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    )
    importance["feature"] = (
        importance["feature"]
        .str.replace("numeric__", "", regex=False)
        .str.replace("categorical__", "", regex=False)
        .str.replace("_", " ")
    )
    top = importance.sort_values("importance", ascending=False).head(12).sort_values("importance")

    fig, ax = plt.subplots(figsize=(9.0, 5.4))
    ax.barh(top["feature"], top["importance"], color="#41ab5d")
    ax.set_title("Top Random Forest Predictors")
    ax.set_xlabel("Feature importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "feature_importance.png", dpi=300)
    plt.close(fig)


def save_country_example_plot(data, fitted_model):
    selected_countries = ["China", "India", "United States", "Brazil", "Nigeria"]
    subset = data[data["country"].isin(selected_countries)].copy()
    subset["predicted_life_expectancy"] = fitted_model.predict(subset[FEATURES])

    fig, ax = plt.subplots(figsize=(8, 5.2))
    for country, group in subset.groupby("country"):
        ax.plot(group["year"], group["life_expectancy"], marker="o", markersize=3, linewidth=1.4, label=f"{country} actual")
        ax.plot(group["year"], group["predicted_life_expectancy"], linestyle="--", linewidth=1.3, label=f"{country} predicted")
    ax.set_title("Actual and Predicted Life Expectancy for Selected Countries")
    ax.set_xlabel("Year")
    ax.set_ylabel("Life expectancy")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "country_examples.png", dpi=300)
    plt.close(fig)


def make_figures(data, fitted, scores, test_predictions):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    save_prediction_plot(test_predictions, scores)
    save_feature_importance_plot(fitted["Random forest"])
    save_country_example_plot(data, fitted["Random forest"])


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = pull_and_clean_data()
    fitted, scores, test_predictions = train_models(data)
    make_figures(data, fitted, scores, test_predictions)

    scores.to_csv(OUTPUT_DIR / "model_scores.csv", index=False)
    print(f"Rows used for modeling: {len(data):,}")
    print(f"Countries: {data['country'].nunique()}")
    print(f"Years: {data['year'].min()}-{data['year'].max()}")
    print()
    print(scores.to_string(index=False))
    print()
    print(f"Figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
