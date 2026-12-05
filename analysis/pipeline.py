import os
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for Flask server safety
import matplotlib.pyplot as plt
import plotly.express as px


class PipelineError(Exception):
    """Custom exception for expected data pipeline validation errors."""
    pass


# Hanako-kun Inspired Solar & Spectral Palette
TUP_CRIMSON = "#9E1B24"   # Seal Crimson (Clear-Sky Regime)
TUP_DARK = "#1E1818"      # Antique Ink
SOLAR_GOLD = "#E59838"    # Spirit Gold (Linear Fit & Mean Marker)
SLATE_BLUE = "#28968D"    # Spectral Teal (Cloud-Attenuated Regime)
BG_LIGHT = "#FFFDF8"      # Warm Washi Paper


def load_datasets(gen_path: str, weather_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 1: Load raw generation and weather CSVs and verify required columns."""
    if not os.path.exists(gen_path):
        raise PipelineError(f"Generation dataset not found at: {gen_path}")
    if not os.path.exists(weather_path):
        raise PipelineError(f"Weather dataset not found at: {weather_path}")

    try:
        df_gen = pd.read_csv(gen_path)
        df_weather = pd.read_csv(weather_path)
    except Exception as exc:
        raise PipelineError(f"Failed to read CSV files: {exc}")

    req_gen = {"DATE_TIME", "SOURCE_KEY", "DC_POWER", "AC_POWER"}
    req_weather = {"DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"}

    missing_gen = req_gen - set(df_gen.columns)
    missing_weather = req_weather - set(df_weather.columns)
    if missing_gen:
        raise PipelineError(f"Generation CSV missing required columns: {sorted(missing_gen)}")
    if missing_weather:
        raise PipelineError(f"Weather CSV missing required columns: {sorted(missing_weather)}")

    return df_gen, df_weather


def standardize_data(df_gen: pd.DataFrame, df_weather: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 2: Parse timestamps, coerce numeric types, and merge telemetry streams."""
    log = {"raw_gen_rows": int(len(df_gen)), "raw_weather_rows": int(len(df_weather))}

    gen = df_gen.copy()
    weather = df_weather.copy()

    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="mixed", dayfirst=True, errors="coerce")
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"], format="mixed", errors="coerce")

    log["invalid_gen_timestamps"] = int(gen["DATE_TIME"].isna().sum())
    log["invalid_weather_timestamps"] = int(weather["DATE_TIME"].isna().sum())

    gen = gen.dropna(subset=["DATE_TIME"])
    weather = weather.dropna(subset=["DATE_TIME"])

    for col in ["DC_POWER", "AC_POWER"]:
        gen[col] = pd.to_numeric(gen[col], errors="coerce")
    for col in ["AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    merged = pd.merge(
        gen[["DATE_TIME", "SOURCE_KEY", "DC_POWER", "AC_POWER"]],
        weather[["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]],
        on="DATE_TIME",
        how="inner",
    )
    log["merged_rows"] = int(len(merged))
    return merged, log


def filter_subset(
    df: pd.DataFrame,
    inverter_id: str = "1BY6WEcLGh8j5v7",
    start_hour: int = 6,
    end_hour: int = 18,
) -> tuple[pd.DataFrame, dict]:
    """Stage 3: Apply unique REN-03 filter (single inverter + active daytime window 06:00-18:00)."""
    subset = df[df["SOURCE_KEY"] == inverter_id].copy()
    after_inverter = int(len(subset))
    if after_inverter == 0:
        raise PipelineError(f"Unique filter yielded 0 rows for inverter '{inverter_id}'.")

    subset["HOUR"] = subset["DATE_TIME"].dt.hour
    subset["DATE"] = subset["DATE_TIME"].dt.date.astype(str)
    subset = subset[(subset["HOUR"] >= start_hour) & (subset["HOUR"] <= end_hour)].copy()
    after_daytime = int(len(subset))

    if after_daytime < 10:
        raise PipelineError("Insufficient daytime observations after applying unique filter.")

    filter_log = {
        "inverter_id": inverter_id,
        "daytime_window": f"{start_hour:02d}:00 to {end_hour:02d}:00",
        "rows_after_inverter_filter": after_inverter,
        "rows_after_daytime_filter": after_daytime,
    }
    return subset, filter_log


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Stage 4: Handle missing values, remove duplicates, flag invalid/outlier records, and define comparison groups."""
    cleaned = df.copy()
    initial_rows = int(len(cleaned))

    dup_count = int(cleaned.duplicated(subset=["DATE_TIME"]).sum())
    cleaned = cleaned.drop_duplicates(subset=["DATE_TIME"]).sort_values("DATE_TIME").reset_index(drop=True)

    numeric_cols = ["DC_POWER", "AC_POWER", "IRRADIATION", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE"]
    missing_before = int(cleaned[numeric_cols].isna().any(axis=1).sum())
    cleaned = cleaned.dropna(subset=numeric_cols).reset_index(drop=True)

    invalid_mask = (cleaned["AC_POWER"] < 0) | (cleaned["DC_POWER"] < 0) | (cleaned["IRRADIATION"] < 0)
    invalid_count = int(invalid_mask.sum())
    cleaned = cleaned[~invalid_mask].reset_index(drop=True)

    if len(cleaned) < 10:
        raise PipelineError("Insufficient valid observations remaining after cleaning.")

    ac_vals = cleaned["AC_POWER"].to_numpy(dtype=float)
    q1, q3 = np.percentile(ac_vals, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    cleaned["IS_AC_OUTLIER"] = (cleaned["AC_POWER"] < lower_bound) | (cleaned["AC_POWER"] > upper_bound)

    irr_threshold = float(np.median(cleaned["IRRADIATION"].to_numpy(dtype=float)))
    cleaned["SKY_REGIME"] = np.where(
        cleaned["IRRADIATION"] >= irr_threshold,
        "Clear-Sky Regime",
        "Cloud-Attenuated Regime",
    )

    clean_log = {
        "rows_before_cleaning": initial_rows,
        "duplicates_removed": dup_count,
        "missing_rows_dropped": missing_before,
        "invalid_negative_dropped": invalid_count,
        "final_clean_rows": int(len(cleaned)),
        "ac_power_outliers_flagged": int(cleaned["IS_AC_OUTLIER"].sum()),
        "irradiance_threshold_kwm2": round(irr_threshold, 4),
        "date_range": f"{cleaned['DATE'].min()} to {cleaned['DATE'].max()}",
    }
    return cleaned, clean_log


def _numpy_variable_summary(arr: np.ndarray, unit: str) -> dict:
    """Compute required descriptive, distribution, and IQR outlier metrics using NumPy (sample ddof=1)."""
    n = int(arr.size)
    if n < 2:
        raise PipelineError("At least 2 observations are required to compute sample variance.")

    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    std_val = float(np.std(arr, ddof=1))
    var_val = float(np.var(arr, ddof=1))
    q1, q3 = np.percentile(arr, [25, 75])
    iqr_val = float(q3 - q1)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    range_val = float(max_val - min_val)

    if std_val > 0 and n > 2:
        skew_val = float((n / ((n - 1) * (n - 2))) * np.sum(((arr - mean_val) / std_val) ** 3))
    else:
        skew_val = 0.0

    lower_fence = q1 - 1.5 * iqr_val
    upper_fence = q3 + 1.5 * iqr_val
    outlier_count = int(np.sum((arr < lower_fence) | (arr > upper_fence)))

    return {
        "count": n,
        "unit": unit,
        "mean": round(mean_val, 4),
        "median": round(median_val, 4),
        "std_dev": round(std_val, 4),
        "variance": round(var_val, 4),
        "skewness": round(skew_val, 4),
        "iqr": round(iqr_val, 4),
        "range": round(range_val, 4),
        "min": round(min_val, 4),
        "max": round(max_val, 4),
        "outlier_count": outlier_count,
    }


def compute_statistics(df: pd.DataFrame) -> dict:
    """Stage 5: Compute descriptive stats, distribution metrics, correlations, and group comparisons."""
    ac = df["AC_POWER"].to_numpy(dtype=float)
    irr = df["IRRADIATION"].to_numpy(dtype=float)
    mod_temp = df["MODULE_TEMPERATURE"].to_numpy(dtype=float)

    overall_stats = {
        "AC_POWER": _numpy_variable_summary(ac, "kW"),
        "IRRADIATION": _numpy_variable_summary(irr, "kW/m²"),
        "MODULE_TEMPERATURE": _numpy_variable_summary(mod_temp, "°C"),
    }

    if np.std(ac, ddof=1) == 0 or np.std(irr, ddof=1) == 0:
        raise PipelineError("Cannot compute Pearson correlation for constant variable.")

    r_irr_ac = float(np.corrcoef(irr, ac)[0, 1])
    r_temp_ac = float(np.corrcoef(mod_temp, ac)[0, 1])

    group_stats = {}
    for regime in ["Clear-Sky Regime", "Cloud-Attenuated Regime"]:
        grp_df = df[df["SKY_REGIME"] == regime]
        grp_ac = grp_df["AC_POWER"].to_numpy(dtype=float)
        grp_irr = grp_df["IRRADIATION"].to_numpy(dtype=float)
        group_stats[regime] = {
            "AC_POWER": _numpy_variable_summary(grp_ac, "kW"),
            "IRRADIATION": _numpy_variable_summary(grp_irr, "kW/m²"),
        }

    return {
        "conventions": {
            "variance_std_type": "Sample statistics (NumPy ddof=1)",
            "skewness_method": "Adjusted Fisher-Pearson sample skewness coefficient",
            "correlation_method": "Pearson linear correlation coefficient (r)",
            "outlier_rule": "Tukey 1.5 * IQR fence rule (flagged, retained)",
        },
        "overall": overall_stats,
        "correlations": {
            "irradiation_vs_ac_power_r": round(r_irr_ac, 4),
            "module_temp_vs_ac_power_r": round(r_temp_ac, 4),
        },
        "groups": group_stats,
    }


def generate_visualizations(df: pd.DataFrame, static_dir: str, anim_dir: str) -> dict:
    """Stage 6: Produce 3 static Matplotlib PNG charts and 2 interactive Plotly HTML animations."""
    os.makedirs(static_dir, exist_ok=True)
    os.makedirs(anim_dir, exist_ok=True)

    plt.rcParams.update({
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "font.size": 10,
    })

    # --- STATIC GRAPH 1: Irradiance vs. AC Power Scatter Plot with Linear Fit ---
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=150)
    colors = {"Clear-Sky Regime": TUP_CRIMSON, "Cloud-Attenuated Regime": SLATE_BLUE}
    for regime, color in colors.items():
        sub = df[df["SKY_REGIME"] == regime]
        ax.scatter(
            sub["IRRADIATION"],
            sub["AC_POWER"],
            c=color,
            label=f"{regime} (n={len(sub)})",
            alpha=0.65,
            edgecolors="none",
            s=28,
        )
    x_vals = df["IRRADIATION"].to_numpy(dtype=float)
    y_vals = df["AC_POWER"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_vals, y_vals, 1)
    x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
    ax.plot(x_line, slope * x_line + intercept, color=SOLAR_GOLD, linewidth=2.2, linestyle="--", label="Linear Fit")

    ax.set_title("Solar Irradiance vs. Inverter AC Power Output by Sky Regime", fontsize=12, fontweight="bold", color=TUP_DARK)
    ax.set_xlabel("Solar Irradiance (kW/m²)")
    ax.set_ylabel("AC Power Output (kW)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    static_1_path = os.path.join(static_dir, "static_1_scatter_irradiance_power.png")
    fig.savefig(static_1_path)
    plt.close(fig)

    # --- STATIC GRAPH 2: Grouped Boxplot Comparing AC Power Across Sky Regimes ---
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    clear_ac = df[df["SKY_REGIME"] == "Clear-Sky Regime"]["AC_POWER"].to_numpy()
    cloud_ac = df[df["SKY_REGIME"] == "Cloud-Attenuated Regime"]["AC_POWER"].to_numpy()

    bp = ax.boxplot(
        [clear_ac, cloud_ac],
        tick_labels=["Clear-Sky Regime", "Cloud-Attenuated Regime"],
        patch_artist=True,
        widths=0.45,
        medianprops={"color": SOLAR_GOLD, "linewidth": 2.2},
    )
    for patch, color in zip(bp["boxes"], [TUP_CRIMSON, SLATE_BLUE]):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)

    ax.set_title("AC Power Spread and Outlier Comparison Across Sky Regimes", fontsize=12, fontweight="bold", color=TUP_DARK)
    ax.set_ylabel("AC Power Output (kW)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    static_2_path = os.path.join(static_dir, "static_2_boxplot_regime_comparison.png")
    fig.savefig(static_2_path)
    plt.close(fig)

    # --- STATIC GRAPH 3: Histogram of Daytime AC Power Distribution ---
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=150)
    ax.hist(y_vals, bins=24, color=TUP_CRIMSON, edgecolor="white", alpha=0.88)
    mean_ac = float(np.mean(y_vals))
    med_ac = float(np.median(y_vals))
    ax.axvline(mean_ac, color=SOLAR_GOLD, linestyle="--", linewidth=2.2, label=f"Mean = {mean_ac:.1f} kW")
    ax.axvline(med_ac, color=TUP_DARK, linestyle="-.", linewidth=2.2, label=f"Median = {med_ac:.1f} kW")

    ax.set_title("Distribution and Skewness of Daytime AC Power Output", fontsize=12, fontweight="bold", color=TUP_DARK)
    ax.set_xlabel("AC Power Output (kW)")
    ax.set_ylabel("Observation Frequency (15-min intervals)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    static_3_path = os.path.join(static_dir, "static_3_histogram_ac_distribution.png")
    fig.savefig(static_3_path)
    plt.close(fig)

    # --- ANIMATION 1: Plotly Day-by-Day Hourly AC Power Curve ---
    hourly_df = (
        df.groupby(["DATE", "HOUR"], as_index=False)[["AC_POWER", "IRRADIATION"]]
        .mean()
        .sort_values(["DATE", "HOUR"])
    )
    anim1 = px.line(
        hourly_df,
        x="HOUR",
        y="AC_POWER",
        animation_frame="DATE",
        markers=True,
        range_x=[5.5, 18.5],
        range_y=[0, float(df["AC_POWER"].max()) * 1.1],
        labels={"HOUR": "Hour of Day (24-hr)", "AC_POWER": "Mean AC Power (kW)", "DATE": "Observation Date"},
        title="Daily Progression of Diurnal AC Power Generation Profile (06:00–18:00)",
        color_discrete_sequence=[TUP_CRIMSON],
    )
    anim1.update_layout(
        plot_bgcolor=BG_LIGHT,
        paper_bgcolor="white",
        font=dict(color=TUP_DARK),
        xaxis=dict(dtick=1),
    )
    anim_1_path = os.path.join(anim_dir, "anim_1_diurnal_power_progression.html")
    anim1.write_html(anim_1_path, include_plotlyjs="cdn", full_html=True)

    # --- ANIMATION 2: Plotly Day-by-Day Irradiance vs. AC Power Operating Shift ---
    anim2 = px.scatter(
        df.sort_values(["DATE", "DATE_TIME"]),
        x="IRRADIATION",
        y="AC_POWER",
        color="SKY_REGIME",
        animation_frame="DATE",
        range_x=[0, float(df["IRRADIATION"].max()) * 1.1],
        range_y=[0, float(df["AC_POWER"].max()) * 1.1],
        color_discrete_map={"Clear-Sky Regime": TUP_CRIMSON, "Cloud-Attenuated Regime": SLATE_BLUE},
        labels={
            "IRRADIATION": "Solar Irradiance (kW/m²)",
            "AC_POWER": "AC Power Output (kW)",
            "SKY_REGIME": "Sky Regime",
            "DATE": "Observation Date",
        },
        title="Daily Operating Point Shifts: Irradiance vs. AC Power Under Varying Sky Regimes",
    )
    anim2.update_traces(marker=dict(size=10, opacity=0.82))
    anim2.update_layout(
        plot_bgcolor=BG_LIGHT,
        paper_bgcolor="white",
        font=dict(color=TUP_DARK),
    )
    anim_2_path = os.path.join(anim_dir, "anim_2_operating_point_shift.html")
    anim2.write_html(anim_2_path, include_plotlyjs="cdn", full_html=True)

    return {
        "static_graphs": [
            "static_1_scatter_irradiance_power.png",
            "static_2_boxplot_regime_comparison.png",
            "static_3_histogram_ac_distribution.png",
        ],
        "animations": [
            "anim_1_diurnal_power_progression.html",
            "anim_2_operating_point_shift.html",
        ],
    }


def export_outputs(
    cleaned_df: pd.DataFrame,
    summary_payload: dict,
    cleaned_csv_path: str,
    tables_dir: str,
) -> None:
    """Stage 8: Export cleaned CSV dataset and statistical JSON/CSV summaries."""
    os.makedirs(os.path.dirname(cleaned_csv_path), exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    cleaned_df.to_csv(cleaned_csv_path, index=False)

    summary_json_path = os.path.join(tables_dir, "ren03_analysis_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    rows = []
    for var_name, metrics in summary_payload["statistics"]["overall"].items():
        rows.append({"Scope": "Overall Daytime Subset", "Variable": var_name, **metrics})
    for grp_name, grp_vars in summary_payload["statistics"]["groups"].items():
        for var_name, metrics in grp_vars.items():
            rows.append({"Scope": grp_name, "Variable": var_name, **metrics})
    pd.DataFrame(rows).to_csv(os.path.join(tables_dir, "ren03_statistical_tables.csv"), index=False)


def run_full_pipeline(base_dir: str, inverter_id: str = "1BY6WEcLGh8j5v7") -> dict:
    """Orchestrate all 8 pipeline stages and record execution runtime."""
    t_start = time.perf_counter()

    gen_path = os.path.join(base_dir, "data", "Plant_1_Generation_Data.csv")
    weather_path = os.path.join(base_dir, "data", "Plant_1_Weather_Sensor_Data.csv")
    cleaned_csv_path = os.path.join(base_dir, "data", "cleaned_solar_ren03.csv")
    static_dir = os.path.join(base_dir, "outputs", "static")
    anim_dir = os.path.join(base_dir, "outputs", "animations")
    tables_dir = os.path.join(base_dir, "outputs", "tables")

    df_gen, df_weather = load_datasets(gen_path, weather_path)
    merged_df, std_log = standardize_data(df_gen, df_weather)
    filtered_df, filter_log = filter_subset(merged_df, inverter_id=inverter_id)
    cleaned_df, clean_log = clean_data(filtered_df)
    stats = compute_statistics(cleaned_df)
    viz_files = generate_visualizations(cleaned_df, static_dir, anim_dir)

    runtime_ms = round((time.perf_counter() - t_start) * 1000, 2)

    preview_df = cleaned_df.head(12).copy()
    preview_df["DATE_TIME"] = preview_df["DATE_TIME"].astype(str)
    preview_df["IS_AC_OUTLIER"] = preview_df["IS_AC_OUTLIER"].astype(bool)

    payload = {
        "topic_id": "REN-03",
        "topic_title": "Cloud Cover Interference — Solar PV Telemetry Analytics",
        "dataset_source": "Kaggle Solar Power Generation Data (Plant 1 Telemetry & Weather Sensors, CC0)",
        "runtime_ms": runtime_ms,
        "standardization_log": std_log,
        "filter_log": filter_log,
        "cleaning_log": clean_log,
        "statistics": stats,
        "visualizations": viz_files,
        "preview_rows": preview_df.to_dict(orient="records"),
    }

    export_outputs(cleaned_df, payload, cleaned_csv_path, tables_dir)
    return payload