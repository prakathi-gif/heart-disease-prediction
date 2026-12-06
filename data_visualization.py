"""Interactive exploratory data visualization using Plotly Express."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from data_preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    load_data,
    preprocess_data,
)

COLOR_MAP = {
    "No Disease (0)": "#4C78A8",
    "Heart Disease (1)": "#E45756",
}


def prepare_visualization_data(
    filepath: str | Path = "heart.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (readable_df, encoded_train_df) for interactive visualization.

    readable_df restores original units for KNN-imputed numeric features and keeps
    human-readable category names; encoded_train_df contains preprocessed numeric
    training features plus HeartDisease for correlation analysis.
    """
    raw_df = load_data(filepath)
    X_train, X_test, y_train, _, preprocessor = preprocess_data(filepath)

    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    all_processed = pd.concat([X_train, X_test]).sort_index()
    imputed_numeric = pd.DataFrame(
        scaler.inverse_transform(all_processed[NUMERIC_FEATURES]),
        index=all_processed.index,
        columns=NUMERIC_FEATURES,
    )

    readable_df = raw_df.loc[all_processed.index].copy()
    readable_df[NUMERIC_FEATURES] = imputed_numeric.round(2)
    readable_df["HeartDiseaseLabel"] = readable_df[TARGET_COLUMN].map(
        {0: "No Disease (0)", 1: "Heart Disease (1)"}
    )

    encoded_train_df = X_train.copy()
    encoded_train_df[TARGET_COLUMN] = y_train
    return readable_df, encoded_train_df


def _finalize_figure(fig: go.Figure, out_path: Path, show: bool) -> tuple[Path, go.Figure]:
    """Apply consistent layout, write interactive HTML, and optionally display."""
    fig.update_layout(template="plotly_white", title_x=0.5)
    fig.write_html(out_path, include_plotlyjs=True)
    if show:
        fig.show()
    return out_path, fig


def plot_target_distribution(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create an interactive bar chart of HeartDisease class balance."""
    counts = (
        df["HeartDiseaseLabel"]
        .value_counts()
        .reindex(["No Disease (0)", "Heart Disease (1)"])
        .reset_index()
    )
    counts.columns = ["Diagnosis", "Count"]
    counts["Percentage"] = (100.0 * counts["Count"] / len(df)).round(1)
    counts["Label"] = counts.apply(
        lambda row: f"{int(row['Count'])} ({row['Percentage']}%)", axis=1
    )

    fig = px.bar(
        counts,
        x="Diagnosis",
        y="Count",
        color="Diagnosis",
        text="Label",
        color_discrete_map=COLOR_MAP,
        title="Heart Disease Target Distribution",
        hover_data={"Percentage": True, "Label": False},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, yaxis_range=[0, counts["Count"].max() * 1.15])
    return _finalize_figure(fig, output_dir / "01_target_distribution.html", show)


def plot_numeric_distributions(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create interactive overlaid histograms for imputed numeric features."""
    melted = df.melt(
        id_vars=["HeartDiseaseLabel"],
        value_vars=NUMERIC_FEATURES,
        var_name="Feature",
        value_name="Value",
    )
    fig = px.histogram(
        melted,
        x="Value",
        color="HeartDiseaseLabel",
        facet_col="Feature",
        facet_col_wrap=3,
        barmode="overlay",
        opacity=0.65,
        color_discrete_map=COLOR_MAP,
        title="Numeric Feature Distributions by Heart Disease Status (KNN-Imputed)",
        height=720,
    )
    fig.update_xaxes(matches=None, showticklabels=True)
    fig.update_yaxes(matches=None)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(legend_title_text="Diagnosis")
    return _finalize_figure(fig, output_dir / "02_numeric_distributions.html", show)


def plot_categorical_vs_target(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create interactive grouped bar charts for categorical features and FastingBS."""
    features = CATEGORICAL_FEATURES + ["FastingBS"]
    plot_df = df[features + ["HeartDiseaseLabel"]].copy()
    plot_df["FastingBS"] = plot_df["FastingBS"].astype(str)

    melted = plot_df.melt(
        id_vars=["HeartDiseaseLabel"],
        value_vars=features,
        var_name="Feature",
        value_name="Category",
    )
    grouped = (
        melted.groupby(["Feature", "Category", "HeartDiseaseLabel"], as_index=False)
        .size()
        .rename(columns={"size": "Count"})
    )

    fig = px.bar(
        grouped,
        x="Category",
        y="Count",
        color="HeartDiseaseLabel",
        facet_col="Feature",
        facet_col_wrap=3,
        barmode="group",
        color_discrete_map=COLOR_MAP,
        title="Categorical Features & FastingBS vs Heart Disease",
        height=720,
    )
    fig.update_xaxes(matches=None, showticklabels=True)
    fig.update_yaxes(matches=None)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(legend_title_text="Diagnosis")
    return _finalize_figure(fig, output_dir / "03_categorical_vs_target.html", show)


def plot_numeric_boxplots(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create interactive boxplots for numeric features grouped by HeartDisease."""
    melted = df.melt(
        id_vars=["HeartDiseaseLabel"],
        value_vars=NUMERIC_FEATURES,
        var_name="Feature",
        value_name="Value",
    )
    fig = px.box(
        melted,
        x="HeartDiseaseLabel",
        y="Value",
        color="HeartDiseaseLabel",
        facet_col="Feature",
        facet_col_wrap=3,
        points="outliers",
        color_discrete_map=COLOR_MAP,
        title="Numeric Feature Boxplots & Outliers (KNN-Imputed)",
        height=720,
    )
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(legend_title_text="Diagnosis")
    return _finalize_figure(fig, output_dir / "04_boxplots_outliers.html", show)


def compute_correlations(
    encoded_train_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute the full correlation matrix and sorted feature correlations with HeartDisease."""
    corr_matrix = encoded_train_df.corr(numeric_only=True)
    target_corr = (
        corr_matrix[TARGET_COLUMN]
        .drop(index=TARGET_COLUMN)
        .sort_values(ascending=False)
    )
    return corr_matrix, target_corr


def print_correlation_summary(
    corr_matrix: pd.DataFrame, target_corr: pd.Series
) -> None:
    """Print sorted correlations with HeartDisease and the full correlation matrix."""
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print("\n=== Correlation with HeartDisease (Sorted) ===")
        print(target_corr.round(4).to_string())
        print("\n=== Full Correlation Matrix (Preprocessed Train Set) ===")
        print(corr_matrix.round(2))


def plot_correlation_heatmap(
    encoded_train_df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create an interactive Pearson correlation heatmap on the preprocessed train set."""
    corr_matrix, _ = compute_correlations(encoded_train_df)
    fig = px.imshow(
        corr_matrix.round(2),
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title="Feature Correlation Heatmap (Preprocessed Train Set)",
        height=750,
        width=900,
    )
    return _finalize_figure(fig, output_dir / "05_correlation_heatmap.html", show)


def plot_target_correlations(
    encoded_train_df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create an interactive horizontal bar chart of feature correlations with HeartDisease."""
    _, target_corr = compute_correlations(encoded_train_df)
    corr_df = target_corr.sort_values(ascending=True).reset_index()
    corr_df.columns = ["Feature", "Correlation"]

    fig = px.bar(
        corr_df,
        x="Correlation",
        y="Feature",
        orientation="h",
        color="Correlation",
        color_continuous_scale="RdBu_r",
        range_color=[-1, 1],
        text=corr_df["Correlation"].round(3).astype(str),
        title="Feature Correlations with HeartDisease (Preprocessed Train Set)",
        height=550,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_range=[-1, 1])
    return _finalize_figure(fig, output_dir / "07_target_correlation_bar.html", show)


def plot_age_vs_maxhr_scatter(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create an interactive scatter plot of Age vs MaxHR with clinical hover details."""
    fig = px.scatter(
        df,
        x="Age",
        y="MaxHR",
        color="HeartDiseaseLabel",
        size="Cholesterol",
        color_discrete_map=COLOR_MAP,
        hover_data=[
            "Sex",
            "ChestPainType",
            "RestingBP",
            "Cholesterol",
            "Oldpeak",
            "ST_Slope",
            "ExerciseAngina",
        ],
        opacity=0.75,
        title="Age vs MaxHR by Heart Disease Status (Marker Size = Cholesterol)",
        height=600,
    )
    fig.update_layout(legend_title_text="Diagnosis")
    return _finalize_figure(fig, output_dir / "06_age_vs_maxhr_scatter.html", show)


def _add_age_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Assign ordered age-group bins to smooth single-year noise in line charts."""
    bins = [25, 35, 40, 45, 50, 55, 60, 65, 70, 80]
    labels = [
        "25-34",
        "35-39",
        "40-44",
        "45-49",
        "50-54",
        "55-59",
        "60-64",
        "65-69",
        "70-79",
    ]
    grouped = df.copy()
    grouped["AgeGroup"] = pd.cut(
        grouped["Age"], bins=bins, labels=labels, right=False
    )
    return grouped


def plot_disease_rate_by_age_line(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create an interactive line chart of Heart Disease prevalence (%) across age groups."""
    age_df = _add_age_groups(df)
    summary = (
        age_df.groupby("AgeGroup", observed=False)
        .agg(
            PatientCount=(TARGET_COLUMN, "size"),
            DiseaseRate=(TARGET_COLUMN, "mean"),
        )
        .reset_index()
    )
    summary["DiseaseRatePct"] = (summary["DiseaseRate"] * 100.0).round(1)
    summary["AgeGroup"] = summary["AgeGroup"].astype(str)
    summary["Label"] = summary["DiseaseRatePct"].map(lambda v: f"{v:.1f}%")

    fig = px.line(
        summary,
        x="AgeGroup",
        y="DiseaseRatePct",
        markers=True,
        text="Label",
        hover_data={"PatientCount": True, "DiseaseRatePct": True, "Label": False},
        title="Heart Disease Prevalence (%) by Age Group",
        labels={
            "AgeGroup": "Age Group (Years)",
            "DiseaseRatePct": "Heart Disease Rate (%)",
        },
        height=520,
    )
    fig.update_traces(
        line={"color": "#E45756", "width": 3},
        marker={"size": 9},
        textposition="top center",
    )
    fig.update_layout(yaxis_range=[0, 105])
    return _finalize_figure(
        fig, output_dir / "08_heart_disease_rate_by_age_line.html", show
    )


def plot_clinical_trends_by_age_line(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create faceted line charts of mean clinical metrics across age groups."""
    age_df = _add_age_groups(df)
    metrics = ["RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
    means = (
        age_df.groupby(["AgeGroup", "HeartDiseaseLabel"], observed=False)[metrics]
        .mean()
        .reset_index()
    )
    means["AgeGroup"] = means["AgeGroup"].astype(str)
    melted = means.melt(
        id_vars=["AgeGroup", "HeartDiseaseLabel"],
        value_vars=metrics,
        var_name="Metric",
        value_name="MeanValue",
    )
    melted["MeanValue"] = melted["MeanValue"].round(2)

    fig = px.line(
        melted,
        x="AgeGroup",
        y="MeanValue",
        color="HeartDiseaseLabel",
        facet_col="Metric",
        facet_col_wrap=2,
        markers=True,
        color_discrete_map=COLOR_MAP,
        title="Mean Clinical Metrics by Age Group and Diagnosis (KNN-Imputed)",
        labels={"AgeGroup": "Age Group", "MeanValue": "Mean Value"},
        height=680,
    )
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_xaxes(matches="x", showticklabels=True)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(legend_title_text="Diagnosis")
    return _finalize_figure(
        fig, output_dir / "09_clinical_trends_by_age_line.html", show
    )


def plot_age_heart_disease_sunburst(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create an interactive sunburst chart of Heart Disease diagnosis by age group."""
    age_df = _add_age_groups(df)
    counts = (
        age_df.groupby(["HeartDiseaseLabel", "AgeGroup"], observed=False)
        .size()
        .reset_index(name="Count")
    )
    counts["AgeGroup"] = counts["AgeGroup"].astype(str)
    counts = counts[counts["Count"] > 0]

    fig = px.sunburst(
        counts,
        path=["HeartDiseaseLabel", "AgeGroup"],
        values="Count",
        color="HeartDiseaseLabel",
        color_discrete_map=COLOR_MAP,
        title="Age Group Breakdown by Heart Disease Diagnosis (Sunburst)",
        height=650,
    )
    fig.update_traces(textinfo="label+value+percent parent")
    return _finalize_figure(
        fig, output_dir / "10_age_heart_disease_sunburst.html", show
    )


def plot_heart_disease_maxhr_violin(
    df: pd.DataFrame, output_dir: Path, show: bool
) -> tuple[Path, go.Figure]:
    """Create an interactive violin plot comparing MaxHR by Heart Disease status."""
    fig = px.violin(
        df,
        x="HeartDiseaseLabel",
        y="MaxHR",
        color="HeartDiseaseLabel",
        box=True,
        points="outliers",
        color_discrete_map=COLOR_MAP,
        title="MaxHR Distribution by Heart Disease Diagnosis (Violin Plot)",
        labels={"HeartDiseaseLabel": "Diagnosis", "MaxHR": "Max Heart Rate (bpm)"},
        height=560,
    )
    fig.update_layout(legend_title_text="Diagnosis")
    return _finalize_figure(
        fig, output_dir / "11_heart_disease_maxhr_violin.html", show
    )


def build_dashboard_html(
    figures: list[tuple[Path, go.Figure]], out_path: Path
) -> Path:
    """Combine all interactive Plotly figures into a single self-contained HTML dashboard."""
    nav_links = []
    sections = []
    for idx, (path, fig) in enumerate(figures):
        chart_id = f"chart-{idx + 1}"
        title = fig.layout.title.text or path.stem
        nav_links.append(f'<a href="#{chart_id}">{idx + 1}. {title}</a>')
        fragment = pio.to_html(
            fig,
            full_html=False,
            include_plotlyjs=True if idx == 0 else False,
            config={"responsive": True},
        )
        sections.append(
            f'<section id="{chart_id}" class="card">{fragment}</section>'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Heart Disease Prediction — EDA Dashboard</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 0;
      padding: 24px;
      background: #f5f7fb;
      color: #1f2937;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{ margin-bottom: 20px; }}
    h1 {{ margin: 0 0 8px 0; font-size: 1.75rem; }}
    p.subtitle {{ margin: 0; color: #4b5563; }}
    nav.toc {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 16px 0 24px 0;
    }}
    nav.toc a {{
      background: #ffffff;
      border: 1px solid #d1d5db;
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 0.85rem;
      color: #1d4ed8;
      text-decoration: none;
    }}
    nav.toc a:hover {{ background: #eff6ff; }}
    .card {{
      background: #ffffff;
      border: 1px solid #e5e7eb;
      border-radius: 10px;
      padding: 16px;
      margin-bottom: 24px;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.06);
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Heart Disease Prediction — Interactive EDA Dashboard</h1>
      <p class="subtitle">All {len(figures)} interactive Plotly Express visualizations (KNN-imputed numeric features + preprocessed training correlations).</p>
      <nav class="toc">{"".join(nav_links)}</nav>
    </header>
    {"".join(sections)}
  </div>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path


def generate_all_plots(
    filepath: str | Path = "heart.csv",
    output_dir: str | Path = "visualizations",
    show: bool = False,
    prepared_data: tuple[pd.DataFrame, pd.DataFrame] | None = None,
) -> list[Path]:
    """Generate all interactive Plotly Express HTML files and a combined dashboard.html."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    readable_df, encoded_train_df = (
        prepared_data
        if prepared_data is not None
        else prepare_visualization_data(filepath)
    )

    built = [
        plot_target_distribution(readable_df, out_dir, False),
        plot_numeric_distributions(readable_df, out_dir, False),
        plot_categorical_vs_target(readable_df, out_dir, False),
        plot_numeric_boxplots(readable_df, out_dir, False),
        plot_correlation_heatmap(encoded_train_df, out_dir, False),
        plot_age_vs_maxhr_scatter(readable_df, out_dir, False),
        plot_target_correlations(encoded_train_df, out_dir, False),
        plot_disease_rate_by_age_line(readable_df, out_dir, False),
        plot_clinical_trends_by_age_line(readable_df, out_dir, False),
        plot_age_heart_disease_sunburst(readable_df, out_dir, False),
        plot_heart_disease_maxhr_violin(readable_df, out_dir, False),
    ]
    dashboard_path = build_dashboard_html(built, out_dir / "dashboard.html")
    if show:
        webbrowser.open(dashboard_path.resolve().as_uri())
    return [path for path, _ in built] + [dashboard_path]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for generating interactive visualizations."""
    parser = argparse.ArgumentParser(
        description="Generate interactive Plotly Express visualizations for the Heart Disease dataset."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="heart.csv",
        help="Path to the raw CSV dataset (default: heart.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="visualizations",
        help="Directory to save interactive HTML plots (default: visualizations).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open interactive figures in the browser while saving.",
    )
    return parser.parse_args()


def main() -> None:
    """Compute correlations, print summary tables, and generate all visualizations."""
    args = parse_args()
    prepared_data = prepare_visualization_data(args.input)
    _, encoded_train_df = prepared_data

    corr_matrix, target_corr = compute_correlations(encoded_train_df)
    print_correlation_summary(corr_matrix, target_corr)

    saved = generate_all_plots(
        filepath=args.input,
        output_dir=args.output_dir,
        show=args.show,
        prepared_data=prepared_data,
    )
    print(f"\nGenerated {len(saved)} interactive HTML visualizations in {Path(args.output_dir).resolve()}:")
    for path in saved:
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
