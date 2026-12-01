"""
Statistical Hypothesis Testing Framework for Real-World Data Analysis

Demonstration dataset: Wine Recognition dataset from scikit-learn.
Tests:
1. One-way ANOVA: alcohol measurements across three cultivars.
2. Pearson correlation: flavanoids versus total phenols.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_wine
from statsmodels.stats.multicomp import pairwise_tukeyhsd


ALPHA = 0.05
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def interpret_result(p_value, alpha=ALPHA):
    """Return the hypothesis-test decision for the selected significance level."""
    if p_value <= alpha:
        return "Reject H0: evidence against H0."
    return "Fail to reject H0: insufficient evidence."


def load_and_validate_data():
    """Load the Wine dataset and perform basic validation."""
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    df["cultivar"] = df["target"].map(
        {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
    )

    selected_columns = [
        "alcohol", "malic_acid", "flavanoids",
        "total_phenols", "color_intensity"
    ]

    print("DATA LOADING AND VALIDATION")
    print("Dataset shape:", df.shape)
    print(
        "Samples:", df.shape[0],
        "| Features:", len(wine.feature_names),
        "| Classes:", df["cultivar"].nunique()
    )
    print("Missing values in dataset:", int(df.isna().sum().sum()))
    print(
        "Analysis variables numeric:",
        all(pd.api.types.is_numeric_dtype(df[column])
            for column in selected_columns)
    )
    print("\nCultivar counts:")
    print(df["cultivar"].value_counts().sort_index().to_string())

    return df, selected_columns


def exploratory_data_analysis(df, selected_columns):
    """Print descriptive summaries and save exploratory plots."""
    print("\nEXPLORATORY DATA ANALYSIS")
    print("\nAlcohol descriptive statistics:")
    print(df["alcohol"].describe().round(3).to_string())

    print("\nAlcohol summary by cultivar:")
    print(
        df.groupby("cultivar")["alcohol"]
        .agg(["count", "mean", "std"])
        .round(3)
    )

    plt.figure(figsize=(8, 5))
    for name, group in df.groupby("cultivar"):
        plt.hist(group["alcohol"], bins=12, alpha=0.45, label=name)
    plt.xlabel("Alcohol measurement")
    plt.ylabel("Frequency")
    plt.title("Alcohol distributions by cultivar")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_histogram.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    cultivar_groups = [
        group["alcohol"].values
        for _, group in df.groupby("cultivar")
    ]
    plt.boxplot(
        cultivar_groups,
        labels=["Cultivar 1", "Cultivar 2", "Cultivar 3"]
    )
    plt.ylabel("Alcohol measurement")
    plt.title("Alcohol distribution across cultivars")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_boxplot.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        df[selected_columns].corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )
    plt.title("Correlation matrix of selected chemical variables")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "fig_heatmap.png", dpi=200)
    plt.close()


def check_assumptions(groups):
    """Run Shapiro-Wilk normality checks and Levene variance test."""
    print("\nASSUMPTION CHECKING")
    for index, group in enumerate(groups, start=1):
        statistic, p_value = stats.shapiro(group)
        print(
            f"Shapiro-Wilk Cultivar {index}: "
            f"W = {statistic:.4f}, p = {p_value:.4f}"
        )

    levene_stat, levene_p = stats.levene(*groups, center="median")
    print(
        f"Levene test: statistic = {levene_stat:.4f}, "
        f"p = {levene_p:.4f}"
    )


def perform_statistical_tests(df, groups):
    """Run ANOVA, Tukey HSD, and Pearson correlation."""
    print("\nHYPOTHESES")
    print("Test 1: One-way ANOVA (alcohol by cultivar)")
    print("H0: mu1 = mu2 = mu3; H1: at least one mean differs")
    print("Test 2: Pearson correlation (flavanoids, total_phenols)")
    print("H0: rho = 0; H1: rho != 0")
    print("Significance level alpha =", ALPHA)

    print("\nSTATISTICAL TESTING")
    f_statistic, anova_p = stats.f_oneway(*groups)
    print(
        f"ANOVA: F(2,175) = {f_statistic:.4f}, "
        f"p = {anova_p:.3e}"
    )

    grand_mean = df["alcohol"].mean()
    ss_between = sum(
        len(group) * (group.mean() - grand_mean) ** 2
        for group in groups
    )
    ss_total = ((df["alcohol"] - grand_mean) ** 2).sum()
    eta_squared = ss_between / ss_total
    print(f"Eta-squared = {eta_squared:.4f}")

    tukey_result = pairwise_tukeyhsd(
        endog=df["alcohol"],
        groups=df["cultivar"],
        alpha=ALPHA
    )
    print("\nTukey HSD:")
    print(tukey_result)

    correlation_r, correlation_p = stats.pearsonr(
        df["flavanoids"], df["total_phenols"]
    )
    print(
        f"\nPearson r = {correlation_r:.4f}, "
        f"p = {correlation_p:.3e}"
    )

    print("\nINTERPRETATION AND REPORTING")
    print("ANOVA       :", interpret_result(anova_p))
    print("Correlation :", interpret_result(correlation_p))
    print(
        f"Effect sizes: eta-squared = {eta_squared:.4f}, "
        f"r = {correlation_r:.4f}"
    )
    print("Report association; do not claim causation.")

    return {
        "anova_f": f_statistic,
        "anova_p": anova_p,
        "eta_squared": eta_squared,
        "pearson_r": correlation_r,
        "pearson_p": correlation_p,
    }


def main():
    df, selected_columns = load_and_validate_data()
    exploratory_data_analysis(df, selected_columns)

    groups = [
        group["alcohol"].values
        for _, group in df.groupby("target")
    ]

    check_assumptions(groups)
    results = perform_statistical_tests(df, groups)

    print("\nPlots saved in:", RESULTS_DIR)
    print("Analysis complete.")
    return results


if __name__ == "__main__":
    main()
