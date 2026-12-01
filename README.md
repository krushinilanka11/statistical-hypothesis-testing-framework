# Statistical Hypothesis Testing Framework

A runnable Python project that demonstrates statistical hypothesis testing using the Wine Recognition dataset included with scikit-learn.

## What the program does

1. Loads the Wine Recognition dataset (178 samples, 13 numerical features, 3 cultivar classes).
2. Checks dataset dimensions, missing values, numeric columns and class counts.
3. Produces descriptive statistics and group summaries.
4. Checks group normality with Shapiro-Wilk and variance homogeneity with Levene's test.
5. Compares mean alcohol measurements across the three cultivars using one-way ANOVA.
6. Performs Tukey's HSD post-hoc comparisons.
7. Measures the relationship between flavanoids and total phenols using Pearson correlation.
8. Prints test statistics, p-values, effect sizes and decisions.
9. Saves three plots in `results/`: a histogram, a box plot and a correlation heat map.

## Requirements

- Python 3.9 or newer
- Internet access for the initial installation of Python packages

## Run locally

Open a terminal in this project folder and run:

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the project:

```bash
python src/statistical_hypothesis_testing.py
```

The dataset is loaded directly through scikit-learn; no separate CSV download is needed. Generated charts are saved in the `results/` folder.

## Main demonstration results

At significance level α = 0.05, the project report records:

- One-way ANOVA: F(2, 175) = 135.0776, p = 3.320e-36, η² = 0.6069.
- Pearson correlation (flavanoids vs total phenols): r = 0.8646, p = 1.756e-54.

These results apply to this demonstration dataset. Correlation does not establish causation.

## Authors

G. Rojee and L. Krushini  
Statistics for Machine Learning  
CSE – Cyber Security
