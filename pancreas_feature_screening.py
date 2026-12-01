import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


SOURCE_CSV = Path(r"C:\Users\nacho\Downloads\Debernardi et al 2020 data.csv")
BASE_DIR = Path(r"C:\Users\nacho\.copilot\chats\829ff6ff-7dca-4a67-bbc6-5cb66158c659")
OUTPUT_DIR = BASE_DIR / "pancreas_analysis_outputs"


def cramer_v(df: pd.DataFrame, feature: str, target: str) -> float:
    contingency = pd.crosstab(df[feature], df[target])
    if contingency.empty:
        return 0.0
    observed = contingency.to_numpy(dtype=float)
    n = observed.sum()
    if n == 0:
        return 0.0
    row_sum = observed.sum(axis=1).reshape(-1, 1)
    col_sum = observed.sum(axis=0).reshape(1, -1)
    expected = (row_sum @ col_sum) / n
    non_zero = expected > 0
    chi2 = ((observed - expected) ** 2 / expected)[non_zero].sum()
    r, k = observed.shape
    denominator = min(k - 1, r - 1)
    if denominator <= 0:
        return 0.0
    return float(math.sqrt((chi2 / n) / denominator))


def safe_cv(std_value: float, mean_value: float) -> float:
    if pd.isna(std_value) or pd.isna(mean_value):
        return float("nan")
    if mean_value == 0:
        return float("nan")
    return float(std_value / abs(mean_value))


def format_stage(value: object) -> object:
    if pd.isna(value):
        return np.nan
    return str(value).strip().upper()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    raw_copy = OUTPUT_DIR / "debernardi_2020_raw_copy.csv"
    shutil.copy2(SOURCE_CSV, raw_copy)

    df = pd.read_csv(raw_copy, na_values=["", " ", "NA", "N/A", "na", "n/a"])
    df.columns = [col.strip().lower() for col in df.columns]

    object_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in object_cols:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA})

    numeric_columns = [
        "age",
        "plasma_ca19_9",
        "creatinine",
        "lyve1",
        "reg1b",
        "tff1",
        "reg1a",
    ]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
    df["sex"] = df["sex"].str.upper()
    df["stage"] = df["stage"].map(format_stage)
    df["target_cancer"] = (df["diagnosis"] == 3).astype(int)
    early_stages = {"I", "IA", "IB", "II", "IIA", "IIB"}
    df["target_early_stage"] = np.where(
        df["target_cancer"] == 1,
        df["stage"].isin(early_stages).astype(int),
        np.nan,
    )

    homogeneous_path = OUTPUT_DIR / "debernardi_2020_homogeneous.csv"
    df.to_csv(homogeneous_path, index=False)

    missingness = df.isna().mean().rename_axis("feature").reset_index(name="missing_ratio")

    numeric_stats = []
    for col in numeric_columns:
        series = df[col]
        std_val = float(series.std(ddof=1))
        mean_val = float(series.mean())
        cv_val = safe_cv(std_val, mean_val)
        n_non_null = int(series.notna().sum())

        cancer = df.loc[df["target_cancer"] == 1, col]
        non_cancer = df.loc[df["target_cancer"] == 0, col]
        mean_cancer = float(cancer.mean())
        mean_non_cancer = float(non_cancer.mean())
        std_cancer = float(cancer.std(ddof=1))
        std_non_cancer = float(non_cancer.std(ddof=1))
        n_cancer = int(cancer.notna().sum())
        n_non_cancer = int(non_cancer.notna().sum())
        pooled_num = ((n_cancer - 1) * (std_cancer**2)) + ((n_non_cancer - 1) * (std_non_cancer**2))
        pooled_den = max(n_cancer + n_non_cancer - 2, 1)
        pooled_std = math.sqrt(pooled_num / pooled_den) if pooled_num >= 0 else float("nan")
        smd = abs(mean_cancer - mean_non_cancer) / pooled_std if pooled_std and not math.isnan(pooled_std) else float("nan")

        point_biserial = float(df[[col, "target_cancer"]].dropna().corr().iloc[0, 1])
        missing_ratio = float(series.isna().mean())

        numeric_stats.append(
            {
                "feature": col,
                "n_non_null": n_non_null,
                "missing_ratio": missing_ratio,
                "mean": mean_val,
                "std_dev": std_val,
                "coef_variation": cv_val,
                "mean_cancer": mean_cancer,
                "mean_non_cancer": mean_non_cancer,
                "abs_smd_cancer_vs_non_cancer": smd,
                "abs_pointbiserial_correlation": abs(point_biserial),
            }
        )

    numeric_df = pd.DataFrame(numeric_stats)

    categorical_features = ["sex", "patient_cohort", "sample_origin", "benign_sample_diagnosis"]
    categorical_stats = []
    for col in categorical_features:
        non_null_df = df[[col, "target_cancer"]].dropna()
        missing_ratio = float(df[col].isna().mean())
        unique_levels = int(non_null_df[col].nunique()) if not non_null_df.empty else 0
        c_v = cramer_v(non_null_df, col, "target_cancer") if not non_null_df.empty else 0.0
        categorical_stats.append(
            {
                "feature": col,
                "missing_ratio": missing_ratio,
                "n_unique_levels": unique_levels,
                "cramers_v_vs_target_cancer": c_v,
            }
        )
    categorical_df = pd.DataFrame(categorical_stats)

    numeric_for_score = numeric_df.copy()
    numeric_for_score["valid_for_model"] = (
        (numeric_for_score["missing_ratio"] <= 0.35)
        & numeric_for_score["std_dev"].notna()
        & (numeric_for_score["std_dev"] > 0)
    )
    score_base = numeric_for_score[numeric_for_score["valid_for_model"]].copy()
    for score_col in ["abs_smd_cancer_vs_non_cancer", "abs_pointbiserial_correlation"]:
        min_v = score_base[score_col].min()
        max_v = score_base[score_col].max()
        if pd.isna(min_v) or pd.isna(max_v) or max_v == min_v:
            score_base[f"{score_col}_norm"] = 0.0
        else:
            score_base[f"{score_col}_norm"] = (score_base[score_col] - min_v) / (max_v - min_v)
    score_base["score"] = (
        0.50 * score_base["abs_smd_cancer_vs_non_cancer_norm"]
        + 0.35 * score_base["abs_pointbiserial_correlation_norm"]
        + 0.15 * (1.0 - score_base["missing_ratio"])
    )
    score_base = score_base.sort_values("score", ascending=False).reset_index(drop=True)

    selected_numeric = score_base.head(5)["feature"].tolist()
    categorical_valid = categorical_df[categorical_df["missing_ratio"] <= 0.35].copy()
    categorical_valid = categorical_valid.sort_values("cramers_v_vs_target_cancer", ascending=False)
    selected_categorical = categorical_valid.head(2)["feature"].tolist()
    selected_features = selected_numeric + selected_categorical

    selected_df = pd.DataFrame(
        {
            "selected_feature": selected_features,
            "feature_type": ["numeric"] * len(selected_numeric) + ["categorical"] * len(selected_categorical),
            "selection_criterion": (
                ["top score (SMD + point-biserial + low missingness)"] * len(selected_numeric)
                + ["top Cramer's V with acceptable missingness"] * len(selected_categorical)
            ),
        }
    )

    numeric_df.sort_values("std_dev", ascending=False).to_csv(
        OUTPUT_DIR / "numeric_feature_screening.csv", index=False
    )
    categorical_df.sort_values("cramers_v_vs_target_cancer", ascending=False).to_csv(
        OUTPUT_DIR / "categorical_feature_screening.csv", index=False
    )
    score_base.to_csv(OUTPUT_DIR / "numeric_feature_score_ranking.csv", index=False)
    selected_df.to_csv(OUTPUT_DIR / "selected_features_for_modeling.csv", index=False)
    missingness.sort_values("missing_ratio", ascending=False).to_csv(
        OUTPUT_DIR / "missingness_report.csv", index=False
    )

    top_numeric = score_base.head(7).copy()
    top_cat = categorical_df.sort_values("cramers_v_vs_target_cancer", ascending=False).head(4).copy()

    latex_report = OUTPUT_DIR / "pancreas_variable_analysis_report.tex"
    latex_content = rf"""
\documentclass[11pt]{{article}}
\usepackage[english]{{babel}}
\usepackage[utf8]{{inputenc}}
\usepackage{{booktabs}}
\usepackage{{geometry}}
\geometry{{margin=2.2cm}}
\title{{Exploratory analysis and feature screening\\
Early detection of pancreatic cancer}}
\author{{Automated analysis with Python/Pandas}}
\date{{\today}}

\begin{{document}}
\maketitle

\section*{{1. Objective}}
This was a \textbf{{strictly exploratory}} analysis to standardize the dataset and obtain an initial set of candidate variables for later logistic-regression and machine-learning models. No predictive models were trained in this stage.

\section*{{2. Original dataset protection}}
The analysis ran on a copied file:
\begin{{itemize}}
  \item Original file: \texttt{{{SOURCE_CSV.as_posix()}}}
  \item Working copy: \texttt{{{raw_copy.as_posix()}}}
\end{{itemize}}

\section*{{3. Standardization steps (Pandas)}}
\begin{{enumerate}}
  \item Normalization of column names to lowercase.
  \item Whitespace cleanup and missing-value normalization (NA).
  \item Numeric conversion for quantitative variables: age, CA19-9, creatinine, LYVE1, REG1B, TFF1, and REG1A.
  \item Standardization of categorical fields (\texttt{{sex}}, \texttt{{stage}}).
  \item Definition of binary screening target:
  \[
  \texttt{{target\_cancer}} = 1 \;\text{{if}}\; \texttt{{diagnosis}} = 3,\; 0 \text{{otherwise.}}
  \]
\end{{enumerate}}

\section*{{4. Feature-screening methods}}
Complementary methods were applied:
\begin{{itemize}}
  \item \textbf{{Data quality}}: missing-value ratio per variable.
  \item \textbf{{Dispersion}}: standard deviation and coefficient of variation (CV).
  \item \textbf{{Class separation}}: standardized mean difference (SMD) between cancer vs non-cancer.
  \item \textbf{{Initial linear association}}: absolute point-biserial correlation with \texttt{{target\_cancer}}.
  \item \textbf{{Categorical association}}: Cramér's V against \texttt{{target\_cancer}}.
\end{{itemize}}

\section*{{5. Main numeric results}}
\subsection*{{5.1 Initial ranking by combined score}}
\begin{{center}}
\begin{{tabular}}{{lrrrr}}
\toprule
Variable & Score & SMD abs. & Corr abs. & Missing \\
\midrule
"""

    for _, row in top_numeric.iterrows():
        latex_content += (
            f"{row['feature']} & {row['score']:.4f} & {row['abs_smd_cancer_vs_non_cancer']:.4f} & "
            f"{row['abs_pointbiserial_correlation']:.4f} & {row['missing_ratio']:.4f} \\\\\n"
        )

    latex_content += r"""\bottomrule
\end{tabular}
\end{center}

\subsection*{5.2 Categorical variables (Cramér's V)}
\begin{center}
\begin{tabular}{lrrr}
\toprule
Variable & Cramér's V & Missing & Levels \\
\midrule
"""

    for _, row in top_cat.iterrows():
        latex_content += (
            f"{row['feature']} & {row['cramers_v_vs_target_cancer']:.4f} & "
            f"{row['missing_ratio']:.4f} & {int(row['n_unique_levels'])} \\\\\n"
        )

    latex_content += r"""\bottomrule
\end{tabular}
\end{center}

\section*{6. Proposed feature set (pre-modeling)}
The following set is proposed for the next modeling stage:
\begin{itemize}
"""
    for feat in selected_features:
        latex_content += f"  \\item \\texttt{{{feat}}}\n"

    latex_content += r"""\end{itemize}

\noindent
\textbf{Methodological note:} this set is a preliminary selection based on univariate screening and data quality criteria. Before training predictive models, validate multicollinearity, resampling stability, and stratified cross-validation performance.

\section*{7. Generated files}
\begin{itemize}
  \item \texttt{debernardi\_2020\_homogeneous.csv}
  \item \texttt{missingness\_report.csv}
  \item \texttt{numeric\_feature\_screening.csv}
  \item \texttt{categorical\_feature\_screening.csv}
  \item \texttt{numeric\_feature\_score\_ranking.csv}
  \item \texttt{selected\_features\_for\_modeling.csv}
  \item \texttt{pancreas\_variable\_analysis\_report.tex}
\end{itemize}

\end{document}
"""

    latex_report.write_text(latex_content, encoding="utf-8")

    print(f"Analysis completed. Outputs in: {OUTPUT_DIR}")
    print("Selected features:", ", ".join(selected_features))


if __name__ == "__main__":
    main()
