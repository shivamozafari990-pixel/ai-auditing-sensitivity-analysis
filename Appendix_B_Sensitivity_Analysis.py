# -*- coding: utf-8 -*-
"""
Appendix B — Sensitivity analysis after restoring Q4
Data: 108 complete cases; items Q1, Q3, Q4, Q5, Q7–Q17
Extraction: iterative principal-axis factoring (PAF) from each correlation matrix
Rotation: oblimin
Matrices: Pearson and polychoric
Variance reporting: total extracted common variance is calculated from
unrotated PAF loadings before oblimin rotation; rotated pattern SS is
reported descriptively only and is not treated as additive variance.
 
Place this script in the same folder as the supplied raw Excel workbook.
Required packages:
    pip install numpy pandas scipy openpyxl factor_analyzer
"""
 
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2, multivariate_normal
from scipy.optimize import minimize_scalar
from factor_analyzer import Rotator
 
 
# ---------------------------------------------------------------------
# 1. Input and item selection
# ---------------------------------------------------------------------
FILE_NAME = "raw_data.xlsx"
SHEET_NAME = "Results"
OUTPUT_FILE = "Appendix_B_Sensitivity_Analysis.xlsx"
 
file_path = Path(__file__).resolve().parent / FILE_NAME
if not file_path.exists():
    raise FileNotFoundError(
        f"Excel file not found: {file_path}\n"
        "Place the Excel file in the same folder as this script, "
        "or edit FILE_NAME."
    )
 
df = pd.read_excel(file_path, sheet_name=SHEET_NAME)
 
if df.shape[1] < 39:
    raise ValueError(
        f"Expected at least 39 columns in sheet '{SHEET_NAME}', "
        f"but found {df.shape[1]}."
    )
 
# The 30 questionnaire items occupy Excel columns J:AM (zero-based 9:39).
# Select Q1, Q3, Q4, Q5, and Q7–Q17.
item_positions = [0, 2, 3, 4] + list(range(6, 17))
item_names = [
    "Q1", "Q3", "Q4", "Q5", "Q7", "Q8", "Q9", "Q10",
    "Q11", "Q12", "Q13", "Q14", "Q15", "Q16", "Q17"
]
 
item_block = df.iloc[:, 9:39].copy()
if item_block.shape[1] != 30:
    raise ValueError(f"Expected 30 item columns; found {item_block.shape[1]}.")
 
X_text = item_block.iloc[:, item_positions].copy()
X_text.columns = item_names
 
likert_mapping = {
    "کاملاً مخالفم": 1,
    "مخالفم": 2,
    "نظری ندارم": 3,
    "موافقم": 4,
    "کاملاً موافقم": 5,
}
 
# Normalize whitespace without changing response meaning.
for col in X_text.columns:
    X_text[col] = X_text[col].map(
        lambda v: v.strip() if isinstance(v, str) else v
    )
 
X = X_text.replace(likert_mapping)
X = X.apply(pd.to_numeric, errors="coerce")
 
# Fail rather than silently treating an unexpected text value as missing.
unknown_mask = X_text.notna() & X.isna()
if unknown_mask.any().any():
    bad = {
        col: sorted(X_text.loc[unknown_mask[col], col].astype(str).unique())
        for col in X_text.columns if unknown_mask[col].any()
    }
    raise ValueError(f"Unrecognized response labels were found: {bad}")
 
n_before = len(X)
X = X.dropna().reset_index(drop=True).astype(int)
 
if X.shape != (108, 15):
    raise ValueError(
        f"Expected 108 complete cases and 15 items; got {X.shape[0]} "
        f"complete cases and {X.shape[1]} items."
    )
 
if not X.isin([1, 2, 3, 4, 5]).all().all():
    raise ValueError("Responses must be coded from 1 to 5.")
 
# Empty response categories are allowed. For example, Q4 has no response
# in category 1 in the supplied raw data. The category is retained as a
# zero-frequency category in the ordinal thresholds and contingency table.
category_counts = {
    col: X[col].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    for col in X.columns
}
 
 
# ---------------------------------------------------------------------
# 2. Polychoric correlation
# ---------------------------------------------------------------------
def polychoric_correlation(x, y, seed=20261230):
    """Two-step ML polychoric correlation for 5-category ordinal items."""
    x = np.asarray(x, dtype=int)
    y = np.asarray(y, dtype=int)
    categories = np.array([1, 2, 3, 4, 5])
 
    px = np.array([(x == k).mean() for k in categories], dtype=float)
    py = np.array([(y == k).mean() for k in categories], dtype=float)
 
    # Marginal thresholds. Repeated thresholds correctly represent
    # categories with zero observed frequency.
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = norm.ppf(np.cumsum(px)[:-1])
        ty = norm.ppf(np.cumsum(py)[:-1])
 
    table = (
        pd.crosstab(x, y)
        .reindex(index=categories, columns=categories, fill_value=0)
        .to_numpy(dtype=float)
    )
    observed = table / table.sum()
 
    def negative_log_likelihood(rho):
        cov = np.array([[1.0, rho], [rho, 1.0]])
        # Cumulative probabilities at the four cut-points for each item.
        cdf = np.zeros((6, 6), dtype=float)
 
        for i in range(1, 5):
            for j in range(1, 5):
                cdf[i, j] = multivariate_normal.cdf(
                    [tx[i - 1], ty[j - 1]],
                    mean=[0.0, 0.0],
                    cov=cov,
                    maxpts=1_000_000,
                    abseps=1e-8,
                    releps=1e-8,
                    rng=np.random.default_rng(seed),
                )
 
        for i in range(1, 5):
            cdf[i, 5] = norm.cdf(tx[i - 1])
        for j in range(1, 5):
            cdf[5, j] = norm.cdf(ty[j - 1])
        cdf[5, 5] = 1.0
 
        probabilities = (
            cdf[1:, 1:]
            - cdf[:-1, 1:]
            - cdf[1:, :-1]
            + cdf[:-1, :-1]
        )
        probabilities = np.clip(probabilities, 1e-14, None)
        return -np.sum(observed * np.log(probabilities))
 
    result = minimize_scalar(
        negative_log_likelihood,
        bounds=(-0.95, 0.95),
        method="bounded",
        options={"xatol": 1e-7},
    )
    if not result.success or not np.isfinite(result.x):
        raise RuntimeError("Polychoric correlation estimation failed.")
    return float(result.x)
 
 
def polychoric_matrix(data):
    names = list(data.columns)
    p = len(names)
    matrix = np.eye(p, dtype=float)
 
    for i in range(p):
        for j in range(i):
            r = polychoric_correlation(data.iloc[:, i], data.iloc[:, j])
            matrix[i, j] = matrix[j, i] = r
 
    return pd.DataFrame(matrix, index=names, columns=names)
 
 
R_pearson = X.corr(method="pearson")
R_polychoric = polychoric_matrix(X)
 
 
# ---------------------------------------------------------------------
# 3. KMO and Bartlett's test
# ---------------------------------------------------------------------
def kmo_bartlett(R, n_obs):
    R = np.asarray(R, dtype=float)
    if not np.allclose(R, R.T, atol=1e-8):
        raise ValueError("Correlation matrix is not symmetric.")
 
    eigenvalues = np.linalg.eigvalsh(R)
    if eigenvalues.min() <= 0:
        raise ValueError(
            "Correlation matrix is not positive definite; "
            f"minimum eigenvalue={eigenvalues.min():.8f}."
        )
 
    inverse_R = np.linalg.inv(R)
    partial = -inverse_R / np.sqrt(
        np.outer(np.diag(inverse_R), np.diag(inverse_R))
    )
    np.fill_diagonal(partial, 0.0)
 
    correlations = R.copy()
    np.fill_diagonal(correlations, 0.0)
 
    r2 = np.sum(correlations ** 2)
    partial2 = np.sum(partial ** 2)
    kmo = r2 / (r2 + partial2)
 
    p = R.shape[0]
    sign, logdet = np.linalg.slogdet(R)
    if sign <= 0:
        raise ValueError("Correlation matrix determinant is not positive.")
 
    bartlett = -(n_obs - 1 - (2 * p + 5) / 6) * logdet
    df_bartlett = p * (p - 1) // 2
    p_value = chi2.sf(bartlett, df_bartlett)
 
    return {
        "KMO": float(kmo),
        "Bartlett_chi_square": float(bartlett),
        "Bartlett_df": int(df_bartlett),
        "Bartlett_p": float(p_value),
        "determinant": float(np.exp(logdet)),
        "minimum_eigenvalue": float(eigenvalues.min()),
    }
 
 
# ---------------------------------------------------------------------
# 4. Three-factor principal factor analysis with oblimin rotation
# ---------------------------------------------------------------------
def fit_paf(R, item_names):
    """Principal-axis factoring (PAF) from a correlation matrix, then oblimin rotation."""
    R = np.asarray(R, dtype=float)
    p = R.shape[0]
    n_factors = 3
 
    if R.shape != (p, p) or not np.allclose(R, R.T, atol=1e-8):
        raise ValueError("PAF requires a square, symmetric correlation matrix.")
 
    # Initialize communalities with squared multiple correlations.
    inverse_R = np.linalg.inv(R)
    communalities = np.clip(1.0 - 1.0 / np.diag(inverse_R), 0.005, 0.999)
 
    tolerance = 1e-7
    max_iterations = 1000
    converged = False
 
    for iteration in range(1, max_iterations + 1):
        reduced_R = R.copy()
        np.fill_diagonal(reduced_R, communalities)
 
        eigenvalues, eigenvectors = np.linalg.eigh(reduced_R)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order][:n_factors]
        eigenvectors = eigenvectors[:, order][:, :n_factors]
 
        if np.any(eigenvalues <= 0):
            raise ValueError(
                "The reduced correlation matrix does not contain "
                "three positive roots for the requested PAF solution."
            )
 
        unrotated = eigenvectors @ np.diag(np.sqrt(eigenvalues))
        updated = np.clip(np.sum(unrotated ** 2, axis=1), 0.005, 0.999)
 
        if np.max(np.abs(updated - communalities)) < tolerance:
            communalities = updated
            converged = True
            break
        communalities = updated
 
    if not converged:
        raise RuntimeError(
            f"PAF communalities did not converge in {max_iterations} iterations."
        )
 
    # Final unrotated loadings at convergence.
    reduced_R = R.copy()
    np.fill_diagonal(reduced_R, communalities)
    eigenvalues, eigenvectors = np.linalg.eigh(reduced_R)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order][:n_factors]
    eigenvectors = eigenvectors[:, order][:, :n_factors]
 
    if np.any(eigenvalues <= 0):
        raise ValueError("Final PAF solution has fewer than three positive roots.")
 
    unrotated = eigenvectors @ np.diag(np.sqrt(eigenvalues))
 
    rotator = Rotator(method="oblimin")
    pattern = np.asarray(rotator.fit_transform(unrotated), dtype=float)
    phi = np.asarray(rotator.phi_, dtype=float) if rotator.phi_ is not None else np.eye(3)
 
    # Validate the oblique factor-correlation matrix.
    if not np.allclose(phi, phi.T, atol=1e-7):
        raise ValueError("The factor-correlation matrix (Phi) is not symmetric.")
    if not np.allclose(np.diag(phi), 1.0, atol=1e-6):
        raise ValueError("The diagonal of the factor-correlation matrix (Phi) must equal 1.")
    if np.linalg.eigvalsh(phi).min() <= 0:
        raise ValueError("The factor-correlation matrix (Phi) is not positive definite.")
 
    communalities_final = np.diag(pattern @ phi @ pattern.T)
 
    # With oblimin (oblique) rotation, sums of squared pattern loadings
    # are not additive factor-specific variance contributions. Therefore,
    # report total extracted common variance from the UNROTATED PAF
    # loadings, before oblique rotation.
    extracted_variance_ss = float(np.sum(unrotated ** 2))
    extracted_variance_percent = extracted_variance_ss / len(item_names) * 100
 
    # Pattern SS is retained only as a descriptive diagnostic; it is not
    # interpreted as an additive percentage of explained variance.
    pattern_ss = np.sum(pattern ** 2, axis=0)
    total_pattern_ss = float(pattern_ss.sum())
 
    loadings_table = pd.DataFrame(
        pattern, index=item_names,
        columns=["Factor 1", "Factor 2", "Factor 3"]
    )
    communality_table = pd.DataFrame(
        {"Communality_h2": communalities_final}, index=item_names
    )
    phi_table = pd.DataFrame(
        phi,
        index=["Factor 1", "Factor 2", "Factor 3"],
        columns=["Factor 1", "Factor 2", "Factor 3"],
    )
 
    return {
        "loadings": loadings_table,
        "communalities": communality_table,
        "factor_correlations": phi_table,
        "pattern_ss": pd.DataFrame(
            {"Pattern_SS": pattern_ss},
            index=["Factor 1", "Factor 2", "Factor 3"],
        ),
        "total_pattern_ss": total_pattern_ss,
        "extracted_variance_ss": extracted_variance_ss,
        "extracted_variance_percent": extracted_variance_percent,
        "PAF_iterations": iteration,
    }
 
 
# ---------------------------------------------------------------------
# 5. Run both analyses and export all audit outputs
# ---------------------------------------------------------------------
analyses = {}
for label, R in [
    ("Pearson", R_pearson),
    ("Polychoric", R_polychoric),
]:
    diagnostics = kmo_bartlett(R, len(X))
    factor_results = fit_paf(R, item_names)
    analyses[label] = {"diagnostics": diagnostics, **factor_results}
 
    print(f"\n===== {label.upper()} =====")
    print("KMO:", round(diagnostics["KMO"], 3))
    print(
        "Bartlett:",
        round(diagnostics["Bartlett_chi_square"], 3),
        "df =", diagnostics["Bartlett_df"],
        "p =", diagnostics["Bartlett_p"],
    )
    print("\nPattern loadings:\n", factor_results["loadings"].round(3))
    print("\nCommunalities:\n", factor_results["communalities"].round(3))
    print("\nFactor correlations:\n",
          factor_results["factor_correlations"].round(3))
    print("\nPattern SS:\n", factor_results["pattern_ss"].round(3))
    print("Total extracted common variance SS (unrotated PAF):",
          round(factor_results["extracted_variance_ss"], 3))
    print("Extracted common variance (%; unrotated PAF):",
          round(factor_results["extracted_variance_percent"], 3))
    print("Total pattern SS (descriptive only; not additive variance):",
          round(factor_results["total_pattern_ss"], 3))
    print("PAF iterations:", factor_results["PAF_iterations"])
 
 
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    X.to_excel(writer, sheet_name="Analysis_Data", index=False)
 
    pd.DataFrame({
        col: category_counts[col] for col in X.columns
    }).to_excel(writer, sheet_name="Category_Frequencies")
 
    R_pearson.to_excel(writer, sheet_name="Pearson_Correlation")
    R_polychoric.to_excel(writer, sheet_name="Polychoric_Correlation")
 
    summary_rows = []
    for label, result in analyses.items():
        row = {"Matrix": label, **result["diagnostics"]}
        row["Total_extracted_common_variance_SS_unrotated"] = result["extracted_variance_ss"]
        row["Extracted_common_variance_percent_unrotated"] = result["extracted_variance_percent"]
        row["Total_pattern_SS_descriptive_only"] = result["total_pattern_ss"]
        row["PAF_iterations"] = result["PAF_iterations"]
        summary_rows.append(row)
 
        result["loadings"].to_excel(
            writer, sheet_name=f"{label}_Loadings"
        )
        result["communalities"].to_excel(
            writer, sheet_name=f"{label}_Communalities"
        )
        result["factor_correlations"].to_excel(
            writer, sheet_name=f"{label}_Factor_Correlations"
        )
        result["pattern_ss"].to_excel(
            writer, sheet_name=f"{label}_Pattern_SS"
        )
 
    pd.DataFrame(summary_rows).to_excel(
        writer, sheet_name="Summary", index=False
    )
 
print(f"\nAnalysis completed. Results saved to: {OUTPUT_FILE}")
