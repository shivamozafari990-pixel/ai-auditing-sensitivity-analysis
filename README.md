# Sensitivity Analysis for Exploratory Factor Analysis in AI Auditing Research

## Overview

This repository provides the Python implementation of the sensitivity analysis conducted for the study:

**“Perceived Barriers and Professional Requirements for the Application of Artificial Intelligence in Auditing in Iran: A Descriptive\-Exploratory Study\.”**

The purpose of this analysis is to examine the robustness of the three\-factor solution obtained in the main exploratory factor analysis by restoring the previously excluded item &#40;Q4&#41; and comparing results based on Pearson and polychoric correlation matrices\.

## Analytical Procedure

The sensitivity analysis was conducted using 108 complete observations and 15 items\.

The analytical procedure includes:

- Pearson correlation matrix estimation\.
- Polychoric correlation matrix estimation\.
- Kaiser\-Meyer\-Olkin &#40;KMO&#41; measure of sampling adequacy\.
- Bartlett’s test of sphericity\.
- Principal Axis Factoring &#40;PAF&#41;\.
- Oblique rotation using the Oblimin method\.
- Examination of factor loadings, communalities, and factor correlations &#40;Phi&#41;\.

The number of factors was fixed at three to assess the sensitivity of the previously identified solution\. Therefore, this analysis is a robustness check rather than an independent factor\-retention procedure\.

## Repository Contents

- `Appendix_B_Sensitivity_Analysis.py` — Python source code for the sensitivity analysis\.
- `README.md` — Description of the analytical procedure and execution instructions\.

## Requirements

The script requires Python 3 and the following packages:

`numpy`, `pandas`, `scipy`, `factor_analyzer`, and `openpyxl`\.

Install the required packages using:

`pip install numpy pandas scipy factor_analyzer openpyxl`

## Input Data

The analysis requires an Excel input file named:

`raw_data.xlsx`

The workbook must contain a worksheet named `Results` and the required item\-level data for the 15 variables included in the sensitivity analysis\.

**The raw dataset is not included in this public repository\.**

## Running the Analysis

Place `raw_data.xlsx` in the same directory as the Python script and run:

`python Appendix_B_Sensitivity_Analysis.py`

Upon successful execution, the script generates:

`Appendix_B_Sensitivity_Analysis.xlsx`

The output workbook contains the results of the sensitivity analysis, including correlation matrices, factor analysis results, and related diagnostic statistics\.

## Reproducibility and Methodological Note

The code is provided to support transparency and computational reproducibility of the sensitivity analysis\.

The three\-factor structure was specified in advance for this robustness assessment\. The results should therefore be interpreted as an evaluation of the sensitivity of the selected solution to the inclusion of Q4 and to the choice of correlation matrix, rather than as conclusive evidence that three factors are uniquely optimal\.

The repository contains the analysis code but does not publicly distribute the underlying respondent\-level data\.
