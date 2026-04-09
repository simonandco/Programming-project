# Screen time impact on academic performance

## Project Description

This mini project analyzes the impact of daily screen time on academic performance by also comparing differences between males and females. It uses Multiple Linear Regression with an interaction term to determine whether screen time effects vary by gender or not.

## Research question

**What is the impact of daily screen time on academic work, and does this impact differ between males and females?**


## Installation

### 1. Clone the repository

### 2. Install the conda environment

### 3. Place the data
Download the file `Smartphone_Usage_And_Addiction_Analysis_7500_Rows.csv` 

### 4. Run the tests

Expected output:
```
test_analysis.py::test_clean_data_filters_outliers PASSED
test_analysis.py::test_clean_data_converts_impact PASSED
test_analysis.py::test_full_pipeline PASSED

### 5. Launch the notebook
```bash
jupyter lab project.ipynb
```

Then execute all cells

## Quick view on the methodology

1. **Data Cleaning**: Filter outliers and create binary academic impact variable
2. **Visualization**: Box plots and proportion analysis
3. **Modeling**: OLS regression with interaction term `screen_time × gender`
4. **Interpretation**: Significance analysis and effect quantification

## Main Results

The analysis reveals **no statistically significant relationship** between:
- Screen time and academic impact
- Gender and academic impact
- Screen time × gender interaction


## Limitations

### Methodological limits
1. **Endogeneity**: Reverse causality (struggling students may use screens more)
2. **Omitted Variables**: Mental health, socioeconomic factors, intrinsic motivation
3. **Variable Type**: Binary dependent variable with linear regression (logistic would be better)

### Suggestions
- **Instrumental Variables (IV)**: Use parental controls as exogenous instrument
- **Panel Data**: Track same individuals over time
- **Randomized Controlled Trial**: Experimental design for causal inference

## Main dependencies

- Python 3.10
- pandas 2.1.0
- statsmodels 0.14.0
- matplotlib 3.7.2
- seaborn 0.12.2
- pytest 7.4.0



This project is for educational purposes.
