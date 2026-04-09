"""
modeling.py: Runs the statistical models and prints out the summary.
"""

import pandas as pd
import statsmodels.formula.api as smf

def fit_ols(df):
    """
    Fits an OLS regression to see how screen time affects academic work.
    I included an interaction term to see if this effect is different for men vs. women.
    """
    # The '*' creates an interaction term: screen_time + gender + (screen_time * gender)
    # This lets us test if the "screen time penalty" is worse for one gender.
    formula = "academic_impact ~ daily_screen_time_hours * C(gender) + sleep_hours + age"
    
    # Fit the model and return the results wrapper
    model = smf.ols(formula=formula, data=df)
    return model.fit()

def interpret_results(result, alpha=0.05):
    """Parses the statsmodels output into a summary."""
    
    print("=" * 70)
    print("REGRESSION RESULTS SUMMARY")
    print("=" * 70)

    # 1. Overall Model Fit
    print("\nOverall Model Fit:")
    print(f"   R² = {result.rsquared:.4f} -> The model explains {result.rsquared * 100:.1f}% of the variance.")
    print(f"   F-test p-value = {result.f_pvalue:.2e}")
    
    if result.f_pvalue < alpha:
        print("   ✓ The model is statistically significant.")
    else:
        print("   ✗ The model is NOT statistically significant.")

    # 2. Coefficient Breakdown
    print(f"\nVariable Breakdown (Alpha = {alpha}):")
    
    for var in result.pvalues.index:
        if var == "Intercept":
            continue
        
        coef = result.params[var]
        pval = result.pvalues[var]
        
        # Flag if significant
        sig = "✓ Significant    " if pval < alpha else "✗ Not Significant"
        
        print(f"   {sig} | {var:<45s} | coef={coef:>7.4f} | p={pval:.4f}")

    # 3. Key Takeaways
    print("\nKey Takeaways:")
    
    screen_pval = result.pvalues.get("daily_screen_time_hours", 1.0)
    interaction_vars = [v for v in result.pvalues.index if "daily_screen_time_hours:C(gender)" in v]
    
    if screen_pval < alpha:
        print("   • Screen time has a significant impact on academic work.")
    else:
        print("   • Screen time alone doesn't show a significant impact on academic work.")
        
    if interaction_vars and any(result.pvalues[v] < alpha for v in interaction_vars):
        print("   • The effect of screen time DIFFERS significantly between men and women.")
    elif interaction_vars:
        print("   • The effect of screen time is relatively similar across both genders.")
    
    print("=" * 70)