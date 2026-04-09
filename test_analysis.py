"""
test_analysis.py: Unit and integration tests for the screen time project.
"""

import pandas as pd
from analysis import clean_data
from modeling import fit_ols


# --- Tests ---

def test_outlier_removal():
    """The idea is to ensure we drop impossible or extreme values for sleep and screen time."""
    # Create a tiny mock dataset with some extreme values
    raw_data = pd.DataFrame({
        "daily_screen_time_hours": [5, 6, 25, 2],  # 25 is way too high
        "sleep_hours": [7, 8, 8, 1],               # 1 is way too low
        "academic_work_impact": ["Yes", "No", "Yes", "No"],
        "gender": ["Female", "Male", "Female", "Male"],
        "age": [21, 22, 23, 24]
    })
    
    df = clean_data(raw_data)
    
    # We should only have 2 valid rows left out of 4
    assert len(df) == 2
    assert df["screen_time"].max() <= 18
    assert df["sleep"].min() >= 3

def test_target_variable_encoding():
    """Check if 'Yes'/'No' correctly maps to 1/0."""
    raw_data = pd.DataFrame({
        "daily_screen_time_hours": [5, 6],
        "sleep_hours": [7, 8],
        "academic_work_impact": ["Yes", "No"],
        "gender": ["Female", "Male"],
        "age": [21, 22]
    })
    
    df = clean_data(raw_data)
    
    # "Yes" should become 1, "No" should become 0
    assert "academic_impact" in df.columns
    assert df["academic_impact"].iloc[0] == 1
    assert df["academic_impact"].iloc[1] == 0


# --- Integration Test ---

def test_full_pipeline():
    """Here we make sure the cleaned data actually fits into the OLS model."""
    raw_data = pd.DataFrame({
        "daily_screen_time_hours": [4, 5, 6, 7, 8, 3, 9, 10],
        "sleep_hours": [8, 7.5, 7, 6.5, 6, 8, 5.5, 5],
        "academic_work_impact": ["No", "Yes", "Yes", "Yes", "Yes", "No", "Yes", "Yes"],
        "gender": ["Female", "Male", "Female", "Male", "Female", "Male", "Female", "Male"],
        "age": [20, 21, 22, 23, 24, 19, 25, 26]
    })
    
    # Run the full flow: Raw Data -> Clean Data -> Model
    df = clean_data(raw_data)
    model = fit_ols(df)
    
    # If the model fit successfully, it should have an r-squared and parameters
    assert hasattr(model, "rsquared")
    assert hasattr(model, "pvalues")
    assert len(model.params) > 0