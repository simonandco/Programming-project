"""
analysis.py: Data processing and visualization utilities.
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np


def load_data(path):
    """Loads the dataset into a Pandas DataFrame."""
    try:
        df = pd.read_csv(path)
        print(f"Data successfully loaded: {len(df)} rows.")
        return df
    except Exception as e:
        print(f"Failed to load data: {e}")
        return None


def clean_data(df):
    """
    Cleans the dataset by isolating relevant columns, encoding variables
    and dropping extreme outliers.
    """
    # 1. Isolate the columns we actually care about
    target_cols = [
        "daily_screen_time_hours", 
        "sleep_hours", 
        "academic_work_impact", 
        "gender",
        "age"
    ]
    clean = df[target_cols].copy()
    
    # 2. Encode the target variable
    # Convert 'Yes' to 1 (Negative Impact) and 'No' to 0
    clean["academic_impact"] = (clean["academic_work_impact"] == "Yes").astype(int)
    
    # Create a friendly label for the charts
    clean["impact_label"] = clean["academic_work_impact"].map({
        "Yes": "Negative Impact",
        "No": "No Impact"
    })
    
    # 3. Handle Demographics
    # Counter-intuitive choice: we filter down to just Male and Female.
    # The "Other" group is usually too small and heterogeneous in these datasets 
    # to yield statistically significant comparisons so we exclude it here.
    clean = clean[clean["gender"].isin(["Male", "Female"])]
    
    # 4. Filter out improbable/extreme daily routines (Outliers)
    # We drop these to prevent data-entry errors or false infos.
    clean = clean[clean["sleep_hours"].between(3, 12)]
    clean = clean[clean["daily_screen_time_hours"].between(0, 18)]
    
    # 5. Final cleanup
    clean = clean.dropna()
    
    # I Keep only the essential columns moving forward (dropping the raw 'Yes/No' column)
    final_cols = [
        "daily_screen_time_hours",
        "sleep_hours", 
        "academic_impact",
        "impact_label",
        "gender",
        "age"
    ]
    
    return clean[final_cols].reset_index(drop=True)


def plot_screen_time_by_gender(df):
    """
    Generates a boxplot to see if the median screen time jumps 
    when students report having academic issues split by gender.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.set_theme(style="whitegrid") # Adds a clean background
    
    sns.boxplot(
        data=df,
        x="impact_label",
        y="daily_screen_time_hours",
        hue="gender",
        palette=["#3498db", "#e74c3c"],
        ax=ax
    )
    
    ax.set_title("Screen Time Distribution by Academic Impact and Gender", fontsize=14, pad=15)
    ax.set_xlabel("Self-Reported Academic Impact", fontsize=12)
    ax.set_ylabel("Daily Screen Time (hours)", fontsize=12)
    ax.legend(title="Gender", loc="upper right")
    
    fig.tight_layout()
    return fig


def plot_proportion_by_screentime(df):
    """
    This visually answers the question: "As screen time goes up, does the 
    proportion of students failing academically also go up?"
    """
    df_plot = df.copy()
    
    # Bucket the continuous screen time data into categories
    df_plot['screen_time_bin'] = pd.cut(
        df_plot['daily_screen_time_hours'],
        bins=[0, 3, 6, 9, 12, 18],
        labels=['0-3h', '3-6h', '6-9h', '9-12h', '12-18h']
    )
    
    # Calculate the percentage of (Impact vs No Impact) inside each bucket
    prop_data = df_plot.groupby(['screen_time_bin', 'impact_label'], observed=True).size().unstack(fill_value=0)
    prop_data_pct = prop_data.div(prop_data.sum(axis=1), axis=0) * 100
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    # Draw the stacked bars
    prop_data_pct.plot(
        kind='bar',
        stacked=True,
        ax=ax,
        color=['#2ecc71', '#e74c3c'],
        alpha=0.85
    )
    
    ax.set_title("Proportion of Students with Academic Impact by Screen Time", fontsize=14, pad=15)
    ax.set_xlabel("Daily Screen Time Range", fontsize=12)
    ax.set_ylabel("Percentage of Students (%)", fontsize=12)
    ax.legend(title="Academic Impact", loc="upper left")
    
    # Keep X-axis labels horizontal for readability
    plt.xticks(rotation=0) 
    
    # Slap the actual percentages inside the bars
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f%%', label_type='center', color='white', fontweight='bold')
    
    fig.tight_layout()
    return fig


def summary_statistics(df):
    """Quick descriptive stats matrix grouped by gender."""
    return df.groupby("gender").agg({
        "daily_screen_time_hours": ["mean", "std"],
        "sleep_hours": ["mean", "std"],
        "academic_impact": "mean"
    }).round(2)