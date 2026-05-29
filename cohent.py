
"""
Unified Data Analytics Portfolio Framework
Author: Aniket Sharma
Description: Production-ready data pipelines using Pandas and NumPy. 
             Project 1: E-Commerce Customer & Net Revenue Retention Analytics
             Project 2: Real Estate Market Dynamics & Localized Pricing Analytics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime as dt

# Set plotting style for clean visuals
sns.set_theme(style="whitegrid")

# ==============================================================================
# PROJECT 1: E-COMMERCE CUSTOMER COHORT & NET REVENUE RETENTION (NRR) ANALYSIS
# ==============================================================================

def run_ecommerce_project():
    print("\n" + "="*80)
    print(" STARTING PROJECT 1: E-COMMERCE CUSTOMER COHORT & RETENTION ANALYSIS")
    print("="*80)
    
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%20Retail.xlsx"
    print("[1/5] Loading retail transactional logs from UCI repository...")
    try:
        df = pd.read_excel(url)
        print(f"--> Ingestion complete. Raw Dataset Shape: {df.shape}")
    except Exception as e:
        print(f"--> Error loading dataset: {e}\nSkipping Project 1.")
        return

    print("\n[2/5] Executing data cleaning and filtering structures...")
    # Clean records missing identifier tracking tokens
    df_clean = df.dropna(subset=['CustomerID']).copy()
    df_clean['CustomerID'] = df_clean['CustomerID'].astype(int)
    
    # Filter out customer returns/cancellations (Invoice prefix 'C')
    df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
    
    # Prune bad entries with negative or zero pricing and volume matrix data
    df_clean = df_clean[(df_clean['Quantity'] > 0) & (df_clean['UnitPrice'] > 0)]
    df_clean['TotalSpend'] = df_clean['Quantity'] * df_clean['UnitPrice']
    
    print(f"--> Cleaned Shape: {df_clean.shape} | Active Unique Users: {df_clean['CustomerID'].nunique()}")

    print("\n[3/5] Constructing chronological customer behavior cohorts...")
    # Group time windows into standardized start-of-month frames
    df_clean['InvoiceMonth'] = df_clean['InvoiceDate'].apply(lambda x: dt.datetime(x.year, x.month, 1))
    df_clean['CohortMonth'] = df_clean.groupby('CustomerID')['InvoiceMonth'].transform('min')
    
    # Calculate index distance offsets
    invoice_year, invoice_month = df_clean['InvoiceMonth'].dt.year, df_clean['InvoiceMonth'].dt.month
    cohort_year, cohort_month = df_clean['CohortMonth'].dt.year, df_clean['CohortMonth'].dt.month
    df_clean['CohortIndex'] = (invoice_year - cohort_year) * 12 + (invoice_month - cohort_month)

    print("\n[4/5] Building user count retention and NRR business matrices...")
    # Calculate unique user tracking matrices
    cohort_counts = df_clean.groupby(['CohortMonth', 'CohortIndex'])['CustomerID'].nunique().reset_index()
    pivot_counts = cohort_counts.pivot(index='CohortMonth', columns='CohortIndex', values='CustomerID')
    customer_retention = pivot_counts.divide(pivot_counts.iloc[:, 0], axis=0)
    customer_retention.index = customer_retention.index.strftime('%Y-%m')

    # Calculate Net Revenue Retention calculations
    cohort_revenue = df_clean.groupby(['CohortMonth', 'CohortIndex'])['TotalSpend'].sum().reset_index()
    pivot_revenue = cohort_revenue.pivot(index='CohortMonth', columns='CohortIndex', values='TotalSpend')
    nrr_matrix = pivot_revenue.divide(pivot_revenue.iloc[:, 0], axis=0)
    nrr_matrix.index = nrr_matrix.index.strftime('%Y-%m')

    print("\n[5/5] Launching Deep-Dive Diagnostics on December 2010 High-Retention Cohort...")
    target_cohort = "2010-12-01"
    baseline_purchases = df_clean[(df_clean['CohortMonth'] == target_cohort) & (df_clean['CohortIndex'] == 0)]
    top_items = (baseline_purchases.groupby('Description')['TotalSpend']
                 .sum().reset_index().sort_values(by='TotalSpend', ascending=False).head(5))
    
    print(f"\n--- TOP 5 REVENUE DRIVERS FOR COHORT {target_cohort} (MONTH 0) ---")
    print(top_items.to_string(index=False))
    print("-" * 65)

    # Plot Visualizations
    fig, axes = plt.subplots(2, 1, figsize=(12, 14))
    sns.heatmap(data=customer_retention, annot=True, fmt='.0%', vmin=0.0, vmax=0.5, cmap='BuGn', ax=axes[0])
    axes[0].set_title('Customer Count Cohort Retention Rate', fontsize=12, fontweight='bold')
    
    sns.heatmap(data=nrr_matrix, annot=True, fmt='.0%', vmin=0.0, vmax=0.5, cmap='Purples', ax=axes[1])
    axes[1].set_title('Net Revenue Retention (NRR) Matrix', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()


# ==============================================================================
# PROJECT 2: REAL ESTATE MARKET DYNAMICS & PRICING ANALYTICS
# ==============================================================================

def run_real_estate_project():
    print("\n" + "="*80)
    print(" STARTING PROJECT 2: REAL ESTATE MARKET DYNAMICS & PRICING ANALYTICS")
    print("="*80)
    
    url = "https://gairing.github.io/housing.csv"
    print("[1/4] Fetching historical property records...")
    try:
        df_housing = pd.read_csv(url)
        print(f"--> Ingestion complete. Dataset dimensions: {df_housing.shape}")
    except Exception as e:
        print(f"--> Error loading dataset: {e}\nSkipping Project 2.")
        return

    print("\n[2/4] Running sub-market imputation rules and calculating valuation metrics...")
    # Context-aware missing value resolution via transform median matching
    df_housing['LotFrontage'] = df_housing.groupby('Neighborhood')['LotFrontage'].transform(lambda x: x.fillna(x.median()))
    
    # Vectorized default category mapping using NumPy where structures
    df_housing['GarageType'] = np.where(df_housing['GarageType'].isnull(), 'No_Garage', df_housing['GarageType'])
    df_housing['MasVnrArea'] = np.where(df_housing['MasVnrArea'].isnull(), 0.0, df_housing['MasVnrArea'])
    df_housing = df_housing.fillna(df_housing.median(numeric_only=True))
    
    # Value Feature Engineering
    df_housing['PPSF'] = df_housing['SalePrice'] / df_housing['GrLivArea']

    print("\n[3/4] Stripping extreme market transactional outlier anomalies...")
    # Using NumPy to calculate mathematical clipping barriers
    q25, q75 = np.percentile(df_housing['SalePrice'], [25, 75])
    iqr = q75 - q25
    upper_bound = q75 + (1.5 * iqr)
    lower_bound = q25 - (1.5 * iqr)
    
    df_filtered = df_housing[(df_housing['SalePrice'] >= lower_bound) & (df_housing['SalePrice'] <= upper_bound)].copy()
    print(f"--> Preserved {df_filtered.shape[0]} active market items. (Pruned {df_housing.shape[0] - df_filtered.shape[0]} entries).")

    print("\n[4/4] Aggregating regional micro-market pricing summaries...")
    neighborhood_stats = (df_filtered.groupby('Neighborhood')
                          .agg(Avg_Price=('SalePrice', 'mean'), Median_PPSF=('PPSF', 'median'), Volume=('Id', 'count'))
                          .reset_index().sort_values(by='Median_PPSF', ascending=False))
    
    print("\n--- TOP 3 PREMIUM SUB-MARKETS (BY PPSF) ---")
    print(neighborhood_stats.head(3).to_string(index=False))
    
    print("\n--- TOP 3 VALUE-DRIVEN INVESTMENT SUB-MARKETS (BY PPSF) ---")
    print(neighborhood_stats.tail(3).to_string(index=False))
    print("="*65)

    # Plot Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.histplot(df_filtered['SalePrice'], kde=True, ax=axes[0], color='teal', bins=30)
    axes[0].set_title('Property Market Value Distribution Density', fontsize=12, fontweight='bold')
    
    top_neighborhoods = neighborhood_stats.head(5)['Neighborhood'].tolist()
    sub_slice = df_filtered[df_filtered['Neighborhood'].isin(top_neighborhoods)]
    sns.boxplot(x='Neighborhood', y='SalePrice', data=sub_slice, ax=axes[1], palette='Set2')
    axes[1].set_title('Price Spreads Across Premium Locations', fontsize=12, fontweight='bold')
    axes[1].tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.show()


# ==============================================================================
# ENTRY POINT PIPELINE CONTROLLER
# ==============================================================================

if __name__ == "__main__":
    print("INITIALIZING DATA PORTFOLIO DISCOVERY ENGINE")
    
    # Run the E-Commerce Cohort pipeline
    run_ecommerce_project()
    
    # Run the Real Estate Analytics pipeline
    run_real_estate_project()
    
    print("\nAll data processing pipelines successfully executed.")
