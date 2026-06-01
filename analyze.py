import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def clean_data():
    fg = pd.read_csv("data_copy/fear_greed_index.csv")
    df = pd.read_csv("data_copy/historical_data.csv")
    
    fg.dropna(subset=['date', 'value', 'classification'], inplace=True)
    fg['classification'] = fg['classification'].str.strip()
    fg['date'] = pd.to_datetime(fg['date']).dt.normalize()
    
    df.dropna(subset=['Timestamp IST', 'Closed PnL', 'Size USD', 'Account', 'Coin', 'Direction'], inplace=True)
    for col in ['Account', 'Coin', 'Direction', 'Side']:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
            
    df['parsed_datetime'] = pd.to_datetime(df['Timestamp IST'], format='%d-%m-%Y %H:%M')
    df['date'] = df['parsed_datetime'].dt.normalize()
    
    merged = pd.merge(df, fg, on='date', how='inner')
    merged.to_csv("data_copy/cleaned_merged_data.csv", index=False)
    print(f"Data cleaned and merged. Shape: {merged.shape}")
    return merged

def perform_statistical_tests(df):
    print("\n=== STATISTICAL TESTING ===")
    
    # Define Fear and Greed cohorts
    fear_pnl = df[df['classification'].isin(['Fear', 'Extreme Fear']) & (df['Closed PnL'] != 0)]['Closed PnL']
    greed_pnl = df[df['classification'].isin(['Greed', 'Extreme Greed']) & (df['Closed PnL'] != 0)]['Closed PnL']
    
    print(f"Fear trade count (non-zero PnL): {len(fear_pnl)}")
    print(f"Greed trade count (non-zero PnL): {len(greed_pnl)}")
    
    # 1. T-test on all trades (Fear vs Greed)
    t_stat, p_val = stats.ttest_ind(fear_pnl, greed_pnl, equal_var=False)
    print(f"\nT-test (Fear vs Greed realized PnL):")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_val:.4g}")
    print(f"  Significant at 5% level: {p_val < 0.05}")
    
    # 2. T-test on Longs vs Shorts in Extreme Fear
    long_dirs = ['Close Long', 'Long > Short', 'Sell']
    short_dirs = ['Close Short', 'Short > Long', 'Liquidated Isolated Short']
    
    df['pos_type'] = 'Other'
    df.loc[df['Direction'].isin(long_dirs), 'pos_type'] = 'Long'
    df.loc[df['Direction'].isin(short_dirs), 'pos_type'] = 'Short'
    
    ext_fear_longs = df[(df['classification'] == 'Extreme Fear') & (df['pos_type'] == 'Long') & (df['Closed PnL'] != 0)]['Closed PnL']
    ext_fear_shorts = df[(df['classification'] == 'Extreme Fear') & (df['pos_type'] == 'Short') & (df['Closed PnL'] != 0)]['Closed PnL']
    
    t_stat_fear, p_val_fear = stats.ttest_ind(ext_fear_longs, ext_fear_shorts, equal_var=False)
    print(f"\nT-test (Extreme Fear: Long vs Short realized PnL):")
    print(f"  t-statistic: {t_stat_fear:.4f}")
    print(f"  p-value: {p_val_fear:.4g}")
    
    # 3. T-test on Longs vs Shorts in Extreme Greed
    ext_greed_longs = df[(df['classification'] == 'Extreme Greed') & (df['pos_type'] == 'Long') & (df['Closed PnL'] != 0)]['Closed PnL']
    ext_greed_shorts = df[(df['classification'] == 'Extreme Greed') & (df['pos_type'] == 'Short') & (df['Closed PnL'] != 0)]['Closed PnL']
    
    t_stat_greed, p_val_greed = stats.ttest_ind(ext_greed_longs, ext_greed_shorts, equal_var=False)
    print(f"\nT-test (Extreme Greed: Long vs Short realized PnL):")
    print(f"  t-statistic: {t_stat_greed:.4f}")
    print(f"  p-value: {p_val_greed:.4g}")

def generate_visualizations(df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="darkgrid")
    
    # Color palette matching modern aesthetics
    colors = {
        'Extreme Fear': '#e74c3c',
        'Fear': '#e67e22',
        'Neutral': '#f1c40f',
        'Greed': '#2ecc71',
        'Extreme Greed': '#1abc9c'
    }
    
    # 1. Trading activity per day by sentiment
    activity = df.groupby('classification').agg(
        num_trades=('Trade ID', 'count'),
        unique_days=('date', 'nunique')
    ).reset_index()
    activity['trades_per_day'] = activity['num_trades'] / activity['unique_days']
    
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x='classification',
        y='trades_per_day',
        data=activity,
        order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
        palette=list(colors.values()),
        hue='classification',
        legend=False
    )
    plt.title('Average Daily Trade Volume by Market Sentiment', fontsize=14, fontweight='bold')
    plt.xlabel('Market Sentiment', fontsize=12)
    plt.ylabel('Trades per Day', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'activity_by_sentiment.png'), dpi=300)
    plt.close()
    
    # 2. Realized Win Rate and Profit Factor
    realized = df[df['Closed PnL'] != 0].copy()
    long_dirs = ['Close Long', 'Long > Short', 'Sell']
    short_dirs = ['Close Short', 'Short > Long', 'Liquidated Isolated Short']
    realized['pos_type'] = 'Other'
    realized.loc[realized['Direction'].isin(long_dirs), 'pos_type'] = 'Long'
    realized.loc[realized['Direction'].isin(short_dirs), 'pos_type'] = 'Short'
    
    perf = realized.groupby(['classification', 'pos_type']).agg(
        total_pnl=('Closed PnL', 'sum'),
        avg_pnl=('Closed PnL', 'mean'),
        trade_count=('Closed PnL', 'count'),
        positive_trades=('Closed PnL', lambda x: (x > 0).sum())
    ).reset_index()
    perf['win_rate'] = perf['positive_trades'] / perf['trade_count']
    perf = perf[perf['pos_type'].isin(['Long', 'Short'])]
    
    plt.figure(figsize=(12, 6))
    sns.barplot(
        x='classification',
        y='win_rate',
        hue='pos_type',
        data=perf,
        order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
        palette={'Long': '#3498db', 'Short': '#9b59b6'}
    )
    plt.title('Win Rate by Position Type and Market Sentiment', fontsize=14, fontweight='bold')
    plt.xlabel('Market Sentiment', fontsize=12)
    plt.ylabel('Realized Win Rate', fontsize=12)
    plt.legend(title='Position Type')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'win_rate_by_sentiment.png'), dpi=300)
    plt.close()

    # 3. Average PnL by Position Type and Sentiment
    plt.figure(figsize=(12, 6))
    sns.barplot(
        x='classification',
        y='avg_pnl',
        hue='pos_type',
        data=perf,
        order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
        palette={'Long': '#3498db', 'Short': '#9b59b6'}
    )
    plt.title('Average Trade PnL by Position Type and Sentiment', fontsize=14, fontweight='bold')
    plt.xlabel('Market Sentiment', fontsize=12)
    plt.ylabel('Average PnL ($)', fontsize=12)
    plt.legend(title='Position Type')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'avg_pnl_by_sentiment.png'), dpi=300)
    plt.close()

if __name__ == "__main__":
    merged_data = clean_data()
    perform_statistical_tests(merged_data.copy())
    
    artifact_plots_dir = r"C:\Users\vaibh\.gemini\antigravity\brain\2c060137-8013-43d1-a6df-0d3a8ba82002"
    generate_visualizations(merged_data, artifact_plots_dir)
    print("Visualizations generated successfully.")
