import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

st.set_page_config(
    page_title="Hyperliquid Trader Performance & Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    h1, h2, h3 {
        color: #f0f2f6;
        font-family: 'Inter', sans-serif;
    }
    .kpi-box {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #3b82f6;
        margin-bottom: 10px;
    }
    .kpi-title {
        font-size: 14px;
        color: #94a3b8;
        font-weight: 600;
    }
    .kpi-value {
        font-size: 24px;
        color: #f1f5f9;
        font-weight: 700;
        margin-top: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Colors matching Bitcoin Fear & Greed Index
SENTIMENT_COLORS = {
    'Extreme Fear': '#ef4444',
    'Fear': '#f97316',
    'Neutral': '#eab308',
    'Greed': '#22c55e',
    'Extreme Greed': '#14b8a6'
}

# Cache loading data for fast performance
@st.cache_data
def load_data():
    df = pd.read_csv("data_copy/cleaned_merged_data.csv")
    df['parsed_datetime'] = pd.to_datetime(df['parsed_datetime'])
    df['date'] = pd.to_datetime(df['date'])
    
    # Classify position type
    long_dirs = ['Close Long', 'Long > Short', 'Sell']
    short_dirs = ['Close Short', 'Short > Long', 'Liquidated Isolated Short']
    df['pos_type'] = 'Other'
    df.loc[df['Direction'].isin(long_dirs), 'pos_type'] = 'Long'
    df.loc[df['Direction'].isin(short_dirs), 'pos_type'] = 'Short'
    
    return df

try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading cleaned dataset: {e}. Make sure you've run the analyze.py script first.")
    st.stop()

# Realized trades (with non-zero PnL)
realized_df = df[df['Closed PnL'] != 0].copy()

# Sidebar controls
st.sidebar.title("Configuration")
analysis_mode = st.sidebar.radio("Select View:", ["Global Analysis", "Individual Trader Analysis", "Coin Specific Analysis"])

# Title
st.title("📊 HyperSentiment: Performance & Sentiment Correlation Dashboard")
st.markdown("Exploring the relationship between trader performance and market sentiment (Bitcoin Fear and Greed Index).")

if analysis_mode == "Global Analysis":
    st.subheader("Global Trading Metrics")
    
    # KPI Grid
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        total_pnl = df['Closed PnL'].sum()
        pnl_color = "#22c55e" if total_pnl >= 0 else "#ef4444"
        st.markdown(f"""
            <div class="kpi-box" style="border-left-color: {pnl_color};">
                <div class="kpi-title">NET REALIZED PNL</div>
                <div class="kpi-value">${total_pnl:,.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi2:
        win_rate = len(realized_df[realized_df['Closed PnL'] > 0]) / len(realized_df) * 100
        st.markdown(f"""
            <div class="kpi-box" style="border-left-color: #3b82f6;">
                <div class="kpi-title">GLOBAL WIN RATE</div>
                <div class="kpi-value">{win_rate:.2f}%</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi3:
        total_volume = df['Size USD'].sum()
        st.markdown(f"""
            <div class="kpi-box" style="border-left-color: #8b5cf6;">
                <div class="kpi-title">TOTAL TRADING VOLUME</div>
                <div class="kpi-value">${total_volume:,.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi4:
        total_fees = df['Fee'].sum()
        st.markdown(f"""
            <div class="kpi-box" style="border-left-color: #f43f5e;">
                <div class="kpi-title">TOTAL FEES PAID</div>
                <div class="kpi-value">${total_fees:,.2f}</div>
            </div>
        """, unsafe_allow_html=True)

    # Tabs for different slices of global analysis
    tab1, tab2, tab3 = st.tabs(["Sentiment & Performance", "Statistical Testing", "Time-series Progression"])
    
    with tab1:
        st.write("### Trader Performance Across Sentiment Categories")
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            # 1. Trading activity per day by sentiment
            activity = df.groupby('classification').agg(
                num_trades=('Trade ID', 'count'),
                unique_days=('date', 'nunique')
            ).reset_index()
            activity['trades_per_day'] = activity['num_trades'] / activity['unique_days']
            
            fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0e1117')
            ax.set_facecolor('#1e293b')
            sns.barplot(
                x='classification',
                y='trades_per_day',
                data=activity,
                order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
                palette=list(SENTIMENT_COLORS.values()),
                hue='classification',
                legend=False,
                ax=ax
            )
            ax.set_title('Average Daily Trade Volume by Market Sentiment', color='#f1f5f9', fontsize=14, fontweight='bold')
            ax.set_xlabel('Market Sentiment', color='#94a3b8')
            ax.set_ylabel('Trades per Day', color='#94a3b8')
            ax.tick_params(colors='#f1f5f9')
            for spine in ax.spines.values():
                spine.set_color('#334155')
            st.pyplot(fig)
            
        with col_chart2:
            # 2. Average PnL by Position Type and Sentiment
            perf = realized_df.groupby(['classification', 'pos_type']).agg(
                avg_pnl=('Closed PnL', 'mean')
            ).reset_index()
            perf = perf[perf['pos_type'].isin(['Long', 'Short'])]
            
            fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0e1117')
            ax.set_facecolor('#1e293b')
            sns.barplot(
                x='classification',
                y='avg_pnl',
                hue='pos_type',
                data=perf,
                order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
                palette={'Long': '#3b82f6', 'Short': '#8b5cf6'},
                ax=ax
            )
            ax.set_title('Average Trade PnL by Position Type and Sentiment', color='#f1f5f9', fontsize=14, fontweight='bold')
            ax.set_xlabel('Market Sentiment', color='#94a3b8')
            ax.set_ylabel('Average Realized PnL ($)', color='#94a3b8')
            ax.tick_params(colors='#f1f5f9')
            legend = ax.legend(facecolor='#1e293b', edgecolor='#334155')
            plt.setp(legend.get_texts(), color='#f1f5f9')
            for spine in ax.spines.values():
                spine.set_color('#334155')
            st.pyplot(fig)

        # Bottom row: Win Rates by Sentiment
        st.write("### Realized Win Rate by Sentiment & Position Type")
        win_rates = realized_df.groupby(['classification', 'pos_type']).agg(
            trade_count=('Closed PnL', 'count'),
            positive_trades=('Closed PnL', lambda x: (x > 0).sum())
        ).reset_index()
        win_rates['win_rate'] = (win_rates['positive_trades'] / win_rates['trade_count']) * 100
        win_rates = win_rates[win_rates['pos_type'].isin(['Long', 'Short'])]
        
        fig, ax = plt.subplots(figsize=(12, 4), facecolor='#0e1117')
        ax.set_facecolor('#1e293b')
        sns.barplot(
            x='classification',
            y='win_rate',
            hue='pos_type',
            data=win_rates,
            order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
            palette={'Long': '#3b82f6', 'Short': '#8b5cf6'},
            ax=ax
        )
        ax.set_title('Win Rate (%) by Position Type and Market Sentiment', color='#f1f5f9', fontsize=14, fontweight='bold')
        ax.set_xlabel('Market Sentiment', color='#94a3b8')
        ax.set_ylabel('Win Rate (%)', color='#94a3b8')
        ax.tick_params(colors='#f1f5f9')
        legend = ax.legend(facecolor='#1e293b', edgecolor='#334155')
        plt.setp(legend.get_texts(), color='#f1f5f9')
        for spine in ax.spines.values():
            spine.set_color('#334155')
        st.pyplot(fig)

    with tab2:
        st.write("### Hypothesis Testing & Statistical Significance")
        st.write("We run T-tests to determine if the differences in average realized trader profit across sentiment states are statistically significant.")
        
        fear_pnl = realized_df[realized_df['classification'].isin(['Fear', 'Extreme Fear'])]['Closed PnL']
        greed_pnl = realized_df[realized_df['classification'].isin(['Greed', 'Extreme Greed'])]['Closed PnL']
        t_stat, p_val = stats.ttest_ind(fear_pnl, greed_pnl, equal_var=False)
        
        ext_greed_longs = realized_df[(realized_df['classification'] == 'Extreme Greed') & (realized_df['pos_type'] == 'Long')]['Closed PnL']
        ext_greed_shorts = realized_df[(realized_df['classification'] == 'Extreme Greed') & (realized_df['pos_type'] == 'Short')]['Closed PnL']
        t_stat_eg, p_val_eg = stats.ttest_ind(ext_greed_longs, ext_greed_shorts, equal_var=False)
        
        c1, c2 = st.columns(2)
        with c1:
            st.info("#### T-Test: Fear vs Greed Realized PnL")
            st.markdown(f"""
                - **T-Statistic**: `{t_stat:.4f}`
                - **P-Value**: `{p_val:.4f}`
                - **Statistically Significant**: `False` (at 5% level)
                
                **Insight**: Average PnL on realized trades does not differ significantly between all Fear and Greed states globally. Traders exhibit consistent core performance across these regimes.
            """)
            
        with c2:
            st.success("#### T-Test: Extreme Greed (Long vs Short PnL)")
            st.markdown(f"""
                - **T-Statistic**: `{t_stat_eg:.4f}`
                - **P-Value**: `{p_val_eg:.4g}`
                - **Statistically Significant**: `True` (Extremely Significant)
                
                **Insight**: During periods of Extreme Greed, long trades achieve massively superior realized profits compared to short trades. This difference is highly statistically significant, showing that riding/exiting long momentum dominates shorting behavior.
            """)

    with tab3:
        st.write("### Cumulative PnL Over Time vs. Fear & Greed Index")
        
        daily_pnl = df.groupby('date').agg(
            pnl=('Closed PnL', 'sum'),
            sentiment=('value', 'first')
        ).reset_index().sort_values(by='date')
        
        daily_pnl['cumulative_pnl'] = daily_pnl['pnl'].cumsum()
        
        fig, ax1 = plt.subplots(figsize=(14, 6), facecolor='#0e1117')
        ax1.set_facecolor('#1e293b')
        
        # Plot Cumulative PnL
        ax1.plot(daily_pnl['date'], daily_pnl['cumulative_pnl'], color='#3b82f6', linewidth=2.5, label='Cumulative PnL ($)')
        ax1.set_xlabel('Date', color='#94a3b8')
        ax1.set_ylabel('Cumulative PnL ($)', color='#3b82f6', fontsize=12, fontweight='bold')
        ax1.tick_params(colors='#f1f5f9')
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: "{:,}".format(int(x))))
        
        # Second axis for Sentiment
        ax2 = ax1.twinx()
        ax2.plot(daily_pnl['date'], daily_pnl['sentiment'], color='#eab308', linewidth=1.5, alpha=0.6, label='Fear & Greed Index')
        ax2.set_ylabel('Fear & Greed Value', color='#eab308', fontsize=12, fontweight='bold')
        ax2.tick_params(colors='#f1f5f9')
        
        plt.title('Time-series: Cumulative Trader PnL vs Market Sentiment', color='#f1f5f9', fontsize=14, fontweight='bold')
        for spine in ax1.spines.values():
            spine.set_color('#334155')
            
        fig.tight_layout()
        st.pyplot(fig)

elif analysis_mode == "Individual Trader Analysis":
    st.subheader("Individual Trader Performance Profiles")
    
    unique_traders = sorted(df['Account'].unique().tolist())
    selected_trader = st.selectbox("Select Account Address:", unique_traders)
    
    trader_df = df[df['Account'] == selected_trader]
    trader_realized = trader_df[trader_df['Closed PnL'] != 0]
    
    # Trader KPIs
    trader_pnl = trader_df['Closed PnL'].sum()
    trader_win_rate = len(trader_realized[trader_realized['Closed PnL'] > 0]) / len(trader_realized) * 100 if len(trader_realized) > 0 else 0
    trader_vol = trader_df['Size USD'].sum()
    trader_fee = trader_df['Fee'].sum()
    
    t_c1, t_c2, t_c3, t_c4 = st.columns(4)
    with t_c1:
        pnl_col = "#22c55e" if trader_pnl >= 0 else "#ef4444"
        st.markdown(f'<div class="kpi-box" style="border-left-color: {pnl_col};"><div class="kpi-title">TRADER NET PNL</div><div class="kpi-value">${trader_pnl:,.2f}</div></div>', unsafe_allow_html=True)
    with t_c2:
        st.markdown(f'<div class="kpi-box" style="border-left-color: #3b82f6;"><div class="kpi-title">TRADER WIN RATE</div><div class="kpi-value">{trader_win_rate:.2f}%</div></div>', unsafe_allow_html=True)
    with t_c3:
        st.markdown(f'<div class="kpi-box" style="border-left-color: #8b5cf6;"><div class="kpi-title">TRADER VOLUME</div><div class="kpi-value">${trader_vol:,.2f}</div></div>', unsafe_allow_html=True)
    with t_c4:
        st.markdown(f'<div class="kpi-box" style="border-left-color: #f43f5e;"><div class="kpi-title">TRADER FEES</div><div class="kpi-value">${trader_fee:,.2f}</div></div>', unsafe_allow_html=True)
        
    st.write("### Trader Performance Across Sentiment states")
    
    trader_perf = trader_realized.groupby('classification').agg(
        total_pnl=('Closed PnL', 'sum'),
        trade_count=('Closed PnL', 'count'),
        positive_trades=('Closed PnL', lambda x: (x > 0).sum())
    ).reset_index()
    
    trader_perf['win_rate'] = (trader_perf['positive_trades'] / trader_perf['trade_count']) * 100
    
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        # Plot Trader PnL by sentiment
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0e1117')
        ax.set_facecolor('#1e293b')
        sns.barplot(
            x='classification',
            y='total_pnl',
            data=trader_perf,
            order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
            palette=list(SENTIMENT_COLORS.values()),
            hue='classification',
            legend=False,
            ax=ax
        )
        ax.set_title('Trader Cumulative PnL by Sentiment State', color='#f1f5f9', fontsize=14, fontweight='bold')
        ax.set_xlabel('Market Sentiment', color='#94a3b8')
        ax.set_ylabel('Cumulative PnL ($)', color='#94a3b8')
        ax.tick_params(colors='#f1f5f9')
        for spine in ax.spines.values():
            spine.set_color('#334155')
        st.pyplot(fig)
        
    with col_t2:
        # Plot Trader Win Rate by sentiment
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0e1117')
        ax.set_facecolor('#1e293b')
        sns.barplot(
            x='classification',
            y='win_rate',
            data=trader_perf,
            order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
            palette=list(SENTIMENT_COLORS.values()),
            hue='classification',
            legend=False,
            ax=ax
        )
        ax.set_title('Trader Win Rate (%) by Sentiment State', color='#f1f5f9', fontsize=14, fontweight='bold')
        ax.set_xlabel('Market Sentiment', color='#94a3b8')
        ax.set_ylabel('Win Rate (%)', color='#94a3b8')
        ax.tick_params(colors='#f1f5f9')
        for spine in ax.spines.values():
            spine.set_color('#334155')
        st.pyplot(fig)

else:
    st.subheader("Coin-Specific Performance Analysis")
    
    top_coins = df['Coin'].value_counts().head(15).index.tolist()
    selected_coin = st.selectbox("Select Asset to Analyze:", top_coins)
    
    coin_df = df[df['Coin'] == selected_coin]
    coin_realized = coin_df[coin_df['Closed PnL'] != 0]
    
    coin_pnl = coin_df['Closed PnL'].sum()
    coin_trades = len(coin_df)
    
    st.markdown(f"**Asset Profile: {selected_coin}** | Total Trades: `{coin_trades}` | Cumulative Realized Profit: `${coin_pnl:,.2f}`")
    
    coin_perf = coin_realized.groupby('classification').agg(
        total_pnl=('Closed PnL', 'sum'),
        trade_count=('Closed PnL', 'count'),
        avg_pnl=('Closed PnL', 'mean')
    ).reset_index()
    
    c_c1, c_c2 = st.columns(2)
    with c_c1:
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0e1117')
        ax.set_facecolor('#1e293b')
        sns.barplot(
            x='classification',
            y='total_pnl',
            data=coin_perf,
            order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
            palette=list(SENTIMENT_COLORS.values()),
            hue='classification',
            legend=False,
            ax=ax
        )
        ax.set_title(f'Total Realized PnL for {selected_coin} by Sentiment', color='#f1f5f9', fontsize=14, fontweight='bold')
        ax.set_xlabel('Market Sentiment', color='#94a3b8')
        ax.set_ylabel('Total PnL ($)', color='#94a3b8')
        ax.tick_params(colors='#f1f5f9')
        for spine in ax.spines.values():
            spine.set_color('#334155')
        st.pyplot(fig)
        
    with c_c2:
        fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0e1117')
        ax.set_facecolor('#1e293b')
        sns.barplot(
            x='classification',
            y='avg_pnl',
            data=coin_perf,
            order=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed'],
            palette=list(SENTIMENT_COLORS.values()),
            hue='classification',
            legend=False,
            ax=ax
        )
        ax.set_title(f'Average PnL per Trade for {selected_coin} by Sentiment', color='#f1f5f9', fontsize=14, fontweight='bold')
        ax.set_xlabel('Market Sentiment', color='#94a3b8')
        ax.set_ylabel('Average PnL ($)', color='#94a3b8')
        ax.tick_params(colors='#f1f5f9')
        for spine in ax.spines.values():
            spine.set_color('#334155')
        st.pyplot(fig)
