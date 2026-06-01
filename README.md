# 📊 HyperSentiment

> **Uncovering the Hidden Patterns Between Trader Performance and Market Sentiment**

[![Python 3.11](https://img.shields.github.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![uv](https://img.shields.github.io/badge/package--manager-uv-purple.svg)](https://github.com/astral-sh/uv)
[![Streamlit](https://img.shields.github.io/badge/framework-streamlit-orange.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.github.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

HyperSentiment is an exploratory data analysis (EDA) and interactive dashboard project designed to explore the correlation between perpetual trader performance on **Hyperliquid** and macro market sentiment (**Bitcoin Fear & Greed Index**) over a 2-year period (May 2023 - May 2025).

---

## 🎯 Project Goals

- **Behavioral Analysis**: Correlate trade size, daily frequency, and asset preferences with market sentiment.
- **Statistical Significance**: Test whether trader performance and direction (Long vs. Short) significantly differ across market regimes.
- **Alpha Extraction**: Formulate actionable trading strategies based on empirical trader behavior during market fear and greed.

---

## 🧠 Key Insights & Statistical Findings

We aligned over **211,000 trades** from 32 distinct Hyperliquid accounts with Bitcoin Fear & Greed Index values and ran independent samples T-tests:

### 1. Daily Trade Activity surges during panic
Traders are significantly more active when the market is fearful. 
* **Extreme Fear**: Peak of **1,528 trades per day** ($8.17M volume/day).
* **Extreme Greed**: Bottom of **350 trades per day** ($1.09M volume/day).

### 2. Extreme Greed Longs outperform Shorts (Highly Significant)
* **T-Test (Extreme Greed Long vs. Short realized PnL)**:
  * **T-Statistic**: `11.9310`
  * **P-Value**: `1.042e-32` (Extremely Significant)
* **Insight**: When the market is in Extreme Greed, traders make the vast majority of their profits closing out highly profitable longs. Attempting to fade the rally (shorting) results in poor performance ($176.05 mean PnL for longs vs. $28.98 for shorts).

### 3. Fear vs. Greed performance is uniform
* **T-Test (Fear vs. Greed realized PnL)**:
  * **T-Statistic**: `-0.4025` | **P-Value**: `0.6873` (Not Significant)
* **Insight**: The baseline execution profit per realized trade does not differ significantly between all Fear and all Greed states, reflecting consistent overall trading competency.

---

## 🖼️ Visualizations

### Daily Trade Volume vs. Sentiment
Activity shows a clean monotonic decline from Extreme Fear to Extreme Greed.
![Daily Trading Activity](plots/activity_by_sentiment.png)

### Win Rate and Average PnL by Position Type
Win rates reach up to 90.62% during Extreme Greed for Longs, driven by taking profits at local market tops.
![Realized Win Rate](plots/win_rate_by_sentiment.png)
![Average PnL](plots/avg_pnl_by_sentiment.png)

---

## 🛠️ Tech Stack & Setup

- **Core**: Python 3.11, `uv` (virtual environment manager)
- **Data & Math**: Pandas, Numpy, SciPy
- **Data Viz**: Matplotlib, Seaborn
- **Dashboard**: Streamlit

### Prerequisites
Install [uv](https://github.com/astral-sh/uv) on your system.

### Installation & Run

1. **Clone the repository**:
   ```bash
   git clone https://github.com/VaibhavMittalData/HyperSentiment-Directly-links-Hyperliquid-and-Market-Sentiment-.git
   cd HyperSentiment-Directly-links-Hyperliquid-and-Market-Sentiment-
   ```

2. **Initialize virtual environment & install dependencies**:
   ```bash
   # Create .venv and install packages automatically
   uv venv
   # Activate venv (Windows)
   .venv\Scripts\activate
   # Install dependencies
   uv pip install pandas numpy matplotlib seaborn streamlit scipy
   ```

3. **Run the cleaning and analysis pipeline**:
   ```bash
   python analyze.py
   ```

4. **Launch the Streamlit interactive dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## 📁 Repository Structure

```
├── data_copy/               # Copied datasets (cleaned_merged_data.csv, etc.)
├── plots/                   # Generated visual plots for the README
├── analyze.py               # Data cleaning, alignment & statistical testing script
├── app.py                   # Streamlit dashboard interface
└── README.md                # Interactive documentation
```
