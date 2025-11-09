import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- 1. DEFINE CONSTANTS ---
DATA_URL = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv'
PLOT_FILE = 'passengers_plot.png'
DECOMPOSITION_FILE = 'passengers_decomposition.png'

print(f"Loading Airline Passengers dataset from {DATA_URL}...")

# --- 2. EXTRACT & TRANSFORM (Time-Series ETL) ---
try:
    # We parse the 'Month' column as dates *during* loading
    df = pd.read_csv(DATA_URL, parse_dates=['Month'])
    print(f"Successfully loaded {len(df)} rows.")

    # --- This is the key "pro" step for time-series ---
    # 1. Set the 'Month' column as the index
    df = df.set_index('Month')
    # 2. Rename the 'Passengers' column for clarity
    df = df.rename(columns={'Passengers': 'num_passengers'})

    print("DataFrame prepared with DatetimeIndex.")

except Exception as e:
    print(f"Error loading or processing data: {e}")
    exit()

# --- 3. PLOT THE DATA ---
print(f"\nPlotting the time series... saving to {PLOT_FILE}")
plt.figure(figsize=(10, 6))
plt.plot(df['num_passengers'])
plt.title('Airline Passengers (1949-1960)')
plt.xlabel('Year')
plt.ylabel('Number of Passengers')
plt.savefig(PLOT_FILE)
print(f"Saved {PLOT_FILE}.")

# --- 4. ANALYZE (Decomposition) ---
# This is a key "pro-level" analysis step.
# We decompose the series into its 3 components.
print(f"\nDecomposing the time series... saving to {DECOMPOSITION_FILE}")
decomposition = seasonal_decompose(df['num_passengers'], model='multiplicative')

# Plot the 3 components
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
decomposition.observed.plot(ax=ax1)
ax1.set_ylabel('Observed')
decomposition.trend.plot(ax=ax2)
ax2.set_ylabel('Trend')
decomposition.seasonal.plot(ax=ax3)
ax3.set_ylabel('Seasonal')
decomposition.resid.plot(ax=ax4)
ax4.set_ylabel('Residual')
plt.xlabel('Year')
fig.suptitle('Time-Series Decomposition', fontsize=16)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(DECOMPOSITION_FILE)
print(f"Saved {DECOMPOSITION_FILE}.")

print("\n--- Analysis Complete ---")
print(f"Check your project folder for two plots: {PLOT_FILE} and {DECOMPOSITION_FILE}")