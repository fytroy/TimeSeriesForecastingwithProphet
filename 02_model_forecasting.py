import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# --- 1. DEFINE CONSTANTS ---
DATA_URL = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv'
FORECAST_PLOT_FILE = 'passengers_forecast.png'

print(f"Loading Airline Passengers dataset from {DATA_URL}...")

# --- 2. EXTRACT & TRANSFORM (for Prophet) ---
try:
    df = pd.read_csv(DATA_URL, parse_dates=['Month'])
    print(f"Successfully loaded {len(df)} rows.")

    # --- Prophet Requirement ---
    # Prophet requires the columns to be named *exactly* 'ds' (for the date)
    # and 'y' (for the value we want to forecast).
    df = df.rename(columns={'Month': 'ds', 'Passengers': 'y'})

    print("Data prepared for Prophet (renamed columns to 'ds' and 'y').")

except Exception as e:
    print(f"Error loading or processing data: {e}")
    exit()

# --- 3. TRAIN THE FORECASTING MODEL ---
print("\nInitializing and training Prophet model...")

# Initialize the model. Prophet automatically detects seasonality.
model = Prophet()

# Train the model on our data
model.fit(df)

print("Model training complete.")

# --- 4. MAKE A FORECAST ---
print("Generating a 1-year (365 days) future forecast...")

# Create a 'future' DataFrame. 'periods=365' asks for 365 days of future dates.
future = model.make_future_dataframe(periods=365)

# Use the model to predict values for the future dates
forecast = model.predict(future)

print("Forecast complete.")

# --- 5. PLOT THE FORECAST ---
print(f"Plotting the forecast... saving to {FORECAST_PLOT_FILE}")

# Prophet has a built-in plotting function
fig = model.plot(forecast)
plt.title('Airline Passengers Forecast (Next 1 Year)')
plt.xlabel('Year')
plt.ylabel('Number of Passengers')

# Save the plot
plt.savefig(FORECAST_PLOT_FILE)
print(f"Saved {FORECAST_PLOT_FILE}.")

print("\n--- Forecasting Complete ---")
print(f"Check your project folder for the plot: {FORECAST_PLOT_FILE}")