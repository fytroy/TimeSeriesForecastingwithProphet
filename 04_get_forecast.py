import pandas as pd
from prophet import Prophet
from prophet.serialize import model_from_json
import warnings

warnings.filterwarnings('ignore')

MODEL_FILE = 'prophet_model.json'
FORECAST_PERIOD_DAYS = 90 # How many days into the future we want to predict

# --- 1. LOAD THE SAVED MODEL ---
print(f"Loading our saved model '{MODEL_FILE}'...")
try:
    with open(MODEL_FILE, 'r') as f:
        model = model_from_json(f.read()) # Use model_from_json to load
    print("Model loaded successfully.")
except FileNotFoundError:
    print("--- ERROR ---")
    print(f"Model file '{MODEL_FILE}' not found.")
    print("Please run '03_save_final_model.py' first.")
    exit()

# --- 2. MAKE A FUTURE FORECAST ---
print(f"\nGenerating a {FORECAST_PERIOD_DAYS}-day future forecast...")
future = model.make_future_dataframe(periods=FORECAST_PERIOD_DAYS)
forecast = model.predict(future)

# --- 3. DISPLAY THE FORECAST ---
print("--- Forecast Complete ---")
print(f"Here is the forecast for the next {FORECAST_PERIOD_DAYS} days:")

# Show the last 5 rows of the forecast (our new predictions)
# 'yhat' is the predicted value
# 'yhat_lower' and 'yhat_upper' are the confidence interval
print(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(5))