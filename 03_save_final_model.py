import pandas as pd
from prophet import Prophet
from prophet.serialize import model_to_json
import warnings

warnings.filterwarnings('ignore')

# --- 1. DEFINE CONSTANTS ---
DATA_URL = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv'
MODEL_FILE = 'prophet_model.json' # Our saved model file

print(f"Loading Airline Passengers dataset from {DATA_URL}...")

# --- 2. EXTRACT & TRANSFORM (for Prophet) ---
try:
    df = pd.read_csv(DATA_URL, parse_dates=['Month'])
    df = df.rename(columns={'Month': 'ds', 'Passengers': 'y'})
    print(f"Successfully loaded and prepared {len(df)} rows.")

except Exception as e:
    print(f"Error loading or processing data: {e}")
    exit()

# --- 3. TRAIN THE FINAL MODEL ---
print("\nInitializing and training final Prophet model on 100% of data...")
model = Prophet()
model.fit(df)
print("Model training complete.")

# --- 4. SAVE THE MODEL ---
print(f"Saving model to {MODEL_FILE}...")
with open(MODEL_FILE, 'w') as f:
    f.write(model_to_json(model)) # Use model_to_json to save

print("--- Model Saved Successfully ---")