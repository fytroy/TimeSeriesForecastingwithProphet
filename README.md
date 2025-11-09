 Time-Series Forecasting with Prophet

This project builds an end-to-end time-series forecasting pipeline using the classic "Airline Passengers" dataset.

 🚀 Project Workflow

1.  `01_load_and_analyze.py`:
     Loads the data and converts the 'Month' column to a proper DatetimeIndex.
     Analyzes the data using `statsmodels` to decompose it into its Trend, Seasonal, and Residual components.
     Saves `passengers_plot.png` and `passengers_decomposition.png`.

2.  `02_model_forecasting.py`:
     Trains a `Prophet` model on the data.
     Generates a 1-year forecast and saves the plot as `passengers_forecast.png`.

3.  `03_save_final_model.py`:
     Re-trains the final Prophet model on 100% of the data.
     Saves the trained model to `prophet_model.json`.

4.  `04_get_forecast.py`:
     A "live" script that loads the saved `prophet_model.json`.
     Generates and prints a 90-day forecast.

 🛠️ Technologies Used
 Python
 Pandas
 Matplotlib (for plotting)
 Statsmodels (for time-series decomposition)
 Prophet (for forecasting)