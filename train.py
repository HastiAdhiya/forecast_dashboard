# Import libraries
import pandas as pd
import joblib
from prophet import Prophet
from sklearn.metrics import (mean_absolute_error, mean_squared_error)

# File and model path
final_data_file = r"C:\Hasti\task\Final_call_data.csv"
model_file_path ="prophet_model.pkl"

# load final data
def load_final_data(file_path):
    df = pd.read_csv(file_path)
    df["ds"]=pd.to_datetime(df["ds"])
    return df

# function to train model
def train_model():
    df = pd.read_csv(final_data_file)
    print(df["ds"].head(20))
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds").reset_index(drop=True)

    print("First Date:", df["ds"].min())
    print("Last Date:", df["ds"].max())
    print(df.tail())

    model = Prophet(yearly_seasonality= True,weekly_seasonality= True, daily_seasonality= True, 
                    changepoint_prior_scale=0.3)
                    
    train_df = df[:-30]
    test_df= df[-30:]
    model.fit(train_df)

    future= model.make_future_dataframe(periods=30)
    print("\nFuture dates:")
    print(future.tail(35))

    # Forecast model
    forecast = model.predict(future)
    predictions = forecast.tail(30)

    # Model evaluation 
    mae = mean_absolute_error(test_df["y"], predictions["yhat"])
    rmse = mean_squared_error(test_df["y"],predictions["yhat"])**0.5

    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

    print("Training on full dataset--------")
    final_model= Prophet(yearly_seasonality= True, weekly_seasonality= True, changepoint_prior_scale= 0.3)
    final_model.fit(df)
    
    # Future forecast from full data
    future_forecast = final_model.make_future_dataframe(periods=30)

    forecast_future = final_model.predict(future_forecast)

    print("\nForecast for next 30 days:")
    print(forecast_future[["ds", "yhat"]].tail(30))

    joblib.dump(final_model, model_file_path)
    print("------model saved successfully-----")

    return final_model, mae, rmse


if __name__ == "__main__":
    train_model()
  