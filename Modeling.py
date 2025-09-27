from rich.console import Console
console = Console()

import joblib
import numpy as np 
import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.cluster import KMeans

def load_data(file_path):
    """Load dataset from a CSV file."""
    return pd.read_csv(file_path)

def calculate_bearing(lat1, lon1, lat2, lon2):
    """
    Calculate the bearing angle between two GPS coordinates.
    All inputs should be in degrees.
    Output is in degrees from North (0° to 360°).
    """
    lat1 = np.radians(lat1)
    lat2 = np.radians(lat2)
    diff_lon = np.radians(lon2 - lon1)

    x = np.sin(diff_lon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - (
        np.sin(lat1) * np.cos(lat2) * np.cos(diff_lon)
    )

    initial_bearing = np.arctan2(x, y)
    bearing = (np.degrees(initial_bearing) + 360) % 360
    return bearing

def month_to_season(month):
    if month in [1, 2, 3]:
        return 0
    elif month in [4, 5, 6]:
        return 1

def preprocess_data(data):
    """Preprocess the dataset by handling missing values and encoding categorical variables."""
    data = data.drop(columns=["id"])
    data = data.drop(columns=["store_and_fwd_flag"])
    #data = data.drop(columns=["vendor_id"])

    data["pickup_datetime"] = pd.to_datetime(data["pickup_datetime"])

    data["month"] = data["pickup_datetime"].dt.month
    data["day"] = data["pickup_datetime"].dt.day
    data["hour"] = data["pickup_datetime"].dt.hour
    data["minute"] = data["pickup_datetime"].dt.minute
    data["dayofweek"] = data["pickup_datetime"].dt.dayofweek
    data["week_end"] = data["dayofweek"].isin([5,6]).astype(int)
    data["rush_hour"] = data["hour"].apply(
        lambda x: 1 if (10 <= x <= 19) else 0
    )
    data = data.drop(columns = ["pickup_datetime"] )

    r = 6371
    lat1 = np.radians(data["pickup_latitude"])
    lon1 = np.radians(data["pickup_longitude"])
    lat2 = np.radians(data["dropoff_latitude"])
    lon2 = np.radians(data["dropoff_longitude"])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    data["haversine_distance"] = r * c

    lat_diff = np.abs(data["pickup_latitude"] - data["dropoff_latitude"]) * 111
    lon_diff = np.abs(data["pickup_longitude"] - data["dropoff_longitude"]) * 111 * np.cos(np.radians(data["pickup_latitude"]))
    data["manhattan_distance"] = lat_diff + lon_diff

    data["bearing"] = calculate_bearing(
        data["pickup_latitude"],
        data["pickup_longitude"],
        data["dropoff_latitude"],
        data["dropoff_longitude"]
    )

    data["season"] = data["month"].apply(month_to_season)
    return data

def split_data(data):
    """Split the dataset"""

    x = data.drop(columns=["trip_duration"])
    y = np.log1p(data["trip_duration"])

    return x, y

def scale_data(x_train, x_val, x_test, degree = 1):
    """Scale the features using StandardScaler."""
    poly = PolynomialFeatures(degree = degree, include_bias = False)
    x_train = poly.fit_transform(x_train)
    x_val = poly.transform(x_val)
    x_test = poly.transform(x_test)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_val_scaled, x_test_scaled, poly, scaler

def train_model(x_train, y_train, alpha = 100):
    """Train a regression model."""

    model = Ridge(alpha = alpha)
    model.fit(x_train, y_train)

    return model

def evaluate_model(model, x, y):
    """Evaluate the model using RMSE and R² metrics."""
    y_pred = model.predict(x)

    rmse = np.sqrt(mean_squared_error(np.expm1(y), np.expm1(y_pred)))
    r2 = r2_score(y, y_pred)
    return rmse, r2

if __name__ == "__main__":

    # Load Data
    train_data = load_data('train.csv')
    train_data = train_data[(train_data["trip_duration"] < 36000) & (train_data["trip_duration"] > 60)]
    train_data = train_data[(train_data["passenger_count"] < 7) & (train_data["passenger_count"] > 0)]
    # train_data = train_data[
    #     train_data["pickup_longitude"].between(-74.05, -73.75) &
    #     train_data["pickup_latitude"].between(40.6, 40.9) &
    #     train_data["dropoff_longitude"].between(-74.05, -73.75) &
    #     train_data["dropoff_latitude"].between(40.6, 40.9)
    # ]

    val_data = load_data('val.csv')
    test_data = load_data('test.csv')

    # Preprocess Data
    train_data_prepro = preprocess_data(train_data)
    val_data_prepro = preprocess_data(val_data)
    test_data_prepro = preprocess_data(test_data)

    # Split Data
    x_train, y_train = split_data(train_data_prepro)
    x_val, y_val = split_data(val_data_prepro)
    x_test, y_test = split_data(test_data_prepro)

    x_train_scaled, x_val_scaled, x_test_scaled, poly, scaler = scale_data(x_train, x_val, x_test, degree=2)

    model = train_model(x_train_scaled, y_train)

    train_rmse, train_r2 = evaluate_model(model, x_train_scaled, y_train)
    Val_rmse, Val_r2 = evaluate_model(model, x_val_scaled, y_val)
    test_rmse, test_r2 = evaluate_model(model, x_test_scaled, y_test)

    console.print(f"Train RMSE: {train_rmse}, Train R²: {train_r2}")
    console.print(f"Validation RMSE: {Val_rmse}, Validation R²: {Val_r2}")
    console.print(f"Test RMSE: {test_rmse}, Test R²: {test_r2}")

    joblib.dump(model, "ridge_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(poly, "poly.pkl")