import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
import numpy as np

def load_data():
    df = pd.read_csv('data/processed/flights_featured.csv')
    return df

def prepare_data(df):
    # Features
    feature_cols = [
        'hour_of_day_sin', 'hour_of_day_cos', 'weekday', 'month', 'holiday_flag',
        'route_mean_delay_7d', 'route_mean_delay_30d', 'route_delay_probability',
        'departures_last_hour_origin', 'arrivals_last_hour_dest',
        'rolling_avg_delay_origin', 'rolling_avg_delay_dest',
        'inbound_aircraft_delay',
        'origin_wind_speed', 'origin_visibility', 'origin_precipitation', 'origin_storm_flag',
        'dest_wind_speed', 'dest_visibility', 'dest_precipitation', 'dest_storm_flag',
        'origin_elevation', 'dest_elevation'
    ]
    
    # Target
    df['delay_minutes'] = df['arrival_delay_minutes']
    
    # Time-based split
    df = df.sort_values('scheduled_departure')
    split_idx = int(0.8 * len(df))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df[feature_cols]
    y_train = train_df['delay_minutes']
    X_test = test_df[feature_cols]
    y_test = test_df['delay_minutes']
    
    return X_train, X_test, y_train, y_test

def train_regressor(X_train, y_train):
    model = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    return model

def evaluate_regressor(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    # % within ±15 min
    within_15 = np.abs(y_pred - y_test) <= 15
    pct_within_15 = np.mean(within_15) * 100
    
    print(f"MAE: {mae}")
    print(f"RMSE: {rmse}")
    print(f"% predictions within ±15 min: {pct_within_15}")

def save_model(model, path='models/delay_regressor.pkl'):
    joblib.dump(model, path)
    print(f"Model saved to {path}")

if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)
    model = train_regressor(X_train, y_train)
    evaluate_regressor(model, X_test, y_test)
    save_model(model)