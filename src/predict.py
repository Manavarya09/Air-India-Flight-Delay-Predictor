import pandas as pd
import joblib
import numpy as np

def load_models():
    classifier = joblib.load('models/delay_classifier.pkl')
    regressor = joblib.load('models/delay_regressor.pkl')
    return classifier, regressor

def predict_delay(flight_features):
    """
    Predict delay probability and expected delay minutes.
    
    flight_features: dict of feature values
    """
    classifier, regressor = load_models()
    
    # Convert to DataFrame
    df = pd.DataFrame([flight_features])
    
    # Predict
    prob = classifier.predict_proba(df)[:, 1][0]
    expected_delay = regressor.predict(df)[0]
    
    return prob, expected_delay

# Example usage
if __name__ == "__main__":
    # Sample features
    features = {
        'hour_of_day_sin': 0.5,
        'hour_of_day_cos': 0.5,
        'weekday': 1,
        'month': 6,
        'holiday_flag': 0,
        'route_mean_delay_7d': 10,
        'route_mean_delay_30d': 12,
        'route_delay_probability': 0.3,
        'departures_last_hour_origin': 5,
        'arrivals_last_hour_dest': 4,
        'rolling_avg_delay_origin': 8,
        'rolling_avg_delay_dest': 9,
        'inbound_aircraft_delay': 5,
        'origin_wind_speed': 10,
        'origin_visibility': 8,
        'origin_precipitation': 0,
        'origin_storm_flag': 0,
        'dest_wind_speed': 12,
        'dest_visibility': 7,
        'dest_precipitation': 1,
        'dest_storm_flag': 0,
        'origin_elevation': 777,
        'dest_elevation': 37
    }
    
    prob, delay = predict_delay(features)
    print(f"Delay probability: {prob}")
    print(f"Expected delay: {delay} minutes")