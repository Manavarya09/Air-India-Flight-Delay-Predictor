import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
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
    df['delay_label'] = (df['arrival_delay_minutes'] > 15).astype(int)
    
    # Time-based split: sort by date, 80% train, 20% test
    df = df.sort_values('scheduled_departure')
    split_idx = int(0.8 * len(df))
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    X_train = train_df[feature_cols]
    y_train = train_df['delay_label']
    X_test = test_df[feature_cols]
    y_test = test_df['delay_label']
    
    return X_train, X_test, y_train, y_test

def train_classifier(X_train, y_train):
    # Handle class imbalance
    pos_weight = len(y_train) / sum(y_train)
    
    model = lgb.LGBMClassifier(
        scale_pos_weight=pos_weight,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    return model

def evaluate_classifier(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # ROC-AUC
    from sklearn.metrics import roc_auc_score
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred_proba)
    print(f"ROC-AUC: {auc}")

def save_model(model, path='models/delay_classifier.pkl'):
    joblib.dump(model, path)
    print(f"Model saved to {path}")

if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = prepare_data(df)
    model = train_classifier(X_train, y_train)
    evaluate_classifier(model, X_test, y_test)
    save_model(model)