import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, auc,
    mean_absolute_error, mean_squared_error,
    brier_score_loss
)
import matplotlib.pyplot as plt
import joblib

def load_models():
    classifier = joblib.load('models/delay_classifier.pkl')
    regressor = joblib.load('models/delay_regressor.pkl')
    return classifier, regressor

def load_test_data():
    df = pd.read_csv('data/processed/flights_featured.csv')
    df = df.sort_values('scheduled_departure')
    split_idx = int(0.8 * len(df))
    test_df = df.iloc[split_idx:]
    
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
    
    X_test = test_df[feature_cols]
    y_test_class = (test_df['arrival_delay_minutes'] > 15).astype(int)
    y_test_reg = test_df['arrival_delay_minutes']
    
    return X_test, y_test_class, y_test_reg

def evaluate_classifier(classifier, X_test, y_test_class):
    y_pred_proba = classifier.predict_proba(X_test)[:, 1]
    
    # ROC-AUC
    roc_auc = roc_auc_score(y_test_class, y_pred_proba)
    print(f"Classifier ROC-AUC: {roc_auc}")
    
    # Precision-Recall
    precision, recall, _ = precision_recall_curve(y_test_class, y_pred_proba)
    pr_auc = auc(recall, precision)
    print(f"Classifier PR-AUC: {pr_auc}")
    
    # Calibration (Brier Score)
    brier = brier_score_loss(y_test_class, y_pred_proba)
    print(f"Classifier Brier Score: {brier}")
    
    # Calibration curve
    # For simplicity, print mean predicted prob vs actual
    mean_pred = np.mean(y_pred_proba)
    mean_actual = np.mean(y_test_class)
    print(f"Mean predicted prob: {mean_pred}, Mean actual: {mean_actual}")

def evaluate_regressor(regressor, X_test, y_test_reg):
    y_pred = regressor.predict(X_test)
    
    mae = mean_absolute_error(y_test_reg, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred))
    
    # % within ±15 min
    within_15 = np.abs(y_pred - y_test_reg) <= 15
    pct_within_15 = np.mean(within_15) * 100
    
    print(f"Regressor MAE: {mae}")
    print(f"Regressor RMSE: {rmse}")
    print(f"Regressor % within ±15 min: {pct_within_15}")

def run_evaluation():
    classifier, regressor = load_models()
    X_test, y_test_class, y_test_reg = load_test_data()
    
    print("Evaluating Classifier:")
    evaluate_classifier(classifier, X_test, y_test_class)
    
    print("\nEvaluating Regressor:")
    evaluate_regressor(regressor, X_test, y_test_reg)

if __name__ == "__main__":
    run_evaluation()