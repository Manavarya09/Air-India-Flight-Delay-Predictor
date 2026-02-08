import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import holidays

def add_time_features(df):
    """
    Add time-based features.
    """
    df['scheduled_departure'] = pd.to_datetime(df['scheduled_departure'])
    df['date'] = pd.to_datetime(df['date'])
    
    df['hour_of_day'] = df['scheduled_departure'].dt.hour
    df['hour_of_day_sin'] = np.sin(2 * np.pi * df['hour_of_day'] / 24)
    df['hour_of_day_cos'] = np.cos(2 * np.pi * df['hour_of_day'] / 24)
    
    df['weekday'] = df['scheduled_departure'].dt.weekday
    df['month'] = df['scheduled_departure'].dt.month
    
    # Holiday flag (simple: weekends or specific holidays)
    india_holidays = holidays.India()
    df['holiday_flag'] = df['date'].apply(lambda x: 1 if x in india_holidays or x.weekday() >= 5 else 0)
    
    return df

def add_route_features(df):
    """
    Add route-based features.
    """
    df = df.sort_values('scheduled_departure')
    
    # Group by route
    df['route'] = df['origin'] + '_' + df['destination']
    
    # Rolling mean delay for last 7 days and 30 days (approximated by last 7/30 flights since sorted by time)
    df['route_mean_delay_7d'] = df.groupby('route')['arrival_delay_minutes'].transform(
        lambda x: x.rolling(window=7, min_periods=1).mean()
    )
    df['route_mean_delay_30d'] = df.groupby('route')['arrival_delay_minutes'].transform(
        lambda x: x.rolling(window=30, min_periods=1).mean()
    )
    
    # Route delay probability (>15 min)
    df['route_delay_probability'] = df.groupby('route')['arrival_delay_minutes'].transform(
        lambda x: (x > 15).rolling(window=30, min_periods=1).mean()
    )
    
    return df

def add_airport_congestion_features(df):
    """
    Add airport congestion features.
    """
    df = df.sort_values('scheduled_departure')
    
    # Departures in the same hour at origin (approximation for last hour)
    df['departures_last_hour_origin'] = df.groupby(['origin', df['scheduled_departure'].dt.hour])['scheduled_departure'].transform('count')
    
    # Arrivals in the same hour at destination
    df['arrivals_last_hour_dest'] = df.groupby(['destination', df['scheduled_arrival'].dt.hour])['scheduled_arrival'].transform('count')
    
    # Rolling avg delay at origin and dest (last 10 flights)
    df['rolling_avg_delay_origin'] = df.groupby('origin')['arrival_delay_minutes'].transform(
        lambda x: x.rolling(window=10, min_periods=1).mean()
    )
    df['rolling_avg_delay_dest'] = df.groupby('destination')['arrival_delay_minutes'].transform(
        lambda x: x.rolling(window=10, min_periods=1).mean()
    )
    
    return df

def add_aircraft_rotation_features(df):
    """
    Add aircraft rotation features.
    Since aircraft ID is not available, simulate inbound delay.
    """
    # For simplicity, assume random inbound delay
    df['inbound_aircraft_delay'] = np.random.normal(0, 20, len(df))
    
    return df

def add_airport_features(df):
    """
    Add airport metadata features.
    """
    # Elevation is already in the data
    return df

def create_features(df):
    """
    Create all features.
    """
    df = add_time_features(df)
    df = add_route_features(df)
    df = add_airport_congestion_features(df)
    df = add_aircraft_rotation_features(df)
    df = add_airport_features(df)
    
    # Fill NaN with 0 for rolling features
    df = df.fillna(0)
    
    return df

if __name__ == "__main__":
    df = pd.read_csv('data/processed/flights.csv', parse_dates=['scheduled_departure', 'scheduled_arrival', 'actual_departure', 'actual_arrival', 'date'])
    df_featured = create_features(df)
    df_featured.to_csv('data/processed/flights_featured.csv', index=False)
    print("Features created and saved.")