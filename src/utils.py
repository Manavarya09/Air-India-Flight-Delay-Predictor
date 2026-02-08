import pandas as pd
import numpy as np

def calculate_delay(scheduled, actual):
    """
    Calculate delay in minutes.
    """
    if pd.isna(actual) or pd.isna(scheduled):
        return 0
    delay = (actual - scheduled).total_seconds() / 60
    return delay

def get_route_key(origin, dest):
    """
    Get route key.
    """
    return f"{origin}_{dest}"

def load_config():
    """
    Load configuration if needed.
    """
    # Placeholder
    return {}

# Add more utilities as needed