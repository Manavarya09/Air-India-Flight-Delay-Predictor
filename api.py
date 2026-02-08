from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from datetime import datetime
from src.predict import predict_delay
from src.feature_engineering import create_features
import joblib

app = FastAPI(title="Air India Delay Predictor API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class FlightRequest(BaseModel):
    flight_number: str
    origin: str
    destination: str
    scheduled_departure: str  # ISO format datetime
    date: str  # ISO format date

class PredictionResponse(BaseModel):
    delay_probability: float
    expected_delay: float
    top_reasons: list[dict]

@app.post("/predict", response_model=PredictionResponse)
async def predict_flight_delay(request: FlightRequest):
    try:
        # Load historical data for feature generation
        df = pd.read_csv('data/processed/flights_featured.csv')
        
        # Parse inputs
        scheduled_departure = pd.to_datetime(request.scheduled_departure)
        date = pd.to_datetime(request.date)
        
        # Create flight input
        flight_input = {
            'flight_number': request.flight_number,
            'origin': request.origin,
            'destination': request.destination,
            'scheduled_departure': scheduled_departure,
            'date': date,
            # Simulated weather (in production, fetch real weather)
            'origin_wind_speed': 10.0,
            'origin_visibility': 8.0,
            'origin_precipitation': 0.0,
            'origin_storm_flag': 0,
            'dest_wind_speed': 12.0,
            'dest_visibility': 7.0,
            'dest_precipitation': 1.0,
            'dest_storm_flag': 0
        }
        
        # Generate features
        features = create_features(pd.DataFrame([flight_input])).iloc[0]
        
        # Remove non-feature columns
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
        
        features_dict = {col: features[col] for col in feature_cols}
        
        # Predict
        prob, expected_delay = predict_delay(features_dict)
        
        # For top reasons, use feature importances (simplified, in production use SHAP)
        classifier = joblib.load('models/delay_classifier.pkl')
        feature_importance = classifier.feature_importances_
        top_features = sorted(zip(feature_cols, feature_importance), key=lambda x: x[1], reverse=True)[:5]
        top_reasons = [{"feature": feat, "importance": float(imp)} for feat, imp in top_features]
        
        return PredictionResponse(
            delay_probability=float(prob),
            expected_delay=float(expected_delay),
            top_reasons=top_reasons
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Air India Delay Predictor API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)