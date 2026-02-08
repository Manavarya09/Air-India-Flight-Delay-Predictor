import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import requests
from meteostat import Point, Hourly

def generate_sample_flights(num_flights=10000, start_date='2023-01-01', end_date='2024-01-01'):
    """
    Generate sample flight data for Air India.
    In production, replace with real data ingestion from APIs or databases.
    """
    # Air India routes (sample)
    routes = [
        ('DEL', 'BOM'), ('BOM', 'DEL'), ('DEL', 'MAA'), ('MAA', 'DEL'),
        ('DEL', 'BLR'), ('BLR', 'DEL'), ('BOM', 'BLR'), ('BLR', 'BOM'),
        ('DEL', 'CCU'), ('CCU', 'DEL'), ('BOM', 'CCU'), ('CCU', 'BOM'),
        ('DEL', 'HYD'), ('HYD', 'DEL'), ('BOM', 'HYD'), ('HYD', 'BOM'),
        ('MAA', 'BLR'), ('BLR', 'MAA'), ('MAA', 'CCU'), ('CCU', 'MAA')
    ]
    
    # Flight numbers
    flight_numbers = [f'AI{random.randint(100, 999)}' for _ in range(50)]
    
    # Airport coordinates and metadata
    airports = {
        'DEL': {'lat': 28.5562, 'lon': 77.1000, 'elevation': 777},
        'BOM': {'lat': 19.0896, 'lon': 72.8656, 'elevation': 37},
        'MAA': {'lat': 12.9941, 'lon': 80.1709, 'elevation': 52},
        'BLR': {'lat': 13.1986, 'lon': 77.7066, 'elevation': 3005},
        'CCU': {'lat': 22.6547, 'lon': 88.4467, 'elevation': 16},
        'HYD': {'lat': 17.2403, 'lon': 78.4294, 'elevation': 1742}
    }
    
    data = []
    
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    
    for _ in range(num_flights):
        route = random.choice(routes)
        origin, dest = route
        flight_number = random.choice(flight_numbers)
        
        # Random date
        date = start + timedelta(days=random.randint(0, (end - start).days))
        
        # Scheduled departure time (random hour)
        dep_hour = random.randint(5, 22)  # 5 AM to 10 PM
        scheduled_departure = date.replace(hour=dep_hour, minute=random.choice([0, 15, 30, 45]), second=0)
        
        # Flight duration (random 1-4 hours)
        duration = timedelta(hours=random.randint(1, 4))
        scheduled_arrival = scheduled_departure + duration
        
        # Actual departure (slight delay)
        actual_dep_delay = timedelta(minutes=random.randint(0, 30))
        actual_departure = scheduled_departure + actual_dep_delay
        
        # Actual arrival (additional delay)
        arrival_delay = timedelta(minutes=random.randint(0, 120))  # 0 to 2 hours delay
        actual_arrival = scheduled_arrival + arrival_delay
        
        # Weather data (simulated - replace with real Meteostat data in production)
        weather_origin = {
            'wind_speed': random.uniform(0, 20),
            'visibility': random.uniform(1, 10),
            'precipitation': random.uniform(0, 10),
            'storm_flag': random.choice([0, 1])
        }
        
        weather_dest = {
            'wind_speed': random.uniform(0, 20),
            'visibility': random.uniform(1, 10),
            'precipitation': random.uniform(0, 10),
            'storm_flag': random.choice([0, 1])
        }
        
        data.append({
            'flight_number': flight_number,
            'origin': origin,
            'destination': dest,
            'date': date.date(),
            'scheduled_departure': scheduled_departure,
            'scheduled_arrival': scheduled_arrival,
            'actual_departure': actual_departure,
            'actual_arrival': actual_arrival,
            'arrival_delay_minutes': arrival_delay.total_seconds() / 60,
            'origin_lat': airports[origin]['lat'],
            'origin_lon': airports[origin]['lon'],
            'origin_elevation': airports[origin]['elevation'],
            'dest_lat': airports[dest]['lat'],
            'dest_lon': airports[dest]['lon'],
            'dest_elevation': airports[dest]['elevation'],
            'origin_wind_speed': weather_origin['wind_speed'],
            'origin_visibility': weather_origin['visibility'],
            'origin_precipitation': weather_origin['precipitation'],
            'origin_storm_flag': weather_origin['storm_flag'],
            'dest_wind_speed': weather_dest['wind_speed'],
            'dest_visibility': weather_dest['visibility'],
            'dest_precipitation': weather_dest['precipitation'],
            'dest_storm_flag': weather_dest['storm_flag']
        })
    
    df = pd.DataFrame(data)
    return df

def fetch_opensky_flights(year=2023):
    """
    Fetch actual flight data from OpenSky Network.
    Requires signup and Impala access.
    Example query for Air India flights.
    """
    # Placeholder: In production, use Impala client
    # from impala.dbapi import connect
    # conn = connect(host='impala.opensky-network.org', port=21050, user='your_user', password='your_pass')
    # cursor = conn.cursor()
    # cursor.execute("""
    #     SELECT callsign, origin, destination, firstseen, lastseen
    #     FROM flights_data4
    #     WHERE callsign LIKE 'AIC%' AND year = {year}
    # """)
    # results = cursor.fetchall()
    
    print("OpenSky data requires Impala access. Using simulated data for demo.")
    return None

def fetch_flight_schedules():
    """
    Fetch flight schedules from OpenFlights or Air India.
    """
    # Download routes from OpenFlights
    url = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat"
    response = requests.get(url)
    routes_data = response.text
    
    # Parse routes (tab-separated)
    routes = []
    for line in routes_data.split('\n'):
        if line:
            parts = line.split('\t')
            if len(parts) > 8:
                airline, airline_id, source, source_id, dest, dest_id, codeshare, stops, equipment = parts[:9]
                if airline == 'AI':  # Air India
                    routes.append({
                        'airline': airline,
                        'source': source,
                        'dest': dest,
                        'stops': stops
                    })
    
    return pd.DataFrame(routes)

def fetch_dgca_stats():
    """
    Fetch DGCA delay statistics.
    In production, scrape or download from DGCA website.
    """
    # Placeholder: Download monthly reports
    print("DGCA data requires manual download from https://www.dgca.gov.in")
    return None

if __name__ == "__main__":
    df = generate_sample_flights()
    save_processed_data(df)