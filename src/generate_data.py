import os
import numpy as np
import pandas as pd
from utils import logger, ensure_dirs, DATA_RAW_DIR, RANDOM_STATE

def generate_synthetic_data(num_rows=5000):
    np.random.seed(RANDOM_STATE)
    
    # 1. State and City mapping
    states = ["California", "Texas", "New York"]
    cities_map = {
        "California": ["Los Angeles", "San Francisco", "San Diego"],
        "Texas": ["Houston", "Austin", "Dallas"],
        "New York": ["New York City", "Buffalo", "Rochester"]
    }
    
    selected_states = np.random.choice(states, size=num_rows, p=[0.4, 0.3, 0.3])
    selected_cities = []
    for state in selected_states:
        cities = cities_map[state]
        selected_cities.append(np.random.choice(cities))
    selected_cities = np.array(selected_cities)
    
    # 2. Location mapping based on City
    locations_pool = ["Downtown", "Suburbs", "Uptown", "Westside", "Eastside", "North End", "South Side"]
    selected_locations = np.random.choice(locations_pool, size=num_rows)
    
    # 3. Basic Numerical Features
    area = np.random.normal(2200, 800, num_rows).astype(int)
    area = np.clip(area, 500, 8000) # clip to reasonable bounds
    
    bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], size=num_rows, p=[0.1, 0.25, 0.35, 0.2, 0.08, 0.02])
    
    # Bathrooms: usually correlated with bedrooms
    bathrooms = []
    for br in bedrooms:
        if br <= 2:
            bathrooms.append(np.random.choice([1, 1.5, 2]))
        elif br <= 4:
            bathrooms.append(np.random.choice([2, 2.5, 3, 3.5]))
        else:
            bathrooms.append(np.random.choice([3, 3.5, 4, 4.5, 5]))
    bathrooms = np.array(bathrooms)
    
    floors = np.random.choice([1, 2, 3, 4], size=num_rows, p=[0.5, 0.35, 0.1, 0.05])
    age = np.random.randint(0, 80, size=num_rows)
    distance_to_center = np.random.exponential(scale=8.0, size=num_rows)
    distance_to_center = np.clip(distance_to_center, 0.2, 45.0)
    
    parking_spaces = np.random.choice([0, 1, 2, 3], size=num_rows, p=[0.2, 0.5, 0.25, 0.05])
    balcony = np.random.choice([0, 1, 2, 3], size=num_rows, p=[0.3, 0.4, 0.2, 0.1])
    
    garden_area = []
    for a in area:
        if np.random.rand() > 0.4:
            garden_area.append(int(np.random.uniform(100, min(1500, a * 0.5))))
        else:
            garden_area.append(0)
    garden_area = np.array(garden_area)
    
    lot_size = area + garden_area + np.random.randint(200, 3000, size=num_rows)
    nearby_schools = np.random.randint(1, 11, size=num_rows)
    crime_rate = np.random.uniform(0.05, 12.0, size=num_rows)
    population_density = np.random.normal(4000, 2500, size=num_rows).astype(int)
    population_density = np.clip(population_density, 200, 20000)
    
    # 4. Categorical features
    prop_types = ["Apartment", "Single Family", "Townhouse", "Condo", "Villa"]
    property_type = np.random.choice(prop_types, size=num_rows, p=[0.3, 0.4, 0.15, 0.1, 0.05])
    
    furnishing_status = np.random.choice(["Unfurnished", "Semi-Furnished", "Fully Furnished"], size=num_rows)
    facing_direction = np.random.choice(["North", "South", "East", "West", "Northeast", "Northwest", "Southeast", "Southwest"], size=num_rows)
    condition = np.random.choice(["Poor", "Fair", "Good", "Excellent"], size=num_rows, p=[0.05, 0.2, 0.55, 0.2])
    construction_quality = np.random.choice(["Low", "Medium", "High", "Luxury"], size=num_rows, p=[0.08, 0.52, 0.3, 0.1])
    
    garage_availability = np.random.choice(["Yes", "No"], size=num_rows, p=[0.7, 0.3])
    swimming_pool = np.random.choice(["Yes", "No"], size=num_rows, p=[0.25, 0.75])
    solar_panels = np.random.choice(["Yes", "No"], size=num_rows, p=[0.15, 0.85])
    nearby_metro = np.random.choice(["Yes", "No"], size=num_rows, p=[0.45, 0.55])
    gated_community = np.random.choice(["Yes", "No"], size=num_rows, p=[0.3, 0.7])
    
    heating_type = np.random.choice(["Central", "Gas", "Electric", "None"], size=num_rows, p=[0.6, 0.2, 0.15, 0.05])
    cooling_type = np.random.choice(["Central Air", "Evaporative", "Window Unit", "None"], size=num_rows, p=[0.7, 0.05, 0.2, 0.05])
    
    # 5. Binary features (Lift, CCTV, etc.)
    binary_cols = ["Lift", "CCTV", "Security", "Power Backup", "Water Supply", "Internet", "Gym", "Clubhouse", "Kids Play Area", "Fire Safety", "Pet Friendly"]
    binary_data = {}
    for col in binary_cols:
        # standard binary features: some have higher probability than others
        prob_yes = np.random.uniform(0.3, 0.85)
        binary_data[col] = np.random.choice(["Yes", "No"], size=num_rows, p=[prob_yes, 1 - prob_yes])
        
    # Lat/Lon ranges centered near New York, California, Texas
    latitudes = []
    longitudes = []
    city_coords = {
        "Los Angeles": (34.0522, -118.2437),
        "San Francisco": (37.7749, -122.4194),
        "San Diego": (32.7157, -117.1611),
        "Houston": (29.7604, -95.3698),
        "Austin": (30.2672, -97.7431),
        "Dallas": (32.7767, -96.7970),
        "New York City": (40.7128, -74.0060),
        "Buffalo": (42.8864, -78.8784),
        "Rochester": (43.1610, -77.6109)
    }
    for city in selected_cities:
        lat_base, lon_base = city_coords[city]
        latitudes.append(lat_base + np.random.normal(0, 0.15))
        longitudes.append(lon_base + np.random.normal(0, 0.15))
    latitudes = np.array(latitudes)
    longitudes = np.array(longitudes)
    
    # Calculate price based on features (Ground Truth Function)
    base_price = 120000.0
    
    # Numerical multipliers
    price = base_price + (area * 180.0) + (bedrooms * 30000.0) + (bathrooms * 35000.0) + (floors * 18000.0)
    price -= age * 1200.0
    price -= distance_to_center * 4500.0
    price += parking_spaces * 15000.0
    price += balcony * 6000.0
    price += garden_area * 35.0
    price += lot_size * 5.0
    price += nearby_schools * 10000.0
    price -= crime_rate * 6000.0
    price -= population_density * 2.5
    
    # Categorical impacts
    city_impacts = {
        "San Francisco": 550000.0,
        "New York City": 450000.0,
        "Los Angeles": 320000.0,
        "San Diego": 220000.0,
        "Austin": 150000.0,
        "Dallas": 80000.0,
        "Houston": 50000.0,
        "Buffalo": -30000.0,
        "Rochester": -40000.0
    }
    city_imp = np.array([city_impacts[c] for c in selected_cities])
    price += city_imp
    
    prop_impacts = {
        "Villa": 220000.0,
        "Single Family": 100000.0,
        "Townhouse": 40000.0,
        "Condo": 15000.0,
        "Apartment": 0.0
    }
    prop_imp = np.array([prop_impacts[p] for p in property_type])
    price += prop_imp
    
    furnishing_impacts = {
        "Fully Furnished": 40000.0,
        "Semi-Furnished": 18000.0,
        "Unfurnished": 0.0
    }
    furn_imp = np.array([furnishing_impacts[f] for f in furnishing_status])
    price += furn_imp
    
    cond_impacts = {
        "Excellent": 90000.0,
        "Good": 45000.0,
        "Fair": 0.0,
        "Poor": -50000.0
    }
    cond_imp = np.array([cond_impacts[c] for c in condition])
    price += cond_imp
    
    qual_impacts = {
        "Luxury": 180000.0,
        "High": 80000.0,
        "Medium": 0.0,
        "Low": -40000.0
    }
    qual_imp = np.array([qual_impacts[q] for q in construction_quality])
    price += qual_imp
    
    # Yes/No features impact
    yes_no_impacts = {
        "Garage Availability": 20000.0,
        "Swimming Pool": 45000.0,
        "Solar Panels": 15000.0,
        "Nearby Metro": 25000.0,
        "Gated Community": 35000.0
    }
    
    for feature, val in [("Garage Availability", garage_availability),
                         ("Swimming Pool", swimming_pool),
                         ("Solar Panels", solar_panels),
                         ("Nearby Metro", nearby_metro),
                         ("Gated Community", gated_community)]:
        price += np.where(val == "Yes", yes_no_impacts[feature], 0.0)
        
    # Binary features impact
    bin_impact = 4500.0
    for col in binary_cols:
        price += np.where(binary_data[col] == "Yes", bin_impact, 0.0)
        
    # Add random noise
    noise = np.random.normal(0, 35000, num_rows)
    price += noise
    
    # Enforce minimum price of $50k
    price = np.clip(price, 50000, None)
    
    # HOA fees and taxes
    hoa_fees = np.zeros(num_rows)
    for i in range(num_rows):
        if property_type[i] in ["Apartment", "Condo", "Townhouse"] or gated_community[i] == "Yes":
            hoa_fees[i] = np.random.uniform(100, 900)
            if swimming_pool[i] == "Yes":
                hoa_fees[i] += 150
        else:
            hoa_fees[i] = np.random.choice([0.0, np.random.uniform(50, 200)], p=[0.8, 0.2])
            
    property_tax = price * np.random.uniform(0.008, 0.018, num_rows)
    
    # Construct DataFrame
    df = pd.DataFrame({
        "Area (sq ft)": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Floors": floors,
        "Age of House": age,
        "Distance to City Center": distance_to_center,
        "Parking Spaces": parking_spaces,
        "Balcony": balcony,
        "Garden Area": garden_area,
        "Lot Size": lot_size,
        "Nearby Schools Rating": nearby_schools,
        "Crime Rate": crime_rate,
        "Population Density": population_density,
        "Monthly HOA Fees": hoa_fees,
        "Property Tax": property_tax,
        "Latitude": latitudes,
        "Longitude": longitudes,
        "Location": selected_locations,
        "City": selected_cities,
        "State": selected_states,
        "Property Type": property_type,
        "Furnishing Status": furnishing_status,
        "Facing Direction": facing_direction,
        "Condition": condition,
        "Construction Quality": construction_quality,
        "Garage Availability": garage_availability,
        "Swimming Pool": swimming_pool,
        "Solar Panels": solar_panels,
        "Nearby Metro": nearby_metro,
        "Gated Community": gated_community,
        "Heating Type": heating_type,
        "Cooling Type": cooling_type
    })
    
    # Add Binary features to DataFrame
    for col in binary_cols:
        df[col] = binary_data[col]
        
    df["Price"] = price.round(2)
    
    # 6. Introduce missing values (approx 2% in specific columns)
    missing_cols = ["Age of House", "Distance to City Center", "Furnishing Status", "Condition", "Nearby Schools Rating", "Monthly HOA Fees"]
    for col in missing_cols:
        mask = np.random.rand(num_rows) < 0.02
        df.loc[mask, col] = np.nan
        
    # 7. Introduce duplicates (approx 1%)
    duplicate_indices = np.random.choice(df.index, size=int(num_rows * 0.01), replace=False)
    dup_df = df.loc[duplicate_indices].copy()
    # append duplicates
    df = pd.concat([df, dup_df], ignore_index=True)
    
    # 8. Introduce some outliers (impossible values / extreme values)
    # Area = -100 for 2 houses
    df.loc[np.random.choice(df.index, 2), "Area (sq ft)"] = -100
    # Age of House = -5 for 2 houses
    df.loc[np.random.choice(df.index, 2), "Age of House"] = -5
    # Price = 50000000 (extreme high price outlier) for 2 houses
    df.loc[np.random.choice(df.index, 2), "Price"] = 50000000.0
    
    return df

if __name__ == "__main__":
    ensure_dirs()
    logger.info("Generating synthetic house price dataset...")
    data = generate_synthetic_data(5000)
    filepath = os.path.join(DATA_RAW_DIR, "house_prices.csv")
    data.to_csv(filepath, index=False)
    logger.info(f"Dataset generated and saved successfully to {filepath}. Shape: {data.shape}")
