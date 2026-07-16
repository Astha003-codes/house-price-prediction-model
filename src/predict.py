import pandas as pd
from utils import load_artifact, logger

# Mapping of UI select options to joblib filenames
MODEL_FILES = {
    "Tuned XGBoost (Best)": "best_model_pipeline.joblib",
    "Ridge Regression": "ridge_regression_pipeline.joblib",
    "Random Forest": "random_forest_pipeline.joblib",
    "Support Vector Regressor (SVR)": "svr_pipeline.joblib"
}

# Cache to store loaded model pipelines in memory (prevents repeated disk reads)
_model_cache = {}

class HousePricePredictor:
    """Legacy predictor interface (kept for notebook compatibility)."""
    def __init__(self, model_name="Tuned XGBoost (Best)"):
        filename = MODEL_FILES.get(model_name, "best_model_pipeline.joblib")
        logger.info(f"Loading trained model: {filename}")
        self.model = load_artifact(filename)
        logger.info("Model loaded successfully.")

    def predict(self, input_data):
        input_df = pd.DataFrame([input_data])
        if "Price" in input_df.columns:
            input_df = input_df.drop(columns=["Price"])
        prediction = self.model.predict(input_df)[0]
        return float(prediction)

def predict_house_price(input_data, model_name="Tuned XGBoost (Best)"):
    """
    Predict the price of a house using the specified model.
    
    Parameters:
    input_data (dict or pd.DataFrame): Features of the house.
    model_name (str): Name of the selected ML model to use for inference.
    
    Returns:
    float: Predicted house price.
    """
    # Safeguard input selection
    if model_name not in MODEL_FILES:
        model_name = "Tuned XGBoost (Best)"
        
    filename = MODEL_FILES[model_name]
    
    # Load and cache model if not already in memory
    if filename not in _model_cache:
        logger.info(f"Cache miss: Loading model '{model_name}' ({filename})...")
        _model_cache[filename] = load_artifact(filename)
        logger.info(f"Model pipeline cached successfully.")
        
    pipeline = _model_cache[filename]
    
    # Convert dictionary to DataFrame
    if isinstance(input_data, dict):
        df_input = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        df_input = input_data.copy()
    else:
        raise ValueError("Input data must be a dictionary or a pandas DataFrame.")
        
    # Exclude target Price column if present
    if "Price" in df_input.columns:
        df_input = df_input.drop(columns=["Price"])
        
    # Run prediction
    prediction = pipeline.predict(df_input)
    
    return float(prediction[0]) if len(prediction) == 1 else prediction.tolist()

if __name__ == "__main__":
    from utils import setup_logging
    setup_logging()
    
    mock_house = {
        "Area (sq ft)": 2200, "Bedrooms": 3, "Bathrooms": 2, "Floors": 2,
        "Age of House": 5, "Distance to City Center": 8, "Parking Spaces": 2,
        "Balcony": 1, "Garden Area": 250, "Lot Size": 3000, "Nearby Schools Rating": 9,
        "Crime Rate": 2.1, "Population Density": 5500, "Monthly HOA Fees": 250,
        "Property Tax": 1.3, "Latitude": 34.05, "Longitude": -118.25,
        "Location": "Urban", "City": "Los Angeles", "State": "California",
        "Property Type": "Villa", "Furnishing Status": "Furnished",
        "Facing Direction": "East", "Condition": "Excellent",
        "Construction Quality": "High", "Garage Availability": "Yes",
        "Swimming Pool": "Yes", "Solar Panels": "No", "Nearby Metro": "Yes",
        "Gated Community": "Yes", "Heating Type": "Central", "Cooling Type": "Central Air",
        "Lift": "Yes", "CCTV": "Yes", "Security": "Yes", "Power Backup": "Yes",
        "Water Supply": "24x7", "Internet": "Fiber", "Gym": "Yes", "Clubhouse": "Yes",
        "Kids Play Area": "Yes", "Fire Safety": "Yes", "Pet Friendly": "Yes"
    }
    
    print("\nVerifying dynamic multi-model predictions...")
    for model_opt in MODEL_FILES.keys():
        try:
            val = predict_house_price(mock_house, model_opt)
            print(f" -> {model_opt}: ${val:,.2f}")
        except Exception as e:
            print(f" -> {model_opt} failed: {e}")