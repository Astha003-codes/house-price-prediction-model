import pandas as pd
from utils import load_artifact, logger

MODEL_NAME = "best_model_pipeline.joblib"


class HousePricePredictor:
    def __init__(self):
        logger.info("Loading trained model...")
        self.model = load_artifact(MODEL_NAME)
        logger.info("Model loaded successfully.")

    def predict(self, input_data):
        """
        Predict house price.

        Parameters
        ----------
        input_data : dict
            Dictionary containing all 43 input features.

        Returns
        -------
        float
        """
        input_df = pd.DataFrame([input_data])
        prediction = self.model.predict(input_df)[0]
        return float(prediction)


if __name__ == "__main__":

    predictor = HousePricePredictor()

    sample_house = {
        "Area (sq ft)": 2200,
        "Bedrooms": 3,
        "Bathrooms": 2,
        "Floors": 2,
        "Age of House": 5,
        "Distance to City Center": 8,
        "Parking Spaces": 2,
        "Balcony": 1,
        "Garden Area": 250,
        "Lot Size": 3000,
        "Nearby Schools Rating": 9,
        "Crime Rate": 2.1,
        "Population Density": 5500,
        "Monthly HOA Fees": 250,
        "Property Tax": 1.3,
        "Latitude": 34.05,
        "Longitude": -118.25,
        "Location": "Urban",
        "City": "Los Angeles",
        "State": "California",
        "Property Type": "Villa",
        "Furnishing Status": "Furnished",
        "Facing Direction": "East",
        "Condition": "Excellent",
        "Construction Quality": "High",
        "Garage Availability": "Yes",
        "Swimming Pool": "Yes",
        "Solar Panels": "No",
        "Nearby Metro": "Yes",
        "Gated Community": "Yes",
        "Heating Type": "Central",
        "Cooling Type": "Central AC",
        "Lift": "Yes",
        "CCTV": "Yes",
        "Security": "Yes",
        "Power Backup": "Yes",
        "Water Supply": "24x7",
        "Internet": "Fiber",
        "Gym": "Yes",
        "Clubhouse": "Yes",
        "Kids Play Area": "Yes",
        "Fire Safety": "Yes",
        "Pet Friendly": "Yes"
    }

    price = predictor.predict(sample_house)

    print("\n" + "=" * 60)
    print(f"Predicted House Price : ${price:,.2f}")
    print("=" * 60)