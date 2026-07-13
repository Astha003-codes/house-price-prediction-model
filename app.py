import os
import sys
from flask import Flask, render_template, request

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from predict import HousePricePredictor

predictor = HousePricePredictor()

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    input_dict = {
        "Area (sq ft)": float(request.form["area"]),
        "Bedrooms": int(request.form["bedrooms"]),
        "Bathrooms": float(request.form["bathrooms"]),
        "Floors": int(request.form["floors"]),
        "Age of House": int(request.form["age"]),
        "Distance to City Center": float(request.form["distance"]),
        "Parking Spaces": int(request.form["parking"]),
        "Garden Area": float(request.form["garden"]),

        # Temporary default values for remaining features
        "Balcony": 1,
        "Lot Size": 3000,
        "Nearby Schools Rating": 8,
        "Crime Rate": 2.0,
        "Population Density": 5000,
        "Monthly HOA Fees": 200,
        "Property Tax": 1.2,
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

    prediction = predictor.predict(input_dict)

    return f"""
    <h1>Predicted House Price</h1>

    <h2>${prediction:,.2f}</h2>

    <br>

    <a href="/">Predict Another House</a>
    """

    

if __name__ == "__main__":
    app.run(debug=True)