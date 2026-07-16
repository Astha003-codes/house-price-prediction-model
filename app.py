import os
import sys
from flask import Flask, render_template, request, jsonify

# Set path relative to project root
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_house_price
from utils import logger, setup_logging

setup_logging()

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

@app.route("/", methods=["GET"])
def home():
    """Render the main single page interface."""
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    """API endpoint to receive property parameters and return estimated price."""
    try:
        data = request.get_json()
        if not data:
            return jsonify({"success": False, "error": "No input data provided"}), 400
            
        logger.info(f"API prediction request received for property configuration: {data.get('Property Type')}")
        
        # Convert numeric keys to float/int
        cleaned_data = {}
        for key, val in data.items():
            if val == "":
                cleaned_data[key] = None
            elif isinstance(val, str) and (val.replace('.', '', 1).isdigit() or val.startswith("-") and val.replace('-', '', 1).replace('.', '', 1).isdigit()):
                cleaned_data[key] = float(val) if '.' in val else int(val)
            else:
                cleaned_data[key] = val
                
        # Extract selected model router instruction and remove it from features to prevent shape mismatch
        model_name = cleaned_data.get("Model", "Tuned XGBoost (Best)")
        if "Model" in cleaned_data:
            cleaned_data.pop("Model")
            
        # Call the modular predict function with selected model routing
        predicted_price = predict_house_price(cleaned_data, model_name=model_name)
        
        return jsonify({
            "success": True,
            "prediction": predicted_price
        })
        
    except FileNotFoundError as e:
        logger.error(f"Prediction model artifact missing: {e}")
        return jsonify({
            "success": False,
            "error": "The prediction model has not been trained yet. Please run the training pipeline first."
        }), 500
    except Exception as e:
        logger.error(f"Inference error in API endpoint: {e}")
        return jsonify({
            "success": False,
            "error": f"An error occurred: {str(e)}"
        }), 500

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)