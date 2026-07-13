import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from utils import logger, TARGET_COL

class HouseFeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom Scikit-Learn transformer for advanced feature engineering."""
    
    def __init__(self):
        self.location_price_sqft_map = {}
        self.global_avg_price_sqft = 0.0
        
    def fit(self, X, y=None):
        # Calculate Location average Price per sqft to avoid direct target leakage
        if y is not None:
            X_temp = X.copy()
            X_temp["Price"] = y
            # Calculate Price per sqft for training data
            X_temp["temp_price_sqft"] = X_temp["Price"] / (X_temp["Area (sq ft)"] + 1e-5)
            # Group by location and get median/mean
            self.location_price_sqft_map = X_temp.groupby("Location")["temp_price_sqft"].median().to_dict()
            self.global_avg_price_sqft = X_temp["temp_price_sqft"].median()
        return self
        
    def transform(self, X):
        X = X.copy()
        
        # 1. Location average price per sqft mapping (calculated from training set)
        if "Location" in X.columns:
            X["Location_Avg_Price_per_sqft"] = X["Location"].map(self.location_price_sqft_map).fillna(self.global_avg_price_sqft)
        else:
            X["Location_Avg_Price_per_sqft"] = self.global_avg_price_sqft

        # Fill potential NaNs in Area or Age before division/binning to prevent errors
        # The SimpleImputer in the pipeline will run later on the final output, but
        # for derived features we do a quick local fill if necessary.
        area = X["Area (sq ft)"].fillna(X["Area (sq ft)"].median() if "Area (sq ft)" in X.columns and not X["Area (sq ft)"].isnull().all() else 2000.0)
        age = X["Age of House"].fillna(X["Age of House"].median() if "Age of House" in X.columns and not X["Age of House"].isnull().all() else 20.0)
        bedrooms = X["Bedrooms"].fillna(3.0)
        bathrooms = X["Bathrooms"].fillna(2.0)
        distance = X["Distance to City Center"].fillna(10.0)
        schools_rating = X["Nearby Schools Rating"].fillna(5.0)
        crime_rate = X["Crime Rate"].fillna(2.0)
        
        # 2. House_Age_Category
        # Categories: New (<5 years), Moderate (5-15 years), Old (>15 years)
        X["House_Age_Category"] = pd.cut(
            age,
            bins=[-np.inf, 5, 15, np.inf],
            labels=["New", "Moderate", "Old"]
        ).astype(str)
        
        # Helper list of luxury columns
        luxury_features = ["Swimming Pool", "Solar Panels", "Gated Community", "Gym", "Clubhouse", "Power Backup"]
        # Convert to string and handle missing values
        for f in luxury_features:
            if f in X.columns:
                X[f] = X[f].fillna("No").astype(str)
        
        # 3. Luxury_Score (Sum of binary indicator features indicating luxury amenities)
        luxury_score = np.zeros(len(X))
        for f in luxury_features:
            if f in X.columns:
                luxury_score += (X[f] == "Yes").astype(int)
        X["Luxury_Score"] = luxury_score
        
        # Helper list of all binary amenities
        amenity_features = [
            "Lift", "CCTV", "Security", "Power Backup", "Water Supply", 
            "Internet", "Gym", "Clubhouse", "Kids Play Area", "Fire Safety", 
            "Pet Friendly", "Swimming Pool", "Solar Panels", "Gated Community"
        ]
        for f in amenity_features:
            if f in X.columns:
                X[f] = X[f].fillna("No").astype(str)
                
        # 4. Total_Amenities
        total_amenities = np.zeros(len(X))
        for f in amenity_features:
            if f in X.columns:
                total_amenities += (X[f] == "Yes").astype(int)
        X["Total_Amenities"] = total_amenities
        
        # 5. Location_Score
        # Higher school rating, lower crime rate, lower distance to city center
        # Normalize/Scale terms to build a score
        schools_term = schools_rating
        crime_term = np.clip(10.0 - crime_rate, 0, 10)
        distance_term = np.clip(15.0 - distance * 0.3, 0, 15)
        X["Location_Score"] = schools_term + crime_term + distance_term
        
        # 6. Area_per_Bedroom
        X["Area_per_Bedroom"] = area / (bedrooms + 1e-5)
        
        # 7. Bathroom_Bedroom_Ratio
        X["Bathroom_Bedroom_Ratio"] = bathrooms / (bedrooms + 1e-5)
        
        # 8. Distance_Category
        # Near (<5 miles), Moderate (5-15 miles), Far (>15 miles)
        X["Distance_Category"] = pd.cut(
            distance,
            bins=[-np.inf, 5, 15, np.inf],
            labels=["Near", "Moderate", "Far"]
        ).astype(str)
        
        return X

def build_preprocessing_pipeline(scaling_method="standard"):
    """
    Build the preprocessing ColumnTransformer pipeline.
    
    Explanation of Scaling Methods:
    - StandardScaler: Standardizes features by removing the mean and scaling to unit variance. 
      It is robust to outliers compared to MinMaxScaler, and works best for algorithms that 
      assume a normal distribution of features (e.g., Linear Regression, Ridge, SVR, KNN).
    - MinMaxScaler: Scales features to a fixed range (usually 0 to 1). 
      It is highly sensitive to outliers, but is ideal for algorithms that do not assume 
      normality and require bounded feature ranges (e.g., Neural Networks, distance-based metrics).
    """
    logger.info(f"Building preprocessing pipeline with scaling method: {scaling_method}")
    
    # 1. Base Feature Lists
    numerical_cols = [
        "Area (sq ft)", "Bedrooms", "Bathrooms", "Floors", "Age of House",
        "Distance to City Center", "Parking Spaces", "Balcony", "Garden Area",
        "Lot Size", "Nearby Schools Rating", "Crime Rate", "Population Density",
        "Monthly HOA Fees", "Property Tax", "Latitude", "Longitude",
        "Location_Avg_Price_per_sqft", "Luxury_Score", "Total_Amenities", 
        "Location_Score", "Area_per_Bedroom", "Bathroom_Bedroom_Ratio"
    ]
    
    categorical_cols = [
        "Location", "City", "State", "Property Type", "Furnishing Status",
        "Facing Direction", "Condition", "Construction Quality", "Garage Availability",
        "Swimming Pool", "Solar Panels", "Nearby Metro", "Gated Community",
        "Heating Type", "Cooling Type", "House_Age_Category", "Distance_Category"
    ]
    
    binary_cols = [
        "Lift", "CCTV", "Security", "Power Backup", "Water Supply",
        "Internet", "Gym", "Clubhouse", "Kids Play Area", "Fire Safety",
        "Pet Friendly"
    ]
    
    all_categorical = categorical_cols + binary_cols
    
    # 2. Imputers and Encoders
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler() if scaling_method == "standard" else MinMaxScaler())
    ])
    
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    # Combine into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numerical_cols),
            ("cat", cat_pipeline, all_categorical)
        ],
        remainder="drop"
    )
    
    # Final full pipeline
    full_pipeline = Pipeline([
        ("feature_engineer", HouseFeatureEngineer()),
        ("preprocessor", preprocessor)
    ])
    
    return full_pipeline

if __name__ == "__main__":
    from utils import setup_logging
    setup_logging()
    pipe = build_preprocessing_pipeline()
    logger.info("Pipeline built successfully.")
