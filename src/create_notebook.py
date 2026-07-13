import json
import os
from utils import logger, BASE_DIR

def create_notebook():
    notebook_path = os.path.join(BASE_DIR, "house_price_prediction.ipynb")
    
    # Define cells
    cells = []
    
    # Cell 1: Markdown Title
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# House Price Prediction: End-to-End Machine Learning Project\n",
            "This notebook walks through building a complete, industry-grade **House Price Prediction** project using Machine Learning (Regression) in Python. We follow senior ML engineer guidelines to build a robust, modular, and explainable pipeline.\n",
            "\n",
            "## Project Pipeline Workflow:\n",
            "1. **Load Dataset & Initial Diagnostics**\n",
            "2. **Exploratory Data Analysis (EDA)**\n",
            "3. **Data Preprocessing & Cleaning**\n",
            "4. **Feature Engineering & Custom Pipeline**\n",
            "5. **Baseline Model Comparison**\n",
            "6. **Hyperparameter Tuning**\n",
            "7. **Advanced Model Evaluation & Explainability (SHAP, Permutation Importance)**\n",
            "8. **Pipeline Export & Test Inference**"
        ]
    })
    
    # Cell 2: Code Imports
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Import core libraries\n",
            "import os\n",
            "import sys\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "# Configure plotting aesthetics\n",
            "sns.set_theme(style=\"whitegrid\")\n",
            "plt.rcParams[\"figure.figsize\"] = (10, 6)\n",
            "\n",
            "# Add src directory to system path for modular imports\n",
            "sys.path.append(os.path.abspath('./src'))"
        ]
    })
    
    # Cell 3: Markdown Step 1
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 1: Load Dataset & Initial Diagnostics\n",
            "We will first load the raw CSV house dataset (which we generated using our data simulation script)."
        ]
    })
    
    # Cell 4: Code Step 1
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from data_preprocessing import load_data, get_diagnostics\n",
            "\n",
            "raw_data_path = './data/raw/house_prices.csv'\n",
            "df = load_data(raw_data_path)\n",
            "\n",
            "# Run diagnostics\n",
            "diagnostics = get_diagnostics(df)\n",
            "\n",
            "# Display first 5 rows\n",
            "df.head()"
        ]
    })
    
    # Cell 5: Markdown Step 2
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 2: Exploratory Data Analysis (EDA)\n",
            "Let's explore correlations, distributions, missing values, and outliers in detail."
        ]
    })
    
    # Cell 6: Code Step 2 - Missing values heatmap
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 1. Missing Values Heatmap\n",
            "plt.figure(figsize=(12, 6))\n",
            "sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis')\n",
            "plt.title(\"Heatmap of Missing Values in Raw Dataset\")\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })
    
    # Cell 7: Code Target distribution
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 2. Target Variable (Price) Distribution\n",
            "fig, axes = plt.subplots(1, 2, figsize=(16, 5))\n",
            "sns.histplot(df['Price'], kde=True, ax=axes[0], color='blue')\n",
            "axes[0].set_title(\"Price Distribution\")\n",
            "\n",
            "# Boxplot for outlier detection\n",
            "sns.boxplot(x=df['Price'], ax=axes[1], color='red')\n",
            "axes[1].set_title(\"Price Boxplot (Detecting Outliers)\")\n",
            "plt.show()"
        ]
    })
    
    # Cell 8: Code Area vs Price scatter
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 3. Relationship: Area vs Price\n",
            "plt.figure(figsize=(10, 6))\n",
            "sns.scatterplot(data=df, x='Area (sq ft)', y='Price', alpha=0.5)\n",
            "plt.title(\"Area (sq ft) vs Price\")\n",
            "plt.show()"
        ]
    })
    
    # Cell 9: Code Correlation Heatmap
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 4. Correlation Matrix of Key Numerical Variables\n",
            "num_cols = ['Area (sq ft)', 'Bedrooms', 'Bathrooms', 'Age of House', \n",
            "            'Distance to City Center', 'Nearby Schools Rating', 'Crime Rate', 'Price']\n",
            "corr_matrix = df[num_cols].corr()\n",
            "plt.figure(figsize=(10, 8))\n",
            "sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)\n",
            "plt.title(\"Correlation Heatmap of Key Numerical Variables\")\n",
            "plt.show()"
        ]
    })
    
    # Cell 10: Code Categorical count/mean plots
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# 5. Categorical Analysis: Average Price by Property Type & City\n",
            "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n",
            "sns.barplot(data=df, x='Property Type', y='Price', ax=axes[0], estimator=np.median)\n",
            "axes[0].set_title(\"Median Price by Property Type\")\n",
            "axes[0].tick_params(axis='x', rotation=45)\n",
            "\n",
            "sns.barplot(data=df, x='City', y='Price', ax=axes[1], estimator=np.median)\n",
            "axes[1].set_title(\"Median Price by City\")\n",
            "axes[1].tick_params(axis='x', rotation=45)\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })
    
    # Cell 11: Markdown Step 3
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 3: Data Preprocessing & Cleaning\n",
            "Now we clean the data by removing duplicates, setting impossible numeric values to NaN, and filtering out extreme outlier records from the training data."
        ]
    })
    
    # Cell 12: Code Step 3
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from data_preprocessing import clean_data, handle_outliers, split_and_save_data\n",
            "\n",
            "# Clean basic impossible values & duplicates\n",
            "df_cleaned = clean_data(df)\n",
            "\n",
            "# Remove extreme price outliers (IQR outlier method)\n",
            "df_cleaned = handle_outliers(df_cleaned, 'Price', method='drop')\n",
            "df_cleaned = handle_outliers(df_cleaned, 'Area (sq ft)', method='cap')\n",
            "\n",
            "# Train-test split (80-20, seed 42)\n",
            "X_train, X_test, y_train, y_test = split_and_save_data(df_cleaned)\n",
            "print(f\"Train features shape: {X_train.shape} | Test features shape: {X_test.shape}\")"
        ]
    })
    
    # Cell 13: Markdown Step 4
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 4: Feature Engineering & Preprocessing Pipeline\n",
            "We construct our `ColumnTransformer` preprocessing pipeline. It includes our custom transformer `HouseFeatureEngineer` which calculates domain features without target leakage."
        ]
    })
    
    # Cell 14: Code Step 4
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from feature_engineering import build_preprocessing_pipeline, HouseFeatureEngineer\n",
            "\n",
            "# Test the feature engineer transformer locally\n",
            "fe = HouseFeatureEngineer()\n",
            "fe.fit(X_train, y_train)\n",
            "X_train_engineered = fe.transform(X_train)\n",
            "print(\"Engineered Columns sample:\", X_train_engineered[['Location_Avg_Price_per_sqft', 'Luxury_Score', 'Location_Score']].head())\n",
            "\n",
            "# Build the full preprocessor pipeline\n",
            "preprocessor_pipeline = build_preprocessing_pipeline(scaling_method='standard')\n",
            "preprocessor_pipeline.fit(X_train, y_train)\n",
            "X_train_transformed = preprocessor_pipeline.transform(X_train)\n",
            "print(f\"Final Transformed Features Shape: {X_train_transformed.shape}\")"
        ]
    })
    
    # Cell 15: Markdown Step 5
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 5: Baseline Model Comparison\n",
            "Let's train and compare multiple regression models."
        ]
    })
    
    # Cell 16: Code Step 5
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from train_model import evaluate_all_models\n",
            "\n",
            "comparison_df = evaluate_all_models(X_train, y_train, X_test, y_test, scaling_method='standard')\n",
            "comparison_df"
        ]
    })
    
    # Cell 17: Markdown Step 6
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 6: Hyperparameter Tuning\n",
            "We tune the best candidate model (e.g. Random Forest, Gradient Boosting or XGBoost) to maximize accuracy."
        ]
    })
    
    # Cell 18: Code Step 6
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from train_model import tune_hyperparameters\n",
            "\n",
            "best_model_name = comparison_df.iloc[0]['Model']\n",
            "print(f\"Tuning hyperparameters for: {best_model_name}\")\n",
            "\n",
            "# Tune (restricts search space parameters locally to speed up rendering)\n",
            "best_pipeline = tune_hyperparameters(X_train, y_train, best_model_name, scaling_method='standard')\n",
            "\n",
            "# Evaluate on test set\n",
            "y_pred = best_pipeline.predict(X_test)"
        ]
    })
    
    # Cell 19: Markdown Step 7
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 7: Model Evaluation & Explainability\n",
            "Let's visualize the model predictions and explain what features are driving pricing."
        ]
    })
    
    # Cell 20: Code Step 7 - Residuals and Prediction plots
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from evaluate import plot_residuals, plot_predictions_vs_actual, plot_feature_importance\n",
            "\n",
            "preprocessor = best_pipeline.named_steps['preprocessor']\n",
            "feature_names = preprocessor.get_feature_names_out()\n",
            "feature_names = [f.split('__')[-1] for f in feature_names]\n",
            "\n",
            "# Plottings\n",
            "plot_residuals(y_test, y_pred)\n",
            "plot_predictions_vs_actual(y_test, y_pred)\n",
            "plot_feature_importance(best_pipeline, feature_names, top_n=15)"
        ]
    })
    
    # Cell 21: Code SHAP plot
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from evaluate import plot_shap_summary\n",
            "\n",
            "# Generate SHAP Summary plot on sample\n",
            "plot_shap_summary(best_pipeline, X_test.sample(200, random_state=42))"
        ]
    })
    
    # Cell 22: Markdown Step 8
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## Step 8: Save Pipeline & Test Inference\n",
            "We save the fully fitted pipeline to disk using joblib and load it back to make batch or single predictions."
        ]
    })
    
    # Cell 23: Code Step 8
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from utils import save_artifact, load_artifact\n",
            "from predict import predict_house_price\n",
            "\n",
            "# Save pipeline\n",
            "save_artifact(best_pipeline, 'best_model_pipeline.joblib')\n",
            "\n",
            "# Single row prediction check\n",
            "sample_house = X_test.iloc[0].to_dict()\n",
            "predicted_val = predict_house_price(sample_house)\n",
            "actual_val = y_test[0]\n",
            "\n",
            "print(f\"Actual Price: ${actual_val:,.2f}\")\n",
            "print(f\"Predicted Price: ${predicted_val:,.2f}\")"
        ]
    })
    
    # Structure full notebook
    notebook_content = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    # Write to file
    with open(notebook_path, "w") as f:
        json.dump(notebook_content, f, indent=2)
        
    logger.info(f"Created notebook at {notebook_path}")

if __name__ == "__main__":
    create_notebook()
