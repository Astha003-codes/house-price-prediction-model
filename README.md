<<<<<<< HEAD
# ValuHouse: House Price Prediction using Machine Learning

ValuHouse is an industry-level, end-to-end House Price Prediction project built in Python. It includes a comprehensive preprocessing and feature engineering pipeline, baseline comparison of multiple regression algorithms, hyperparameter tuning, model explanation using SHAP and Permutation Importance, and an interactive Streamlit web dashboard.

---

## Project Architecture & Workflow

```mermaid
graph TD
    A[Raw Data: house_prices.csv] --> B[Data Preprocessing]
    B -->|Remove Duplicates & Outliers| C[Cleaned Data]
    C --> D[Train-Test Split 80/20]
    D --> E[Inference/Feature Pipeline]
    
    subgraph Pipeline [Feature Engineering & Preprocessing Pipeline]
        E --> F[Custom HouseFeatureEngineer]
        F -->|New Features: Luxury Score, Location Score, Age Category...| G[ColumnTransformer]
        G -->|SimpleImputer + StandardScaler| H[Encoded & Scaled Features]
    end
    
    H --> I[Model Training & Hyperparameter Tuning]
    I -->|GridSearchCV / RandomizedSearchCV| J[Best Model Selector]
    J -->|Save Pipeline via Joblib| K[best_model_pipeline.joblib]
    
    K --> L[Streamlit Web App app.py]
    K --> M[Notebook / Batch Inference]
```

### ML Workflow Steps
1. **Data Preprocessing (`data_preprocessing.py`)**: Checks for duplicates, drops missing values/crap rows, detects and handles outliers using the Interquartile Range (IQR) method, and splits raw data.
2. **Feature Engineering (`feature_engineering.py`)**: Uses a Scikit-Learn custom transformer to create domain-specific features without target leakage:
   - `Location_Avg_Price_per_sqft`: Derived from training set target stats mapped to locations.
   - `House_Age_Category`: Age grouped into `New`, `Moderate`, and `Old`.
   - `Luxury_Score` & `Total_Amenities`: Numeric indicators summing premium amenities.
   - `Location_Score`: Aggregate rating based on school grades, crime rates, and city center distance.
   - `Area_per_Bedroom` & `Bathroom_Bedroom_Ratio`: Density metrics.
3. **Model Selection & Tuning (`train_model.py`)**: Compares multiple regressors (Linear, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, XGBoost, SVR, KNN, LightGBM) and applies hyperparameter optimization to the top candidates.
4. **Evaluation (`evaluate.py`)**: Evaluates performance using $R^2$, Adj. $R^2$, MAE, MSE, RMSE, and Cross Validation scores. Generates residual plots, actual vs. predicted scatters, learning curves, and model explainability metrics (SHAP and Permutation Importance).
5. **Interactive UI (`app.py`)**: Uses Streamlit to provide an end-user dashboard for property valuation.

---

## Directory Structure

```
house-price-prediction/
│
├── data/
│   ├── raw/                  # Raw CSV dataset
│   └── processed/            # Cleaned splits and model comparisons
│
├── notebooks/
│   └── house_price_prediction.ipynb # Step-by-step EDA & training workbook
│
├── src/
│   ├── __init__.py
│   ├── generate_data.py      # Script to generate realistic synthetic dataset
│   ├── data_preprocessing.py # Data loading, cleaning, diagnostics, and split
│   ├── feature_engineering.py# Custom transformers, scaling, and preprocessor pipelines
│   ├── train_model.py        # Model training loop and hyperparameter tuning
│   ├── evaluate.py           # Metrics calculation and plotting functions
│   ├── predict.py            # Prediction utility and sample inference
│   └── utils.py              # Log setups and joblib serializers
│
├── models/                   # Saved joblib pipelines
│   └── best_model_pipeline.joblib
│
├── app.py                    # Streamlit Dashboard UI
├── requirements.txt          # Package requirements
├── README.md                 # Project documentation
└── project.log               # Project execution logs
```

---

## Feature Scaling: Standard vs MinMax

- **StandardScaler** standardizes features to have a mean of 0 and standard deviation of 1:
  $$x_{scaled} = \frac{x - \mu}{\sigma}$$
  *Best for*: Linear Regression, Logistic Regression, SVR, KNN, and Principal Component Analysis (PCA). Standard scaling is less affected by extreme outliers since it doesn't compress data to a tight boundary.
- **MinMaxScaler** bounds features precisely between $[0, 1]$ (or any specified range):
  $$x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}}$$
  *Best for*: Neural Networks (which expect normalized inputs), algorithms sensitive to positive bounds (like image processing), or when you know the distribution is not Gaussian. It is highly sensitive to outliers.

---

## Getting Started Locally

### 1. Set Up Environment
Create and activate a virtual environment:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the Dataset
Create the synthetic dataset of 5,000 houses (incorporating missing data, duplicates, and outliers):
```bash
python src/generate_data.py
```

### 4. Run Training & Evaluation Pipeline
This trains all models, compares their performance, tunes the best candidate, generates report plots, and exports the serialized pipeline:
```bash
python src/train_model.py
```

### 5. Launch Streamlit Web Application
```bash
streamlit run app.py
```

---

## Deployment Options

### 1. Streamlit Community Cloud (Recommended)
1. Commit the workspace codebase to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. Click "New App", select your repository, branch, and set the entrypoint file to `app.py`.
4. Click **Deploy!** The cloud service automatically detects `requirements.txt` and starts the app.
   > [!NOTE]
   > Make sure the model pipeline (`models/best_model_pipeline.joblib`) is either tracked in Git (e.g. using Git LFS) or generated upon build.

### 2. Render
1. Create a `Render` account and connect your GitHub.
2. Select **Web Service** and choose your repository.
3. Use environment settings:
   - **Environment**: Python
   - **Build Command**: `pip install -r requirements.txt && python src/generate_data.py && python src/train_model.py` (this automatically runs model training on deploy!)
   - **Start Command**: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Click **Deploy**.

### 3. Hugging Face Spaces
1. Create a new Space on [Hugging Face](https://huggingface.co/spaces) and select the **Streamlit** SDK.
2. Clone the Hugging Face git repository.
3. Copy all project files (except virtual environments and large cache files) into the cloned directory.
4. Git push to the Hugging Face remote. The Space will build and deploy automatically.
=======
# house-price-prediction-model
>>>>>>> 934741f0fffec6e1d654cc859614aeafebf27bf0
