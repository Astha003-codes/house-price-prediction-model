import os
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, 
    GradientBoostingRegressor, AdaBoostRegressor
)
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import RandomizedSearchCV, KFold, cross_val_score
import xgboost as xgb
try:
    import lightgbm as lgb
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

from utils import logger, save_artifact, DATA_PROCESSED_DIR, RANDOM_STATE
from feature_engineering import build_preprocessing_pipeline
from evaluate import (
    calculate_metrics, plot_residuals, plot_predictions_vs_actual, 
    plot_feature_importance, plot_permutation_importance, plot_learning_curve
)

def load_processed_data():
    """Load train/test splits from processed directory."""
    X_train = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "X_train.csv"))
    X_test = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "X_test.csv"))
    y_train = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "y_train.csv")).values.ravel()
    y_test = pd.read_csv(os.path.join(DATA_PROCESSED_DIR, "y_test.csv")).values.ravel()
    
    logger.info("Loaded processed splits successfully.")
    return X_train, X_test, y_train, y_test

def get_base_models():
    """Instantiate baseline models."""
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=1.0, max_iter=2000),
        "ElasticNet": ElasticNet(alpha=1.0, l1_ratio=0.5, max_iter=2000),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "Extra Trees": ExtraTreesRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "AdaBoost": AdaBoostRegressor(random_state=RANDOM_STATE),
        "XGBoost": xgb.XGBRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
        "SVR": SVR(kernel="rbf"),
        "K-Neighbors": KNeighborsRegressor(n_neighbors=5)
    }
    
    if LGBM_AVAILABLE:
        models["LightGBM"] = lgb.LGBMRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    else:
        logger.warning("LightGBM not installed. Skipping from comparison.")
        
    return models

def evaluate_all_models(X_train, y_train, X_test, y_test, scaling_method="standard"):
    """Train and evaluate all base models to select candidate models."""
    models = get_base_models()
    results = []
    
    logger.info("Starting model training and evaluation loop...")
    for name, model in models.items():
        logger.info(f"Training base model: {name}")
        
        # Build pipeline
        pipeline = build_preprocessing_pipeline(scaling_method=scaling_method)
        pipeline.steps.append(("model", model))
        
        # Fit pipeline
        pipeline.fit(X_train, y_train)
        
        # Save baseline pipelines for choice in the UI
        if name == "Ridge Regression":
            save_artifact(pipeline, "ridge_regression_pipeline.joblib")
        elif name == "Random Forest":
            save_artifact(pipeline, "random_forest_pipeline.joblib")
        elif name == "XGBoost":
            save_artifact(pipeline, "xgboost_pipeline.joblib")
        elif name == "SVR":
            save_artifact(pipeline, "svr_pipeline.joblib")
            
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Determine number of features after transform (for adjusted R2)
        # Transform X_train using preprocessor to get final shape
        preprocessor = pipeline.named_steps["preprocessor"]
        X_eng = pipeline.named_steps["feature_engineer"].transform(X_train)
        X_trans = preprocessor.transform(X_eng)
        
        # Metrics
        metrics = calculate_metrics(y_test, y_pred, X_trans.shape)
        
        # Cross validation score
        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=kf, scoring="r2", n_jobs=-1)
        
        metrics["Model"] = name
        metrics["CV_R2_Mean"] = np.mean(cv_scores)
        metrics["CV_R2_Std"] = np.std(cv_scores)
        
        results.append(metrics)
        logger.info(f"{name} -> R2: {metrics['R2']:.4f} | CV Mean R2: {metrics['CV_R2_Mean']:.4f}")
        
    df_results = pd.DataFrame(results).sort_values(by="R2", ascending=False).reset_index(drop=True)
    return df_results

def tune_hyperparameters(X_train, y_train, model_name, scaling_method="standard"):
    """Tune hyperparameters for the best selected model."""
    logger.info(f"Performing hyperparameter tuning for {model_name}...")
    
    # Define pipelines and param grids
    pipeline = build_preprocessing_pipeline(scaling_method=scaling_method)
    
    if model_name == "XGBoost":
        model = xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        pipeline.steps.append(("model", model))
        param_grid = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [3, 5, 7, 9],
            "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "model__subsample": [0.6, 0.8, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0]
        }
    elif model_name == "Random Forest":
        model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        pipeline.steps.append(("model", model))
        param_grid = {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [10, 15, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", None]
        }
    elif model_name == "Gradient Boosting":
        model = GradientBoostingRegressor(random_state=RANDOM_STATE)
        pipeline.steps.append(("model", model))
        param_grid = {
            "model__n_estimators": [100, 150, 200],
            "model__max_depth": [3, 5, 7],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__min_samples_split": [2, 5, 10]
        }
    else: # Default/Fallback: Decision Tree
        model = DecisionTreeRegressor(random_state=RANDOM_STATE)
        pipeline.steps.append(("model", model))
        param_grid = {
            "model__max_depth": [5, 10, 15, 20, None],
            "model__min_samples_split": [2, 5, 10, 20],
            "model__min_samples_leaf": [1, 2, 5, 10]
        }
        
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    # Use RandomizedSearchCV to speed up execution
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=param_grid,
        n_iter=12,
        scoring="r2",
        cv=kf,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=1
    )
    
    search.fit(X_train, y_train)
    logger.info(f"Hyperparameter tuning completed. Best R2 score: {search.best_score_:.4f}")
    logger.info(f"Best parameters: {search.best_params_}")
    
    return search.best_estimator_

def run_training_pipeline(scaling_method="standard"):
    """Run full training workflow: compare, tune, evaluate, and save best model."""
    # Ensure data splits exist
    import os
    if not os.path.exists(os.path.join(DATA_PROCESSED_DIR, "X_train.csv")):
        from data_preprocessing import run_preprocessing_pipeline
        run_preprocessing_pipeline()
        
    X_train, X_test, y_train, y_test = load_processed_data()
    
    # 1. Compare models
    comparison_df = evaluate_all_models(X_train, y_train, X_test, y_test, scaling_method)
    logger.info(f"\nModel Comparison Results:\n{comparison_df.to_string()}")
    comparison_df.to_csv(os.path.join(DATA_PROCESSED_DIR, "model_comparison.csv"), index=False)
    
    # 2. Select best base model name
    best_base_name = comparison_df.iloc[0]["Model"]
    logger.info(f"Best base model selected for tuning: {best_base_name}")
    
    # 3. Hyperparameter tuning (we support tuning RF, XGB, GB, and DT)
    # If the best model is none of these, default to XGBoost or Random Forest
    tunable_models = ["XGBoost", "Random Forest", "Gradient Boosting", "Decision Tree"]
    tuning_model_name = best_base_name if best_base_name in tunable_models else "XGBoost"
    
    best_pipeline = tune_hyperparameters(X_train, y_train, tuning_model_name, scaling_method)
    
    # Evaluate Tuned Pipeline
    y_pred = best_pipeline.predict(X_test)
    
    # Feature Names extraction for plotting
    preprocessor = best_pipeline.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    # clean names
    feature_names = [f.split("__")[-1] for f in feature_names]
    
    # Create evaluation directory under reports/
    reports_dir = os.path.join(os.path.dirname(DATA_PROCESSED_DIR), "reports")
    if not os.path.exists(reports_dir):
        os.makedirs(reports_dir)
        
    # Generate and save diagnostic plots
    plot_residuals(y_test, y_pred, save_path=os.path.join(reports_dir, "residuals_plot.png"))
    plot_predictions_vs_actual(y_test, y_pred, save_path=os.path.join(reports_dir, "predictions_vs_actual.png"))
    plot_feature_importance(best_pipeline, feature_names, top_n=20, save_path=os.path.join(reports_dir, "feature_importance.png"))
    
    # Optional plots (Permutation Importance can take extra time so sample test set)
    test_sample_size = min(1000, len(X_test))
    plot_permutation_importance(
        best_pipeline, 
        X_test.iloc[:test_sample_size], 
        y_test[:test_sample_size], 
        feature_names, 
        top_n=15, 
        save_path=os.path.join(reports_dir, "permutation_importance.png")
    )
    
    # Learning Curve
    plot_learning_curve(best_pipeline, X_train, y_train, cv=3, save_path=os.path.join(reports_dir, "learning_curve.png"))
    
    # 4. Save best pipeline
    save_artifact(best_pipeline, "best_model_pipeline.joblib")
    logger.info("Training pipeline completed successfully. Best model pipeline saved.")
    
    # Print metrics
    final_metrics = calculate_metrics(y_test, y_pred, X_test.shape)
    logger.info(f"Final Tuned {tuning_model_name} Test Metrics:")
    for k, v in final_metrics.items():
        logger.info(f"  {k}: {v:.4f}")

if __name__ == "__main__":
    from utils import setup_logging
    setup_logging()
    run_training_pipeline()
