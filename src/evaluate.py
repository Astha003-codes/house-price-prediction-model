import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import learning_curve
from sklearn.inspection import permutation_importance
import shap
from utils import logger, MODELS_DIR

def calculate_metrics(y_true, y_pred, X_shape):
    """Calculate standard regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    # Adjusted R2 = 1 - [(1 - R2) * (n - 1) / (n - k - 1)]
    n = X_shape[0]
    k = X_shape[1]
    if n - k - 1 > 0:
        adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - k - 1))
    else:
        adj_r2 = r2 # fallback if dimensions are tight
        
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Adjusted_R2": adj_r2
    }

def plot_residuals(y_true, y_pred, save_path=None):
    """Plot residuals scatter and distribution."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Residuals vs Predicted
    sns.scatterplot(x=y_pred, y=residuals, ax=axes[0], alpha=0.5, color="#1f77b4")
    axes[0].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted Values")
    axes[0].set_ylabel("Residuals (Actual - Predicted)")
    axes[0].set_title("Residuals vs. Predicted Values")
    
    # Residuals distribution
    sns.histplot(residuals, kde=True, ax=axes[1], color="#2ca02c")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual Value")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Distribution of Residuals")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Saved residual plot to {save_path}")
    plt.close()

def plot_predictions_vs_actual(y_true, y_pred, save_path=None):
    """Plot predicted vs actual scatter."""
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.5, color="#d62728")
    
    # Diagonal line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, color="blue")
    
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Predicted vs. Actual Prices")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Saved predictions vs actual plot to {save_path}")
    plt.close()

def plot_feature_importance(model, feature_names, top_n=20, save_path=None):
    """Plot feature importances if the model supports it."""
    # Check if model has feature_importances_ or coef_
    importances = None
    title = "Feature Importances"
    
    # If the model is a pipeline, we check the final estimator
    estimator = model
    if hasattr(model, "steps"):
        estimator = model.steps[-1][1]
        
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_)
        title = "Feature Coefficients (Magnitude)"
        
    if importances is None:
        logger.warning("Model does not have feature_importances_ or coef_ attributes.")
        return
        
    # Check dimensions
    if len(importances) != len(feature_names):
        # This can happen if ColumnTransformer output length differs (e.g. one-hot encoding expands columns)
        logger.warning(f"Length of importances ({len(importances)}) does not match feature names ({len(feature_names)}). Cannot plot.")
        return
        
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(12, 8))
    sns.barplot(x=importances[indices], y=np.array(feature_names)[indices], palette="viridis")
    plt.title(f"Top {top_n} {title}")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Saved feature importance plot to {save_path}")
    plt.close()

def plot_permutation_importance(model, X_val, y_val, feature_names, top_n=15, save_path=None):
    """Calculate and plot permutation importance."""
    logger.info("Calculating permutation importance (this might take a few moments)...")
    result = permutation_importance(model, X_val, y_val, n_repeats=5, random_state=42, n_jobs=-1)
    
    importances_mean = result.importances_mean
    indices = np.argsort(importances_mean)[::-1][:top_n]
    
    plt.figure(figsize=(12, 8))
    sns.barplot(
        x=importances_mean[indices], 
        y=np.array(feature_names)[indices], 
        palette="magma"
    )
    plt.title(f"Top {top_n} Permutation Importances (Validation Set)")
    plt.xlabel("Mean Decrease in R2 Score")
    plt.ylabel("Features")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Saved permutation importance plot to {save_path}")
    plt.close()

def plot_shap_summary(pipeline, X_sample, save_path=None):
    """
    Generate SHAP summary plot.
    pipeline is the full Pipeline including feature_engineer and preprocessor.
    X_sample is raw dataframe sample.
    """
    logger.info("Generating SHAP summary plot...")
    try:
        # 1. Transform raw sample data to pipeline output
        # If pipeline has multiple steps, we fit/transform through all steps except final estimator
        feature_engineer = pipeline.named_steps["feature_engineer"]
        preprocessor = pipeline.named_steps["preprocessor"]
        estimator = pipeline.named_steps[-1][1]
        
        # Get feature names from preprocessor
        # In modern scikit-learn, ColumnTransformer has get_feature_names_out()
        X_engineered = feature_engineer.transform(X_sample)
        X_trans = preprocessor.transform(X_engineered)
        
        feature_names = preprocessor.get_feature_names_out()
        # strip prefix like 'num__' or 'cat__' for cleaner display
        feature_names = [f.split("__")[-1] for f in feature_names]
        
        # 2. Compute SHAP values
        # Depending on estimator type, use Explainer or TreeExplainer
        explainer = shap.Explainer(estimator, X_trans)
        shap_values = explainer(X_trans)
        
        # Plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_trans, feature_names=feature_names, show=False)
        plt.title("SHAP Summary Plot", fontsize=14)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300)
            logger.info(f"Saved SHAP summary plot to {save_path}")
        plt.close()
    except Exception as e:
        logger.error(f"Failed to generate SHAP summary plot: {e}")

def plot_learning_curve(estimator, X, y, cv=5, save_path=None):
    """Plot learning curves to diagnose high bias/variance."""
    logger.info("Generating learning curve...")
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1, 
        train_sizes=np.linspace(0.1, 1.0, 5), 
        scoring="r2"
    )
    
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    test_scores_mean = np.mean(test_scores, axis=1)
    test_scores_std = np.std(test_scores, axis=1)
    
    plt.figure(figsize=(10, 6))
    plt.fill_between(train_sizes, train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_scores_mean - test_scores_std,
                     test_scores_mean + test_scores_std, alpha=0.1, color="g")
    
    plt.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training Score")
    plt.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Cross-validation Score")
    
    plt.xlabel("Training Examples")
    plt.ylabel("R2 Score")
    plt.title("Learning Curve")
    plt.legend(loc="best")
    plt.grid(True)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        logger.info(f"Saved learning curve plot to {save_path}")
    plt.close()
