"""
House Price Predictor - Model Training Script
Author: Lalitaditya Tickoo
Description: Trains and evaluates multiple ML models for house price prediction.
             Saves the best model for deployment.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def load_data():
    print("=" * 60)
    print("STEP 1: Loading California Housing Dataset...")
    print("=" * 60)
    
    housing = fetch_california_housing()
    df = pd.DataFrame(housing.data, columns=housing.feature_names)
    df['Price'] = housing.target * 100000
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Total Samples: {len(df)}")
    print(f"\nFeature Names: {list(housing.feature_names)}")
    print(f"\nPrice Statistics:")
    print(f"  Min:    ${df['Price'].min():,.0f}")
    print(f"  Max:    ${df['Price'].max():,.0f}")
    print(f"  Mean:   ${df['Price'].mean():,.0f}")
    print(f"  Median: ${df['Price'].median():,.0f}")
    print(f"\nFirst 5 rows:")
    print(df.head().to_string())
    
    return df, housing.feature_names


def explore_data(df):
    print("\n" + "=" * 60)
    print("STEP 2: Exploratory Data Analysis...")
    print("=" * 60)
    
    os.makedirs("plots", exist_ok=True)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('House Price Predictor - Exploratory Data Analysis', fontsize=16, fontweight='bold')
    
    axes[0, 0].hist(df['Price'], bins=50, color='#3498db', edgecolor='black', linewidth=0.3, alpha=0.8)
    axes[0, 0].set_title('House Price Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Price ($)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(df['Price'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: ${df['Price'].mean():,.0f}")
    axes[0, 0].legend()
    
    scatter = axes[0, 1].scatter(df['MedInc'], df['Price'], c=df['Price'], cmap='viridis', alpha=0.3, s=5)
    axes[0, 1].set_title('Median Income vs House Price', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Median Income ($10k)')
    axes[0, 1].set_ylabel('Price ($)')
    plt.colorbar(scatter, ax=axes[0, 1], label='Price ($)')
    
    corr_matrix = df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
                center=0, ax=axes[1, 0], square=True, annot_kws={'size': 7})
    axes[1, 0].set_title('Feature Correlation Heatmap', fontsize=12, fontweight='bold')
    
    scatter2 = axes[1, 1].scatter(df['Longitude'], df['Latitude'], c=df['Price'], 
                                   cmap='plasma', alpha=0.3, s=3)
    axes[1, 1].set_title('Geographic Price Distribution (California)', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Longitude')
    axes[1, 1].set_ylabel('Latitude')
    plt.colorbar(scatter2, ax=axes[1, 1], label='Price ($)')
    
    plt.tight_layout()
    plt.savefig('plots/eda_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: plots/eda_analysis.png")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    price_corr = corr_matrix['Price'].drop('Price').sort_values(ascending=True)
    colors = ['#e74c3c' if x < 0 else '#2ecc71' for x in price_corr.values]
    price_corr.plot(kind='barh', ax=ax, color=colors, edgecolor='black', linewidth=0.3)
    ax.set_title('Feature Correlation with House Price', fontsize=14, fontweight='bold')
    ax.set_xlabel('Correlation Coefficient')
    ax.axvline(x=0, color='black', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig('plots/feature_correlations.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: plots/feature_correlations.png")


def train_models(df, feature_names):
    print("\n" + "=" * 60)
    print("STEP 3: Training Models...")
    print("=" * 60)
    
    os.makedirs("models", exist_ok=True)
    
    X = df[list(feature_names)]
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Testing set:  {len(X_test)} samples")
    
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=5, learning_rate=0.1, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')
        
        results[name] = {
            'model': model,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'y_pred': y_pred
        }
        
        print(f"  MAE:     ${mae:,.0f}")
        print(f"  RMSE:    ${rmse:,.0f}")
        print(f"  R2 Score: {r2:.4f}")
        print(f"  CV R2 (5-fold): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    
    best_name = max(results, key=lambda x: results[x]['r2'])
    best_result = results[best_name]
    
    print(f"\n{'=' * 60}")
    print(f"BEST MODEL: {best_name}")
    print(f"  R2 Score: {best_result['r2']:.4f}")
    print(f"  MAE:      ${best_result['mae']:,.0f}")
    print(f"  RMSE:     ${best_result['rmse']:,.0f}")
    print(f"{'=' * 60}")
    
    joblib.dump(best_result['model'], 'models/model.joblib')
    joblib.dump(scaler, 'models/scaler.joblib')
    joblib.dump(list(feature_names), 'models/feature_names.joblib')
    joblib.dump({
        'r2': best_result['r2'],
        'mae': best_result['mae'],
        'rmse': best_result['rmse'],
        'model_name': best_name
    }, 'models/metrics.joblib')
    
    print("\nSaved: models/model.joblib")
    print("Saved: models/scaler.joblib")
    print("Saved: models/feature_names.joblib")
    print("Saved: models/metrics.joblib")
    
    return results, y_test, best_name


def plot_results(results, y_test, best_name):
    print("\n" + "=" * 60)
    print("STEP 4: Generating Performance Plots...")
    print("=" * 60)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    model_names = list(results.keys())
    r2_scores = [results[m]['r2'] for m in model_names]
    colors = ['#2ecc71' if m == best_name else '#3498db' for m in model_names]
    
    bars = axes[0, 0].barh(model_names, r2_scores, color=colors, edgecolor='black', linewidth=0.3)
    axes[0, 0].set_title('R2 Score Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('R2 Score')
    axes[0, 0].set_xlim(0, 1)
    for bar, score in zip(bars, r2_scores):
        axes[0, 0].text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{score:.4f}', va='center', fontweight='bold', fontsize=10)
    
    mae_scores = [results[m]['mae'] for m in model_names]
    bars2 = axes[0, 1].barh(model_names, mae_scores, color=colors, edgecolor='black', linewidth=0.3)
    axes[0, 1].set_title('Mean Absolute Error Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('MAE ($)')
    for bar, score in zip(bars2, mae_scores):
        axes[0, 1].text(bar.get_width() + 500, bar.get_y() + bar.get_height()/2,
                        f'${score:,.0f}', va='center', fontweight='bold', fontsize=10)
    
    best_pred = results[best_name]['y_pred']
    axes[1, 0].scatter(y_test, best_pred, alpha=0.3, s=5, color='#3498db')
    max_val = max(y_test.max(), best_pred.max())
    axes[1, 0].plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    axes[1, 0].set_title(f'Actual vs Predicted ({best_name})', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Actual Price ($)')
    axes[1, 0].set_ylabel('Predicted Price ($)')
    axes[1, 0].legend()
    
    residuals = y_test - best_pred
    axes[1, 1].hist(residuals, bins=50, color='#9b59b6', edgecolor='black', linewidth=0.3, alpha=0.8)
    axes[1, 1].axvline(x=0, color='red', linewidth=2, linestyle='--')
    axes[1, 1].set_title(f'Residual Distribution ({best_name})', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Residual (Actual - Predicted) ($)')
    axes[1, 1].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig('plots/model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: plots/model_comparison.png")
    
    best_model = results[best_name]['model']
    if hasattr(best_model, 'feature_importances_'):
        feature_names = joblib.load('models/feature_names.joblib')
        importances = best_model.feature_importances_
        indices = np.argsort(importances)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(len(indices)), importances[indices], color='#e67e22', edgecolor='black', linewidth=0.3)
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_title(f'Feature Importance ({best_name})', fontsize=14, fontweight='bold')
        ax.set_xlabel('Importance')
        
        plt.tight_layout()
        plt.savefig('plots/feature_importance.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved: plots/feature_importance.png")


def main():
    print("\nHOUSE PRICE PREDICTOR - TRAINING PIPELINE\n")
    
    df, feature_names = load_data()
    explore_data(df)
    results, y_test, best_name = train_models(df, feature_names)
    plot_results(results, y_test, best_name)
    
    best = results[best_name]
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"""
    Best Model: {best_name}
    R2 Score:   {best['r2']:.4f}
    MAE:        ${best['mae']:,.0f}
    RMSE:       ${best['rmse']:,.0f}
    
    To launch the web app, run:
      streamlit run app.py
    """)


if __name__ == "__main__":
    main()