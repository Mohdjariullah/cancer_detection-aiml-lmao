"""
Cancer Detection using KNN - Model Training Script
This script trains a KNN classifier for cancer detection using an alternative cancer dataset.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Set style for plots
try:
    plt.style.use('seaborn-v0_8')
except OSError:
    try:
        plt.style.use('seaborn')
    except OSError:
        plt.style.use('default')
sns.set_palette("husl")

def load_data():
    """
    Load cancer dataset. Using a liver cancer dataset structure.
    If dataset file doesn't exist, create synthetic data for demonstration.
    """
    dataset_path = 'cancer_detection/data.csv'
    
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
        print(f"Dataset loaded from {dataset_path}")
    else:
        print("Dataset file not found. Creating synthetic liver cancer dataset...")
        # Create synthetic liver cancer dataset with realistic features
        np.random.seed(42)
        n_samples = 500
        
        # Features for liver cancer detection
        data = {
            'Age': np.random.randint(20, 80, n_samples),
            'Gender': np.random.choice([0, 1], n_samples),  # 0: Female, 1: Male
            'Total_Bilirubin': np.random.uniform(0.1, 3.0, n_samples),
            'Direct_Bilirubin': np.random.uniform(0.0, 1.5, n_samples),
            'Alkaline_Phosphotase': np.random.randint(63, 400, n_samples),
            'Alamine_Aminotransferase': np.random.randint(10, 200, n_samples),
            'Aspartate_Aminotransferase': np.random.randint(10, 200, n_samples),
            'Total_Proteins': np.random.uniform(6.0, 8.5, n_samples),
            'Albumin': np.random.uniform(3.0, 5.5, n_samples),
            'Albumin_and_Globulin_Ratio': np.random.uniform(0.5, 2.5, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Create target variable (1: Cancer, 0: No Cancer)
        # Higher bilirubin, AST, ALT, and lower albumin increase cancer probability
        cancer_prob = (
            (df['Total_Bilirubin'] > 1.2).astype(int) * 0.3 +
            (df['Direct_Bilirubin'] > 0.5).astype(int) * 0.2 +
            (df['Aspartate_Aminotransferase'] > 100).astype(int) * 0.2 +
            (df['Alamine_Aminotransferase'] > 100).astype(int) * 0.15 +
            (df['Albumin'] < 3.5).astype(int) * 0.15
        )
        df['Target'] = (cancer_prob + np.random.random(n_samples) * 0.3 > 0.5).astype(int)
        
        # Save synthetic dataset
        os.makedirs('cancer_detection', exist_ok=True)
        df.to_csv(dataset_path, index=False)
        print(f"Synthetic dataset created and saved to {dataset_path}")
    
    return df

def explore_data(df):
    """Perform data exploration and visualization."""
    print("\n" + "="*60)
    print("DATA EXPLORATION")
    print("="*60)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"\nColumn Names: {list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nMissing Values:\n{df.isnull().sum()}")
    print(f"\nStatistical Summary:\n{df.describe()}")
    print(f"\nTarget Distribution:\n{df['Target'].value_counts()}")
    print(f"\nTarget Percentage:\n{df['Target'].value_counts(normalize=True) * 100}")
    
    # Create visualizations directory
    os.makedirs('cancer_detection/visualizations', exist_ok=True)
    
    # Distribution plots for numerical features
    numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'Target' in numerical_features:
        numerical_features.remove('Target')
    
    n_features = len(numerical_features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, feature in enumerate(numerical_features[:len(axes)]):
        df[feature].hist(bins=30, ax=axes[idx], edgecolor='black')
        axes[idx].set_title(f'Distribution of {feature}')
        axes[idx].set_xlabel(feature)
        axes[idx].set_ylabel('Frequency')
    
    # Hide extra subplots
    for idx in range(len(numerical_features), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('cancer_detection/visualizations/feature_distributions.png', dpi=300, bbox_inches='tight')
    print("\nFeature distributions saved to visualizations/feature_distributions.png")
    plt.close()
    
    # Correlation heatmap
    plt.figure(figsize=(12, 10))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig('cancer_detection/visualizations/correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print("Correlation heatmap saved to visualizations/correlation_heatmap.png")
    plt.close()
    
    # Box plots for features by target
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, feature in enumerate(numerical_features[:6]):
        df.boxplot(column=feature, by='Target', ax=axes[idx])
        axes[idx].set_title(f'{feature} by Target')
        axes[idx].set_xlabel('Target (0: No Cancer, 1: Cancer)')
        axes[idx].set_ylabel(feature)
    
    # Hide extra subplots
    for idx in range(6, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Feature Distributions by Target Variable', fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig('cancer_detection/visualizations/boxplots_by_target.png', dpi=300, bbox_inches='tight')
    print("Box plots saved to visualizations/boxplots_by_target.png")
    plt.close()

def prepare_data(df):
    """Prepare data for training."""
    # Separate features and target
    X = df.drop('Target', axis=1)
    y = df['Target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns

def train_knn_model(X_train, X_test, y_train, y_test):
    """Train KNN model with hyperparameter tuning."""
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    # Hyperparameter tuning
    print("\nPerforming hyperparameter tuning...")
    param_grid = {'n_neighbors': range(1, 31)}
    knn = KNeighborsClassifier()
    grid_search = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    best_k = grid_search.best_params_['n_neighbors']
    print(f"\nBest k value: {best_k}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    # Train final model with best k
    best_model = KNeighborsClassifier(n_neighbors=best_k)
    best_model.fit(X_train, y_train)
    
    # Cross-validation scores
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"\nCross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Plot accuracy vs k values
    k_values = range(1, 31)
    k_scores = []
    for k in k_values:
        knn_temp = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn_temp, X_train, y_train, cv=5, scoring='accuracy')
        k_scores.append(scores.mean())
    
    plt.figure(figsize=(12, 6))
    plt.plot(k_values, k_scores, marker='o', linestyle='-', linewidth=2, markersize=8)
    plt.axvline(x=best_k, color='r', linestyle='--', label=f'Best k={best_k}')
    plt.xlabel('k (Number of Neighbors)', fontsize=12)
    plt.ylabel('Cross-Validation Accuracy', fontsize=12)
    plt.title('KNN: Accuracy vs k Value', fontsize=14, pad=15)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('cancer_detection/visualizations/knn_accuracy_vs_k.png', dpi=300, bbox_inches='tight')
    print("\nAccuracy vs k plot saved to visualizations/knn_accuracy_vs_k.png")
    plt.close()
    
    return best_model

def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model."""
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:\n{cm}")
    
    # Classification Report
    print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    
    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['No Cancer', 'Cancer'],
                yticklabels=['No Cancer', 'Cancer'])
    plt.title('Confusion Matrix', fontsize=14, pad=15)
    plt.ylabel('Actual', fontsize=12)
    plt.xlabel('Predicted', fontsize=12)
    plt.tight_layout()
    plt.savefig('cancer_detection/visualizations/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\nConfusion matrix saved to visualizations/confusion_matrix.png")
    plt.close()
    
    return accuracy, precision, recall, f1

def save_model(model, scaler, feature_names):
    """Save the trained model and scaler."""
    os.makedirs('cancer_detection/models', exist_ok=True)
    
    joblib.dump(model, 'cancer_detection/models/knn_model.pkl')
    joblib.dump(scaler, 'cancer_detection/models/scaler.pkl')
    joblib.dump(feature_names, 'cancer_detection/models/feature_names.pkl')
    
    print("\n" + "="*60)
    print("MODEL SAVED")
    print("="*60)
    print("\nModel saved to: cancer_detection/models/knn_model.pkl")
    print("Scaler saved to: cancer_detection/models/scaler.pkl")
    print("Feature names saved to: cancer_detection/models/feature_names.pkl")

def main():
    """Main function to run the training pipeline."""
    print("="*60)
    print("CANCER DETECTION USING KNN - MODEL TRAINING")
    print("="*60)
    
    # Load data
    df = load_data()
    
    # Explore data
    explore_data(df)
    
    # Prepare data
    X_train, X_test, y_train, y_test, scaler, feature_names = prepare_data(df)
    
    # Train model
    model = train_knn_model(X_train, X_test, y_train, y_test)
    
    # Evaluate model
    evaluate_model(model, X_test, y_test)
    
    # Save model
    save_model(model, scaler, feature_names)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)

if __name__ == "__main__":
    main()

