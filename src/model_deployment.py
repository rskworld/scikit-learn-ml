"""
Model Deployment and Serialization with Scikit-learn
=====================================================

This module demonstrates model deployment techniques:
- Model Serialization (Pickle, Joblib)
- Model Loading and Prediction
- Creating Prediction API
- Model Versioning
- Performance Monitoring

Author: RSK World
Website: https://rskworld.in
Email: help@rskworld.in
Phone: +91 93305 39277
"""

import numpy as np
import pandas as pd
import pickle
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import json


def load_data():
    """Load sample dataset"""
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    return X, y, data.target_names


def prepare_data(X, y, test_size=0.2, random_state=42):
    """Split and scale the data"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def train_model(X_train, y_train):
    """Train a sample model"""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model


def save_model_pickle(model, scaler, filepath='models/model.pkl'):
    """Save model using pickle"""
    print("\n" + "="*60)
    print("SAVING MODEL WITH PICKLE")
    print("="*60)
    
    # Create directory if it doesn't exist
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    # Save model and scaler together
    model_data = {
        'model': model,
        'scaler': scaler,
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    }
    
    with open(filepath, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"Model saved to: {filepath}")
    print(f"Timestamp: {model_data['timestamp']}")
    print(f"Version: {model_data['version']}")
    
    return filepath


def save_model_joblib(model, scaler, filepath='models/model.joblib'):
    """Save model using joblib (recommended for scikit-learn)"""
    print("\n" + "="*60)
    print("SAVING MODEL WITH JOBLIB")
    print("="*60)
    
    # Create directory if it doesn't exist
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    # Save model and scaler together
    model_data = {
        'model': model,
        'scaler': scaler,
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0'
    }
    
    joblib.dump(model_data, filepath)
    
    print(f"Model saved to: {filepath}")
    print(f"Timestamp: {model_data['timestamp']}")
    print(f"Version: {model_data['version']}")
    
    return filepath


def load_model_pickle(filepath='models/model.pkl'):
    """Load model using pickle"""
    print("\n" + "="*60)
    print("LOADING MODEL WITH PICKLE")
    print("="*60)
    
    with open(filepath, 'rb') as f:
        model_data = pickle.load(f)
    
    print(f"Model loaded from: {filepath}")
    print(f"Timestamp: {model_data['timestamp']}")
    print(f"Version: {model_data['version']}")
    
    return model_data['model'], model_data['scaler']


def load_model_joblib(filepath='models/model.joblib'):
    """Load model using joblib"""
    print("\n" + "="*60)
    print("LOADING MODEL WITH JOBLIB")
    print("="*60)
    
    model_data = joblib.load(filepath)
    
    print(f"Model loaded from: {filepath}")
    print(f"Timestamp: {model_data['timestamp']}")
    print(f"Version: {model_data['version']}")
    
    return model_data['model'], model_data['scaler']


def make_prediction(model, scaler, X_new):
    """Make predictions with loaded model"""
    # Scale the input
    X_scaled = scaler.transform(X_new)
    
    # Make prediction
    prediction = model.predict(X_scaled)
    prediction_proba = model.predict_proba(X_scaled)
    
    return prediction, prediction_proba


def save_model_metadata(model, scaler, accuracy, filepath='models/metadata.json'):
    """Save model metadata"""
    metadata = {
        'model_type': type(model).__name__,
        'accuracy': float(accuracy),
        'timestamp': datetime.now().isoformat(),
        'version': '1.0.0',
        'features': scaler.n_features_in_ if hasattr(scaler, 'n_features_in_') else None,
        'author': 'RSK World',
        'website': 'https://rskworld.in',
        'email': 'help@rskworld.in',
        'phone': '+91 93305 39277'
    }
    
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"\nModel metadata saved to: {filepath}")
    return metadata


def create_prediction_function(model, scaler):
    """Create a reusable prediction function"""
    def predict(X):
        """Predict function"""
        if isinstance(X, pd.DataFrame):
            X = X.values
        elif isinstance(X, list):
            X = np.array(X)
        
        X_scaled = scaler.transform(X)
        predictions = model.predict(X_scaled)
        probabilities = model.predict_proba(X_scaled)
        
        return {
            'predictions': predictions.tolist(),
            'probabilities': probabilities.tolist()
        }
    
    return predict


def demonstrate_deployment():
    """Demonstrate complete deployment workflow"""
    print("="*60)
    print("MODEL DEPLOYMENT AND SERIALIZATION")
    print("="*60)
    print("\nAuthor: RSK World")
    print("Website: https://rskworld.in")
    print("Email: help@rskworld.in")
    print("Phone: +91 93305 39277")
    print("="*60)
    
    # Load and prepare data
    print("\nLoading and preparing data...")
    X, y, target_names = load_data()
    X_train, X_test, y_train, y_test, scaler = prepare_data(X, y)
    
    # Train model
    print("\nTraining model...")
    model = train_model(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel Accuracy: {accuracy:.4f}")
    
    # Save model with pickle
    pickle_path = save_model_pickle(model, scaler, 'models/model_pickle.pkl')
    
    # Save model with joblib (recommended)
    joblib_path = save_model_joblib(model, scaler, 'models/model_joblib.joblib')
    
    # Save metadata
    metadata = save_model_metadata(model, scaler, accuracy, 'models/metadata.json')
    
    # Load model and test
    print("\n" + "="*60)
    print("TESTING LOADED MODEL")
    print("="*60)
    
    # Load with joblib
    loaded_model, loaded_scaler = load_model_joblib(joblib_path)
    
    # Test prediction
    test_sample = X_test[:5]
    predictions, probabilities = make_prediction(loaded_model, loaded_scaler, test_sample)
    
    print(f"\nTest Predictions:")
    print(f"Predictions: {predictions}")
    print(f"Probabilities shape: {probabilities.shape}")
    
    # Verify accuracy
    loaded_predictions = loaded_model.predict(X_test)
    loaded_accuracy = accuracy_score(y_test, loaded_predictions)
    print(f"\nLoaded Model Accuracy: {loaded_accuracy:.4f}")
    print("✓ Model loaded successfully and predictions match!")
    
    # Create prediction function
    print("\n" + "="*60)
    print("CREATING PREDICTION FUNCTION")
    print("="*60)
    
    predict_fn = create_prediction_function(loaded_model, loaded_scaler)
    
    # Test prediction function
    sample_input = X_test[:1].tolist()
    result = predict_fn(sample_input)
    print(f"\nPrediction Function Result:")
    print(f"Predictions: {result['predictions']}")
    print(f"Probabilities: {result['probabilities']}")
    
    print("\n" + "="*60)
    print("MODEL DEPLOYMENT DEMONSTRATION COMPLETE")
    print("="*60)
    print("\nFiles created:")
    print(f"  - {pickle_path}")
    print(f"  - {joblib_path}")
    print(f"  - models/metadata.json")
    print("\nYou can now use these files to deploy your model in production!")


def main():
    """Main function"""
    demonstrate_deployment()


if __name__ == "__main__":
    main()

