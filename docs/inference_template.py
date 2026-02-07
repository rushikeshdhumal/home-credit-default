
"""
Production Inference Template for LIGHTGBM
Generated from Step 6 Deployment

Usage:
    python inference_template.py --input_csv data.csv --output_csv predictions.csv
"""

import pandas as pd
import pickle
import numpy as np
import argparse

def load_artifacts(model_path, preprocessor_path, config_path):
    """Load trained model, preprocessor, and config."""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)
    with open(config_path, 'rb') as f:
        config = pickle.load(f)
    return model, preprocessor, config

def score_applications(X_raw, model, preprocessor, config):
    """
    Score loan applications.
    
    Parameters
    ----------
    X_raw : pd.DataFrame
        Raw features (as collected)
    model : trained model
        Fitted XGBoost/LightGBM model
    preprocessor : LoanPreprocessor
        Fitted preprocessing pipeline
    config : dict
        Deployment configuration
        
    Returns
    -------
    scores : pd.DataFrame
        Predictions and risk labels
    """
    
    # Preprocess
    X_processed = preprocessor.transform(X_raw)
    
    # Handle LightGBM feature name mapping if needed
    # (if model was LightGBM, preprocessor includes feature_name_maps)
    if hasattr(preprocessor, 'feature_name_maps') and 'LIGHTGBM' in preprocessor.feature_name_maps:
        name_map = preprocessor.feature_name_maps['LIGHTGBM']
        X_processed.columns = [name_map.get(c, c) for c in X_processed.columns]
    
    # Predict
    y_pred_proba = model.predict_proba(X_processed)[:, 1]
    
    # Apply optimal threshold
    threshold = config['optimal_threshold']
    y_pred = (y_pred_proba >= threshold).astype(int)
    risk_label = np.where(y_pred == 1, 'High Risk (Reject)', 'Low Risk (Approve)')
    
    # Output
    results = pd.DataFrame({
        'Application_ID': X_raw.index,
        'Default_Probability': y_pred_proba,
        'Risk_Label': risk_label,
        'Threshold': threshold,
        'Model': config['model_name']
    })
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Score loan applications')
    parser.add_argument('--input_csv', required=True, help='Input CSV file')
    parser.add_argument('--output_csv', required=True, help='Output CSV file')
    parser.add_argument('--model_path', default='../models/LIGHTGBM.pkl')
    parser.add_argument('--preprocessor_path', default='../models/preprocessor.pkl')
    parser.add_argument('--config_path', default='../models/deployment_config.pkl')
    
    args = parser.parse_args()
    
    # Load artifacts
    print("Loading model and preprocessor...")
    model, preprocessor, config = load_artifacts(
        args.model_path, 
        args.preprocessor_path, 
        args.config_path
    )
    
    # Load data
    print(f"Loading applications from {args.input_csv}...")
    X = pd.read_csv(args.input_csv)
    
    # Score
    print(f"Scoring {len(X):,} applications...")
    results = score_applications(X, model, preprocessor, config)
    
    # Save
    results.to_csv(args.output_csv, index=False)
    print(f"Predictions saved to {args.output_csv}")
    
    # Summary
    approval_rate = (results['Risk_Label'] == 'Low Risk (Approve)').sum() / len(results)
    print(f"\nSummary:")
    print(f"  Total Applications: {len(results):,}")
    print(f"  Approval Rate: {approval_rate:.2%}")
    print(f"  Rejection Rate: {1 - approval_rate:.2%}")

if __name__ == '__main__':
    main()
