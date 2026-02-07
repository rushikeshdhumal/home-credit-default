import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pickle


class SHAPExplainer:
    """
    SHAP-based model explainability for credit risk models.
    
    Generates:
    - Global feature importance
    - Local (instance-level) explanations
    - Visualizations for stakeholders
    """

    def __init__(self, model, model_name, X_background=None, feature_names=None):
        """
        Initialize SHAP explainer.
        
        Parameters
        ----------
        model : trained model
            XGBoost, LightGBM, or sklearn model
        model_name : str
            Name of model (for logging/saving)
        X_background : pd.DataFrame, optional
            Background dataset for SHAP (subset of training data)
            If None, uses full X_train (slower)
        feature_names : list, optional
            Feature names (for renaming if needed)
        """
        self.model = model
        self.model_name = model_name
        self.feature_names = feature_names
        
        # Initialize SHAP explainer based on model type
        if 'xgboost' in str(type(model)).lower() or 'xgb' in str(type(model)).lower():
            self.explainer = shap.TreeExplainer(model)
            print(f"Initialized TreeExplainer for XGBoost")
        elif 'lightgbm' in str(type(model)).lower() or 'lgbm' in str(type(model)).lower():
            self.explainer = shap.TreeExplainer(model)
            print(f"Initialized TreeExplainer for LightGBM")
        elif ('randomforest' in str(type(model)).lower()
              or 'decisiontree' in str(type(model)).lower()):
            self.explainer = shap.TreeExplainer(model)
            print(f"Initialized TreeExplainer for sklearn tree model")
        else:
            # Fallback: KernelExplainer (model-agnostic, slower)
            if X_background is None:
                raise ValueError("X_background required for KernelExplainer")
            self.explainer = shap.KernelExplainer(
                model.predict_proba, 
                shap.sample(X_background, 100)
            )
            print(f"Initialized KernelExplainer (model-agnostic)")

        self.shap_values = None
        self.expected_value = None

    def compute_shap_values(self, X, max_samples=None):
        """
        Compute SHAP values for dataset.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (validation or test set)
        max_samples : int, optional
            Subsample X for speed (default: use all)
            
        Returns
        -------
        shap_values : np.ndarray
            SHAP values for each prediction
        """
        print(f"\nComputing SHAP values for {len(X):,} samples...")
        
        if max_samples and len(X) > max_samples:
            X = X.sample(n=max_samples, random_state=42)
            print(f"  Subsampled to {max_samples:,} for speed")
        
        # Compute SHAP values
        shap_values = self.explainer.shap_values(X)
        
        # Handle binary classification (SHAP returns [negative_class, positive_class])
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Use positive class (default)
        
        self.shap_values = shap_values
        self.expected_value = self.explainer.expected_value
        
        # Handle binary expected_value
        if isinstance(self.expected_value, (list, np.ndarray)):
            self.expected_value = self.expected_value[1]
        
        print(f"SHAP values computed: {self.shap_values.shape}")
        
        return shap_values

    # ==================== GLOBAL EXPLAINABILITY ====================

    def plot_feature_importance(self, X, top_n=20, save_path=None):
        """
        Plot global feature importance (mean absolute SHAP values).
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        top_n : int
            Number of top features to show
        save_path : str, optional
            Path to save plot
        """
        if self.shap_values is None:
            raise ValueError("Compute SHAP values first using compute_shap_values()")
        
        print(f"\n{'='*80}")
        print(f"GLOBAL FEATURE IMPORTANCE (Top {top_n})")
        print(f"{'='*80}")
        
        # Calculate mean absolute SHAP value per feature
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Mean_|SHAP|': np.abs(self.shap_values).mean(axis=0)
        }).sort_values('Mean_|SHAP|', ascending=False)
        
        print("\n" + feature_importance.head(top_n).to_string(index=False))
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        top_features = feature_importance.head(top_n)
        ax.barh(top_features['Feature'], top_features['Mean_|SHAP|'], color='steelblue')
        ax.set_xlabel('Mean |SHAP Value| (Average Impact on Prediction)', fontweight='bold')
        ax.set_title(f'Top {top_n} Features by SHAP Importance ({self.model_name})', 
                     fontweight='bold', fontsize=14)
        ax.invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        
        plt.show()
        
        return feature_importance

    def plot_summary(self, X, max_display=20, save_path=None):
        """
        SHAP summary plot (beeswarm): shows feature value vs SHAP impact.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        max_display : int
            Number of features to show
        save_path : str, optional
            Path to save plot
        """
        if self.shap_values is None:
            raise ValueError("Compute SHAP values first")
        
        print(f"\nGenerating SHAP Summary Plot (Beeswarm)...")
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.shap_values, 
            X, 
            max_display=max_display,
            show=False
        )
        plt.title(f'SHAP Summary Plot ({self.model_name})', fontweight='bold', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        
        plt.show()

    def plot_dependence(self, X, feature, interaction_feature='auto', save_path=None):
        """
        SHAP dependence plot: feature value vs SHAP value with interaction coloring.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        feature : str
            Feature to plot
        interaction_feature : str or 'auto'
            Feature to color by (auto selects strongest interaction)
        save_path : str, optional
            Path to save plot
        """
        if self.shap_values is None:
            raise ValueError("Compute SHAP values first")
        
        if feature not in X.columns:
            raise ValueError(f"Feature '{feature}' not in dataset")
        
        print(f"\nGenerating SHAP Dependence Plot for '{feature}'...")
        
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            feature, 
            self.shap_values, 
            X,
            interaction_index=interaction_feature,
            show=False
        )
        plt.title(f'SHAP Dependence: {feature} ({self.model_name})', 
                  fontweight='bold', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        
        plt.show()

    # ==================== LOCAL EXPLAINABILITY ====================

    def explain_prediction(self, X, idx, feature_names=None, save_path=None, top_n=10):
        """
        Force plot: visual explanation for single prediction.
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        idx : int
            Row index to explain
        feature_names : list, optional
            Feature names
        save_path : str, optional
            Path to save plot
        top_n : int, optional
            Show only top N most impactful features (default: 10)
        """
        if self.shap_values is None:
            raise ValueError("Compute SHAP values first")
        
        if idx >= len(X):
            raise ValueError(f"Index {idx} out of range (max: {len(X)-1})")
        
        print(f"\nExplaining prediction for sample {idx}...")
        
        # Filter to top N features by absolute SHAP value
        shap_sample = self.shap_values[idx]
        top_indices = np.argsort(np.abs(shap_sample))[-top_n:]
        
        # Force plot with filtered features
        shap.initjs()
        force_plot = shap.force_plot(
            self.expected_value,
            shap_sample[top_indices],
            X.iloc[idx, top_indices],
            feature_names=feature_names[top_indices] if feature_names else X.columns[top_indices].tolist(),
            matplotlib=True,
            show=False,
            figsize=(20, 4)  # Wider figure for better spacing
        )
        
        plt.title(f'SHAP Force Plot: Sample {idx} (Top {top_n} Features, {self.model_name})', 
                fontweight='bold', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        
        plt.show()
        
        return force_plot

    def explain_top_predictions(self, X, y_pred_proba, n_samples=5, label='high_risk'):
        """
        Explain top predictions (highest/lowest risk).
        
        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix
        y_pred_proba : np.ndarray
            Predicted probabilities
        n_samples : int
            Number of samples to explain
        label : str
            'high_risk' (top probabilities) or 'low_risk' (bottom probabilities)
        """
        if self.shap_values is None:
            raise ValueError("Compute SHAP values first")
        
        print(f"\n{'='*80}")
        print(f"EXPLAINING TOP {n_samples} {label.upper()} PREDICTIONS")
        print(f"{'='*80}")
        
        if label == 'high_risk':
            top_idx = np.argsort(y_pred_proba)[-n_samples:][::-1]
        else:
            top_idx = np.argsort(y_pred_proba)[:n_samples]
        
        for i, idx in enumerate(top_idx):
            print(f"\n--- Sample {i+1}: Index {idx}, Probability = {y_pred_proba[idx]:.4f} ---")
            
            # Top 5 positive/negative contributors
            shap_sample = self.shap_values[idx]
            feature_shap = pd.DataFrame({
                'Feature': X.columns,
                'SHAP_Value': shap_sample,
                'Feature_Value': X.iloc[idx].values
            }).sort_values('SHAP_Value', key=abs, ascending=False)
            
            print("\nTop 5 Positive Contributors (increase default risk):")
            print(feature_shap[feature_shap['SHAP_Value'] > 0].head(5)[['Feature', 'SHAP_Value', 'Feature_Value']].to_string(index=False))
            
            print("\nTop 5 Negative Contributors (decrease default risk):")
            print(feature_shap[feature_shap['SHAP_Value'] < 0].head(5)[['Feature', 'SHAP_Value', 'Feature_Value']].to_string(index=False))

    def save_explainer(self, filepath):
        """Save SHAP explainer to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"SHAP explainer saved to {filepath}")

    @staticmethod
    def load_explainer(filepath):
        """Load SHAP explainer from disk."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)