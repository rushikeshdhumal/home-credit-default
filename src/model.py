import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, 
    confusion_matrix, classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import re
import xgboost as xgb
import lightgbm as lgb
import pickle
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """
    Training and evaluation of multiple models with cross-validation.
    
    Supports:
    - Logistic Regression (baseline)
    - Decision Tree
    - Random Forest
    - XGBoost
    - LightGBM
    - Stratified k-fold cross-validation
    - Multiple metrics (AUC, Gini, Precision-Recall)
    - Threshold optimization
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.cv_results = {}
        self.best_thresholds = {}
        self.feature_name_maps = {}

    # ==================== BASELINE: LOGISTIC REGRESSION ====================

    def train_logistic_regression(self, X_train, y_train, cv_folds=5):
        """
        Train logistic regression baseline.
        
        Why Logistic Regression?
        - Interpretable (coefficients show feature direction & magnitude)
        - Fast (no hyperparameter tuning needed)
        - Establishes performance floor; justifies more complex models
        - Provides probability calibration baseline
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features (already scaled)
        y_train : pd.Series
            Training target
        cv_folds : int
            Number of cross-validation folds
        """
        print("=" * 80)
        print("BASELINE: LOGISTIC REGRESSION")
        print("=" * 80)

        # Calculate class weight (rebalance imbalanced classes)
        n_non_default = (y_train == 0).sum()
        n_default = (y_train == 1).sum()
        scale_pos_weight = n_non_default / n_default
        
        print(f"\nClass imbalance: {n_non_default:,} non-default vs {n_default:,} default")
        print(f"Class weight (default): {scale_pos_weight:.2f}")

        # Logistic Regression with class weight
        lr = LogisticRegression(
            max_iter=1000,
            random_state=self.random_state,
            class_weight='balanced',  # Auto-weight by class frequency
            solver='lbfgs',
            n_jobs=-1
        )

        # Stratified k-fold cross-validation
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        cv_scores = cross_validate(
            lr, X_train, y_train,
            cv=skf,
            scoring={
                'roc_auc': 'roc_auc',
                'precision': 'precision',
                'recall': 'recall'
            },
            n_jobs=-1,
            verbose=1
        )

        # Train final model on full training set
        lr.fit(X_train, y_train)
        
        # Store results
        self.models['logistic_regression'] = lr
        self.cv_results['logistic_regression'] = {
            'cv_auc': cv_scores['test_roc_auc'],
            'cv_precision': cv_scores['test_precision'],
            'cv_recall': cv_scores['test_recall'],
            'mean_auc': cv_scores['test_roc_auc'].mean(),
            'std_auc': cv_scores['test_roc_auc'].std()
        }

        print(f"\nCross-validation Results (k={cv_folds}):")
        print(f"  AUC-ROC:  {cv_scores['test_roc_auc'].mean():.4f} ± {cv_scores['test_roc_auc'].std():.4f}")
        print(f"  Precision: {cv_scores['test_precision'].mean():.4f} ± {cv_scores['test_precision'].std():.4f}")
        print(f"  Recall:    {cv_scores['test_recall'].mean():.4f} ± {cv_scores['test_recall'].std():.4f}")

        # Feature importance (coefficients)
        coef_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Coefficient': lr.coef_[0]
        }).sort_values('Coefficient', key=abs, ascending=False)

        print(f"\nTop 10 Most Important Features:")
        print(coef_df.head(10).to_string(index=False))

        return lr

    # ==================== DECISION TREE ====================

    def train_decision_tree(self, X_train, y_train, cv_folds=5, **kwargs):
        """
        Train a Decision Tree classifier as a simple non-linear baseline.
        """
        print("\n" + "=" * 80)
        print("DECISION TREE")
        print("=" * 80)

        params = {
            'max_depth': 6,
            'min_samples_leaf': 20,
            'class_weight': 'balanced',
            'random_state': self.random_state,
        }
        params.update(kwargs)

        dt = DecisionTreeClassifier(**params)

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        cv_scores = cross_validate(
            dt, X_train, y_train,
            cv=skf,
            scoring={'roc_auc': 'roc_auc'},
            n_jobs=-1,
            verbose=1
        )

        dt.fit(X_train, y_train)
        self.models['decision_tree'] = dt
        self.cv_results['decision_tree'] = {
            'cv_auc': cv_scores['test_roc_auc'],
            'mean_auc': cv_scores['test_roc_auc'].mean(),
            'std_auc': cv_scores['test_roc_auc'].std()
        }

        print(f"\nCross-validation Results (k={cv_folds}):")
        print(f"  AUC-ROC: {cv_scores['test_roc_auc'].mean():.4f} ± {cv_scores['test_roc_auc'].std():.4f}")

        return dt

    # ==================== RANDOM FOREST ====================

    def train_random_forest(self, X_train, y_train, cv_folds=5, **kwargs):
        """
        Train a Random Forest classifier (bagging of trees).
        """
        print("\n" + "=" * 80)
        print("RANDOM FOREST")
        print("=" * 80)

        params = {
            'n_estimators': 200,
            'max_depth': None,
            'min_samples_leaf': 10,
            'class_weight': 'balanced',
            'random_state': self.random_state,
            'n_jobs': -1,
        }
        params.update(kwargs)

        rf = RandomForestClassifier(**params)

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        cv_scores = cross_validate(
            rf, X_train, y_train,
            cv=skf,
            scoring={'roc_auc': 'roc_auc'},
            n_jobs=-1,
            verbose=1
        )

        rf.fit(X_train, y_train)
        self.models['random_forest'] = rf
        self.cv_results['random_forest'] = {
            'cv_auc': cv_scores['test_roc_auc'],
            'mean_auc': cv_scores['test_roc_auc'].mean(),
            'std_auc': cv_scores['test_roc_auc'].std()
        }

        print(f"\nCross-validation Results (k={cv_folds}):")
        print(f"  AUC-ROC: {cv_scores['test_roc_auc'].mean():.4f} ± {cv_scores['test_roc_auc'].std():.4f}")

        # Feature importance (mean decrease impurity)
        importance_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': rf.feature_importances_
        }).sort_values('Importance', ascending=False)

        print(f"\nTop 10 Most Important Features:")
        print(importance_df.head(10).to_string(index=False))

        return rf

    # ==================== XGBOOST ====================

    def train_xgboost(self, X_train, y_train, cv_folds=5, **kwargs):
        """
        Train XGBoost model with class weighting and hyperparameter tuning.
        
        Why XGBoost over Logistic Regression?
        - Captures non-linear relationships (weak linear correlations in data)
        - Handles imbalanced classes via scale_pos_weight
        - Automatic feature interactions
        - Fast, production-ready
        - Feature importance built-in
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        cv_folds : int
            Number of cross-validation folds
        **kwargs : dict
            Additional XGBoost parameters
        """
        print("\n" + "=" * 80)
        print("XGBOOST")
        print("=" * 80)

        # Calculate class weight
        n_non_default = (y_train == 0).sum()
        n_default = (y_train == 1).sum()
        scale_pos_weight = n_non_default / n_default

        # Default XGBoost parameters (tuned for credit scoring)
        # Note: early_stopping_rounds only used during CV folds, not final fit
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'n_estimators': 500,
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': scale_pos_weight,
            'random_state': self.random_state,
            'tree_method': 'hist',
            'n_jobs': -1,
            'verbosity': 0
        }
        
        # Override with custom parameters if provided
        params.update(kwargs)

        print(f"\nXGBoost Parameters:")
        for k, v in params.items():
            print(f"  {k}: {v}")

        # Stratified k-fold
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        cv_results = []
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            print(f"\nFold {fold_idx + 1}/{cv_folds}...", end='')
            
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]
            y_fold_val = y_train.iloc[val_idx]

            # Train XGBoost model on fold training set
            # Note: sklearn wrapper doesn't support early_stopping; use full n_estimators
            xgb_fold = xgb.XGBClassifier(**params)
            xgb_fold.fit(
                X_fold_train,
                y_fold_train,
                verbose=False
            )

            # Evaluate on fold validation set
            y_fold_pred_proba = xgb_fold.predict_proba(X_fold_val)[:, 1]
            fold_auc = roc_auc_score(y_fold_val, y_fold_pred_proba)
            
            cv_results.append({'fold': fold_idx + 1, 'auc': fold_auc})
            print(f" AUC = {fold_auc:.4f}")

        # Train final model on full training set (no early stopping, no eval_set)
        xgb_final = xgb.XGBClassifier(**params)
        xgb_final.fit(X_train, y_train)

        self.models['xgboost'] = xgb_final
        
        # Store CV results
        cv_auc_scores = [r['auc'] for r in cv_results]
        self.cv_results['xgboost'] = {
            'cv_auc': cv_auc_scores,
            'mean_auc': np.mean(cv_auc_scores),
            'std_auc': np.std(cv_auc_scores)
        }

        print(f"\nCross-validation Results (k={cv_folds}):")
        print(f"  AUC-ROC: {np.mean(cv_auc_scores):.4f} ± {np.std(cv_auc_scores):.4f}")

        # Feature importance
        importance_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': xgb_final.feature_importances_
        }).sort_values('Importance', ascending=False)

        print(f"\nTop 10 Most Important Features:")
        print(importance_df.head(10).to_string(index=False))

        return xgb_final

    # ==================== LIGHTGBM ====================

    def train_lightgbm(self, X_train, y_train, cv_folds=5, **kwargs):
        """
        Train LightGBM as faster alternative to XGBoost.
        
        Why LightGBM?
        - 10x faster training than XGBoost (leaf-wise growth)
        - Comparable or better performance
        - Lower memory footprint
        - Good for large datasets (305k rows)
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features
        y_train : pd.Series
            Training target
        """
        print("\n" + "=" * 80)
        print("LIGHTGBM")
        print("=" * 80)

        model_key = 'lightgbm'

        # Calculate class weight
        n_non_default = (y_train == 0).sum()
        n_default = (y_train == 1).sum()
        scale_pos_weight = n_non_default / n_default

        # Default LightGBM parameters
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'max_depth': 7,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': scale_pos_weight,
            'random_state': self.random_state,
            'num_leaves': 31,
            'verbose': -1
        }
        
        params.update(kwargs)

        print(f"\nLightGBM Parameters:")
        for k, v in params.items():
            print(f"  {k}: {v}")

        # Sanitize feature names to avoid JSON special character errors
        def _make_feature_name_map(columns):
            mapping = {}
            used = set()
            for col in columns:
                safe = re.sub(r'[^0-9a-zA-Z_]+', '_', col)
                if not safe:
                    safe = 'f'
                if safe[0].isdigit():
                    safe = f"f_{safe}"
                # Ensure uniqueness
                original_safe = safe
                counter = 1
                while safe in used:
                    safe = f"{original_safe}_{counter}"
                    counter += 1
                used.add(safe)
                mapping[col] = safe
            return mapping

        # Build or reuse mapping
        if model_key in self.feature_name_maps:
            name_map = self.feature_name_maps[model_key]
        else:
            name_map = _make_feature_name_map(X_train.columns)
            self.feature_name_maps[model_key] = name_map

        def _apply_name_map(df):
            renamed = df.copy()
            renamed.columns = [name_map.get(c, c) for c in df.columns]
            return renamed

        # Apply mapping to full training set
        X_train_safe = _apply_name_map(X_train)

        # Stratified k-fold
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
        
        cv_results = []
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train_safe, y_train)):
            print(f"\nFold {fold_idx + 1}/{cv_folds}...", end='')
            
            X_fold_train = X_train_safe.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_val = X_train_safe.iloc[val_idx]
            y_fold_val = y_train.iloc[val_idx]

            # Train LightGBM
            lgb_model = lgb.LGBMClassifier(
                **params,
                n_estimators=500,
                early_stopping_rounds=50
            )
            lgb_model.fit(
                X_fold_train, y_fold_train,
                eval_set=[(X_fold_val, y_fold_val)],
                callbacks=[lgb.log_evaluation(period=0)]
            )

            # Evaluate
            y_fold_pred_proba = lgb_model.predict_proba(X_fold_val)[:, 1]
            fold_auc = roc_auc_score(y_fold_val, y_fold_pred_proba)
            
            cv_results.append({'fold': fold_idx + 1, 'auc': fold_auc})
            print(f" AUC = {fold_auc:.4f}")

        # Train final model
        lgb_final = lgb.LGBMClassifier(
            **params,
            n_estimators=500
        )
        lgb_final.fit(X_train_safe, y_train)

        self.models['lightgbm'] = lgb_final
        
        cv_auc_scores = [r['auc'] for r in cv_results]
        self.cv_results['lightgbm'] = {
            'cv_auc': cv_auc_scores,
            'mean_auc': np.mean(cv_auc_scores),
            'std_auc': np.std(cv_auc_scores)
        }

        print(f"\nCross-validation Results (k={cv_folds}):")
        print(f"  AUC-ROC: {np.mean(cv_auc_scores):.4f} ± {np.std(cv_auc_scores):.4f}")

        # Feature importance (model trained on sanitized names, map back to originals)
        reverse_name_map = {v: k for k, v in name_map.items()}
        original_names = [reverse_name_map.get(sanitized, sanitized) for sanitized in X_train_safe.columns]
        
        importance_df = pd.DataFrame({
            'Feature': original_names,
            'Importance': lgb_final.feature_importances_
        }).sort_values('Importance', ascending=False)

        print(f"\nTop 10 Most Important Features:")
        print(importance_df.head(10).to_string(index=False))

        return lgb_final

    # ==================== EVALUATION & COMPARISON ====================

    def evaluate_on_validation(self, model_name, X_val, y_val):
        """
        Evaluate trained model on validation set.
        Compute AUC, Gini, Precision-Recall curve.
        
        Parameters
        ----------
        model_name : str
            Name of model ('logistic_regression', 'xgboost', 'lightgbm')
        X_val : pd.DataFrame
            Validation features
        y_val : pd.Series
            Validation target
            
        Returns
        -------
        metrics : dict
            Evaluation metrics
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not trained. Train first.")

        model = self.models[model_name]

        # If LightGBM was trained with sanitized feature names, apply the same mapping
        if model_name == 'lightgbm' and 'lightgbm' in self.feature_name_maps:
            name_map = self.feature_name_maps['lightgbm']
            X_val = X_val.copy()
            X_val.columns = [name_map.get(c, c) for c in X_val.columns]

        y_val_pred_proba = model.predict_proba(X_val)[:, 1]

        # AUC-ROC
        auc = roc_auc_score(y_val, y_val_pred_proba)
        
        # Gini (lending industry standard)
        gini = 2 * auc - 1

        # Precision-Recall curve
        precision, recall, thresholds = precision_recall_curve(y_val, y_val_pred_proba)

        metrics = {
            'model': model_name,
            'auc': auc,
            'gini': gini,
            'precision': precision,
            'recall': recall,
            'thresholds': thresholds,
            'y_pred_proba': y_val_pred_proba
        }

        print(f"\n{model_name.upper()} - Validation Performance:")
        print(f"  AUC-ROC: {auc:.4f}")
        print(f"  Gini:    {gini:.4f}")

        return metrics

    def compare_models(self):
        """
        Compare cross-validation results across all trained models.
        
        Returns
        -------
        comparison_df : pd.DataFrame
            Model comparison table
        """
        print("\n" + "=" * 80)
        print("MODEL COMPARISON (Cross-Validation)")
        print("=" * 80)

        comparison_data = []
        for model_name, results in self.cv_results.items():
            comparison_data.append({
                'Model': model_name,
                'Mean AUC': results['mean_auc'],
                'Std AUC': results['std_auc'],
                'Min AUC': min(results['cv_auc']),
                'Max AUC': max(results['cv_auc'])
            })

        comparison_df = pd.DataFrame(comparison_data).sort_values('Mean AUC', ascending=False)
        
        print("\n" + comparison_df.to_string(index=False))

        return comparison_df

    def save_model(self, model_name, filepath):
        """Save trained model to disk."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not trained.")
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.models[model_name], f)
        print(f"Model '{model_name}' saved to {filepath}")

    @staticmethod
    def load_model(filepath):
        """Load trained model from disk."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)