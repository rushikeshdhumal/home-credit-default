import pandas as pd
import numpy as np
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, 
    confusion_matrix, classification_report, auc
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
import matplotlib.pyplot as plt
import seaborn as sns
import pickle


class ModelDeployment:
    """
    Deployment utilities: threshold optimization, final evaluation, 
    business impact analysis.
    """

    def __init__(self, model, preprocessor=None, model_name='model'):
        """
        Initialize deployment handler.
        
        Parameters
        ----------
        model : trained model
            Fitted XGBoost/LightGBM/sklearn model
        preprocessor : preprocessing object, optional
            Fitted LoanPreprocessor for inference
        model_name : str
            Model identifier
        """
        self.model = model
        self.preprocessor = preprocessor
        self.model_name = model_name
        self.optimal_threshold = 0.5
        self.threshold_metrics = None
        self.calibrated_model = None

    # ==================== THRESHOLD OPTIMIZATION ====================

    def find_optimal_threshold(self, X_val, y_val, metric='f1'):
        """
        Find optimal decision threshold balancing precision/recall.
        
        Why threshold tuning matters:
        - Default threshold (0.5) rarely optimal for imbalanced classification
        - Business goal determines best trade-off:
          * Risk-averse: Maximize precision (reject risky, accept cost of lost volume)
          * Volume-focused: Maximize recall (approve more, accept higher defaults)
          * Balanced: F1-score or custom cost function
        
        Parameters
        ----------
        X_val : pd.DataFrame
            Validation features
        y_val : pd.Series
            Validation target
        metric : str
            Optimization metric: 'f1', 'precision', 'recall', 'youden', 'custom'
            - 'f1': Harmonic mean of precision & recall
            - 'precision': Minimize false positives (conservative lending)
            - 'recall': Minimize false negatives (volume-focused)
            - 'youden': Sensitivity + Specificity - 1 (balanced)
            - 'custom': See custom cost function below
            
        Returns
        -------
        threshold : float
            Optimal threshold
        metrics_df : pd.DataFrame
            Threshold vs metric trade-offs
        """
        print("=" * 80)
        print("THRESHOLD OPTIMIZATION")
        print("=" * 80)

        # Use calibrated model if available
        model_to_use = self.calibrated_model if self.calibrated_model is not None else self.model
        model_label = "Calibrated" if self.calibrated_model is not None else "Uncalibrated"

        print(f"Using {model_label} model for threshold optimization")

        # Get predictions
        if hasattr(model_to_use, 'predict_proba'):
            y_pred_proba = model_to_use.predict_proba(X_val)[:, 1]
        else:
            y_pred_proba = model_to_use.predict(X_val)

        # Compute precision-recall curve
        precision, recall, thresholds = precision_recall_curve(y_val, y_pred_proba)

        # Build metrics dataframe
        metrics_list = []
        for thresh in np.arange(0.0, 1.01, 0.01):
            y_pred = (y_pred_proba >= thresh).astype(int)
            
            # Calculate metrics
            tn, fp, fn, tp = confusion_matrix(y_val, y_pred).ravel()
            
            # Prevent division by zero
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            youden = rec + specificity - 1
            
            # Approval rate (% of applicants approved)
            approval_rate = (y_pred == 0).sum() / len(y_pred)
            
            metrics_list.append({
                'Threshold': thresh,
                'Precision': prec,
                'Recall': rec,
                'F1': f1,
                'Youden': youden,
                'Specificity': specificity,
                'Approval_Rate': approval_rate,
                'TP': tp,
                'FP': fp,
                'TN': tn,
                'FN': fn
            })

        metrics_df = pd.DataFrame(metrics_list)

        # Find optimal threshold based on metric
        if metric == 'f1':
            optimal_idx = metrics_df['F1'].idxmax()
        elif metric == 'precision':
            # Max precision while maintaining >40% recall
            valid = metrics_df[metrics_df['Recall'] >= 0.4]
            optimal_idx = valid['Precision'].idxmax() if len(valid) > 0 else 0
        elif metric == 'recall':
            # Max recall while maintaining >60% precision
            valid = metrics_df[metrics_df['Precision'] >= 0.6]
            optimal_idx = valid['Recall'].idxmax() if len(valid) > 0 else 0
        elif metric == 'youden':
            optimal_idx = metrics_df['Youden'].idxmax()
        else:
            raise ValueError(f"Unknown metric: {metric}")

        optimal_threshold = metrics_df.loc[optimal_idx, 'Threshold']
        
        print(f"\nOptimal Threshold (metric={metric}): {optimal_threshold:.3f}")
        print(f"\nMetrics at Optimal Threshold:")
        optimal_row = metrics_df.loc[optimal_idx]
        print(f"  Precision:     {optimal_row['Precision']:.4f} (% of approvals that don't default)")
        print(f"  Recall:        {optimal_row['Recall']:.4f} (% of defaults caught by model)")
        print(f"  F1-Score:      {optimal_row['F1']:.4f}")
        print(f"  Approval Rate: {optimal_row['Approval_Rate']:.2%} (% of applicants approved)")
        print(f"  True Positives (defaults caught): {int(optimal_row['TP']):,}")
        print(f"  False Positives (good rejected): {int(optimal_row['FP']):,}")

        self.optimal_threshold = optimal_threshold
        self.threshold_metrics = metrics_df

        return optimal_threshold, metrics_df

    def plot_precision_recall_curve(self, X_val, y_val, save_path=None):
        """
        Plot precision-recall curve with optimal threshold marked.
        
        Parameters
        ----------
        X_val : pd.DataFrame
            Validation features
        y_val : pd.Series
            Validation target
        save_path : str, optional
            Path to save plot
        """
        if self.threshold_metrics is None:
            raise ValueError("Run find_optimal_threshold first")

        # Use calibrated model if available
        model_to_use = self.calibrated_model if self.calibrated_model is not None else self.model
        model_label = "Calibrated" if self.calibrated_model is not None else "Uncalibrated"

        print(f"Using {model_label} model for precision-recall curve")

        y_pred_proba = model_to_use.predict_proba(X_val)[:, 1]
        precision, recall, thresholds = precision_recall_curve(y_val, y_pred_proba)
        pr_auc = auc(recall, precision)

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.plot(recall, precision, label=f'PR Curve (AUC={pr_auc:.3f})', linewidth=2, color='steelblue')

        # Mark optimal threshold
        optimal_row = self.threshold_metrics[self.threshold_metrics['Threshold'] == self.optimal_threshold].iloc[0]
        ax.scatter(optimal_row['Recall'], optimal_row['Precision'], 
                  color='red', s=200, marker='*', label=f'Optimal Threshold={self.optimal_threshold:.3f}',
                  zorder=5)

        ax.set_xlabel('Recall (True Positive Rate)', fontweight='bold', fontsize=12)
        ax.set_ylabel('Precision (Positive Predictive Value)', fontweight='bold', fontsize=12)
        ax.set_title(f'Precision-Recall Curve ({self.model_name})', fontweight='bold', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        plt.show()

    def plot_threshold_metrics(self, save_path=None):
        """
        Plot how metrics change with threshold.
        
        Parameters
        ----------
        save_path : str, optional
            Path to save plot
        """
        if self.threshold_metrics is None:
            raise ValueError("Run find_optimal_threshold first")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Precision vs Threshold
        axes[0, 0].plot(self.threshold_metrics['Threshold'], self.threshold_metrics['Precision'], 
                       label='Precision', color='green', linewidth=2)
        axes[0, 0].axvline(self.optimal_threshold, color='red', linestyle='--', label='Optimal')
        axes[0, 0].set_xlabel('Decision Threshold')
        axes[0, 0].set_ylabel('Precision')
        axes[0, 0].set_title('Precision vs Threshold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        # Recall vs Threshold
        axes[0, 1].plot(self.threshold_metrics['Threshold'], self.threshold_metrics['Recall'], 
                       label='Recall', color='blue', linewidth=2)
        axes[0, 1].axvline(self.optimal_threshold, color='red', linestyle='--', label='Optimal')
        axes[0, 1].set_xlabel('Decision Threshold')
        axes[0, 1].set_ylabel('Recall')
        axes[0, 1].set_title('Recall vs Threshold')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        # F1-Score vs Threshold
        axes[1, 0].plot(self.threshold_metrics['Threshold'], self.threshold_metrics['F1'], 
                       label='F1-Score', color='purple', linewidth=2)
        axes[1, 0].axvline(self.optimal_threshold, color='red', linestyle='--', label='Optimal')
        axes[1, 0].set_xlabel('Decision Threshold')
        axes[1, 0].set_ylabel('F1-Score')
        axes[1, 0].set_title('F1-Score vs Threshold')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        # Approval Rate vs Threshold
        axes[1, 1].plot(self.threshold_metrics['Threshold'], self.threshold_metrics['Approval_Rate'] * 100, 
                       label='Approval Rate', color='orange', linewidth=2)
        axes[1, 1].axvline(self.optimal_threshold, color='red', linestyle='--', label='Optimal')
        axes[1, 1].set_xlabel('Decision Threshold')
        axes[1, 1].set_ylabel('Approval Rate (%)')
        axes[1, 1].set_title('Approval Rate vs Threshold')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)

        plt.suptitle(f'Threshold Optimization Analysis ({self.model_name})', 
                    fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        plt.show()

    # ==================== CALIBRATION ====================

    def plot_calibration_curve(self, X_val, y_val, n_bins=10, save_path=None):
        """
        Plot calibration curve (reliability diagram).
        
        A well-calibrated model should have predicted probabilities that match
        observed frequencies. For example, of all samples predicted as 30% risk,
        approximately 30% should actually default.
        
        Parameters
        ----------
        X_val : pd.DataFrame
            Validation features
        y_val : pd.Series
            Validation target
        n_bins : int
            Number of bins for grouping predictions
        save_path : str, optional
            Path to save plot
        """
        print("\n" + "="*80)
        print("CALIBRATION CURVE ANALYSIS")
        print("="*80)
        
        # Get predictions from base model
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]
        
        # Compute calibration curve
        prob_true, prob_pred = calibration_curve(
            y_val, y_pred_proba, n_bins=n_bins, strategy='uniform'
        )
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)
        
        # Model calibration
        ax.plot(prob_pred, prob_true, 's-', label=f'{self.model_name} (Uncalibrated)',
                linewidth=2, markersize=8, color='steelblue')
        
        # If calibrated model exists, plot it too
        if self.calibrated_model is not None:
            y_pred_proba_cal = self.calibrated_model.predict_proba(X_val)[:, 1]
            prob_true_cal, prob_pred_cal = calibration_curve(
                y_val, y_pred_proba_cal, n_bins=n_bins, strategy='uniform'
            )
            ax.plot(prob_pred_cal, prob_true_cal, 'o-', 
                   label=f'{self.model_name} (Calibrated)',
                   linewidth=2, markersize=8, color='darkgreen')
        
        ax.set_xlabel('Mean Predicted Probability', fontweight='bold', fontsize=12)
        ax.set_ylabel('Fraction of Positives (Actual)', fontweight='bold', fontsize=12)
        ax.set_title('Calibration Curve (Reliability Diagram)', fontweight='bold', fontsize=14)
        ax.legend(fontsize=11, loc='upper left')
        ax.grid(alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        
        # Add calibration metrics
        from sklearn.metrics import brier_score_loss
        brier_uncal = brier_score_loss(y_val, y_pred_proba)
        text = f'Brier Score (Uncalibrated): {brier_uncal:.4f}'
        
        if self.calibrated_model is not None:
            brier_cal = brier_score_loss(y_val, y_pred_proba_cal)
            text += f'\nBrier Score (Calibrated): {brier_cal:.4f}'
            text += f'\nImprovement: {((brier_uncal - brier_cal) / brier_uncal * 100):.2f}%'
        
        ax.text(0.65, 0.15, text, fontsize=10, bbox=dict(boxstyle='round', 
                facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved to {save_path}")
        
        plt.show()
        
        print(f"\nCalibration Analysis:")
        print(f"  Brier Score (Uncalibrated): {brier_uncal:.4f} (lower is better)")
        if self.calibrated_model is not None:
            print(f"  Brier Score (Calibrated):   {brier_cal:.4f}")
            print(f"  Improvement:                {((brier_uncal - brier_cal) / brier_uncal * 100):.2f}%")
        print(f"\nInterpretation:")
        print(f"  - Points above diagonal: Model underestimates risk")
        print(f"  - Points below diagonal: Model overestimates risk")
        print(f"  - Points on diagonal: Well-calibrated")

    def calibrate_model(self, X_val, y_val, method='isotonic', cv=5):
        """
        Calibrate model probabilities using validation set.
        
        Why calibrate?
        - Tree-based models (XGBoost, LightGBM) often produce poorly calibrated
          probabilities due to binning effects
        - Calibration improves probability estimates without changing rank order
        - Critical for credit risk where actual probabilities matter (not just ranking)
        
        Methods:
        - 'sigmoid' (Platt scaling): Fits logistic regression on predictions
          * Good for small datasets
          * Assumes sigmoid-shaped calibration curve
        - 'isotonic': Fits non-parametric isotonic regression
          * More flexible, no shape assumptions
          * Requires more data (recommended for >1000 samples)
          * Default choice for tree models
        
        Parameters
        ----------
        X_val : pd.DataFrame
            Validation features
        y_val : pd.Series
            Validation target
        method : str
            'sigmoid' or 'isotonic'
        cv : int or 'prefit'
            Cross-validation folds or 'prefit' if model already fitted
            
        Returns
        -------
        calibrated_model : CalibratedClassifierCV
            Calibrated model wrapper
        """
        print("\n" + "="*80)
        print(f"MODEL CALIBRATION ({method.upper()})")
        print("="*80)
        
        print(f"\nCalibrating model on {len(X_val):,} validation samples...")
        print(f"  Method: {method}")
        print(f"  CV strategy: {'prefit' if cv == 'prefit' else f'{cv}-fold'}")
        
        # Create calibrated classifier
        # Use cv='prefit' since model is already fitted
        self.calibrated_model = CalibratedClassifierCV(
            self.model,
            method=method,
            cv='prefit'  # Model already fitted on training set
        )
        
        # Fit calibration on validation set
        self.calibrated_model.fit(X_val, y_val)
        
        print(f"Calibration complete")
        
        # Compare predictions
        y_pred_uncal = self.model.predict_proba(X_val)[:, 1]
        y_pred_cal = self.calibrated_model.predict_proba(X_val)[:, 1]
        
        # Metrics
        from sklearn.metrics import brier_score_loss
        brier_uncal = brier_score_loss(y_val, y_pred_uncal)
        brier_cal = brier_score_loss(y_val, y_pred_cal)
        
        auc_uncal = roc_auc_score(y_val, y_pred_uncal)
        auc_cal = roc_auc_score(y_val, y_pred_cal)
        
        print(f"\nCalibration Results:")
        print(f"  Brier Score (Before): {brier_uncal:.4f}")
        print(f"  Brier Score (After):  {brier_cal:.4f}")
        print(f"  Improvement:          {((brier_uncal - brier_cal) / brier_uncal * 100):.2f}%")
        print(f"\n  AUC-ROC (Before):     {auc_uncal:.4f}")
        print(f"  AUC-ROC (After):      {auc_cal:.4f}")
        print(f"  Change:               {(auc_cal - auc_uncal):.4f} (should be ~0)")
        
        print(f"\nNote: Calibration improves probability estimates without changing rank order.")
        print(f"      AUC should remain nearly identical.")
        
        return self.calibrated_model

    # ==================== FINAL EVALUATION ===================="

    def evaluate_final(self, X_test, y_test, use_optimal_threshold=True, use_calibrated=False):
        """
        Final evaluation on held-out test set.
        
        Parameters
        ----------
        X_test : pd.DataFrame
            Test features
        y_test : pd.Series
            Test target
        use_optimal_threshold : bool
            Use optimal threshold or default 0.5
        use_calibrated : bool
            Use calibrated model if available
            
        Returns
        -------
        results : dict
            Evaluation metrics
        """
        print("\n" + "=" * 80)
        print("FINAL EVALUATION (Test Set)")
        print("=" * 80)

        # Select model
        model_to_use = self.calibrated_model if (use_calibrated and self.calibrated_model is not None) else self.model
        model_label = "Calibrated" if (use_calibrated and self.calibrated_model is not None) else "Uncalibrated"
        
        print(f"Using {model_label} model")
        
        # Get predictions
        y_pred_proba = model_to_use.predict_proba(X_test)[:, 1]
        threshold = self.optimal_threshold if use_optimal_threshold else 0.5
        y_pred = (y_pred_proba >= threshold).astype(int)

        # Metrics
        auc_score = roc_auc_score(y_test, y_pred_proba)
        gini = 2 * auc_score - 1

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / len(y_test)
        approval_rate = (y_pred == 0).sum() / len(y_pred)

        # Compute Brier score for calibration quality
        from sklearn.metrics import brier_score_loss
        brier_score = brier_score_loss(y_test, y_pred_proba)
        
        results = {
            'auc': auc_score,
            'gini': gini,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'f1': f1,
            'accuracy': accuracy,
            'approval_rate': approval_rate,
            'threshold': threshold,
            'brier_score': brier_score,
            'calibrated': use_calibrated and self.calibrated_model is not None,
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn,
            'y_pred_proba': y_pred_proba,
            'y_pred': y_pred
        }

        print(f"\nTest Set Performance (Threshold={threshold:.3f}):")
        print(f"\n  Classification Metrics:")
        print(f"    Precision:        {precision:.4f}  (of approved, % that don't default)")
        print(f"    Recall:           {recall:.4f}   (of actual defaults, % caught)")
        print(f"    Specificity:      {specificity:.4f}  (of non-defaults, % correctly approved)")
        print(f"    F1-Score:         {f1:.4f}")
        print(f"    Accuracy:         {accuracy:.4f}")
        print(f"\n  Ranking Metrics:")
        print(f"    AUC-ROC:          {auc_score:.4f}")
        print(f"    Gini Coefficient: {gini:.4f}")
        print(f"\n  Calibration Metrics:")
        print(f"    Brier Score:      {brier_score:.4f}  (lower is better)")
        print(f"\n  Business Metrics:")
        print(f"    Approval Rate:    {approval_rate:.2%}  (% of applicants approved)")
        print(f"\n  Confusion Matrix:")
        print(f"    True Positives:   {tp:,}   (defaults caught)")
        print(f"    False Positives:  {fp:,}   (good borrowers rejected)")
        print(f"    True Negatives:   {tn:,}   (good borrowers approved)")
        print(f"    False Negatives:  {fn:,}   (defaults missed)")

        return results

    # ==================== BUSINESS IMPACT ====================

    def calculate_business_impact(self, test_results, false_negative_cost=10500, false_positive_cost=2250):
        """
        Quantify financial impact of model deployment using cost-based framework.
        
        Confusion Matrix for Credit Risk:
        - True Positive (TP): Correctly rejected defaulter → Saved FN cost
        - False Positive (FP): Incorrectly rejected non-defaulter → Lost FP cost
        - True Negative (TN): Correctly approved non-defaulter → Generated profit
        - False Negative (FN): Incorrectly approved defaulter → Lost FN cost
        
        Parameters
        ----------
        test_results : dict
            Results from evaluate_final()
        false_negative_cost : float
            Cost of approving a loan that defaults (FN)
            Example: $15,000 loan × 70% loss rate = $10,500
        false_positive_cost : float
            Cost of rejecting a good customer (FP) - opportunity cost
            Example: $15,000 loan × 15% margin = $2,250
            
        Returns
        -------
        impact : dict
            Business impact metrics ($)
        """
        print("\n" + "=" * 80)
        print("BUSINESS IMPACT ANALYSIS")
        print("=" * 80)

        tp = test_results['tp']  # Correctly rejected defaults
        fp = test_results['fp']  # Incorrectly rejected good customers
        fn = test_results['fn']  # Incorrectly approved defaults (missed)
        tn = test_results['tn']  # Correctly approved good customers

        # Model costs
        model_fn_loss = fn * false_negative_cost  # Cost of missed defaults
        model_fp_loss = fp * false_positive_cost  # Cost of rejected good customers
        model_total_cost = model_fn_loss + model_fp_loss

        # Baseline: Approve-all strategy (naive approach)
        total_applications = tp + fp + tn + fn
        total_defaults = tp + fn  # All actual defaults
        baseline_approve_all_cost = total_defaults * false_negative_cost  # All defaults slip through
        
        # Baseline: 80% approval strategy (typical manual underwriting)
        baseline_default_rate = total_defaults / total_applications
        baseline_approved = total_applications * 0.8
        baseline_defaults = baseline_approved * baseline_default_rate
        baseline_rejections_good = total_applications * 0.2 * (1 - baseline_default_rate)
        baseline_cost = (baseline_defaults * false_negative_cost + 
                        baseline_rejections_good * false_positive_cost)

        # Model performance
        model_approved = tn + fn  # Total approved by model
        model_rejected = tp + fp  # Total rejected by model
        
        # Savings vs baselines
        savings_vs_approve_all = baseline_approve_all_cost - model_total_cost
        savings_vs_manual = baseline_cost - model_total_cost
        
        impact = {
            'fn_count': fn,
            'fp_count': fp,
            'tp_count': tp,
            'tn_count': tn,
            'fn_cost': false_negative_cost,
            'fp_cost': false_positive_cost,
            'model_fn_loss': model_fn_loss,
            'model_fp_loss': model_fp_loss,
            'model_total_cost': model_total_cost,
            'baseline_approve_all_cost': baseline_approve_all_cost,
            'baseline_manual_cost': baseline_cost,
            'savings_vs_approve_all': savings_vs_approve_all,
            'savings_vs_manual': savings_vs_manual,
            'cost_per_application': model_total_cost / total_applications,
            'roi_vs_approve_all': (savings_vs_approve_all / baseline_approve_all_cost) if baseline_approve_all_cost > 0 else 0,
            'roi_vs_manual': (savings_vs_manual / baseline_cost) if baseline_cost > 0 else 0
        }

        print(f"\nCost Assumptions:")
        print(f"  False Negative Cost (approved default): ${false_negative_cost:,.0f} per loan")
        print(f"  False Positive Cost (rejected good):    ${false_positive_cost:,.0f} per loan")
        print(f"  FN/FP Cost Ratio:                        {false_negative_cost / false_positive_cost:.1f}x")

        print(f"\nConfusion Matrix:")
        print(f"  True Positives (defaults rejected):     {tp:,}")
        print(f"  False Positives (good rejected):        {fp:,}")
        print(f"  True Negatives (good approved):         {tn:,}")
        print(f"  False Negatives (defaults approved):    {fn:,}")

        print(f"\nModel Costs (Threshold={test_results['threshold']:.3f}):")
        print(f"  FN Loss (missed defaults):   ${model_fn_loss:,.0f}  ({fn:,} × ${false_negative_cost:,.0f})")
        print(f"  FP Loss (rejected good):     ${model_fp_loss:,.0f}  ({fp:,} × ${false_positive_cost:,.0f})")
        print(f"  Total Cost:                  ${model_total_cost:,.0f}")
        print(f"  Cost per Application:        ${impact['cost_per_application']:.2f}")

        print(f"\nBaseline Comparisons:")
        print(f"  Approve-All Cost:            ${baseline_approve_all_cost:,.0f}")
        print(f"    Savings:                   ${savings_vs_approve_all:,.0f}  ({impact['roi_vs_approve_all']:.1%} reduction)")
        print(f"\n  Manual Underwriting Cost:    ${baseline_cost:,.0f}  (80% approval)")
        print(f"    Savings:                   ${savings_vs_manual:,.0f}  ({impact['roi_vs_manual']:.1%} reduction)")

        print(f"\nBusiness Impact Summary:")
        print(f"  Model reduces total cost by ${savings_vs_manual:,.0f} vs manual underwriting")
        print(f"  Approved {model_approved:,} / {total_applications:,} applications ({model_approved/total_applications:.1%})")
        print(f"  Caught {tp:,} / {total_defaults:,} defaults ({tp/total_defaults:.1%} detection rate)")

        return impact

    # ==================== DEPLOYMENT ARTIFACTS ====================

    def save_deployment_package(self, model_path, deployment_dir='../models'):
        """
        Save all artifacts needed for inference.
        
        Parameters
        ----------
        model_path : str
            Path to save model
        deployment_dir : str
            Directory for all artifacts
        """
        import os
        os.makedirs(deployment_dir, exist_ok=True)

        # Save model
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {model_path}")

        # Save preprocessor
        if self.preprocessor:
            with open(f'{deployment_dir}/preprocessor.pkl', 'wb') as f:
                pickle.dump(self.preprocessor, f)
            print(f"Preprocessor saved to {deployment_dir}/preprocessor.pkl")

        # Save deployment config
        config = {
            'model_name': self.model_name,
            'optimal_threshold': self.optimal_threshold,
            'feature_count': None  # Will be set during inference
        }
        with open(f'{deployment_dir}/deployment_config.pkl', 'wb') as f:
            pickle.dump(config, f)
        print(f"Config saved to {deployment_dir}/deployment_config.pkl")

    def generate_inference_code(self, output_path='../docs/inference_template.py'):
        """
        Generate template code for production inference.
        
        Parameters
        ----------
        output_path : str
            Path to save template
        """
        code = f'''
"""
Production Inference Template for {self.model_name}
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
    if hasattr(preprocessor, 'feature_name_maps') and '{self.model_name}' in preprocessor.feature_name_maps:
        name_map = preprocessor.feature_name_maps['{self.model_name}']
        X_processed.columns = [name_map.get(c, c) for c in X_processed.columns]
    
    # Predict
    y_pred_proba = model.predict_proba(X_processed)[:, 1]
    
    # Apply optimal threshold
    threshold = config['optimal_threshold']
    y_pred = (y_pred_proba >= threshold).astype(int)
    risk_label = np.where(y_pred == 1, 'High Risk (Reject)', 'Low Risk (Approve)')
    
    # Output
    results = pd.DataFrame({{
        'Application_ID': X_raw.index,
        'Default_Probability': y_pred_proba,
        'Risk_Label': risk_label,
        'Threshold': threshold,
        'Model': config['model_name']
    }})
    
    return results

def main():
    parser = argparse.ArgumentParser(description='Score loan applications')
    parser.add_argument('--input_csv', required=True, help='Input CSV file')
    parser.add_argument('--output_csv', required=True, help='Output CSV file')
    parser.add_argument('--model_path', default='../models/{self.model_name}.pkl')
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
    print(f"Loading applications from {{args.input_csv}}...")
    X = pd.read_csv(args.input_csv)
    
    # Score
    print(f"Scoring {{len(X):,}} applications...")
    results = score_applications(X, model, preprocessor, config)
    
    # Save
    results.to_csv(args.output_csv, index=False)
    print(f"Predictions saved to {{args.output_csv}}")
    
    # Summary
    approval_rate = (results['Risk_Label'] == 'Low Risk (Approve)').sum() / len(results)
    print(f"\\nSummary:")
    print(f"  Total Applications: {{len(results):,}}")
    print(f"  Approval Rate: {{approval_rate:.2%}}")
    print(f"  Rejection Rate: {{1 - approval_rate:.2%}}")

if __name__ == '__main__':
    main()
'''
        
        with open(output_path, 'w') as f:
            f.write(code)
        print(f"Inference template saved to {output_path}")

    def save_deployment(self, filepath):
        """Save deployment handler to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
        print(f"Deployment handler saved to {filepath}")