"""
Evaluation utilities for mistake detection models.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_curve, auc, precision_recall_curve
)
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Any
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class ModelEvaluator:
    """Comprehensive evaluation for mistake detection models."""
    
    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor
        self.model.eval()
    
    def predict_proba(self, sequences: np.ndarray) -> np.ndarray:
        """Get prediction probabilities for sequences."""
        self.model.eval()
        with torch.no_grad():
            sequences_tensor = torch.FloatTensor(sequences)
            logits = self.model(sequences_tensor)
            probabilities = torch.sigmoid(logits).cpu().numpy()
        return probabilities
    
    def predict(self, sequences: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Get binary predictions."""
        probabilities = self.predict_proba(sequences)
        return (probabilities > threshold).astype(int)
    
    def evaluate_model(self, test_loader, save_plots: bool = True, output_dir: str = "./") -> Dict[str, Any]:
        """Comprehensive model evaluation."""
        all_predictions = []
        all_probabilities = []
        all_labels = []
        
        # Collect predictions
        self.model.eval()
        with torch.no_grad():
            for batch in test_loader:
                sequences, labels = batch
                logits = self.model(sequences)
                probabilities = torch.sigmoid(logits)
                predictions = (probabilities > 0.5).float()
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        all_predictions = np.array(all_predictions)
        all_probabilities = np.array(all_probabilities)
        all_labels = np.array(all_labels)
        
        # Calculate metrics
        results = self._calculate_metrics(all_labels, all_predictions, all_probabilities)
        
        if save_plots:
            self._create_evaluation_plots(all_labels, all_predictions, all_probabilities, output_dir)
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
        """Calculate comprehensive evaluation metrics."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        results = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
        }
        
        # ROC AUC
        if len(np.unique(y_true)) > 1:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            results['roc_auc'] = auc(fpr, tpr)
            
            # PR AUC
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            results['pr_auc'] = auc(recall, precision)
        
        # Classification report
        results['classification_report'] = classification_report(y_true, y_pred)
        results['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return results
    
    def _create_evaluation_plots(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, output_dir: str):
        """Create comprehensive evaluation plots."""
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=['Confusion Matrix', 'ROC Curve', 'Precision-Recall Curve',
                          'Prediction Distribution', 'Probability Histogram', 'Feature Importance'],
            specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        fig.add_trace(
            go.Heatmap(z=cm, text=cm, texttemplate="%{text}", textfont={"size": 16},
                      colorscale='Blues', showscale=False),
            row=1, col=1
        )
        
        # ROC Curve
        if len(np.unique(y_true)) > 1:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            fig.add_trace(
                go.Scatter(x=fpr, y=tpr, name=f'ROC Curve (AUC = {roc_auc:.3f})'),
                row=1, col=2
            )
            fig.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash'), 
                          name='Random Classifier'),
                row=1, col=2
            )
        
        # Precision-Recall Curve
        if len(np.unique(y_true)) > 1:
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = auc(recall, precision)
            fig.add_trace(
                go.Scatter(x=recall, y=precision, name=f'PR Curve (AUC = {pr_auc:.3f})'),
                row=1, col=3
            )
        
        # Prediction Distribution
        mistake_probs = y_prob[y_true == 1]
        no_mistake_probs = y_prob[y_true == 0]
        
        fig.add_trace(
            go.Histogram(x=mistake_probs, name='Actual Mistakes', opacity=0.7, nbinsx=20),
            row=2, col=1
        )
        fig.add_trace(
            go.Histogram(x=no_mistake_probs, name='No Mistakes', opacity=0.7, nbinsx=20),
            row=2, col=1
        )
        
        # Probability Histogram
        fig.add_trace(
            go.Histogram(x=y_prob, nbinsx=50, name='All Predictions'),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="Model Evaluation Dashboard",
            showlegend=True,
            height=800,
            width=1200
        )
        
        fig.write_html(f"{output_dir}/evaluation_dashboard.html")
        print(f"Evaluation dashboard saved to {output_dir}/evaluation_dashboard.html")
    
    def analyze_mistakes_temporal(self, df: pd.DataFrame, sequences: np.ndarray, 
                                 predictions: np.ndarray, game_time_col: str = 'game_time_minutes') -> Dict:
        """Analyze mistake patterns over game time."""
        # This is a simplified version - would need more complex logic to match sequences back to original data
        results = {
            'mistake_rate_by_time': None,
            'common_mistake_times': None,
            'temporal_patterns': None
        }
        
        # Group by game time and calculate mistake rates
        if game_time_col in df.columns:
            df['predicted_mistake'] = 0  # Placeholder - would need proper mapping
            time_analysis = df.groupby(pd.cut(df[game_time_col], bins=20)).agg({
                'predicted_mistake': ['count', 'sum', 'mean']
            })
            results['mistake_rate_by_time'] = time_analysis
        
        return results
    
    def generate_report(self, results: Dict[str, Any], output_path: str = "./evaluation_report.txt"):
        """Generate a comprehensive evaluation report."""
        with open(output_path, 'w') as f:
            f.write("Dota 2 Mistake Detection Model Evaluation Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("Overall Performance Metrics:\n")
            f.write(f"Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"Precision: {results['precision']:.4f}\n")
            f.write(f"Recall: {results['recall']:.4f}\n")
            f.write(f"F1-Score: {results['f1_score']:.4f}\n")
            
            if 'roc_auc' in results:
                f.write(f"ROC AUC: {results['roc_auc']:.4f}\n")
            if 'pr_auc' in results:
                f.write(f"PR AUC: {results['pr_auc']:.4f}\n")
            
            f.write("\n" + "=" * 30 + "\n")
            f.write("Detailed Classification Report:\n")
            f.write(results['classification_report'])
            
            f.write("\n" + "=" * 30 + "\n")
            f.write("Confusion Matrix:\n")
            f.write(str(results['confusion_matrix']))
        
        print(f"Evaluation report saved to {output_path}")


def evaluate_saved_model(model_path: str, preprocessor_path: str, test_data_path: str, 
                        model_class, output_dir: str = "./evaluation/"):
    """Evaluate a saved model on test data."""
    import pickle
    
    # Load preprocessor
    with open(preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)
    
    # Load model
    model = model_class.load_from_checkpoint(model_path)
    
    # Load and preprocess test data
    df = preprocessor.load_data(test_data_path)
    sequences, labels = preprocessor.transform(df)
    
    # Create evaluator
    evaluator = ModelEvaluator(model, preprocessor)
    
    # Evaluate
    results = evaluator.evaluate_model(
        [(torch.FloatTensor(sequences), torch.FloatTensor(labels))],
        save_plots=True,
        output_dir=output_dir
    )
    
    # Generate report
    evaluator.generate_report(results, f"{output_dir}/evaluation_report.txt")
    
    return results