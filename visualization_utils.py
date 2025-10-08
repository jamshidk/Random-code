"""
Visualization Utilities
Functions for plotting training history, learning curves, calibration curves, etc.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve


def plot_training_history(history, model_name, best_epoch=None, save_path=None):
    """
    Plot training history with loss and accuracy curves.
    
    Args:
        history: Dictionary with 'loss', 'val_loss', 'binary_accuracy', 'val_binary_accuracy'
        model_name: Name of the model for the title
        best_epoch: Optional best epoch to mark with vertical line
        save_path: Optional path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(history['loss'], label='Training Loss', marker='o')
    ax1.plot(history['val_loss'], label='Validation Loss', marker='s')
    if best_epoch is not None:
        ax1.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{model_name} - Training History (Loss)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    metric_name = 'accuracy' if 'accuracy' in history else 'binary_accuracy'
    val_metric_name = f'val_{metric_name}'
    
    ax2.plot(history[metric_name], label='Training Accuracy', marker='o')
    ax2.plot(history[val_metric_name], label='Validation Accuracy', marker='s')
    if best_epoch is not None:
        ax2.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'{model_name} - Training History (Accuracy)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_calibration_curve_binary(y_true, y_prob, model_name, n_bins=10, save_path=None):
    """
    Plot calibration curve for binary classification.
    
    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        model_name: Name of the model
        n_bins: Number of bins for calibration
        save_path: Optional path to save the plot
    """
    fraction_of_positives, mean_predicted_value = calibration_curve(
        y_true, y_prob, n_bins=n_bins
    )
    
    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{model_name}")
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title(f"Calibration Curve - {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_learning_curve(train_sizes, train_scores, val_scores, model_name, save_path=None):
    """
    Plot learning curve showing performance vs training size.
    
    Args:
        train_sizes: Array of training sizes
        train_scores: Training scores for each size
        val_scores: Validation scores for each size
        model_name: Name of the model
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_scores, marker='o', label='Training Score', linewidth=2)
    plt.plot(train_sizes, val_scores, marker='s', label='Validation Score', linewidth=2)
    plt.fill_between(train_sizes, train_scores - 0.02, train_scores + 0.02, alpha=0.1)
    plt.fill_between(train_sizes, val_scores - 0.02, val_scores + 0.02, alpha=0.1)
    plt.xlabel('Training Set Size')
    plt.ylabel('Score')
    plt.title(f'Learning Curve - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_complexity_curve(param_counts, accuracies, roc_aucs, save_path=None):
    """
    Plot model complexity vs performance.
    
    Args:
        param_counts: List of parameter counts
        accuracies: List of test accuracies
        roc_aucs: List of ROC-AUC scores
        save_path: Optional path to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy vs parameters
    ax1.plot(param_counts, accuracies, marker='o', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Parameters')
    ax1.set_ylabel('Test Accuracy')
    ax1.set_title('Model Complexity vs Accuracy')
    ax1.grid(True, alpha=0.3)
    
    # ROC-AUC vs parameters
    ax2.plot(param_counts, roc_aucs, marker='s', linewidth=2, markersize=8, color='red')
    ax2.set_xlabel('Number of Parameters')
    ax2.set_ylabel('Test ROC-AUC')
    ax2.set_title('Model Complexity vs ROC-AUC')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_comparison_bar(results_dict, metric='accuracy', save_path=None):
    """
    Create bar plot comparing multiple models.
    
    Args:
        results_dict: Dictionary with model names as keys and metric values as values
        metric: Name of the metric being compared
        save_path: Optional path to save the plot
    """
    models = list(results_dict.keys())
    values = list(results_dict.values())
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(models, values, color='steelblue', alpha=0.7)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom')
    
    plt.xlabel('Model')
    plt.ylabel(metric.replace('_', ' ').title())
    plt.title(f'Model Comparison - {metric.replace("_", " ").title()}')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_confusion_matrix(y_true, y_pred, class_names=['Not Canceled', 'Canceled'], save_path=None):
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Names of the classes
        save_path: Optional path to save the plot
    """
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to {save_path}")
    
    plt.show()

