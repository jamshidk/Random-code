"""
Example Usage of Modular Neural Network Training
Demonstrates how to use the refactored modules for any dataset.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

# Import our custom modules
from neural_network_utils import (
    frequency_encoding, 
    create_mlp_torch, 
    freeze_mlp_layers, 
    count_parameters_torch
)
from training_utils import (
    train_validate, 
    predict_proba_torch, 
    evaluate_model, 
    create_data_loaders
)
from randomized_optimizers import (
    randomized_optimization_training,
    randomized_hill_climbing,
    simulated_annealing
)
from visualization_utils import (
    plot_training_history,
    plot_calibration_curve_binary,
    plot_comparison_bar
)

# Set random seeds
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Create output directory
os.makedirs('outputs', exist_ok=True)


def load_and_prepare_data(file_path, target_column, categorical_cols=None, numerical_cols=None, 
                          test_size=0.2, max_samples=None):
    """
    Load and prepare any dataset for neural network training.
    
    Args:
        file_path: Path to CSV file
        target_column: Name of the target column
        categorical_cols: List of categorical column names (optional)
        numerical_cols: List of numerical column names (optional)
        test_size: Fraction of data for testing
        max_samples: Maximum number of samples to use (for large datasets)
    
    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_dim)
    """
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Dataset shape: {df.shape}")
    
    # Extract target
    y = df[target_column].astype(int)
    X = df.drop(columns=[target_column])
    
    # Subsample if needed
    if max_samples and len(X) > max_samples:
        print(f"Subsampling to {max_samples:,} samples...")
        X, _, y, _ = train_test_split(X, y, train_size=max_samples, stratify=y, random_state=RANDOM_STATE)
    
    print(f"Class distribution: {np.bincount(y)}")
    
    # Auto-detect column types if not provided
    if categorical_cols is None:
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    if numerical_cols is None:
        numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    
    print(f"Categorical columns: {len(categorical_cols)}")
    print(f"Numerical columns: {len(numerical_cols)}")
    
    # Handle missing values
    for col in categorical_cols:
        if col in X.columns:
            X[col] = X[col].fillna('Unknown')
    
    for col in numerical_cols:
        if col in X.columns:
            X[col] = X[col].fillna(X[col].median())
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    
    # Encode categorical variables
    if categorical_cols:
        X_train, X_test = frequency_encoding(X_train, X_test, categorical_cols)
    
    # Ensure all columns are numeric after encoding
    for col in X_train.columns:
        if X_train[col].dtype == 'object':
            # Convert any remaining object columns to numeric, coercing errors to NaN
            X_train[col] = pd.to_numeric(X_train[col], errors='coerce')
            X_test[col] = pd.to_numeric(X_test[col], errors='coerce')
            # Fill NaN with 0
            X_train[col] = X_train[col].fillna(0)
            X_test[col] = X_test[col].fillna(0)
    
    # Scale numerical features
    if numerical_cols:
        scaler = StandardScaler()
        X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
        X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
        # Clip extreme values
        X_train[numerical_cols] = np.clip(X_train[numerical_cols], -10, 10)
        X_test[numerical_cols] = np.clip(X_test[numerical_cols], -10, 10)
    
    # Fill any remaining NaN or inf values
    X_train = X_train.fillna(0)
    X_test = X_test.fillna(0)
    X_train = X_train.replace([np.inf, -np.inf], 0)
    X_test = X_test.replace([np.inf, -np.inf], 0)
    
    # Convert to numpy arrays
    X_train_final = X_train.astype(np.float32).values
    X_test_final = X_test.astype(np.float32).values
    y_train_final = y_train.values.astype(np.int32)
    y_test_final = y_test.values.astype(np.int32)
    
    print(f"Final training shape: {X_train_final.shape}")
    print(f"Final test shape: {X_test_final.shape}")
    
    return X_train_final, X_test_final, y_train_final, y_test_final, X_train_final.shape[1]


def train_with_backprop(X_train, y_train, X_test, y_test, architecture, 
                       batch_size=1024, epochs=15, lr=1e-3, patience=3):
    """Train a model using standard backpropagation."""
    print("\n" + "="*60)
    print("TRAINING WITH BACKPROPAGATION")
    print("="*60)
    
    input_dim = X_train.shape[1]
    model = create_mlp_torch(input_dim, architecture, dropout_rate=0.1, num_classes=2)
    model = model.to(DEVICE)
    
    print(f"Architecture: {architecture}")
    print(f"Parameters: {count_parameters_torch(model):,}")
    
    # Create data loaders
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    train_loader, val_loader = create_data_loaders(X_tr, y_tr, X_val, y_val, batch_size)
    
    # Train
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    
    model, history = train_validate(model, optimizer, loss_fn, train_loader, val_loader, 
                                    epochs, patience, DEVICE)
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test, DEVICE, batch_size)
    
    # Plot
    best_epoch = np.argmin(history['val_loss'])
    plot_training_history(history, "Backprop", best_epoch, 
                         save_path="outputs/backprop_training_history.png")
    plot_calibration_curve_binary(y_test, results['probabilities'], "Backprop",
                                  save_path="outputs/backprop_calibration.png")
    
    return model, history, results


def train_with_randomized_optimizer(X_train, y_train, X_test, y_test, architecture,
                                   optimizer_type='SA', batch_size=1024, 
                                   num_iterations=1000, patience=50, freeze_layers=1):
    """Train a model using randomized optimization."""
    print("\n" + "="*60)
    print(f"TRAINING WITH {optimizer_type.upper()}")
    print("="*60)
    
    input_dim = X_train.shape[1]
    model = create_mlp_torch(input_dim, architecture, dropout_rate=0.0, 
                           freeze_layers=freeze_layers, num_classes=2)
    model = model.to(DEVICE)
    
    print(f"Architecture: {architecture}")
    print(f"Trainable parameters: {count_parameters_torch(model):,}")
    
    # Create data loaders
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    train_loader, val_loader = create_data_loaders(X_tr, y_tr, X_val, y_val, batch_size)
    
    # Train with selected optimizer
    if optimizer_type == 'RO':
        history = randomized_optimization_training(
            model, train_loader, val_loader, DEVICE, 
            num_iterations=num_iterations, noise_scale=0.05, patience=patience
        )
    elif optimizer_type == 'RHC':
        history = randomized_hill_climbing(
            model, train_loader, val_loader, DEVICE,
            num_iterations=num_iterations, noise_scale=0.05, patience=patience,
            restart_strategy='adaptive', max_restarts=3
        )
    elif optimizer_type == 'SA':
        history = simulated_annealing(
            model, train_loader, val_loader, DEVICE,
            num_iterations=num_iterations, initial_temp=1.0, final_temp=0.01,
            patience=patience, cooling_schedule='exponential',
            step_size_schedule='adaptive', max_restarts=2
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test, DEVICE, batch_size)
    
    # Plot
    plot_training_history(history, f"{optimizer_type}", 
                         save_path=f"outputs/{optimizer_type}_training_history.png")
    plot_calibration_curve_binary(y_test, results['probabilities'], f"{optimizer_type}",
                                  save_path=f"outputs/{optimizer_type}_calibration.png")
    
    return model, history, results


def main():
    """Main execution function."""
    
    # Example 1: Hotel Bookings Dataset
    print("\n" + "="*80)
    print("EXAMPLE: HOTEL BOOKINGS DATASET")
    print("="*80)
    
    # Define columns for hotel bookings
    categorical_cols = [
        'hotel', 'arrival_date_month', 'meal', 'country', 'market_segment',
        'distribution_channel', 'reserved_room_type', 'assigned_room_type',
        'deposit_type', 'agent', 'company', 'customer_type'
    ]
    
    numerical_cols = [
        'lead_time', 'arrival_date_year', 'arrival_date_week_number',
        'arrival_date_day_of_month', 'stays_in_weekend_nights',
        'stays_in_week_nights', 'adults', 'children', 'babies',
        'previous_cancellations', 'previous_bookings_not_canceled',
        'booking_changes', 'days_in_waiting_list', 'adr',
        'required_car_parking_spaces', 'total_of_special_requests'
    ]
    
    # Load and prepare data
    X_train, X_test, y_train, y_test, input_dim = load_and_prepare_data(
        'hotel_bookings.csv',
        target_column='is_canceled',
        categorical_cols=categorical_cols,
        numerical_cols=numerical_cols,
        max_samples=80000
    )
    
    # Define architecture
    architecture = [256, 128, 64]
    
    # Train with backpropagation
    model_bp, history_bp, results_bp = train_with_backprop(
        X_train, y_train, X_test, y_test, architecture,
        batch_size=1024, epochs=15, lr=1e-3, patience=3
    )
    
    # Train with Simulated Annealing
    model_sa, history_sa, results_sa = train_with_randomized_optimizer(
        X_train, y_train, X_test, y_test, architecture,
        optimizer_type='SA', batch_size=1024, 
        num_iterations=500, patience=50, freeze_layers=2
    )
    
    # Compare results
    print("\n" + "="*80)
    print("RESULTS COMPARISON")
    print("="*80)
    
    comparison = {
        'Backprop': results_bp['roc_auc'],
        'Simulated Annealing': results_sa['roc_auc']
    }
    
    plot_comparison_bar(comparison, metric='ROC-AUC', 
                       save_path='outputs/algorithm_comparison.png')
    
    print("\nDone! Check the 'outputs' folder for plots.")


if __name__ == '__main__':
    main()

