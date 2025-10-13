"""
Example Usage of Modular Neural Network Training
Demonstrates how to use the refactored modules for any dataset.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    simulated_annealing,
    genetic_algorithm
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

# Create output directory relative to script location
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)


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
                       optimizer_type='Adam', batch_size=1024, epochs=15, 
                       lr=1e-3, momentum=0.9, weight_decay=1e-4, patience=3):
    """
    Train a model using standard backpropagation with various gradient-based optimizers.
    
    Supported optimizers:
        - SGD: Standard gradient descent (no momentum)
        - SGD_Momentum: SGD with momentum
        - SGD_Nesterov: SGD with Nesterov momentum
        - Adam: Adam optimizer (baseline)
        - Adam_NoBias: Adam with AMSGrad (approximation of no bias correction)
        - Adam_RMSProp: Adam with β1=0 (RMSProp-like)
        - AdamW: Adam with decoupled weight decay
    """
    print("\n" + "="*60)
    print(f"TRAINING WITH BACKPROPAGATION ({optimizer_type})")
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
    
    # Adjust learning rate for SGD variants (they typically need higher lr than Adam)
    adjusted_lr = lr
    if 'SGD' in optimizer_type:
        adjusted_lr = lr * 10  # SGD typically needs 10x higher learning rate than Adam
        print(f"Adjusted learning rate for {optimizer_type}: {adjusted_lr}")
    
    # Select optimizer based on type
    if optimizer_type == 'SGD':
        # SGD without momentum
        optimizer = optim.SGD(
            model.parameters(), 
            lr=adjusted_lr, 
            momentum=0.0,
            weight_decay=weight_decay
        )
    elif optimizer_type == 'SGD_Momentum':
        # SGD with momentum
        optimizer = optim.SGD(
            model.parameters(), 
            lr=adjusted_lr, 
            momentum=momentum,
            weight_decay=weight_decay
        )
    elif optimizer_type == 'SGD_Nesterov':
        # SGD with Nesterov momentum
        optimizer = optim.SGD(
            model.parameters(), 
            lr=adjusted_lr, 
            momentum=momentum,
            nesterov=True,
            weight_decay=weight_decay
        )
    elif optimizer_type == 'Adam':
        # Adam optimizer (baseline)
        optimizer = optim.Adam(
            model.parameters(), 
            lr=adjusted_lr, 
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay
        )
    elif optimizer_type == 'Adam_NoBias':
        # Adam with AMSGrad (approximation of no bias correction)
        optimizer = optim.Adam(
            model.parameters(), 
            lr=adjusted_lr, 
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay,
            amsgrad=True
        )
        print("Note: Using AMSGrad variant (closest to no bias correction in PyTorch)")
    elif optimizer_type == 'Adam_RMSProp':
        # Adam with β1 = 0 (RMSProp-like)
        optimizer = optim.Adam(
            model.parameters(), 
            lr=adjusted_lr, 
            betas=(0.0, 0.999),  # β1 = 0 makes it RMSProp-like
            eps=1e-8,
            weight_decay=weight_decay
        )
    elif optimizer_type == 'AdamW':
        # AdamW with decoupled weight decay
        optimizer = optim.AdamW(
            model.parameters(), 
            lr=adjusted_lr, 
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    print(f"Optimizer: {optimizer_type}")
    print(f"Learning rate: {adjusted_lr}, Weight decay: {weight_decay}")
    if 'SGD' in optimizer_type and optimizer_type != 'SGD':
        print(f"Momentum: {momentum}")

    loss_fn = nn.BCEWithLogitsLoss()
    
    model, history = train_validate(model, optimizer, loss_fn, train_loader, val_loader, 
                                    epochs, patience, DEVICE)
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test, DEVICE, batch_size)
    
    # Plot
    best_epoch = np.argmin(history['val_loss'])
    plot_training_history(history, f"{optimizer_type}", best_epoch, 
                         save_path=os.path.join(OUTPUT_DIR, f"backprop_{optimizer_type}_history.png"))
    plot_calibration_curve_binary(y_test, results['probabilities'], f"{optimizer_type}",
                                  save_path=os.path.join(OUTPUT_DIR, f"backprop_{optimizer_type}_calibration.png"))
    
    return model, history, results

def run_optimizer_ablation(X_train, y_train, X_test, y_test, architecture, 
                          batch_size=1024, epochs=15, lr=1e-3, patience=3):
    """
    Run an optimizer ablation study with different gradient-based optimizers.
    """
    print("\n" + "="*80)
    print("GRADIENT-BASED OPTIMIZER ABLATION STUDY")
    print("="*80)

    # Corrected optimizer names to match function implementation
    optimizer_types = ['SGD', 'SGD_Momentum', 'SGD_Nesterov', 'Adam', 
                      'Adam_NoBias', 'Adam_RMSProp', 'AdamW']

    ablation_results = {}

    for optimizer_type in optimizer_types:
        print(f"\n{'='*80}")
        print(f"Training with {optimizer_type}")
        print(f"{'='*80}")

        model, history, results = train_with_backprop(
            X_train, y_train, X_test, y_test, architecture,
            optimizer_type=optimizer_type, 
            batch_size=batch_size, 
            epochs=epochs, 
            lr=lr,
            momentum=0.9,      # For SGD variants
            weight_decay=1e-4,
            patience=patience
        )
        
        ablation_results[optimizer_type] = {
            'model': model,
            'history': history,
            'results': results
        }
    
    # Print comparison summary
    print("\n" + "="*80)
    print("OPTIMIZER ABLATION RESULTS SUMMARY")
    print("="*80)
    print(f"\n{'Optimizer':<20} {'ROC-AUC':>10} {'Accuracy':>10} {'Loss':>10}")
    print("-" * 52)

    for optimizer_type, result in ablation_results.items():
        results = result['results']
        print(f"{optimizer_type:<20} {results['roc_auc']:>10.4f} "
              f"{results['binary_accuracy']:>10.4f} {results['loss']:>10.4f}")

    # Plot comparison
    roc_auc_comparison = {name: result['results']['roc_auc'] 
                         for name, result in ablation_results.items()}
    plot_comparison_bar(roc_auc_comparison, metric='ROC-AUC', 
                       save_path=os.path.join(OUTPUT_DIR, 'optimizer_ablation_comparison.png'))

    return ablation_results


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
    elif optimizer_type == 'GA':
        history = genetic_algorithm(
            model, train_loader, val_loader, DEVICE,
            num_generations=num_iterations // 10,  # Fewer generations, more evaluations per gen
            population_size=20, 
            mutation_rate=0.1, 
            mutation_scale=0.1,
            crossover_rate=0.7, 
            elitism_count=2,
            tournament_size=3,
            patience=patience
        )
    else:
        raise ValueError(f"Unknown optimizer type: {optimizer_type}")
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test, DEVICE, batch_size)
    
    # Plot
    plot_training_history(history, f"{optimizer_type}", 
                         save_path=os.path.join(OUTPUT_DIR, f"{optimizer_type}_training_history.png"))
    plot_calibration_curve_binary(y_test, results['probabilities'], f"{optimizer_type}",
                                  save_path=os.path.join(OUTPUT_DIR, f"{optimizer_type}_calibration.png"))
    
    return model, history, results

def adam_sensitivity_analysis(X_train, y_train, X_test, y_test, architecture, batch_size=1024, epochs=10, patience=3, num_seeds=5):
    """Perform sensitivity analysis for Adam optimizer.

    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        architecture: Neural network architecture
        batch_size: Batch size
        epochs: Number of epochs
        patience: Patience for early stopping
    """
    print("\n" + "="*80)
    print("ADAM SENSITIVITY ANALYSIS")
    print("="*80)

    # Define coarse grids for hyperparameters
    # Learning rates (α) - logarithmic scale
    alphas = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
    
    # β1 values (first moment decay)
    beta1_values = [0.0, 0.3, 0.5, 0.7, 0.85, 0.9, 0.95, 0.99]
    
    # β2 values (second moment decay)
    beta2_values = [0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 0.9999]

    # Seeds values
    seeds=[42, 123, 456, 789, 101][:num_seeds]


    # Store results
    #results_alpha_beta1 = np.zeros((len(alphas), len(beta1_values)))
    #results_alpha_beta2 = np.zeros((len(alphas), len(beta2_values)))
    results_alpha_beta1 = np.zeros((len(alphas), len(beta1_values), num_seeds))
    results_alpha_beta2 = np.zeros((len(alphas), len(beta2_values), num_seeds))


    gaps_alpha_beta1 = np.zeros((len(alphas), len(beta1_values), num_seeds))
    gaps_alpha_beta2 = np.zeros((len(alphas), len(beta2_values), num_seeds))

    
    # Grid Search 1: (α, β1) with β2 = 0.999
    
    print("\n" + "="*80)
    print("GRID SEARCH 1: Learning Rate (α) vs β1 (β2 fixed at 0.999)")
    print("="*80)

    fixed_beta2 = 0.999
    #total_runs = len(alphas) * len(beta1_values)
    total_runs = len(alphas) * len(beta1_values) * num_seeds
    current_run = 0

    for i, alpha in enumerate(alphas):
        for j, beta1 in enumerate(beta1_values):
            for k, seed in enumerate(seeds):

                current_run += 1
                print(f"Running {current_run}/{total_runs} - α: {alpha}, β1: {beta1}, β2: {fixed_beta2}, seed: {seed}")

                try:
                    # Set a random seed
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed(seed)

                    input_dim = X_train.shape[1]
                    model = create_mlp_torch(input_dim, architecture, dropout_rate=0.1, num_classes=2)
                    model = model.to(DEVICE)

                    # Data Loaders
                    X_tr, X_val, y_tr, y_val = train_test_split(
                    X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed)

                    train_loader, val_loader = create_data_loaders(X_tr, y_tr, X_val, y_val, batch_size)

                    # Optimizer
                    optimizer = optim.Adam(
                        model.parameters(),
                        lr=alpha,
                        betas=(beta1, fixed_beta2),
                        eps=1e-8,
                        weight_decay=1e-4
                        )
                    
                    loss_fn = nn.BCEWithLogitsLoss()
                    model, history = train_validate(model, optimizer, loss_fn, train_loader, val_loader, epochs, patience, DEVICE)
                    
                    # Evaluate
                    results = evaluate_model(model, X_test, y_test, DEVICE, batch_size, verbose=False)
                    
                    # Store results
                    results_alpha_beta1[i, j, k] = results['roc_auc']

                    #Compute Generalization Gap at budge (early stopping point)
                    final_epoch_idx=len(history['loss'])-1
                    train_acc_final=history['binary_accuracy'][final_epoch_idx]
                    val_acc_final=history['val_binary_accuracy'][final_epoch_idx]
                    gap_acc=train_acc_final-val_acc_final
                    gaps_alpha_beta1[i, j, k] = gap_acc

                    print(f"  → Results: {results['roc_auc']:.4f}, Gap: {gap_acc:.4f}")
                
                except Exception as e:
                    print(f"  → Failed: {str(e)}")
                    results_alpha_beta1[i, j, k] = 0.5
                    gaps_alpha_beta1[i, j, k] = 0.0
                
    # Grid Search 2: (α, β2) with β1 = 0.9
    print("\n" + "="*80)
    print("GRID SEARCH 2: Learning Rate (α) vs β2 (β1 fixed at 0.9)")
    print(f" Testing {num_seeds} seeds for stability")
    print("="*80)

    fixed_beta1 = 0.9
    #total_runs = len(alphas) * len(beta2_values)
    total_runs = len(alphas) * len(beta2_values) * num_seeds
    current_run = 0

    for i, alpha in enumerate(alphas):
        for j, beta2 in enumerate(beta2_values):
            for k, seed in enumerate(seeds):
                current_run += 1
                print(f"Running {current_run}/{total_runs} - α: {alpha}, β2: {beta2}, β1: {fixed_beta1}, seed: {seed}")
            
                try:
                # Set a random seed
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed(seed)

                    input_dim = X_train.shape[1]
                    model = create_mlp_torch(input_dim, architecture, dropout_rate=0.1, num_classes=2)
                    model = model.to(DEVICE)

                # Data Loaders
                    X_tr, X_val, y_tr, y_val = train_test_split(
                        X_train, y_train, test_size=0.2, stratify=y_train, random_state=seed
                    )
                    train_loader, val_loader = create_data_loaders(X_tr, y_tr, X_val, y_val, batch_size)


                # Optimizer
                    optimizer = optim.Adam(
                        model.parameters(),
                        lr=alpha,
                        betas=(fixed_beta1, beta2),
                        eps=1e-8,
                        weight_decay=1e-4
                    )

                    loss_fn = nn.BCEWithLogitsLoss()
                    model, history = train_validate(model, optimizer, loss_fn, train_loader, val_loader, epochs, patience, DEVICE)

                    # Evaluate
                    results = evaluate_model(model, X_test, y_test, DEVICE, batch_size, verbose=False)

                    # Store results
                    results_alpha_beta2[i, j, k] = results['roc_auc']


                    #Compute Generalization Gap at budge (early stopping point)
                    final_epoch_idx=len(history['loss'])-1
                    train_acc_final=history['binary_accuracy'][final_epoch_idx]
                    val_acc_final=history['val_binary_accuracy'][final_epoch_idx]
                    gap_acc=train_acc_final-val_acc_final
                    gaps_alpha_beta2[i, j, k] = gap_acc

                    print(f"  → Results: {results['roc_auc']:.4f}, Gap: {gap_acc:.4f}")
                
                except Exception as e:
                    print(f"  → Failed: {str(e)}")
                    results_alpha_beta2[i, j, k] = 0.5
                    gaps_alpha_beta2[i, j, k] = 0.0

    
    # ========================================
    # Calculate Stability Metrics
    # ========================================
    print("\n" + "="*80)
    print("CALCULATING STABILITY METRICS")
    print("="*80)
    
    # For (α, β1) grid
    median_alpha_beta1 = np.median(results_alpha_beta1, axis=2)
    mean_alpha_beta1 = np.mean(results_alpha_beta1, axis=2)
    std_alpha_beta1 = np.std(results_alpha_beta1, axis=2)
    q25_alpha_beta1 = np.percentile(results_alpha_beta1, 25, axis=2)
    q75_alpha_beta1 = np.percentile(results_alpha_beta1, 75, axis=2)
    iqr_alpha_beta1 = q75_alpha_beta1 - q25_alpha_beta1
    cv_alpha_beta1 = std_alpha_beta1 / (mean_alpha_beta1 + 1e-8)  # Coefficient of variation

    # ADD GENERALIZATION GAP METRICS:
    median_gap_alpha_beta1 = np.median(gaps_alpha_beta1, axis=2)
    mean_gap_alpha_beta1 = np.mean(gaps_alpha_beta1, axis=2)
    std_gap_alpha_beta1 = np.std(gaps_alpha_beta1, axis=2)

    
    # For (α, β2) grid
    median_alpha_beta2 = np.median(results_alpha_beta2, axis=2)
    mean_alpha_beta2 = np.mean(results_alpha_beta2, axis=2)
    std_alpha_beta2 = np.std(results_alpha_beta2, axis=2)
    q25_alpha_beta2 = np.percentile(results_alpha_beta2, 25, axis=2)
    q75_alpha_beta2 = np.percentile(results_alpha_beta2, 75, axis=2)
    iqr_alpha_beta2 = q75_alpha_beta2 - q25_alpha_beta2
    cv_alpha_beta2 = std_alpha_beta2 / (mean_alpha_beta2 + 1e-8)

    # ADD GENERALIZATION GAP METRICS:
    median_gap_alpha_beta2 = np.median(gaps_alpha_beta2, axis=2)
    mean_gap_alpha_beta2 = np.mean(gaps_alpha_beta2, axis=2)
    std_gap_alpha_beta2 = np.std(gaps_alpha_beta2, axis=2)
   

    # ========================================
    # Visualizations
    # ========================================
    print("\n" + "="*80)
    print("CREATING STABILITY VISUALIZATIONS")
    print("="*80)
    
    # Create comprehensive figure with multiple subplots
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
    
    alpha_labels = [f"{a:.0e}" for a in alphas]
    beta1_labels = [f"{b:.2f}" for b in beta1_values]
    beta2_labels = [f"{b:.4f}" for b in beta2_values]
    
    # Row 1: (α, β1) analysis
    # Median performance
    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(median_alpha_beta1, annot=True, fmt='.3f', cmap='RdYlGn',
                xticklabels=beta1_labels, yticklabels=alpha_labels,
                vmin=0.5, vmax=1.0, cbar_kws={'label': 'Median ROC-AUC'}, ax=ax1)
    ax1.set_xlabel('β₁', fontsize=10, fontweight='bold')
    ax1.set_ylabel('α', fontsize=10, fontweight='bold')
    ax1.set_title(f'Median Performance\n(α, β₁) [β₂={fixed_beta2}]', fontsize=11, fontweight='bold')
    
    # IQR (stability measure)
    ax2 = fig.add_subplot(gs[0, 1])
    sns.heatmap(iqr_alpha_beta1, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=beta1_labels, yticklabels=alpha_labels,
                vmin=0.0, cbar_kws={'label': 'IQR'}, ax=ax2)
    ax2.set_xlabel('β₁', fontsize=10, fontweight='bold')
    ax2.set_ylabel('α', fontsize=10, fontweight='bold')
    ax2.set_title(f'Stability (IQR)\n(α, β₁) [β₂={fixed_beta2}]', fontsize=11, fontweight='bold')
    
    # Standard deviation
    ax3 = fig.add_subplot(gs[0, 2])
    sns.heatmap(std_alpha_beta1, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=beta1_labels, yticklabels=alpha_labels,
                vmin=0.0, cbar_kws={'label': 'Std Dev'}, ax=ax3)
    ax3.set_xlabel('β₁', fontsize=10, fontweight='bold')
    ax3.set_ylabel('α', fontsize=10, fontweight='bold')
    ax3.set_title(f'Variability (Std Dev)\n(α, β₁) [β₂={fixed_beta2}]', fontsize=11, fontweight='bold')
    
    # Coefficient of Variation (CV = std/mean)
    ax4 = fig.add_subplot(gs[0, 3])
    sns.heatmap(cv_alpha_beta1, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=beta1_labels, yticklabels=alpha_labels,
                vmin=0.0, cbar_kws={'label': 'CV'}, ax=ax4)
    ax4.set_xlabel('β₁', fontsize=10, fontweight='bold')
    ax4.set_ylabel('α', fontsize=10, fontweight='bold')
    ax4.set_title(f'Coefficient of Variation\n(α, β₁) [β₂={fixed_beta2}]', fontsize=11, fontweight='bold')
    
    # Row 2: (α, β2) analysis
    ax5 = fig.add_subplot(gs[1, 0])
    sns.heatmap(median_alpha_beta2, annot=True, fmt='.3f', cmap='RdYlGn',
                xticklabels=beta2_labels, yticklabels=alpha_labels,
                vmin=0.5, vmax=1.0, cbar_kws={'label': 'Median ROC-AUC'}, ax=ax5)
    ax5.set_xlabel('β₂', fontsize=10, fontweight='bold')
    ax5.set_ylabel('α', fontsize=10, fontweight='bold')
    ax5.set_title(f'Median Performance\n(α, β₂) [β₁={fixed_beta1}]', fontsize=11, fontweight='bold')
    
    ax6 = fig.add_subplot(gs[1, 1])
    sns.heatmap(iqr_alpha_beta2, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=beta2_labels, yticklabels=alpha_labels,
                vmin=0.0, cbar_kws={'label': 'IQR'}, ax=ax6)
    ax6.set_xlabel('β₂', fontsize=10, fontweight='bold')
    ax6.set_ylabel('α', fontsize=10, fontweight='bold')
    ax6.set_title(f'Stability (IQR)\n(α, β₂) [β₁={fixed_beta1}]', fontsize=11, fontweight='bold')
    
    ax7 = fig.add_subplot(gs[1, 2])
    sns.heatmap(std_alpha_beta2, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=beta2_labels, yticklabels=alpha_labels,
                vmin=0.0, cbar_kws={'label': 'Std Dev'}, ax=ax7)
    ax7.set_xlabel('β₂', fontsize=10, fontweight='bold')
    ax7.set_ylabel('α', fontsize=10, fontweight='bold')
    ax7.set_title(f'Variability (Std Dev)\n(α, β₂) [β₁={fixed_beta1}]', fontsize=11, fontweight='bold')
    
    ax8 = fig.add_subplot(gs[1, 3])
    sns.heatmap(cv_alpha_beta2, annot=True, fmt='.3f', cmap='RdYlGn_r',
                xticklabels=beta2_labels, yticklabels=alpha_labels,
                vmin=0.0, cbar_kws={'label': 'CV'}, ax=ax8)
    ax8.set_xlabel('β₂', fontsize=10, fontweight='bold')
    ax8.set_ylabel('α', fontsize=10, fontweight='bold')
    ax8.set_title(f'Coefficient of Variation\n(α, β₂) [β₁={fixed_beta1}]', fontsize=11, fontweight='bold')

    # Row 3: Variance bands for selected configurations
    # Pick a few interesting α values to show variance bands
    # Show 3 different learning rates
    
    ax9 = fig.add_subplot(gs[2, 0])
    sns.heatmap(median_gap_alpha_beta1, annot=True, fmt='.3f', cmap='RdYlGn_r',
            xticklabels=beta1_labels, yticklabels=alpha_labels,
            vmin=0.0, vmax=0.15, cbar_kws={'label': 'Gap'}, ax=ax9)
    ax9.set_xlabel('β₁', fontsize=10, fontweight='bold')
    ax9.set_ylabel('α', fontsize=10, fontweight='bold')
    ax9.set_title(f'Generalization Gap\n(α, β₁) [Lower = Better]', fontsize=11, fontweight='bold')
    
    ax10 = fig.add_subplot(gs[2, 1])
    sns.heatmap(median_gap_alpha_beta2, annot=True, fmt='.3f', cmap='RdYlGn_r',
            xticklabels=beta2_labels, yticklabels=alpha_labels,
            vmin=0.0, vmax=0.15, cbar_kws={'label': 'Gap'}, ax=ax10)
    ax10.set_xlabel('β₂', fontsize=10, fontweight='bold')
    ax10.set_ylabel('α', fontsize=10, fontweight='bold')
    ax10.set_title(f'Generalization Gap\n(α, β₂) [Lower = Better]', fontsize=11, fontweight='bold')


    
    # Scatter plots: Performance vs Gap
    ax11 = fig.add_subplot(gs[2, 2])
    scatter_x = median_gap_alpha_beta1.flatten()
    scatter_y = median_alpha_beta1.flatten()
    ax11.scatter(scatter_x, scatter_y, alpha=0.6, s=100, c='blue', label='(α, β₁) configs')
    ax11.set_xlabel('Generalization Gap (Train - Val Acc)', fontsize=10, fontweight='bold')
    ax11.set_ylabel('Median ROC-AUC', fontsize=10, fontweight='bold')
    ax11.set_title('Performance vs Generalization\n[Ideal: Top-Left Corner]', fontsize=11, fontweight='bold')
    ax11.axvline(0.05, color='red', linestyle='--', alpha=0.5, linewidth=2, label='Gap threshold (0.05)')
    ax11.axhline(0.85, color='green', linestyle='--', alpha=0.5, linewidth=2, label='Performance threshold')
    ax11.grid(True, alpha=0.3)
    ax11.legend()


    # Row 4: Keep variance bands as before (update gs indices from gs[2, :] to gs[3, :])
    ax12 = fig.add_subplot(gs[3, :2])
    selected_alpha_indices = [1, 3, 5]
    for idx in selected_alpha_indices:
        alpha = alphas[idx]
        medians = median_alpha_beta1[idx, :]
        q25s = q25_alpha_beta1[idx, :]
        q75s = q75_alpha_beta1[idx, :]
        x = np.arange(len(beta1_values))
        ax12.plot(x, medians, marker='o', label=f'α={alpha:.0e}', linewidth=2)
        ax12.fill_between(x, q25s, q75s, alpha=0.3)

    ax12.set_xticks(x)
    ax12.set_xticklabels(beta1_labels, rotation=45)
    ax12.set_xlabel('β₁', fontsize=11, fontweight='bold')
    ax12.set_ylabel('ROC-AUC', fontsize=11, fontweight='bold')
    ax12.set_title(f'Median ± IQR Bands: α vs β₁ [β₂={fixed_beta2}]', fontsize=12, fontweight='bold')
    ax12.legend()
    ax12.grid(True, alpha=0.3)
    ax12.set_ylim([0.5, 1.0])

    
    ax13 = fig.add_subplot(gs[3, 2:])
    for idx in selected_alpha_indices:
        alpha = alphas[idx]
        medians = median_alpha_beta2[idx, :]
        q25s = q25_alpha_beta2[idx, :]
        q75s = q75_alpha_beta2[idx, :]
        x = np.arange(len(beta2_values))
        ax13.plot(x, medians, marker='o', label=f'α={alpha:.0e}', linewidth=2)
        ax13.fill_between(x, q25s, q75s, alpha=0.3)


    ax13.set_xticks(x)
    ax13.set_xticklabels(beta2_labels, rotation=45)
    ax13.set_xlabel('β₂', fontsize=11, fontweight='bold')
    ax13.set_ylabel('ROC-AUC', fontsize=11, fontweight='bold')
    ax13.set_title(f'Median ± IQR Bands: α vs β₂ [β₁={fixed_beta1}]', fontsize=12, fontweight='bold')
    ax13.legend()
    ax13.grid(True, alpha=0.3)
    ax13.set_ylim([0.5, 1.0])

    plt.suptitle(f'Adam Sensitivity Analysis, stability and generalization gap({num_seeds} seeds)', fontsize=14, fontweight='bold', y=0.995)

    # # create heatmaps
    # print("\n" + "="*80)
    # print("HEATMAPS OF ADAM SENSITIVITY ANALYSIS")
    # print("="*80)

    # fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # # Heatmap 1: (α, β1)
    # alpha_labels = [f"{a:.0e}" for a in alphas]
    # beta1_labels = [f"{b:.2f}" for b in beta1_values]
    # sns.heatmap(
    #     results_alpha_beta1,
    #     annot=True,
    #     fmt='.3f',
    #     cmap='RdYlGn',
    #     xticklabels=beta1_labels,
    #     yticklabels=alpha_labels,
    #     vmin=0.5,
    #     vmax=1.0,
    #     cbar_kws={'label': 'ROC-AUC'},
    #     ax=ax1
    # )
    # ax1.set_xlabel('β₁ (First Moment Decay)', fontsize=12, fontweight='bold')
    # ax1.set_ylabel('Learning Rate (α)', fontsize=12, fontweight='bold')
    # ax1.set_title(f'Adam Sensitivity: α vs β₁ (β₂={fixed_beta2})', 
    #               fontsize=14, fontweight='bold', pad=20)
    
    # # Heatmap 2: (α, β2)
    # beta2_labels = [f"{b:.4f}" for b in beta2_values]
    
    # sns.heatmap(
    #     results_alpha_beta2,
    #     annot=True,
    #     fmt='.3f',
    #     cmap='RdYlGn',
    #     xticklabels=beta2_labels,
    #     yticklabels=alpha_labels,
    #     vmin=0.5,
    #     vmax=1.0,
    #     cbar_kws={'label': 'ROC-AUC'},
    #     ax=ax2
    # )
    # ax2.set_xlabel('β₂ (Second Moment Decay)', fontsize=12, fontweight='bold')
    # ax2.set_ylabel('Learning Rate (α)', fontsize=12, fontweight='bold')
    # ax2.set_title(f'Adam Sensitivity: α vs β₂ (β₁={fixed_beta1})', 
    #               fontsize=14, fontweight='bold', pad=20)
    
    # plt.tight_layout()
    # save_path = os.path.join(OUTPUT_DIR, 'adam_sensitivity_heatmaps.png')
    # plt.savefig(save_path, dpi=300, bbox_inches='tight')
    # print(f"Heatmaps saved to: {save_path}")
    # plt.close()

    # ========================================
    # Find Best Hyperparameters
    # ========================================
    print("\n" + "="*80)
    print("BEST HYPERPARAMETERS")
    print("="*80)
    
    # Best median performance for (α, β1)
    best_idx_1 = np.unravel_index(np.argmax(median_alpha_beta1), median_alpha_beta1.shape)
    best_alpha_1 = alphas[best_idx_1[0]]
    best_beta1 = beta1_values[best_idx_1[1]]
    best_score_1 = median_alpha_beta1[best_idx_1]
    
    # Best median performance for (α, β2)
    best_idx_2 = np.unravel_index(np.argmax(median_alpha_beta2), median_alpha_beta2.shape)
    best_alpha_2 = alphas[best_idx_2[0]]
    best_beta2 = beta2_values[best_idx_2[1]]
    best_score_2 = median_alpha_beta2[best_idx_2]
    
    print(f"\nBest for (α, β₁) grid:")
    print(f"  α = {best_alpha_1:.2e}")
    print(f"  β₁ = {best_beta1:.3f}")
    print(f"  β₂ = {fixed_beta2:.3f} (fixed)")
    print(f"  ROC-AUC = {best_score_1:.4f}")
    
    print(f"\nBest for (α, β₂) grid:")
    print(f"  α = {best_alpha_2:.2e}")
    print(f"  β₁ = {fixed_beta1:.3f} (fixed)")
    print(f"  β₂ = {best_beta2:.4f}")
    print(f"  ROC-AUC = {best_score_2:.4f}")
    
    print("\n" + "="*80)

    # Most stable for (α, β1)
    most_stable_idx_1 = np.unravel_index(np.argmin(cv_alpha_beta1), cv_alpha_beta1.shape)
    most_stable_alpha_1 = alphas[most_stable_idx_1[0]]
    most_stable_beta1 = beta1_values[most_stable_idx_1[1]]
    most_stable_score_1 = cv_alpha_beta1[most_stable_idx_1]
    
    
    print(f"\nMost stable for (α, β₁) grid:")
    print(f"  α = {most_stable_alpha_1:.2e}")
    print(f"  β₁ = {most_stable_beta1:.3f}")
    print(f"  β₂ = {fixed_beta2:.3f} (fixed)")
    print(f"  CV = {most_stable_score_1:.4f}")
    
    # Most stable for (α, β2)
    most_stable_idx_2 = np.unravel_index(np.argmin(cv_alpha_beta2), cv_alpha_beta2.shape)
    most_stable_alpha_2 = alphas[most_stable_idx_2[0]]
    most_stable_beta2 = beta2_values[most_stable_idx_2[1]]
    most_stable_score_2 = cv_alpha_beta2[most_stable_idx_2]
    
    print(f"\nMost stable for (α, β₂) grid:")
    print(f"  α = {most_stable_alpha_2:.2e}")
    print(f"  β₁ = {fixed_beta1:.3f} (fixed)")
    print(f"  β₂ = {most_stable_beta2:.4f}")
    print(f"  CV = {most_stable_score_2:.4f}")
    
    print("\n" + "="*80)
    print("GENERALIZATION GAP ANALYSIS")
    print("="*80)

# Best configs with low gap
    print(f"\nGrid 1: Configs with Gap < 0.05 and ROC-AUC > 0.85:")
    good_gap_mask_1 = (median_gap_alpha_beta1 < 0.05) & (median_alpha_beta1 > 0.85)
    if np.any(good_gap_mask_1):
        indices = np.argwhere(good_gap_mask_1)
        for idx in indices:
            i, j = idx
            print(f"  α={alphas[i]:.2e}, β₁={beta1_values[j]:.2f}: "
              f"ROC-AUC={median_alpha_beta1[i,j]:.4f}, Gap={median_gap_alpha_beta1[i,j]:.4f}")
    else:
        print("  None found")

    print(f"\nGrid 2: Configs with Gap < 0.05 and ROC-AUC > 0.85:")
    good_gap_mask_2 = (median_gap_alpha_beta2 < 0.05) & (median_alpha_beta2 > 0.85)
    if np.any(good_gap_mask_2):
        indices = np.argwhere(good_gap_mask_2)
        for idx in indices:
            i, j = idx
            print(f"  α={alphas[i]:.2e}, β₂={beta2_values[j]:.4f}: "
              f"ROC-AUC={median_alpha_beta2[i,j]:.4f}, Gap={median_gap_alpha_beta2[i,j]:.4f}")
    else:
        print("  None found")

    print("\n" + "="*80)
    
    return {
        'results_alpha_beta1': results_alpha_beta1,
        'results_alpha_beta2': results_alpha_beta2,
        'alphas': alphas,
        'beta1_values': beta1_values,
        'beta2_values': beta2_values,
        'best_params_1': (best_alpha_1, best_beta1, fixed_beta2),
        'best_params_2': (best_alpha_2, fixed_beta1, best_beta2),
        'most_stable_params_1': (most_stable_alpha_1, most_stable_beta1, fixed_beta2),
        'most_stable_params_2': (most_stable_alpha_2, fixed_beta1, most_stable_beta2),
        'best_score_1': best_score_1,
        'best_score_2': best_score_2,
        'most_stable_score_1': most_stable_score_1,
        'most_stable_score_2': most_stable_score_2,
        'num_seeds': num_seeds,
    }
    



    # # Best for (α, β1)
    # best_idx_1 = np.unravel_index(np.argmax(results_alpha_beta1), results_alpha_beta1.shape)
    # best_alpha_1 = alphas[best_idx_1[0]]
    # best_beta1 = beta1_values[best_idx_1[1]]
    # best_score_1 = results_alpha_beta1[best_idx_1]
    
    # print(f"\nBest for (α, β₁) grid:")
    # print(f"  α = {best_alpha_1:.2e}")
    # print(f"  β₁ = {best_beta1:.3f}")
    # print(f"  β₂ = {fixed_beta2:.3f} (fixed)")
    # print(f"  ROC-AUC = {best_score_1:.4f}")
    
    # # Best for (α, β2)
    # best_idx_2 = np.unravel_index(np.argmax(results_alpha_beta2), results_alpha_beta2.shape)
    # best_alpha_2 = alphas[best_idx_2[0]]
    # best_beta2 = beta2_values[best_idx_2[1]]
    # best_score_2 = results_alpha_beta2[best_idx_2]
    
    # print(f"\nBest for (α, β₂) grid:")
    # print(f"  α = {best_alpha_2:.2e}")
    # print(f"  β₁ = {fixed_beta1:.3f} (fixed)")
    # print(f"  β₂ = {best_beta2:.4f}")
    # print(f"  ROC-AUC = {best_score_2:.4f}")
    
    # print("\n" + "="*80)
    
    # return {
    #     'results_alpha_beta1': results_alpha_beta1,
    #     'results_alpha_beta2': results_alpha_beta2,
    #     'alphas': alphas,
    #     'beta1_values': beta1_values,
    #     'beta2_values': beta2_values,
    #     'best_params_1': (best_alpha_1, best_beta1, fixed_beta2),
    #     'best_params_2': (best_alpha_2, fixed_beta1, best_beta2),
    #     'best_score_1': best_score_1,
    #     'best_score_2': best_score_2
    # }
    
                
                
                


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
    # Use os.path to construct the correct path relative to this script
    csv_path = os.path.join(SCRIPT_DIR, 'hotel_bookings.csv')
    X_train, X_test, y_train, y_test, input_dim = load_and_prepare_data(
        csv_path,
        target_column='is_canceled',
        categorical_cols=categorical_cols,
        numerical_cols=numerical_cols,
        max_samples=80000
    )
    
    # Define architecture
    architecture = [256, 128, 64, 32]
    
    # ============================================================
    # PART 1: GRADIENT-BASED OPTIMIZER ABLATION STUDY
    # ============================================================
    # Note: Using conservative learning rate to prevent gradient explosion
    # SGD variants may need even lower lr (1e-4) if NaN issues persist
    #ablation_results = run_optimizer_ablation(
    #    X_train, y_train, X_test, y_test, architecture,
    #    batch_size=1024, epochs=15, lr=1e-4, patience=3  # Reduced from 1e-3 to 1e-4
    #)
    
    # ============================================================
    # PART 2: COMPARE WITH RANDOMIZED OPTIMIZERS (Optional)
    # ============================================================
    # Uncomment below to also compare with randomized optimizers
    
    # print("\n" + "="*80)
    # print("RANDOMIZED OPTIMIZER COMPARISON")
    # print("="*80)
    
    # # Train with Simulated Annealing
    # model_sa, history_sa, results_sa = train_with_randomized_optimizer(
    #     X_train, y_train, X_test, y_test, architecture,
    #     optimizer_type='SA', batch_size=1024, 
    #     num_iterations=500, patience=50, freeze_layers=2
    # )
    
    # # Train with Genetic Algorithm
    # model_ga, history_ga, results_ga = train_with_randomized_optimizer(
    #     X_train, y_train, X_test, y_test, architecture,
    #     optimizer_type='GA', batch_size=1024,
    #     num_iterations=500, patience=20, freeze_layers=2
    # )
    
    # # Compare gradient-based vs randomized
    # print("\n" + "="*80)
    # print("GRADIENT-BASED vs RANDOMIZED OPTIMIZERS")
    # print("="*80)
    
    # all_comparison = {
    #     'Adam (Best Gradient)': ablation_results['Adam']['results']['roc_auc'],
    #     'Simulated Annealing': results_sa['roc_auc'],
    #     'Genetic Algorithm': results_ga['roc_auc']
    # }
    
    # plot_comparison_bar(all_comparison, metric='ROC-AUC',
    #                    save_path=os.path.join(OUTPUT_DIR, 'all_methods_comparison.png'))
    
    sensitivity_results = adam_sensitivity_analysis(
        X_train, y_train, X_test, y_test, architecture,
        batch_size=1024, epochs=15, patience=3, num_seeds=5
    )
    

    print("\nDone! Check the 'outputs' folder for Heatmaps.")

if __name__ == '__main__':
    main()

