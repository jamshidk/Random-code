"""
Test script to demonstrate the Genetic Algorithm implementation.
This creates a simple synthetic dataset and tests the GA optimizer.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import our custom modules
from neural_network_utils import create_mlp_torch, count_parameters_torch
from training_utils import create_data_loaders, evaluate_model
from randomized_optimizers import genetic_algorithm
from visualization_utils import plot_training_history

# Set random seeds
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Create output directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def test_genetic_algorithm():
    """Test the genetic algorithm on a synthetic binary classification dataset."""
    
    print("\n" + "="*80)
    print("TESTING GENETIC ALGORITHM")
    print("="*80)
    
    # Generate synthetic dataset
    print("\nGenerating synthetic dataset...")
    X, y = make_classification(
        n_samples=5000,
        n_features=20,
        n_informative=15,
        n_redundant=3,
        n_classes=2,
        random_state=RANDOM_STATE,
        class_sep=1.5
    )
    
    print(f"Dataset shape: {X.shape}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Split and scale data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # Create model
    print("\nCreating neural network...")
    input_dim = X_train.shape[1]
    architecture = [64, 32]  # Smaller architecture for GA
    
    model = create_mlp_torch(
        input_dim=input_dim,
        architecture=architecture,
        dropout_rate=0.0,  # No dropout for GA
        freeze_layers=1,   # Freeze first layer
        num_classes=2
    )
    model = model.to(DEVICE)
    
    print(f"Architecture: {architecture}")
    print(f"Trainable parameters: {count_parameters_torch(model):,}")
    
    # Create data loaders
    print("\nPreparing data loaders...")
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    train_loader, val_loader = create_data_loaders(X_tr, y_tr, X_val, y_val, batch_size=256)
    
    # Train with Genetic Algorithm
    print(f"\n{'='*80}")
    print(f"Training with Genetic Algorithm (Tournament Selection)")
    print(f"{'='*80}")
    
    history = genetic_algorithm(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=DEVICE,
        num_generations=30,
        population_size=20,
        mutation_rate=0.15,
        mutation_scale=0.1,
        crossover_rate=0.7,
        elitism_count=2,
        tournament_size=3,
        patience=10
    )
    
    # Evaluate on test set
    print(f"\nEvaluating GA on test set...")
    test_results = evaluate_model(model, X_test, y_test, DEVICE, batch_size=256)
    
    # Plot training history
    plot_training_history(
        history,
        "Genetic Algorithm",
        save_path=os.path.join(OUTPUT_DIR, "ga_training_history.png")
    )
    
    print(f"\nGenetic Algorithm Results:")
    print(f"  Final Val Loss: {history['val_loss'][-1]:.4f}")
    print(f"  Final Val Acc: {history['val_binary_accuracy'][-1]:.4f}")
    print(f"  Test ROC-AUC: {test_results['roc_auc']:.4f}")
    print(f"  Test Accuracy: {test_results['binary_accuracy']:.4f}")
    print(f"  Test Loss: {test_results['loss']:.4f}")
    
    print(f"\n{'='*80}")
    print("Test completed! Check the 'outputs' folder for plots.")
    print(f"{'='*80}\n")


def test_ga_hyperparameters():
    """Test different GA hyperparameter configurations."""
    
    print("\n" + "="*80)
    print("TESTING GA HYPERPARAMETER VARIATIONS")
    print("="*80)
    
    # Generate synthetic dataset
    X, y = make_classification(
        n_samples=2000,
        n_features=15,
        n_informative=10,
        n_classes=2,
        random_state=RANDOM_STATE
    )
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE
    )
    train_loader, val_loader = create_data_loaders(X_tr, y_tr, X_val, y_val, batch_size=256)
    
    # Test configurations
    configs = [
        {'pop': 10, 'mut': 0.1, 'cross': 0.7, 'name': 'Small Pop'},
        {'pop': 30, 'mut': 0.1, 'cross': 0.7, 'name': 'Large Pop'},
        {'pop': 20, 'mut': 0.05, 'cross': 0.7, 'name': 'Low Mutation'},
        {'pop': 20, 'mut': 0.2, 'cross': 0.7, 'name': 'High Mutation'},
        {'pop': 20, 'mut': 0.1, 'cross': 0.5, 'name': 'Low Crossover'},
        {'pop': 20, 'mut': 0.1, 'cross': 0.9, 'name': 'High Crossover'},
    ]
    
    for config in configs:
        print(f"\n{'='*60}")
        print(f"Testing: {config['name']}")
        print(f"{'='*60}")
        
        model = create_mlp_torch(
            input_dim=X_train.shape[1],
            architecture=[32, 16],
            dropout_rate=0.0,
            freeze_layers=1,
            num_classes=2
        )
        model = model.to(DEVICE)
        
        history = genetic_algorithm(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=DEVICE,
            num_generations=20,
            population_size=config['pop'],
            mutation_rate=config['mut'],
            mutation_scale=0.1,
            crossover_rate=config['cross'],
            elitism_count=2,
            selection_method='tournament',
            patience=8
        )
        
        test_results = evaluate_model(model, X_test, y_test, DEVICE, batch_size=256)
        
        print(f"\n{config['name']} Results:")
        print(f"  Final Val Loss: {history['val_loss'][-1]:.4f}")
        print(f"  Test ROC-AUC: {test_results['roc_auc']:.4f}")


if __name__ == '__main__':
    print("\n" + "="*80)
    print("GENETIC ALGORITHM TEST SUITE")
    print("="*80)
    
    # Run main GA test
    test_genetic_algorithm()
    
    # Optionally test hyperparameters (comment out if too slow)
    # test_ga_hyperparameters()
    
    print("\nAll tests completed successfully!")

