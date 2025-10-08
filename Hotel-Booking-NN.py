# Hotel-Booking-NN.py
# Neural Network (MLP) classification on Hotel Booking Demand dataset
import os, platform, random, time
import psutil
import numpy as np
import pandas as pd
import matplotlib
# Use a non-interactive backend so script doesn't block on plt.show()
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.calibration import calibration_curve

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

import warnings
warnings.filterwarnings('ignore')

# Ensure outputs directory exists
os.makedirs("outputs", exist_ok=True)

print(f"PyTorch version: {getattr(torch, '__version__', 'not-installed')}")

# Reproducibility
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def target_encoding_cv(X_train, X_val, y_train, categorical_cols, smoothing=10):
    """Target encoding with cross-validation to prevent overfitting"""
    X_train_encoded = X_train.copy()
    X_val_encoded = X_val.copy()
    
    for col in categorical_cols:
        if col in X_train.columns:
            # Calculate global mean
            global_mean = y_train.mean()
            
            # Calculate category means
            cat_means = X_train.groupby(col)[y_train.name].agg(['mean', 'count']).reset_index()
            cat_means['encoded'] = (cat_means['mean'] * cat_means['count'] + global_mean * smoothing) / (cat_means['count'] + smoothing)
            
            # Create mapping dictionary
            encoding_dict = dict(zip(cat_means[col], cat_means['encoded']))
            
            # Apply encoding
            X_train_encoded[col] = X_train[col].map(encoding_dict).fillna(global_mean)
            X_val_encoded[col] = X_val[col].map(encoding_dict).fillna(global_mean)
    
    return X_train_encoded, X_val_encoded

def frequency_encoding(X_train, X_val, categorical_cols):
    """Frequency encoding for categorical variables"""
    X_train_encoded = X_train.copy()
    X_val_encoded = X_val.copy()
    
    for col in categorical_cols:
        if col in X_train.columns:
            # Calculate frequencies
            freq_map = X_train[col].value_counts().to_dict()
            
            # Apply encoding
            X_train_encoded[col] = X_train[col].map(freq_map).fillna(0)
            X_val_encoded[col] = X_val[col].map(freq_map).fillna(0)
    
    return X_train_encoded, X_val_encoded

def create_mlp_torch(input_dim, architecture, dropout_rate=0.1, l2_reg=1e-4, freeze_layers=None):
    """
    Create MLP with optional layer freezing for Randomized Optimization.
    
    Args:
        input_dim: Input dimension
        architecture: List of hidden layer sizes
        dropout_rate: Dropout rate
        l2_reg: L2 regularization
        freeze_layers: Number of layers to keep trainable from the end (None = all trainable)
    """
    layers = []
    in_dim = input_dim
    for i, units in enumerate(architecture):
        layers.append(nn.Linear(in_dim, units))
        layers.append(nn.ReLU())
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        in_dim = units
    # Output layer for binary
    out_units = 1 if NUM_CLASSES == 2 else NUM_CLASSES
    layers.append(nn.Linear(in_dim, out_units))
    model = nn.Sequential(*layers)
    
    # Freeze layers if specified
    if freeze_layers is not None:
        freeze_mlp_layers(model, freeze_layers)
    
    return model

def freeze_mlp_layers(model, num_trainable_layers):
    """
    Freeze all but the last num_trainable_layers for Randomized Optimization.
    
    Args:
        model: PyTorch Sequential model
        num_trainable_layers: Number of layers to keep trainable from the end
    """
    # Count total layers (Linear + ReLU + Dropout combinations)
    total_layers = len([m for m in model if isinstance(m, nn.Linear)])
    
    if num_trainable_layers >= total_layers:
        print(f"Warning: num_trainable_layers ({num_trainable_layers}) >= total layers ({total_layers}). No freezing applied.")
        return
    
    # Calculate how many layers to freeze from the beginning
    layers_to_freeze = total_layers - num_trainable_layers
    
    # Freeze layers from the beginning
    frozen_count = 0
    for i, module in enumerate(model):
        if isinstance(module, nn.Linear):
            if frozen_count < layers_to_freeze:
                # Freeze this layer
                for param in module.parameters():
                    param.requires_grad = False
                frozen_count += 1
                print(f"Frozen layer {i//3 + 1}: {module.in_features} -> {module.out_features}")
            else:
                # Keep this layer trainable
                for param in module.parameters():
                    param.requires_grad = True
                print(f"Trainable layer {i//3 + 1}: {module.in_features} -> {module.out_features}")
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Frozen layers: {layers_to_freeze}, Trainable layers: {num_trainable_layers}")
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    return trainable_params

def count_parameters_torch(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def randomized_optimization_training(model, train_loader, val_loader, device, 
                                   num_iterations=1000, learning_rate=1e-3, 
                                   noise_scale=0.1, patience=50):
    """
    Randomized Optimization training for frozen neural networks.
    
    Args:
        model: PyTorch model with frozen layers
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to run on
        num_iterations: Number of RO iterations
        learning_rate: Learning rate for parameter updates
        noise_scale: Scale of random noise for exploration
        patience: Early stopping patience
    """
    # Only get trainable parameters
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("No trainable parameters found!")
        return {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    
    print(f"RO Training with {len(trainable_params)} trainable parameter tensors")
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    
    # Initialize parameters randomly
    for param in trainable_params:
        torch.nn.init.normal_(param, 0, 0.1)
    
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    best_val_loss = float('inf')
    best_params = [p.clone() for p in trainable_params]
    wait = 0
    
    # Loss function
    loss_fn = nn.BCEWithLogitsLoss()
    
    for iteration in range(num_iterations):
        # Generate random perturbation
        perturbations = []
        for param in trainable_params:
            noise = torch.randn_like(param) * noise_scale
            perturbations.append(noise)
        
        # Apply perturbation
        for param, noise in zip(trainable_params, perturbations):
            param.data += noise
        
        # Evaluate on training set
        model.eval()
        train_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device).unsqueeze(1).float()
                out = model(xb)
                loss = loss_fn(out, yb)
                probs = torch.sigmoid(out)
                train_loss += loss.item() * xb.size(0)
                preds = (probs > 0.5).long()
                correct += (preds == yb.long()).sum().item()
                total += xb.size(0)
        
        train_loss /= total
        train_acc = correct / total if total > 0 else 0.0
        
        # Evaluate on validation set
        val_loss = 0.0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device).unsqueeze(1).float()
                out = model(xb)
                loss = loss_fn(out, yb)
                probs = torch.sigmoid(out)
                val_loss += loss.item() * xb.size(0)
                preds = (probs > 0.5).long()
                v_correct += (preds == yb.long()).sum().item()
                v_total += xb.size(0)
        
        val_loss /= max(v_total, 1)
        val_acc = v_correct / v_total if v_total > 0 else 0.0
        
        # Store history
        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['binary_accuracy'].append(train_acc)
        history['val_binary_accuracy'].append(val_acc)
        
        # Check for improvement
        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_params = [p.clone() for p in trainable_params]
            wait = 0
        else:
            wait += 1
            # Revert to best parameters
            for param, best_param in zip(trainable_params, best_params):
                param.data = best_param.data.clone()
        
        if iteration % 100 == 0 or iteration < 10:
            print(f"RO Iteration {iteration+1}/{num_iterations} - loss: {train_loss:.4f} - acc: {train_acc:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - wait: {wait}")
        
        if wait >= patience:
            print(f"Early stopping at iteration {iteration+1}")
            break
    
    # Restore best parameters
    for param, best_param in zip(trainable_params, best_params):
        param.data = best_param.data.clone()
    
    return history

def randomized_hill_climbing(model, train_loader, val_loader, device, 
                            num_iterations=1000, noise_scale=0.1, patience=50,
                            restart_strategy='adaptive', max_restarts=5):
    """
    Randomized Hill Climbing optimization for frozen neural networks.
    Enhanced with restart policy and adaptive step-size schedule.
    
    Args:
        model: PyTorch model with frozen layers
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to run on
        num_iterations: Number of iterations per restart
        noise_scale: Initial scale of random noise
        patience: Early stopping patience per restart
        restart_strategy: 'adaptive', 'fixed_interval', or 'none'
        max_restarts: Maximum number of restarts allowed
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("No trainable parameters found!")
        return {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    
    print(f"RHC Training with {len(trainable_params)} trainable parameter tensors")
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    print(f"Restart strategy: {restart_strategy}, Max restarts: {max_restarts}")
    
    # Global best tracking across all restarts
    global_best_val_loss = float('inf')
    global_best_params = None
    
    # Initialize history
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    loss_fn = nn.BCEWithLogitsLoss()
    
    for restart in range(max_restarts + 1):  # +1 for initial run
        print(f"\n--- RHC Restart {restart + 1}/{max_restarts + 1} ---")
        
        # Initialize parameters randomly for this restart
        for param in trainable_params:
            torch.nn.init.normal_(param, 0, 0.1)
        
        # Restart-specific tracking
        restart_best_val_loss = float('inf')
        restart_best_params = [p.clone() for p in trainable_params]
        wait = 0
        
        # Adaptive step-size schedule
        if restart == 0:
            current_noise_scale = noise_scale
        else:
            # Increase initial exploration after restarts
            current_noise_scale = noise_scale * (1.5 ** restart)
        
        # Step-size schedule parameters
        min_noise = 0.001
        max_noise = 1.0
        improvement_factor = 1.2
        stagnation_factor = 0.8
        stagnation_threshold = patience // 3
        
        # Main iteration loop for this restart
        for iteration in range(num_iterations):
            # Generate random perturbation with current noise scale
            perturbations = []
            for param in trainable_params:
                noise = torch.randn_like(param) * current_noise_scale
                perturbations.append(noise)
            
            # Apply perturbation
            for param, noise in zip(trainable_params, perturbations):
                param.data += noise
            
            # Evaluate on validation set
            model.eval()
            val_loss = 0.0
            v_correct = 0
            v_total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    yb = yb.to(device).unsqueeze(1).float()
                    out = model(xb)
                    loss = loss_fn(out, yb)
                    probs = torch.sigmoid(out)
                    val_loss += loss.item() * xb.size(0)
                    preds = (probs > 0.5).long()
                    v_correct += (preds == yb.long()).sum().item()
                    v_total += xb.size(0)
            
            val_loss /= max(v_total, 1)
            val_acc = v_correct / v_total if v_total > 0 else 0.0
            
            # Evaluate on training set for history
            train_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for xb, yb in train_loader:
                    xb = xb.to(device)
                    yb = yb.to(device).unsqueeze(1).float()
                    out = model(xb)
                    loss = loss_fn(out, yb)
                    probs = torch.sigmoid(out)
                    train_loss += loss.item() * xb.size(0)
                    preds = (probs > 0.5).long()
                    correct += (preds == yb.long()).sum().item()
                    total += xb.size(0)
            
            train_loss /= total
            train_acc = correct / total if total > 0 else 0.0
            
            # Store history
            history['loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['binary_accuracy'].append(train_acc)
            history['val_binary_accuracy'].append(val_acc)
            
            # Enhanced hill climbing logic with adaptive step-size
            improvement = val_loss < restart_best_val_loss - 1e-8
            
            if improvement:
                restart_best_val_loss = val_loss
                restart_best_params = [p.clone() for p in trainable_params]
                wait = 0
                
                # Update global best if needed
                if val_loss < global_best_val_loss - 1e-8:
                    global_best_val_loss = val_loss
                    global_best_params = [p.clone() for p in trainable_params]
                    print(f"New global best: {val_loss:.6f}")
                
                # Increase exploration when improving (but cap it)
                current_noise_scale = min(current_noise_scale * improvement_factor, max_noise)
                
            else:
                wait += 1
                # Revert to best parameters for this restart
                for param, best_param in zip(trainable_params, restart_best_params):
                    param.data = best_param.data.clone()
                
                # Adaptive step-size reduction
                if wait > stagnation_threshold:
                    # More aggressive reduction when stagnating
                    current_noise_scale = max(current_noise_scale * (stagnation_factor ** 2), min_noise)
                else:
                    current_noise_scale = max(current_noise_scale * stagnation_factor, min_noise)
                
            # Logging
            if iteration % 100 == 0 or iteration < 10:
                print(f"Restart {restart+1}, Iter {iteration+1}/{num_iterations} - "
                      f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
                      f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - "
                      f"noise: {current_noise_scale:.4f} - wait: {wait}")
            
            # Early stopping for this restart
            if wait >= patience:
                print(f"Early stopping at iteration {iteration+1} (restart {restart+1})")
                break
    
    # Restore global best parameters
    if global_best_params is not None:
        for param, best_param in zip(trainable_params, global_best_params):
            param.data = best_param.data.clone()
        print(f"Final global best validation loss: {global_best_val_loss:.6f}")
    else:
        print("Warning: No global best found!")
    
    return history

def simulated_annealing(model, train_loader, val_loader, device, 
                       num_iterations=1000, initial_temp=1.0, final_temp=0.01, patience=50,
                       cooling_schedule='exponential', step_size_schedule='adaptive',
                       restart_strategy='adaptive', max_restarts=3):
    """
    Enhanced Simulated Annealing optimization for frozen neural networks.
    Supports multiple cooling schedules, adaptive step-sizes, and restart strategies.
    
    Args:
        model: PyTorch model with frozen layers
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to run on
        num_iterations: Number of iterations per restart
        initial_temp: Initial temperature for annealing
        final_temp: Final temperature for annealing
        patience: Early stopping patience per restart
        cooling_schedule: 'exponential', 'linear', 'logarithmic', 'quadratic', 'adaptive'
        step_size_schedule: 'linear', 'adaptive', 'parameter_aware'
        restart_strategy: 'adaptive', 'fixed_interval', 'none'
        max_restarts: Maximum number of restarts allowed
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("No trainable parameters found!")
        return {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    
    print(f"SA Training with {len(trainable_params)} trainable parameter tensors")
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    print(f"Cooling schedule: {cooling_schedule}, Step-size schedule: {step_size_schedule}")
    print(f"Restart strategy: {restart_strategy}, Max restarts: {max_restarts}")
    
    # Global best tracking across all restarts
    global_best_val_loss = float('inf')
    global_best_params = None
    
    # Initialize history
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    loss_fn = nn.BCEWithLogitsLoss()
    
    # Parameter-aware step-size initialization
    if step_size_schedule == 'parameter_aware':
        param_scales = []
        for param in trainable_params:
            # Scale based on parameter magnitude and layer type
            param_std = param.std().item() if param.numel() > 0 else 0.1
            param_scales.append(max(param_std * 0.1, 0.001))
    
    for restart in range(max_restarts + 1):  # +1 for initial run
        print(f"\n--- SA Restart {restart + 1}/{max_restarts + 1} ---")
        
        # Initialize parameters randomly for this restart
        for param in trainable_params:
            torch.nn.init.normal_(param, 0, 0.1)
        
        # Restart-specific tracking
        restart_best_val_loss = float('inf')
        restart_best_params = [p.clone() for p in trainable_params]
        current_params = [p.clone() for p in trainable_params]
        current_val_loss = float('inf')
        wait = 0
        
        # Adaptive initial temperature based on restart
        if restart == 0:
            current_initial_temp = initial_temp
        else:
            # Increase exploration after restarts
            current_initial_temp = initial_temp * (1.2 ** restart)
        
        # Temperature and step-size tracking
        acceptance_rate = 0.0
        recent_acceptances = []
        recent_deltas = []
        
        for iteration in range(num_iterations):
            # Enhanced temperature calculation based on cooling schedule
            progress = iteration / num_iterations
            
            if cooling_schedule == 'exponential':
                temp = current_initial_temp * (final_temp / current_initial_temp) ** progress
            elif cooling_schedule == 'linear':
                temp = current_initial_temp - (current_initial_temp - final_temp) * progress
            elif cooling_schedule == 'logarithmic':
                temp = current_initial_temp / (1 + np.log(1 + progress * 10))
            elif cooling_schedule == 'quadratic':
                temp = current_initial_temp * (1 - progress) ** 2 + final_temp
            elif cooling_schedule == 'adaptive':
                # Adaptive cooling based on acceptance rate
                if len(recent_acceptances) > 10:
                    recent_acceptance_rate = np.mean(recent_acceptances[-20:])
                    if recent_acceptance_rate < 0.1:
                        # Too low acceptance rate, slow down cooling
                        temp = current_initial_temp * (final_temp / current_initial_temp) ** (progress * 0.5)
                    else:
                        # Normal cooling
                        temp = current_initial_temp * (final_temp / current_initial_temp) ** progress
                else:
                    temp = current_initial_temp * (final_temp / current_initial_temp) ** progress
            else:
                temp = current_initial_temp * (final_temp / current_initial_temp) ** progress
            
            # Enhanced step-size calculation
            if step_size_schedule == 'linear':
                noise_scale = 0.1 * temp
            elif step_size_schedule == 'adaptive':
                # Adaptive step-size based on acceptance rate and temperature
                if len(recent_acceptances) > 5:
                    recent_acceptance_rate = np.mean(recent_acceptances[-10:])
                    # Adjust step-size based on acceptance rate
                    if recent_acceptance_rate < 0.2:
                        step_multiplier = 0.5  # Reduce step size
                    elif recent_acceptance_rate > 0.8:
                        step_multiplier = 2.0  # Increase step size
                    else:
                        step_multiplier = 1.0
                else:
                    step_multiplier = 1.0
                noise_scale = 0.1 * temp * step_multiplier
            elif step_size_schedule == 'parameter_aware':
                # Parameter-specific step sizes
                base_scale = 0.1 * temp
                noise_scales = [base_scale * scale for scale in param_scales]
            else:
                noise_scale = 0.1 * temp
            
            # Generate random perturbation
            perturbations = []
            if step_size_schedule == 'parameter_aware':
                for param, param_noise_scale in zip(trainable_params, noise_scales):
                    noise = torch.randn_like(param) * param_noise_scale
                    perturbations.append(noise)
            else:
                for param in trainable_params:
                    noise = torch.randn_like(param) * noise_scale
                    perturbations.append(noise)
            
            # Apply perturbation
            for param, noise in zip(trainable_params, perturbations):
                param.data += noise
            
            # Evaluate on validation set
            model.eval()
            val_loss = 0.0
            v_correct = 0
            v_total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    yb = yb.to(device).unsqueeze(1).float()
                    out = model(xb)
                    loss = loss_fn(out, yb)
                    probs = torch.sigmoid(out)
                    val_loss += loss.item() * xb.size(0)
                    preds = (probs > 0.5).long()
                    v_correct += (preds == yb.long()).sum().item()
                    v_total += xb.size(0)
            
            val_loss /= max(v_total, 1)
            val_acc = v_correct / v_total if v_total > 0 else 0.0
            
            # Evaluate on training set for history
            train_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for xb, yb in train_loader:
                    xb = xb.to(device)
                    yb = yb.to(device).unsqueeze(1).float()
                    out = model(xb)
                    loss = loss_fn(out, yb)
                    probs = torch.sigmoid(out)
                    train_loss += loss.item() * xb.size(0)
                    preds = (probs > 0.5).long()
                    correct += (preds == yb.long()).sum().item()
                    total += xb.size(0)
            
            train_loss /= total
            train_acc = correct / total if total > 0 else 0.0
            
            # Store history
            history['loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['binary_accuracy'].append(train_acc)
            history['val_binary_accuracy'].append(val_acc)
            
            # Enhanced simulated annealing acceptance criteria
            delta = val_loss - current_val_loss
            recent_deltas.append(delta)
            
            # Calculate acceptance probability
            if temp > 0:
                acceptance_prob = np.exp(-delta / temp)
            else:
                acceptance_prob = 0.0 if delta > 0 else 1.0
            
            # Accept or reject move
            accepted = (delta < 0) or (np.random.random() < acceptance_prob)
            recent_acceptances.append(accepted)
            
            # Keep only recent history for adaptive calculations
            if len(recent_acceptances) > 50:
                recent_acceptances = recent_acceptances[-30:]
                recent_deltas = recent_deltas[-30:]
            
            if accepted:
                # Accept the move
                current_val_loss = val_loss
                current_params = [p.clone() for p in trainable_params]
                
                # Update restart best
                if val_loss < restart_best_val_loss - 1e-8:
                    restart_best_val_loss = val_loss
                    restart_best_params = [p.clone() for p in trainable_params]
                    wait = 0
                    
                    # Update global best if needed
                    if val_loss < global_best_val_loss - 1e-8:
                        global_best_val_loss = val_loss
                        global_best_params = [p.clone() for p in trainable_params]
                        print(f"New global best: {val_loss:.6f}")
            else:
                # Reject the move
                wait += 1
                for param, current_param in zip(trainable_params, current_params):
                    param.data = current_param.data.clone()
            
            # Logging with enhanced information
            if iteration % 100 == 0 or iteration < 10:
                current_acceptance_rate = np.mean(recent_acceptances[-10:]) if recent_acceptances else 0.0
                print(f"Restart {restart+1}, Iter {iteration+1}/{num_iterations} - "
                      f"loss: {train_loss:.4f} - acc: {train_acc:.4f} - "
                      f"val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - "
                      f"temp: {temp:.4f} - accept_rate: {current_acceptance_rate:.3f} - wait: {wait}")
                
            # Early stopping for this restart
            if wait >= patience:
                print(f"Early stopping at iteration {iteration+1} (restart {restart+1})")
                break
    
    # Restore global best parameters
    if global_best_params is not None:
        for param, best_param in zip(trainable_params, global_best_params):
            param.data = best_param.data.clone()
        print(f"Final global best validation loss: {global_best_val_loss:.6f}")
    else:
        print("Warning: No global best found!")
    
    return history

def genetic_algorithm(model, train_loader, val_loader, device, 
                     num_generations=100, population_size=20, mutation_rate=0.1, 
                     crossover_rate=0.8, elite_size=2, patience=10,
                     selection_strategy='tournament', tournament_size=3,
                     mutation_strategy='uniform', crossover_strategy='uniform'):
    """
    Enhanced Genetic Algorithm optimization for frozen neural networks.
    Supports multiple selection, crossover, and mutation strategies.
    
    Args:
        model: PyTorch model with frozen layers
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to run on
        num_generations: Number of generations
        population_size: Size of population
        mutation_rate: Probability of mutation
        crossover_rate: Probability of crossover
        elite_size: Number of best individuals to keep
        patience: Early stopping patience
        selection_strategy: 'tournament', 'roulette', 'rank'
        tournament_size: Size of tournament for tournament selection
        mutation_strategy: 'uniform', 'gaussian', 'adaptive'
        crossover_strategy: 'uniform', 'single_point', 'two_point'
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("No trainable parameters found!")
        return {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    
    print(f"GA Training with {len(trainable_params)} trainable parameter tensors")
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    print(f"Population size: {population_size}, Selection: {selection_strategy}, Crossover: {crossover_strategy}, Mutation: {mutation_strategy}")
    
    # Initialize population
    population = []
    for _ in range(population_size):
        individual = []
        for param in trainable_params:
            individual.append(torch.randn_like(param) * 0.1)
        population.append(individual)
    
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    best_val_loss = float('inf')
    best_individual = None
    wait = 0
    
    loss_fn = nn.BCEWithLogitsLoss()
    
    def evaluate_individual(individual):
        """Evaluate fitness of an individual"""
        # Set model parameters
        for param, ind_param in zip(trainable_params, individual):
            param.data = ind_param.clone()
        
        # Evaluate on validation set
        model.eval()
        val_loss = 0.0
        v_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device).unsqueeze(1).float()
                out = model(xb)
                loss = loss_fn(out, yb)
                probs = torch.sigmoid(out)
                val_loss += loss.item() * xb.size(0)
                v_total += xb.size(0)
        
        return val_loss / max(v_total, 1)
    
    def crossover(parent1, parent2):
        """Crossover between two parents based on strategy"""
        if crossover_strategy == 'uniform':
            # Uniform crossover - each parameter randomly chosen from parents
            child = []
            for p1, p2 in zip(parent1, parent2):
                if np.random.random() < 0.5:
                    child.append(p1.clone())
                else:
                    child.append(p2.clone())
            return child
        elif crossover_strategy == 'single_point':
            # Single point crossover - split at random point
            child = []
            split_point = np.random.randint(0, len(parent1))
            for i, (p1, p2) in enumerate(zip(parent1, parent2)):
                if i < split_point:
                    child.append(p1.clone())
                else:
                    child.append(p2.clone())
            return child
        elif crossover_strategy == 'two_point':
            # Two point crossover - swap middle section
            child = []
            point1 = np.random.randint(0, len(parent1))
            point2 = np.random.randint(point1, len(parent1))
            for i, (p1, p2) in enumerate(zip(parent1, parent2)):
                if point1 <= i < point2:
                    child.append(p2.clone())
                else:
                    child.append(p1.clone())
            return child
        else:
            # Default to uniform
            child = []
            for p1, p2 in zip(parent1, parent2):
                if np.random.random() < 0.5:
                    child.append(p1.clone())
                else:
                    child.append(p2.clone())
            return child
    
    def mutate(individual):
        """Mutate an individual based on strategy"""
        mutated = []
        for param in individual:
            if np.random.random() < mutation_rate:
                if mutation_strategy == 'uniform':
                    # Uniform mutation - fixed noise
                    noise = torch.randn_like(param) * 0.05
                    mutated.append(param + noise)
                elif mutation_strategy == 'gaussian':
                    # Gaussian mutation - noise scaled by parameter magnitude
                    noise_scale = torch.std(param) * 0.1
                    noise = torch.randn_like(param) * noise_scale
                    mutated.append(param + noise)
                elif mutation_strategy == 'adaptive':
                    # Adaptive mutation - noise decreases over generations
                    adaptive_scale = 0.05 * (1 - generation / num_generations)
                    noise = torch.randn_like(param) * adaptive_scale
                    mutated.append(param + noise)
                else:
                    # Default to uniform
                    noise = torch.randn_like(param) * 0.05
                    mutated.append(param + noise)
            else:
                mutated.append(param.clone())
        return mutated
    
    for generation in range(num_generations):
        # Evaluate population
        fitness_scores = [evaluate_individual(ind) for ind in population]
        
        # Sort by fitness (lower is better)
        sorted_indices = np.argsort(fitness_scores)
        sorted_population = [population[i] for i in sorted_indices]
        sorted_fitness = [fitness_scores[i] for i in sorted_indices]
        
        # Update best
        current_best_fitness = sorted_fitness[0]
        if current_best_fitness < best_val_loss - 1e-8:
            best_val_loss = current_best_fitness
            best_individual = sorted_population[0]
            wait = 0
        else:
            wait += 1
        
        # Calculate average fitness for history
        avg_fitness = np.mean(sorted_fitness)
        
        # Evaluate current best on training set for history
        if best_individual:
            for param, best_param in zip(trainable_params, best_individual):
                param.data = best_param.clone()
            
            model.eval()
            train_loss = 0.0
            correct = 0
            total = 0
            with torch.no_grad():
                for xb, yb in train_loader:
                    xb = xb.to(device)
                    yb = yb.to(device).unsqueeze(1).float()
                    out = model(xb)
                    loss = loss_fn(out, yb)
                    probs = torch.sigmoid(out)
                    train_loss += loss.item() * xb.size(0)
                    preds = (probs > 0.5).long()
                    correct += (preds == yb.long()).sum().item()
                    total += xb.size(0)
            
            train_loss /= total
            train_acc = correct / total if total > 0 else 0.0
        else:
            train_loss = avg_fitness
            train_acc = 0.0
        
        # Store history
        history['loss'].append(train_loss)
        history['val_loss'].append(avg_fitness)
        history['binary_accuracy'].append(train_acc)
        history['val_binary_accuracy'].append(train_acc)  # Approximation
        
        # Create new generation
        new_population = []
        
        # Elite selection
        for i in range(elite_size):
            new_population.append(sorted_population[i])
        
        # Selection functions
        def tournament_selection():
            """Tournament selection"""
            tournament_indices = np.random.choice(population_size, tournament_size, replace=False)
            tournament_fitness = [fitness_scores[i] for i in tournament_indices]
            winner_idx = tournament_indices[np.argmin(tournament_fitness)]
            return sorted_population[winner_idx]
        
        def roulette_selection():
            """Roulette wheel selection based on fitness"""
            # Convert to maximization problem (invert fitness)
            max_fitness = max(fitness_scores)
            adjusted_fitness = [max_fitness - f + 1e-8 for f in fitness_scores]
            total_fitness = sum(adjusted_fitness)
            probabilities = [f / total_fitness for f in adjusted_fitness]
            
            # Select based on probabilities
            cumsum = np.cumsum(probabilities)
            r = np.random.random()
            selected_idx = np.searchsorted(cumsum, r)
            return sorted_population[selected_idx]
        
        def rank_selection():
            """Rank-based selection"""
            # Assign ranks (lower fitness = higher rank)
            ranks = np.arange(population_size, 0, -1)
            total_rank = sum(ranks)
            probabilities = [r / total_rank for r in ranks]
            
            # Select based on rank probabilities
            cumsum = np.cumsum(probabilities)
            r = np.random.random()
            selected_idx = np.searchsorted(cumsum, r)
            return sorted_population[selected_idx]
        
        # Generate offspring
        while len(new_population) < population_size:
            # Select parents based on strategy
            if selection_strategy == 'tournament':
                parent1 = tournament_selection()
                parent2 = tournament_selection()
            elif selection_strategy == 'roulette':
                parent1 = roulette_selection()
                parent2 = roulette_selection()
            elif selection_strategy == 'rank':
                parent1 = rank_selection()
                parent2 = rank_selection()
            else:
                # Default to tournament
                parent1 = tournament_selection()
                parent2 = tournament_selection()
            
            # Crossover
            if np.random.random() < crossover_rate:
                child = crossover(parent1, parent2)
            else:
                child = parent1.copy()
            
            # Mutation
            child = mutate(child)
            new_population.append(child)
        
        population = new_population
        
        if generation % 10 == 0 or generation < 5:
            print(f"GA Generation {generation+1}/{num_generations} - best_fitness: {current_best_fitness:.4f} - avg_fitness: {avg_fitness:.4f} - wait: {wait}")
        
        if wait >= patience:
            print(f"Early stopping at generation {generation+1}")
            break
    
    # Set best individual as final model
    if best_individual:
        for param, best_param in zip(trainable_params, best_individual):
            param.data = best_param.clone()
    
    return history

def train_validate(model, optimizer, loss_fn, train_loader, val_loader, epochs, patience, device):
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    best_val_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device).unsqueeze(1).float()
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            probs = torch.sigmoid(out)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
            preds = (probs.detach() > 0.5).long()
            correct += (preds == yb.long()).sum().item()
            total += xb.size(0)

        train_loss /= total
        train_acc = correct / total if total > 0 else 0.0

        # Validation
        model.eval()
        val_loss = 0.0
        v_correct = 0
        v_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device).unsqueeze(1).float()
                out = model(xb)
                loss = loss_fn(out, yb)
                probs = torch.sigmoid(out)
                val_loss += loss.item() * xb.size(0)
                preds = (probs > 0.5).long()
                v_correct += (preds == yb.long()).sum().item()
                v_total += xb.size(0)

        val_loss /= max(v_total, 1)
        val_acc = v_correct / v_total if v_total > 0 else 0.0

        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['binary_accuracy'].append(train_acc)
        history['val_binary_accuracy'].append(val_acc)

        # Early stopping
        if np.isnan(val_loss) or np.isinf(val_loss):
            print(f"Epoch {epoch+1}: NaN/Inf val_loss detected, stopping.")
            break

        if val_loss < best_val_loss - 1e-8:
            best_val_loss = val_loss
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1

        print(f"Epoch {epoch+1}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f} - wait: {wait}")

        if wait >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    return history

def plot_training_history_torch(history, model_name, best_epoch=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(history['loss'], label='Training Loss', marker='o')
    ax1.plot(history['val_loss'], label='Validation Loss', marker='s')
    if best_epoch is not None:
        ax1.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{model_name} - Training History (Loss)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(history['binary_accuracy'], label='Training Accuracy', marker='o')
    ax2.plot(history['val_binary_accuracy'], label='Validation Accuracy', marker='s')
    if best_epoch is not None:
        ax2.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'{model_name} - Training History (Accuracy)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"outputs/Hotel_Booking_NN_{model_name}_training_history_torch.png", dpi=300, bbox_inches="tight")
    plt.close()

def plot_calibration_curve_binary_torch(y_true, y_prob, model_name, n_bins=10):
    fraction_of_positives, mean_predicted_value = calibration_curve(y_true, y_prob, n_bins=n_bins)
    plt.figure(figsize=(8, 6))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label=f"{model_name}")
    plt.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title(f"Calibration Curve - {model_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"outputs/Hotel_Booking_NN_{model_name}_calibration_torch.png", dpi=300, bbox_inches="tight")
    plt.close()

def neural_network_learning_curve_torch(X, y, architecture, train_sizes, l2_reg=1e-4, dropout_rate=0.1, 
                                       batch_size=256, epochs=15, model_name="NN"):
    """Compute learning curve for neural network using PyTorch"""
    train_scores = []
    val_scores = []
    
    for train_size in train_sizes:
        print(f"Computing learning curve for training size: {train_size}")
        
        # Subsample data
        if train_size < len(X):
            X_sub, _, y_sub, _ = train_test_split(X, y, train_size=train_size, 
                                                stratify=y, random_state=RANDOM_STATE)
        else:
            X_sub, y_sub = X, y
        
        # Train-validation split
        X_train, X_val, y_train, y_val = train_test_split(X_sub, y_sub, test_size=0.2, 
                                                         stratify=y_sub, random_state=RANDOM_STATE)
        
        # Create and train model
        model = create_mlp_torch(X_train.shape[1], architecture, dropout_rate, l2_reg).to(DEVICE)
        
        # Prepare DataLoaders
        X_tr = torch.from_numpy(X_train.astype(np.float32))
        y_tr = torch.from_numpy(y_train.astype(np.int32))
        X_val_t = torch.from_numpy(X_val.astype(np.float32))
        y_val_t = torch.from_numpy(y_val.astype(np.int32))
        
        train_ds = TensorDataset(X_tr, y_tr)
        val_ds = TensorDataset(X_val_t, y_val_t)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        
        # Train model
        history = train_validate(model, optimizer, loss_fn, train_loader, val_loader, 
                               epochs=epochs, patience=3, device=DEVICE)
        
        # Evaluate
        train_loss = min(history['loss']) if history['loss'] else 1.0
        val_loss = min(history['val_loss']) if history['val_loss'] else 1.0
        
        train_scores.append(1 - train_loss)  # Convert to score
        val_scores.append(1 - val_loss)
    
    return np.array(train_scores), np.array(val_scores)

# ------------------
# 1) Load and prepare data
print("Loading Hotel Booking data...")
df = pd.read_csv("hotel_bookings.csv")
print(f"Dataset shape: {df.shape}")

y = df['is_canceled'].astype(int)

DROP_COLS = ['is_canceled', 'reservation_status', 'reservation_status_date']
X = df.drop(columns=DROP_COLS, errors='ignore')

MAX_SAMPLES_NN = 80000
if len(X) > MAX_SAMPLES_NN:
    print(f"Dataset large ({len(X):,} samples). Subsampling to {MAX_SAMPLES_NN:,} for NN analysis.")
    X, _, y, _ = train_test_split(X, y, train_size=MAX_SAMPLES_NN, stratify=y, random_state=RANDOM_STATE)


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

categorical_cols = [col for col in categorical_cols if col in X.columns]
numerical_cols = [col for col in numerical_cols if col in X.columns]

for col in categorical_cols:
        X[col] = X[col].fillna('Unknown')
for col in numerical_cols:
        X[col] = X[col].fillna(X[col].median())

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

X_train_encoded, X_test_encoded = frequency_encoding(X_train, X_test, categorical_cols)

scaler = StandardScaler()
if numerical_cols:
    X_train_scaled = scaler.fit_transform(X_train_encoded[numerical_cols])
    X_test_scaled = scaler.transform(X_test_encoded[numerical_cols])
    X_train_scaled = np.clip(X_train_scaled, -10, 10)
    X_test_scaled = np.clip(X_test_scaled, -10, 10)
    X_train_encoded[numerical_cols] = X_train_scaled
    X_test_encoded[numerical_cols] = X_test_scaled

X_train_encoded = X_train_encoded.fillna(0).replace([np.inf, -np.inf], 0)
X_test_encoded = X_test_encoded.fillna(0).replace([np.inf, -np.inf], 0)

X_train_final = X_train_encoded.astype(np.float32).values
X_test_final = X_test_encoded.astype(np.float32).values
y_train_final = y_train.astype(np.int32).values
y_test_final = y_test.astype(np.int32).values

print(f"Final feature shape: {X_train_final.shape}")


# Hyperparameters
PATIENCE = 3
L2_REG = 1e-4
DROPOUT_RATE = 0.1
NUM_CLASSES = 2
BATCH_SIZE = 1024
MAX_EPOCHS = 30

architectures = {
    #'Shallow_Wide': [512, 256],     # Larger for binary classification
    'Deep_Narrow': [256, 128, 64, 32]  # Deeper but narrower
}

results = {}

print("\n" + "="*60)
print("NEURAL NETWORK ARCHITECTURE COMPARISON")
print("="*60)

for arch_name, architecture in architectures.items():
    print(f"\n{'='*20} {arch_name} {'='*20}")
    model = create_mlp_torch(X_train_final.shape[1], architecture, DROPOUT_RATE, L2_REG).to(DEVICE)
    param_count = count_parameters_torch(model)
    print(f"Architecture: {architecture}")
    print(f"Trainable parameters: {param_count:,}")
    
    if param_count > 1000000:
        print("WARNING: Parameter count exceeds 1M limit! Skipping...")
        continue
    
    # Prepare DataLoaders
    X_tr = torch.from_numpy(X_train_final)
    y_tr = torch.from_numpy(y_train_final)
    X_te = torch.from_numpy(X_test_final)
    y_te = torch.from_numpy(y_test_final)

    # Split train -> train/val
    tr_X, val_X, tr_y, val_y = train_test_split(X_tr.numpy(), y_tr.numpy(), test_size=0.2, stratify=y_tr.numpy(), random_state=RANDOM_STATE)
    tr_X = torch.from_numpy(tr_X.astype(np.float32))
    val_X = torch.from_numpy(val_X.astype(np.float32))
    tr_y = torch.from_numpy(tr_y.astype(np.int32))
    val_y = torch.from_numpy(val_y.astype(np.int32))

    train_ds = TensorDataset(tr_X, tr_y)
    val_ds = TensorDataset(val_X, val_y)
    test_ds = TensorDataset(X_te, y_te)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Use BCEWithLogits? We apply sigmoid externally so use BCELoss on sigmoid outputs
    loss_fn = nn.BCEWithLogitsLoss()

    print(f"Training {arch_name}...")
    start_time = time.time()
    history = train_validate(model, optimizer, loss_fn, train_loader, val_loader, epochs=MAX_EPOCHS, patience=PATIENCE, device=DEVICE)
    training_time = time.time() - start_time
    
    # Best epoch is index of min val_loss
    best_epoch = int(np.argmin(history['val_loss'])) if history['val_loss'] else 0
    plot_training_history_torch(history, arch_name, best_epoch)
    
    # Evaluate on test set
    model.eval()
    all_probs = []
    all_preds = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE)
            out = model(xb)
            probs = torch.sigmoid(out).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)
            all_probs.extend(probs.tolist())
            all_preds.extend(preds.tolist())

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)

    if np.isnan(all_probs).any():
        print(f"Warning: Model {arch_name} produced NaN predictions. Skipping this architecture.")
        continue
    
    roc_auc = roc_auc_score(y_test_final, all_probs)
    
    results[arch_name] = {
        'architecture': architecture,
        'parameters': param_count,
        'training_time': training_time,
        'best_epoch': best_epoch + 1,
        'roc_auc': roc_auc,
        'history': history,
        'model_state_dict': {k: v.cpu() for k, v in model.state_dict().items()}
    }
    
    print(f"Training completed in {training_time:.1f} seconds")
    print(f"Best epoch: {best_epoch + 1}/{MAX_EPOCHS}")
    print(f"Test ROC-AUC: {roc_auc:.4f}")
    print(f"\nClassification Report - {arch_name}:")
    print(classification_report(y_test_final, all_preds))
    
    plot_calibration_curve_binary_torch(y_test_final, all_probs, arch_name)

# Randomized Optimization training with frozen layers
print("\n" + "="*60)
print("RANDOMIZED OPTIMIZATION TRAINING (FROZEN LAYERS)")
print("="*60)

# Create datasets for randomized optimization (reuse the same train/test split)
X_tr_ro = torch.from_numpy(X_train_final.astype(np.float32))
y_tr_ro = torch.from_numpy(y_train_final.astype(np.int32))
X_te_ro = torch.from_numpy(X_test_final.astype(np.float32))
y_te_ro = torch.from_numpy(y_test_final.astype(np.int32))

# Split training data into train/val for RO
tr_X_ro, val_X_ro, tr_y_ro, val_y_ro = train_test_split(X_tr_ro.numpy(), y_tr_ro.numpy(), test_size=0.2, stratify=y_tr_ro.numpy(), random_state=RANDOM_STATE)
tr_X_ro = torch.from_numpy(tr_X_ro.astype(np.float32))
val_X_ro = torch.from_numpy(val_X_ro.astype(np.float32))
tr_y_ro = torch.from_numpy(tr_y_ro.astype(np.int32))
val_y_ro = torch.from_numpy(val_y_ro.astype(np.int32))

train_ds = TensorDataset(tr_X_ro, tr_y_ro)
val_ds = TensorDataset(val_X_ro, val_y_ro)
test_ds = TensorDataset(X_te_ro, y_te_ro)

# Randomized Optimization configurations with different algorithms
ro_configs = {
    # Random Search configurations
    'RandomSearch_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'random_search'},
    'RandomSearch_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'random_search'},
    'RandomSearch_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'random_search'},
    
    # RHC configurations
    'RHC_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'rhc'},
    'RHC_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'rhc'},
    'RHC_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'rhc'},
    
    # SA configurations - Comprehensive parameter sweep
    # 1. Exponential cooling with different initial temperatures
    'SA_exp_low_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                           'cooling_schedule': 'exponential', 'initial_temp': 0.5, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_exp_med_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                           'cooling_schedule': 'exponential', 'initial_temp': 1.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_exp_high_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                            'cooling_schedule': 'exponential', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_exp_vhigh_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                             'cooling_schedule': 'exponential', 'initial_temp': 5.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    
    # 2. Linear cooling with different initial temperatures
    'SA_linear_low_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                              'cooling_schedule': 'linear', 'initial_temp': 0.5, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_linear_med_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                              'cooling_schedule': 'linear', 'initial_temp': 1.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_linear_high_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                               'cooling_schedule': 'linear', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    
    # 3. Logarithmic cooling (best for complex landscapes)
    'SA_log_med_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                           'cooling_schedule': 'logarithmic', 'initial_temp': 1.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_log_high_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                            'cooling_schedule': 'logarithmic', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    
    # 4. Quadratic cooling
    'SA_quad_med_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                            'cooling_schedule': 'quadratic', 'initial_temp': 1.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_quad_high_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                             'cooling_schedule': 'quadratic', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    
    # 5. Adaptive cooling with different step-size strategies
    'SA_adaptive_linear_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                                   'cooling_schedule': 'adaptive', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'linear'},
    'SA_adaptive_adaptive_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                                     'cooling_schedule': 'adaptive', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'adaptive'},
    'SA_adaptive_param_aware_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                                        'cooling_schedule': 'adaptive', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'parameter_aware'},
    
    # 6. Best configurations for 2 and 3 layers (based on 1-layer results)
    'SA_best_exp_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                             'cooling_schedule': 'exponential', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'adaptive'},
    'SA_best_adaptive_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                                  'cooling_schedule': 'adaptive', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'adaptive'},
    'SA_best_log_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                             'cooling_schedule': 'logarithmic', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'adaptive'},
    
    'SA_best_exp_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                             'cooling_schedule': 'exponential', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'adaptive'},
    'SA_best_adaptive_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                                  'cooling_schedule': 'adaptive', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'adaptive'},
    'SA_best_log_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'sa', 
                             'cooling_schedule': 'logarithmic', 'initial_temp': 2.0, 'final_temp': 0.001, 'step_size_schedule': 'adaptive'},
    
    # GA configurations - Comprehensive parameter sweep
    # 1. Population size variations
    'GA_small_pop_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                             'population_size': 10, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 1,
                             'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_med_pop_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                           'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                           'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_large_pop_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                             'population_size': 50, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 3,
                             'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    
    # 2. Selection strategy variations
    'GA_tournament_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                              'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                              'selection_strategy': 'tournament', 'tournament_size': 3, 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_roulette_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                            'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                            'selection_strategy': 'roulette', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_rank_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                        'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                        'selection_strategy': 'rank', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    
    # 3. Crossover rate variations
    'GA_low_cross_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                             'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.4, 'elite_size': 2,
                             'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_med_cross_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                             'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                             'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_high_cross_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                              'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.9, 'elite_size': 2,
                              'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    
    # 4. Mutation rate variations
    'GA_low_mut_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                           'population_size': 30, 'mutation_rate': 0.05, 'crossover_rate': 0.7, 'elite_size': 2,
                           'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_med_mut_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                           'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                           'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_high_mut_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                            'population_size': 30, 'mutation_rate': 0.2, 'crossover_rate': 0.7, 'elite_size': 2,
                            'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    
    # 5. Elitism variations
    'GA_no_elite_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                            'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 0,
                            'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_med_elite_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                             'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                             'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_high_elite_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                              'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 5,
                              'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    
    # 6. Crossover strategy variations
    'GA_uniform_cross_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                 'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                 'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_single_cross_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                'selection_strategy': 'tournament', 'crossover_strategy': 'single_point', 'mutation_strategy': 'uniform'},
    'GA_two_cross_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                             'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                             'selection_strategy': 'tournament', 'crossover_strategy': 'two_point', 'mutation_strategy': 'uniform'},
    
    # 7. Mutation strategy variations
    'GA_uniform_mut_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                               'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                               'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'uniform'},
    'GA_gaussian_mut_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'gaussian'},
    'GA_adaptive_mut_1_layer': {'freeze_layers': 1, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'adaptive'},
    
    # 8. Best configurations for 2 and 3 layers (based on 1-layer results)
    'GA_best_tournament_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                    'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                    'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'gaussian'},
    'GA_best_roulette_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                  'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                  'selection_strategy': 'roulette', 'crossover_strategy': 'uniform', 'mutation_strategy': 'gaussian'},
    'GA_best_large_pop_2_layers': {'freeze_layers': 2, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                   'population_size': 50, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 3,
                                   'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'gaussian'},
    
    'GA_best_tournament_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                    'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                    'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'gaussian'},
    'GA_best_roulette_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                  'population_size': 30, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 2,
                                  'selection_strategy': 'roulette', 'crossover_strategy': 'uniform', 'mutation_strategy': 'gaussian'},
    'GA_best_large_pop_3_layers': {'freeze_layers': 3, 'architecture': [256, 128, 128, 64, 32], 'algorithm': 'ga',
                                   'population_size': 50, 'mutation_rate': 0.1, 'crossover_rate': 0.7, 'elite_size': 3,
                                   'selection_strategy': 'tournament', 'crossover_strategy': 'uniform', 'mutation_strategy': 'gaussian'}
}

ro_results = {}

for ro_name, ro_config in ro_configs.items():
    print(f"\n{'='*20} {ro_name} {'='*20}")
    
    # Create model with frozen layers
    model_ro = create_mlp_torch(X_train_final.shape[1], ro_config['architecture'], 
                               DROPOUT_RATE, L2_REG, freeze_layers=ro_config['freeze_layers']).to(DEVICE)
    
    param_count = count_parameters_torch(model_ro)
    print(f"Architecture: {ro_config['architecture']}")
    print(f"Trainable layers: {ro_config['freeze_layers']}")
    print(f"Trainable parameters: {param_count:,}")
    
    if param_count > 50000:
        print(f"WARNING: Parameter count ({param_count:,}) exceeds 50k limit for RO! Skipping...")
        continue
    
    if param_count == 0:
        print("WARNING: No trainable parameters! Skipping...")
        continue
    
    # Prepare DataLoaders (reuse existing ones)
    train_loader_ro = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader_ro = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader_ro = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Training {ro_name} with {ro_config['algorithm'].upper()} algorithm...")
    start_time = time.time()
    
    # Algorithm-specific parameters
    algorithm = ro_config['algorithm']
    if algorithm == 'random_search':
        ro_iterations = 2000
        noise_scale = 0.05
        ro_patience = 100
        history_ro = randomized_optimization_training(
            model_ro, train_loader_ro, val_loader_ro, DEVICE,
            num_iterations=ro_iterations, noise_scale=noise_scale, patience=ro_patience
        )
    elif algorithm == 'rhc':
        ro_iterations = 1000  # Reduced per restart since we have multiple restarts
        noise_scale = 0.05
        ro_patience = 50
        restart_strategy = 'adaptive'  # Use adaptive restart strategy
        max_restarts = 3  # Allow up to 3 restarts
        history_ro = randomized_hill_climbing(
            model_ro, train_loader_ro, val_loader_ro, DEVICE,
            num_iterations=ro_iterations, noise_scale=noise_scale, patience=ro_patience,
            restart_strategy=restart_strategy, max_restarts=max_restarts
        )
    elif algorithm == 'sa':
        ro_iterations = 1000  # Reduced per restart since we have multiple restarts
        ro_patience = 50
        restart_strategy = 'adaptive'      # Use adaptive restart strategy
        max_restarts = 3                   # Allow up to 3 restarts
        
        # Get SA-specific parameters from configuration
        initial_temp = ro_config.get('initial_temp', 2.0)  # Default to 2.0 if not specified
        final_temp = ro_config.get('final_temp', 0.001)    # Default to 0.001 if not specified
        cooling_schedule = ro_config.get('cooling_schedule', 'adaptive')  # Default to adaptive
        step_size_schedule = ro_config.get('step_size_schedule', 'adaptive')  # Default to adaptive
        
        history_ro = simulated_annealing(
            model_ro, train_loader_ro, val_loader_ro, DEVICE,
            num_iterations=ro_iterations, initial_temp=initial_temp, 
            final_temp=final_temp, patience=ro_patience,
            cooling_schedule=cooling_schedule, step_size_schedule=step_size_schedule,
            restart_strategy=restart_strategy, max_restarts=max_restarts
        )
    elif algorithm == 'ga':
        num_generations = 100
        ro_patience = 10
        
        # Get GA-specific parameters from configuration
        population_size = ro_config.get('population_size', 20)
        mutation_rate = ro_config.get('mutation_rate', 0.1)
        crossover_rate = ro_config.get('crossover_rate', 0.8)
        elite_size = ro_config.get('elite_size', 2)
        selection_strategy = ro_config.get('selection_strategy', 'tournament')
        tournament_size = ro_config.get('tournament_size', 3)
        crossover_strategy = ro_config.get('crossover_strategy', 'uniform')
        mutation_strategy = ro_config.get('mutation_strategy', 'uniform')
        
        history_ro = genetic_algorithm(
            model_ro, train_loader_ro, val_loader_ro, DEVICE,
            num_generations=num_generations, population_size=population_size,
            mutation_rate=mutation_rate, crossover_rate=crossover_rate,
            elite_size=elite_size, patience=ro_patience,
            selection_strategy=selection_strategy, tournament_size=tournament_size,
            mutation_strategy=mutation_strategy, crossover_strategy=crossover_strategy
        )
    else:
        print(f"Unknown algorithm: {algorithm}")
        continue
    
    training_time = time.time() - start_time
    
    # Best iteration is index of min val_loss
    best_iteration = int(np.argmin(history_ro['val_loss'])) if history_ro['val_loss'] else 0
    plot_training_history_torch(history_ro, ro_name, best_iteration)
    
    # Evaluate on test set
    model_ro.eval()
    all_probs_ro = []
    all_preds_ro = []
    with torch.no_grad():
        for xb, yb in test_loader_ro:
            xb = xb.to(DEVICE)
            out = model_ro(xb)
            probs = torch.sigmoid(out).cpu().numpy().flatten()
            preds = (probs > 0.5).astype(int)
            all_probs_ro.extend(probs.tolist())
            all_preds_ro.extend(preds.tolist())
    
    all_probs_ro = np.array(all_probs_ro)
    all_preds_ro = np.array(all_preds_ro)
    
    if np.isnan(all_probs_ro).any():
        print(f"Warning: Model {ro_name} produced NaN predictions. Skipping this configuration.")
        continue
    
    roc_auc_ro = roc_auc_score(y_test_final, all_probs_ro)
    
    ro_results[ro_name] = {
        'architecture': ro_config['architecture'],
        'algorithm': ro_config['algorithm'],
        'freeze_layers': ro_config['freeze_layers'],
        'parameters': param_count,
        'training_time': training_time,
        'best_iteration': best_iteration + 1,
        'roc_auc': roc_auc_ro,
        'history': history_ro,
        'model_state_dict': {k: v.cpu() for k, v in model_ro.state_dict().items()}
    }
    
    print(f"RO Training completed in {training_time:.1f} seconds")
    print(f"Best iteration: {best_iteration + 1}/{ro_iterations}")
    print(f"Test ROC-AUC: {roc_auc_ro:.4f}")
    print(f"\nClassification Report - {ro_name}:")
    print(classification_report(y_test_final, all_preds_ro))
    
    plot_calibration_curve_binary_torch(y_test_final, all_probs_ro, ro_name)

# Learning curves for best model
print("\n" + "="*60)
print("LEARNING CURVE ANALYSIS")
print("="*60)
if not results:
    print("No successful models to analyze. Skipping learning curve analysis.")
else:
        best_model_name = max(results.keys(), key=lambda k: results[k]['roc_auc'])
        best_architecture = results[best_model_name]['architecture']

        print(f"Computing learning curves for best model: {best_model_name}")

        # Learning curve with different training sizes
        train_sizes = np.array([0.2, 0.4, 0.6, 0.8, 1.0]) * len(X_train_final)
        train_sizes = train_sizes.astype(int)

        print("Computing neural network learning curve...")
        train_scores, val_scores = neural_network_learning_curve_torch(
            X_train_final, y_train_final, best_architecture, train_sizes, 
            L2_REG, DROPOUT_RATE, BATCH_SIZE, MAX_EPOCHS, best_model_name
        )

        # Plot learning curve
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_scores, marker='o', label='Training Score', linewidth=2)
        plt.plot(train_sizes, val_scores, marker='s', label='Validation Score', linewidth=2)
        plt.fill_between(train_sizes, train_scores - 0.02, train_scores + 0.02, alpha=0.1)
        plt.fill_between(train_sizes, val_scores - 0.02, val_scores + 0.02, alpha=0.1)
        plt.xlabel('Training Set Size')
        plt.ylabel('Score (1 - Loss)')
        plt.title(f'Learning Curve - {best_model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"outputs/Hotel_Booking_NN_{best_model_name}_learning_curve_torch.png", dpi=300, bbox_inches="tight")
        plt.close()

# Model complexity curve (width variation)
print("\n" + "="*60)
print("MODEL COMPLEXITY ANALYSIS")
print("="*60)

complexity_results = {}

if not results:
    print("No successful models to analyze. Skipping complexity analysis.")
else:
    # Vary width while keeping depth constant
    widths = [128, 256, 384, 512]  # Different widths to test
    complexity_results = {}

    for width in widths:
        arch = [width, width//2]  # Keep 2-layer structure with decreasing width

        # Create model to check parameter count
        temp_model = create_mlp_torch(X_train_final.shape[1], arch, L2_REG, DROPOUT_RATE)
        param_count = count_parameters_torch(temp_model)

        if param_count > 1000000:  # Skip if exceeds parameter limit
            print(f"Skipping width {width}: {param_count:,} parameters exceeds 1M limit")
            continue

        print(f"Testing width {width}: {param_count:,} parameters")

        # Train model
        model = create_mlp_torch(X_train_final.shape[1], arch, L2_REG, DROPOUT_RATE).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()

        # Prepare DataLoaders for complexity analysis
        train_ds = TensorDataset(torch.from_numpy(X_train_final.astype(np.float32)), 
                               torch.from_numpy(y_train_final.astype(np.int32)))
        val_ds = TensorDataset(torch.from_numpy(val_X.numpy().astype(np.float32)), 
                             torch.from_numpy(val_y.numpy().astype(np.int32)))
        test_ds = TensorDataset(torch.from_numpy(X_test_final.astype(np.float32)), 
                              torch.from_numpy(y_test_final.astype(np.int32)))

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

            # Train with validation split
        history = train_validate(model, optimizer, loss_fn, train_loader, val_loader, 
                               epochs=MAX_EPOCHS, patience=PATIENCE, device=DEVICE)

            # Check for NaN values in history
        if np.isnan(history['loss'][-1]) or np.isnan(history['val_loss'][-1]):
                print(f"Warning: Model with width {width} produced NaN. Skipping.")
                continue

        # Evaluate on test set
        model.eval()
        all_probs = []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(DEVICE)
                out = model(xb)
                probs = torch.sigmoid(out).cpu().numpy().flatten()
                all_probs.extend(probs.tolist())
        
        all_probs = np.array(all_probs)

        # Check for NaN predictions
        if np.isnan(all_probs).any():
            print(f"Warning: Model with width {width} produced NaN predictions. Skipping.")
            continue

        roc_auc = roc_auc_score(y_test_final, all_probs)

        complexity_results[width] = {
            'parameters': param_count,
            'roc_auc': roc_auc,
            'best_val_loss': min(history['val_loss'])
        }

    # Plot complexity curve
    if complexity_results:
        widths_tested = list(complexity_results.keys())
        param_counts = [complexity_results[w]['parameters'] for w in widths_tested]
        roc_aucs = [complexity_results[w]['roc_auc'] for w in widths_tested]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # ROC-AUC vs parameters (both subplots show same data for consistency)
        ax1.plot(param_counts, roc_aucs, marker='o', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Parameters')
        ax1.set_ylabel('Test ROC-AUC')
        ax1.set_title('Model Complexity vs ROC-AUC')
        ax1.grid(True, alpha=0.3)
        
        # ROC-AUC vs parameters (second subplot for consistency with TensorFlow version)
        ax2.plot(param_counts, roc_aucs, marker='s', linewidth=2, markersize=8, color='red')
        ax2.set_xlabel('Number of Parameters')
        ax2.set_ylabel('Test ROC-AUC')
        ax2.set_title('Model Complexity vs ROC-AUC (Alternative)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("outputs/Hotel_Booking_NN_complexity_curve_torch.png", dpi=300, bbox_inches="tight")
        plt.close()
    else:
        print("No successful complexity models to plot.")

# Final summary
print("\n" + "="*80)
print("HOTEL BOOKING NEURAL NETWORK ANALYSIS SUMMARY")
print("="*80)

print(f"Dataset: {len(X):,} samples, {X.shape[1]} features")
print(f"Target: Binary classification (0: Not Canceled, 1: Canceled)")
print(f"Class distribution: {np.bincount(y)}")

print(f"\nHyperparameters:")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Max epochs: {MAX_EPOCHS} (early stopping patience: {PATIENCE})")
print(f"  L2 regularization: {L2_REG}")
print(f"  Dropout rate: {DROPOUT_RATE}")
print(f"  Precision: float32")

print(f"\nArchitecture Comparison:")
for name, result in results.items():
    print(f"  {name}:")
    print(f"    Architecture: {result['architecture']}")
    print(f"    Parameters: {result['parameters']:,}")
    print(f"    Training time: {result['training_time']:.1f}s")
    print(f"    Best epoch: {result['best_epoch']}/{MAX_EPOCHS}")
    print(f"    ROC-AUC: {result['roc_auc']:.4f}")
    print()

if results:
    best_model = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    print(f"Best performing model: {best_model}")
    print(f"  Superior ROC-AUC: {results[best_model]['roc_auc']:.4f}")

print(f"\nRandomized Optimization Results (Frozen Layers):")
print(f"{'Algorithm':<15} {'Layers':<8} {'ROC-AUC':<8} {'Params':<10} {'Time(s)':<8}")
print("-" * 60)

# Group results by algorithm
algorithm_groups = {}
for name, r in ro_results.items():
    algo = r['algorithm']
    if algo not in algorithm_groups:
        algorithm_groups[algo] = []
    algorithm_groups[algo].append((name, r))

# Print results grouped by algorithm
for algo in ['random_search', 'rhc', 'sa', 'ga']:
    if algo in algorithm_groups:
        print(f"\n{algo.upper().replace('_', ' ')}:")
        for name, r in sorted(algorithm_groups[algo], key=lambda x: x[1]['freeze_layers']):
            print(f"  {name:<20} {r['freeze_layers']:<8} {r['roc_auc']:.4f}   {r['parameters']:<10} {r['training_time']:.1f}")

if ro_results:
    best_ro_model = max(ro_results.keys(), key=lambda k: ro_results[k]['roc_auc'])
    print(f"\nBest overall RO model: {best_ro_model}")
    print(f"  Algorithm: {ro_results[best_ro_model]['algorithm']}")
    print(f"  ROC-AUC: {ro_results[best_ro_model]['roc_auc']:.4f}")
    print(f"  Trainable layers: {ro_results[best_ro_model]['freeze_layers']}")
    
    # Best by algorithm
    for algo in ['random_search', 'rhc', 'sa', 'ga']:
        algo_results = [r for name, r in ro_results.items() if r['algorithm'] == algo]
        if algo_results:
            best_algo = max(algo_results, key=lambda x: x['roc_auc'])
            best_algo_name = [name for name, r in ro_results.items() if r == best_algo][0]
            print(f"  Best {algo.replace('_', ' ').upper()}: {best_algo_name} (ROC-AUC: {best_algo['roc_auc']:.4f})")

print(f"\nEncoding strategy:")
print(f"  Categorical features: Frequency encoding (no one-hot)")
print(f"  Numerical features: StandardScaler normalization")
print(f"  Target: Binary classification with binary crossentropy")

print(f"\nGenerated outputs:")
print(f"  • Training history plots with early stopping markers")
print(f"  • Binary calibration curves")
print(f"  • Learning curve vs training size")
print(f"  • Model complexity curve (parameters vs performance)")
print(f"  • Comprehensive performance analysis")

print(f"\nKey insights:")
print(f"  • Neural networks effective for hotel booking cancellation prediction")
print(f"  • Early stopping prevents overfitting (patience={PATIENCE})")
print(f"  • Frequency encoding efficient for categorical variables")
print(f"  • Parameter constraints (200k-1M) enable practical deployment")
print(f"  • Binary classification achieves strong discriminative performance")

if complexity_results:
    best_complexity = max(complexity_results.keys(), key=lambda k: complexity_results[k]['roc_auc'])
    print(f"  • Optimal width for complexity: {best_complexity} units")
    print(f"    Parameters: {complexity_results[best_complexity]['parameters']:,}")
    print(f"    ROC-AUC: {complexity_results[best_complexity]['roc_auc']:.4f}")

# SA Parameter Sweep Analysis
print(f"\n" + "="*60)
print("SA PARAMETER SWEEP ANALYSIS")
print("="*60)

sa_results = {name: result for name, result in ro_results.items() if 'SA_' in name}

if sa_results:
    print(f"\nSA Configuration Performance Summary:")
    print(f"{'Configuration':<35} {'Freeze Layers':<12} {'Cooling':<12} {'Initial Temp':<12} {'Step-Size':<15} {'ROC-AUC':<8}")
    print("-" * 100)
    
    # Group SA results by freeze layers for better analysis
    for freeze_layers in [1, 2, 3]:
        layer_sa_results = {name: result for name, result in sa_results.items() if f'_{freeze_layers}_layer' in name}
        if layer_sa_results:
            print(f"\n{freeze_layers} Trainable Layer(s):")
            for name, result in sorted(layer_sa_results.items(), key=lambda x: x[1]['roc_auc'], reverse=True):
                # Parse configuration name to extract parameters
                config = ro_configs[name]
                cooling = config.get('cooling_schedule', 'adaptive')
                initial_temp = config.get('initial_temp', 2.0)
                step_size = config.get('step_size_schedule', 'adaptive')
                
                print(f"  {name:<35} {freeze_layers:<12} {cooling:<12} {initial_temp:<12} {step_size:<15} {result['roc_auc']:.4f}")
    
    # Find overall best SA configuration
    best_sa_overall = max(sa_results.keys(), key=lambda k: sa_results[k]['roc_auc'])
    best_sa_config = ro_configs[best_sa_overall]
    
    print(f"\n🏆 BEST SA CONFIGURATION:")
    print(f"  Configuration: {best_sa_overall}")
    print(f"  ROC-AUC: {sa_results[best_sa_overall]['roc_auc']:.4f}")
    print(f"  Trainable Layers: {best_sa_config['freeze_layers']}")
    print(f"  Cooling Schedule: {best_sa_config.get('cooling_schedule', 'adaptive')}")
    print(f"  Initial Temperature: {best_sa_config.get('initial_temp', 2.0)}")
    print(f"  Final Temperature: {best_sa_config.get('final_temp', 0.001)}")
    print(f"  Step-Size Schedule: {best_sa_config.get('step_size_schedule', 'adaptive')}")
    print(f"  Training Time: {sa_results[best_sa_overall]['training_time']:.1f}s")
    
    # Find best cooling schedule overall
    cooling_performance = {}
    for name, result in sa_results.items():
        cooling = ro_configs[name].get('cooling_schedule', 'adaptive')
        if cooling not in cooling_performance:
            cooling_performance[cooling] = []
        cooling_performance[cooling].append(result['roc_auc'])
    
    print(f"\n📊 Cooling Schedule Performance:")
    for cooling, scores in cooling_performance.items():
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {cooling.capitalize():<12}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best initial temperature overall
    temp_performance = {}
    for name, result in sa_results.items():
        temp = ro_configs[name].get('initial_temp', 2.0)
        if temp not in temp_performance:
            temp_performance[temp] = []
        temp_performance[temp].append(result['roc_auc'])
    
    print(f"\n🌡️ Initial Temperature Performance:")
    for temp in sorted(temp_performance.keys()):
        scores = temp_performance[temp]
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {temp:<6}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best step-size schedule overall
    step_performance = {}
    for name, result in sa_results.items():
        step = ro_configs[name].get('step_size_schedule', 'adaptive')
        if step not in step_performance:
            step_performance[step] = []
        step_performance[step].append(result['roc_auc'])
    
    print(f"\n📏 Step-Size Schedule Performance:")
    for step, scores in step_performance.items():
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {step.capitalize():<15}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
else:
    print("No SA results found for analysis.")

# GA Parameter Sweep Analysis
print(f"\n" + "="*60)
print("GA PARAMETER SWEEP ANALYSIS")
print("="*60)

ga_results = {name: result for name, result in ro_results.items() if 'GA_' in name}

if ga_results:
    print(f"\nGA Configuration Performance Summary:")
    print(f"{'Configuration':<35} {'Freeze Layers':<12} {'Pop Size':<8} {'Selection':<10} {'Crossover':<10} {'Mutation':<10} {'Elite':<6} {'ROC-AUC':<8}")
    print("-" * 110)
    
    # Group GA results by freeze layers for better analysis
    for freeze_layers in [1, 2, 3]:
        layer_ga_results = {name: result for name, result in ga_results.items() if f'_{freeze_layers}_layer' in name}
        if layer_ga_results:
            print(f"\n{freeze_layers} Trainable Layer(s):")
            for name, result in sorted(layer_ga_results.items(), key=lambda x: x[1]['roc_auc'], reverse=True):
                # Parse configuration name to extract parameters
                config = ro_configs[name]
                pop_size = config.get('population_size', 20)
                selection = config.get('selection_strategy', 'tournament')
                crossover = config.get('crossover_strategy', 'uniform')
                mutation = config.get('mutation_strategy', 'uniform')
                elite = config.get('elite_size', 2)
                
                print(f"  {name:<35} {freeze_layers:<12} {pop_size:<8} {selection:<10} {crossover:<10} {mutation:<10} {elite:<6} {result['roc_auc']:.4f}")
    
    # Find overall best GA configuration
    best_ga_overall = max(ga_results.keys(), key=lambda k: ga_results[k]['roc_auc'])
    best_ga_config = ro_configs[best_ga_overall]
    
    print(f"\n🏆 BEST GA CONFIGURATION:")
    print(f"  Configuration: {best_ga_overall}")
    print(f"  ROC-AUC: {ga_results[best_ga_overall]['roc_auc']:.4f}")
    print(f"  Trainable Layers: {best_ga_config['freeze_layers']}")
    print(f"  Population Size: {best_ga_config.get('population_size', 20)}")
    print(f"  Selection Strategy: {best_ga_config.get('selection_strategy', 'tournament')}")
    print(f"  Crossover Rate: {best_ga_config.get('crossover_rate', 0.8)}")
    print(f"  Mutation Rate: {best_ga_config.get('mutation_rate', 0.1)}")
    print(f"  Elite Size: {best_ga_config.get('elite_size', 2)}")
    print(f"  Crossover Strategy: {best_ga_config.get('crossover_strategy', 'uniform')}")
    print(f"  Mutation Strategy: {best_ga_config.get('mutation_strategy', 'uniform')}")
    print(f"  Training Time: {ga_results[best_ga_overall]['training_time']:.1f}s")
    
    # Find best population size overall
    pop_performance = {}
    for name, result in ga_results.items():
        pop_size = ro_configs[name].get('population_size', 20)
        if pop_size not in pop_performance:
            pop_performance[pop_size] = []
        pop_performance[pop_size].append(result['roc_auc'])
    
    print(f"\n👥 Population Size Performance:")
    for pop_size in sorted(pop_performance.keys()):
        scores = pop_performance[pop_size]
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {pop_size:<6}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best selection strategy overall
    selection_performance = {}
    for name, result in ga_results.items():
        selection = ro_configs[name].get('selection_strategy', 'tournament')
        if selection not in selection_performance:
            selection_performance[selection] = []
        selection_performance[selection].append(result['roc_auc'])
    
    print(f"\n🎯 Selection Strategy Performance:")
    for selection, scores in selection_performance.items():
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {selection.capitalize():<12}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best crossover rate overall
    crossover_performance = {}
    for name, result in ga_results.items():
        crossover_rate = ro_configs[name].get('crossover_rate', 0.8)
        if crossover_rate not in crossover_performance:
            crossover_performance[crossover_rate] = []
        crossover_performance[crossover_rate].append(result['roc_auc'])
    
    print(f"\n🔄 Crossover Rate Performance:")
    for crossover_rate in sorted(crossover_performance.keys()):
        scores = crossover_performance[crossover_rate]
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {crossover_rate:<6}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best mutation rate overall
    mutation_performance = {}
    for name, result in ga_results.items():
        mutation_rate = ro_configs[name].get('mutation_rate', 0.1)
        if mutation_rate not in mutation_performance:
            mutation_performance[mutation_rate] = []
        mutation_performance[mutation_rate].append(result['roc_auc'])
    
    print(f"\n🧬 Mutation Rate Performance:")
    for mutation_rate in sorted(mutation_performance.keys()):
        scores = mutation_performance[mutation_rate]
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {mutation_rate:<6}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best elitism level overall
    elite_performance = {}
    for name, result in ga_results.items():
        elite_size = ro_configs[name].get('elite_size', 2)
        if elite_size not in elite_performance:
            elite_performance[elite_size] = []
        elite_performance[elite_size].append(result['roc_auc'])
    
    print(f"\n👑 Elitism Performance:")
    for elite_size in sorted(elite_performance.keys()):
        scores = elite_performance[elite_size]
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {elite_size:<6}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best crossover strategy overall
    crossover_strategy_performance = {}
    for name, result in ga_results.items():
        crossover_strategy = ro_configs[name].get('crossover_strategy', 'uniform')
        if crossover_strategy not in crossover_strategy_performance:
            crossover_strategy_performance[crossover_strategy] = []
        crossover_strategy_performance[crossover_strategy].append(result['roc_auc'])
    
    print(f"\n🔀 Crossover Strategy Performance:")
    for crossover_strategy, scores in crossover_strategy_performance.items():
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {crossover_strategy.capitalize():<15}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
    
    # Find best mutation strategy overall
    mutation_strategy_performance = {}
    for name, result in ga_results.items():
        mutation_strategy = ro_configs[name].get('mutation_strategy', 'uniform')
        if mutation_strategy not in mutation_strategy_performance:
            mutation_strategy_performance[mutation_strategy] = []
        mutation_strategy_performance[mutation_strategy].append(result['roc_auc'])
    
    print(f"\n⚡ Mutation Strategy Performance:")
    for mutation_strategy, scores in mutation_strategy_performance.items():
        avg_score = np.mean(scores)
        max_score = np.max(scores)
        print(f"  {mutation_strategy.capitalize():<15}: Avg ROC-AUC: {avg_score:.4f}, Max ROC-AUC: {max_score:.4f}")
else:
    print("No GA results found for analysis.")
