"""
Neural Network Utility Functions
Data preprocessing, encoding, and helper functions for neural network experiments.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def target_encoding_cv(X_train, X_val, y_train, categorical_cols, smoothing=10):
    """
    Target encoding for categorical variables with smoothing.
    
    Args:
        X_train: Training features
        X_val: Validation features
        y_train: Training labels
        categorical_cols: List of categorical column names
        smoothing: Smoothing parameter
    
    Returns:
        Tuple of (X_train_encoded, X_val_encoded)
    """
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
    """
    Frequency encoding for categorical variables.
    
    Args:
        X_train: Training features
        X_val: Validation features
        categorical_cols: List of categorical column names
    
    Returns:
        Tuple of (X_train_encoded, X_val_encoded)
    """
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


def create_mlp_torch(input_dim, architecture, dropout_rate=0.1, l2_reg=1e-4, freeze_layers=None, num_classes=2):
    """
    Create MLP with optional layer freezing for Randomized Optimization.
    
    Args:
        input_dim: Input dimension
        architecture: List of hidden layer sizes
        dropout_rate: Dropout rate
        l2_reg: L2 regularization (not used directly, for reference)
        freeze_layers: Number of layers to keep trainable from the end (None = all trainable)
        num_classes: Number of output classes
    
    Returns:
        PyTorch Sequential model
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
    out_units = 1 if num_classes == 2 else num_classes
    layers.append(nn.Linear(in_dim, out_units))
    model = nn.Sequential(*layers)
    
    # Freeze layers if specified
    if freeze_layers is not None:
        freeze_mlp_layers(model, freeze_layers)
    
    return model


def freeze_mlp_layers(model, num_trainable_layers):
    """
    Freeze layers of an MLP model, keeping only the last N layers trainable.
    
    Args:
        model: PyTorch Sequential model
        num_trainable_layers: Number of layers to keep trainable from the end
    
    Returns:
        Number of trainable parameters
    """
    total_layers = len([m for m in model.modules() if isinstance(m, nn.Linear)])

    if num_trainable_layers >= total_layers:
        print(f"WARNING: Number of trainable layers ({num_trainable_layers}) is greater than or equal to total layers ({total_layers}).")
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    layers_to_freeze = total_layers - num_trainable_layers

    # Freeze layers from the beginning
    frozen_count = 0
    for i, module in enumerate(model):
        if isinstance(module, nn.Linear):
            if frozen_count < layers_to_freeze:
                # Freeze this layer
                for param in module.parameters():
                    param.requires_grad = False
                print(f"Frozen layer {frozen_count+1}: {module.in_features} -> {module.out_features}")
                frozen_count += 1
            else:
                # Keep this layer trainable
                for param in module.parameters():
                    param.requires_grad = True
                print(f"Trainable layer {frozen_count+1}: {module.in_features} -> {module.out_features}")
        
    # Count trainable parameters    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Frozen layers: {layers_to_freeze}, Trainable layers: {num_trainable_layers}")
    print(f"Trainable parameters: {trainable_params:,}, Total parameters: {total_params:,}")

    return trainable_params


def count_parameters_torch(model):
    """Count trainable parameters in a PyTorch model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

