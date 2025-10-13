"""
Training and Evaluation Utilities
Functions for training, validation, and prediction with PyTorch models.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, classification_report


def train_validate(model, optimizer, loss_fn, train_loader, val_loader, epochs, patience, device):
    """
    Train and validate a PyTorch model with early stopping.
    
    Args:
        model: PyTorch model
        optimizer: PyTorch optimizer
        loss_fn: Loss function
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Maximum number of epochs
        patience: Early stopping patience
        device: Device to train on
    
    Returns:
        Tuple of (model, history)
    """
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    best_val_loss = float('inf')
    best_state = None
    wait = 0
    
    for epoch in range(epochs):
        # Training phase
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
        train_acc = correct / total
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device).unsqueeze(1).float()
                out = model(xb)
                loss = loss_fn(out, yb)
                probs = torch.sigmoid(out)
                val_loss += loss.item() * xb.size(0)
                preds = (probs > 0.5).long()
                val_correct += (preds == yb.long()).sum().item()
                val_total += xb.size(0)
        val_loss /= val_total
        val_acc = val_correct / val_total
        
        # Store history
        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['binary_accuracy'].append(train_acc)
        history['val_binary_accuracy'].append(val_acc)
        
        # Print progress
        print(f"Epoch {epoch+1}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f} - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Restore best model
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, history


def predict_proba_torch(model, X_test, device, batch_size=1024):
    """
    Predict probabilities using PyTorch model.
    
    Args:
        model: Trained PyTorch model
        X_test: Test data (numpy array)
        device: Device to run on
        batch_size: Batch size for prediction
    
    Returns:
        Numpy array of predicted probabilities
    """
    model.eval()
    model = model.to(device)
    
    # Create data loader
    X_test_tensor = torch.from_numpy(X_test).float()
    test_dataset = TensorDataset(X_test_tensor)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    all_probs = []
    with torch.no_grad():
        for (xb,) in test_loader:
            xb = xb.to(device)
            out = model(xb)
            probs = torch.sigmoid(out).cpu().numpy().flatten()
            all_probs.extend(probs.tolist())
    
    return np.array(all_probs)


def evaluate_model(model, X_test, y_test, device, batch_size=1024, verbose=True):
    """
    Evaluate a PyTorch model on test data.
    
    Args:
        model: Trained PyTorch model
        X_test: Test features (numpy array)
        y_test: Test labels (numpy array)
        device: Device to run on
        batch_size: Batch size for evaluation
        verbose: if True, print the results
    
    Returns:
        Dictionary with evaluation metrics
    """
    
    
    # Get predictions
    y_pred_proba = predict_proba_torch(model, X_test, device, batch_size)
    y_pred = (y_pred_proba > 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    logloss = log_loss(y_test, y_pred_proba)
    
    results = {
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'log_loss': logloss,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }
    
    if verbose:
        print(f"\nTest Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"  Log Loss: {logloss:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
    

    
    return results


def create_data_loaders(X_train, y_train, X_val, y_val, batch_size=1024):
    """
    Create PyTorch data loaders from numpy arrays.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        batch_size: Batch size
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Convert to tensors
    X_train_t = torch.from_numpy(X_train).float()
    y_train_t = torch.from_numpy(y_train.values if hasattr(y_train, 'values') else y_train).float()
    X_val_t = torch.from_numpy(X_val).float()
    y_val_t = torch.from_numpy(y_val.values if hasattr(y_val, 'values') else y_val).float()
    
    # Create data loaders
    train_dataset = TensorDataset(X_train_t, y_train_t)
    val_dataset = TensorDataset(X_val_t, y_val_t)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

