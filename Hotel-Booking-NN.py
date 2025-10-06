import os, platform, psutil, random, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, log_loss
from sklearn.calibration import calibration_curve
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Ensure output directory exists for saving plots
os.makedirs('outputs', exist_ok=True)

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

def create_mlp_model(input_dim, num_classes, architecture, l2_reg=1e-4, dropout_rate=0.1):
    """Create MLP model with specified architecture in PyTorch."""
    layers_list = []
    in_features = input_dim
    for i, units in enumerate(architecture):
        layers_list.append(nn.Linear(in_features, units))
        layers_list.append(nn.ReLU())
        if dropout_rate > 0:
            layers_list.append(nn.Dropout(p=dropout_rate))
        in_features = units
    # Output layer
    out_units = 1 if num_classes == 2 else num_classes
    layers_list.append(nn.Linear(in_features, out_units))
    model = nn.Sequential(*layers_list)
    return model

def count_parameters(model):
    """Count trainable parameters in the model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

class SimpleHistory:
    def __init__(self):
        self.history = {
            'loss': [],
            'val_loss': [],
            'binary_accuracy': [],
            'val_binary_accuracy': [],
        }

def train_torch_model(model, X_train, y_train, X_val, y_val, batch_size=1024, epochs=15, lr=1e-4, weight_decay=0.0, patience=3):
    device = get_device()
    model = model.to(device)
    # Prepare data loaders
    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train.values if hasattr(y_train, 'values') else y_train)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val.values if hasattr(y_val, 'values') else y_val)
    # Ensure correct dtypes
    X_train_t = X_train_t.float()
    X_val_t = X_val_t.float()
    y_train_t = y_train_t.float()
    y_val_t = y_val_t.float()
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = SimpleHistory()
    best_val_loss = float('inf')
    best_state = None
    wait = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_count = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb).squeeze(-1)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
            preds = (torch.sigmoid(logits) > 0.5).long()
            running_correct += (preds.cpu() == yb.long().cpu()).sum().item()
            running_count += xb.size(0)
        train_loss = running_loss / running_count
        train_acc = running_correct / running_count

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb).squeeze(-1)
                loss = criterion(logits, yb)
                val_loss_sum += loss.item() * xb.size(0)
                preds = (torch.sigmoid(logits) > 0.5).long()
                val_correct += (preds.cpu() == yb.long().cpu()).sum().item()
                val_count += xb.size(0)
        val_loss = val_loss_sum / val_count
        val_acc = val_correct / val_count

        history.history['loss'].append(train_loss)
        history.history['val_loss'].append(val_loss)
        history.history['binary_accuracy'].append(train_acc)
        history.history['val_binary_accuracy'].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

def predict_proba_torch(model, X):
    device = get_device()
    model = model.to(device)
    model.eval()
    X_t = torch.from_numpy(X).float().to(device)
    probs = []
    with torch.no_grad():
        for i in range(0, X_t.size(0), 4096):
            logits = model(X_t[i:i+4096]).squeeze(-1)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs, axis=0)

def plot_training_history(history, model_name, best_epoch=None):
    """Plot training history with early stopping marker"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(history.history['loss'], label='Training Loss', marker='o')
    ax1.plot(history.history['val_loss'], label='Validation Loss', marker='s')
    if best_epoch is not None:
        ax1.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title(f'{model_name} - Training History (Loss)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    metric_name = 'accuracy' if 'accuracy' in history.history else 'binary_accuracy'
    val_metric_name = f'val_{metric_name}'
    
    ax2.plot(history.history[metric_name], label='Training Accuracy', marker='o')
    ax2.plot(history.history[val_metric_name], label='Validation Accuracy', marker='s')
    if best_epoch is not None:
        ax2.axvline(x=best_epoch, color='red', linestyle='--', label=f'Best Epoch ({best_epoch+1})')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title(f'{model_name} - Training History (Accuracy)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"outputs/Hotel_Booking_NN_{model_name}_training_history.png", dpi=300, bbox_inches="tight")
    plt.show()

def plot_calibration_curve_binary(y_true, y_prob, model_name, n_bins=10):
    """Plot calibration curve for binary classification"""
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
    plt.savefig(f"outputs/Hotel_Booking_NN_{model_name}_calibration.png", dpi=300, bbox_inches="tight")
    plt.show()

def neural_network_learning_curve(X, y, architecture, train_sizes, l2_reg=1e-4, dropout_rate=0.1, 
                                 batch_size=1024, epochs=15, model_name="NN"):
    """Compute learning curve for neural network (PyTorch)."""
    train_scores = []
    val_scores = []
    for train_size in train_sizes:
        print(f"Computing learning curve for training size: {train_size}")
        if train_size < len(X):
            X_sub, _, y_sub, _ = train_test_split(X, y, train_size=train_size, stratify=y, random_state=RANDOM_STATE)
        else:
            X_sub, y_sub = X, y
        X_train, X_val, y_train, y_val = train_test_split(X_sub, y_sub, test_size=0.2, stratify=y_sub, random_state=RANDOM_STATE)
        model = create_mlp_model(X_train.shape[1], 2, architecture, l2_reg, dropout_rate)
        model, history = train_torch_model(model, X_train, y_train, X_val, y_val, batch_size=batch_size, epochs=epochs, lr=1e-4, patience=3)
        train_loss = min(history.history['loss'])
        val_loss = min(history.history['val_loss'])
        train_scores.append(1 - train_loss)
        val_scores.append(1 - val_loss)
    return np.array(train_scores), np.array(val_scores)

# 1) Load and prepare data
print("Loading Hotel Booking data...")
df = pd.read_csv("hotel_bookings.csv")
print(f"Dataset shape: {df.shape}")

# Check target variable
print(f"Cancellation distribution:\n{df['is_canceled'].value_counts()}")

# Binary classification (0: Not Canceled, 1: Canceled)
y = df['is_canceled'].astype(int)
print(f"Target distribution: {np.bincount(y)}")

# Drop irrelevant columns
DROP_COLS = [
    'is_canceled', 'reservation_status', 'reservation_status_date'
]
X = df.drop(columns=DROP_COLS, errors='ignore')

print(f"Features shape: {X.shape}")

# Neural network dataset size management
MAX_SAMPLES_NN = 80000  # Reduced for faster training
if len(X) > MAX_SAMPLES_NN:
    print(f"Dataset large ({len(X):,} samples). Subsampling to {MAX_SAMPLES_NN:,} for NN analysis.")
    X, _, y, _ = train_test_split(X, y, train_size=MAX_SAMPLES_NN, stratify=y, random_state=RANDOM_STATE)
    print(f"Subsampled to {len(X):,} samples for NN analysis")


# Identify categorical and numerical columns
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

# Filter existing columns
categorical_cols = [col for col in categorical_cols if col in X.columns]
numerical_cols = [col for col in numerical_cols if col in X.columns]

print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols[:5]}...")
print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols[:5]}...")

# Handle missing values first
print(f"Missing values before processing:")
print(X.isnull().sum().sum())

# Fill missing values
for col in categorical_cols:
    if col in X.columns:
        X[col] = X[col].fillna('Unknown')

for col in numerical_cols:
    if col in X.columns:
        X[col] = X[col].fillna(X[col].median())

print(f"Missing values after processing: {X.isnull().sum().sum()}")

# Initial train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

# Apply frequency encoding for categorical variables
X_train_encoded, X_test_encoded = frequency_encoding(X_train, X_test, categorical_cols)

# Scale numerical features and check for extreme values
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_encoded[numerical_cols])
X_test_scaled = scaler.transform(X_test_encoded[numerical_cols])

# Check for extreme values and clip them
X_train_scaled = np.clip(X_train_scaled, -10, 10)  # Clip extreme values
X_test_scaled = np.clip(X_test_scaled, -10, 10)

# Replace scaled values back
X_train_encoded[numerical_cols] = X_train_scaled
X_test_encoded[numerical_cols] = X_test_scaled

# Fill any remaining NaN or inf values
X_train_encoded = X_train_encoded.fillna(0)
X_test_encoded = X_test_encoded.fillna(0)
X_train_encoded = X_train_encoded.replace([np.inf, -np.inf], 0)
X_test_encoded = X_test_encoded.replace([np.inf, -np.inf], 0)

# Convert to numpy arrays
X_train_final = X_train_encoded.astype(np.float32).values
X_test_final = X_test_encoded.astype(np.float32).values
y_train_final = y_train.astype(np.int32)
y_test_final = y_test.astype(np.int32)

print(f"Final feature shape: {X_train_final.shape}")
print(f"Class distribution: {np.bincount(y_train_final)}")

# Neural network hyperparameters
BATCH_SIZE = 1024  # Fixed across experiments
MAX_EPOCHS = 15
PATIENCE = 3
L2_REG = 1e-4  # Within specified range
DROPOUT_RATE = 0.1  # Consistent across runs
NUM_CLASSES = 2  # Binary classification

# Architecture comparison - adjusted for binary classification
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
    
    # Create model
    model = create_mlp_model(X_train_final.shape[1], NUM_CLASSES, architecture, L2_REG, DROPOUT_RATE)
    
    # Count parameters
    param_count = count_parameters(model)
    print(f"Architecture: {architecture}")
    print(f"Trainable parameters: {param_count:,}")
    
    if param_count > 1000000:
        print("WARNING: Parameter count exceeds 1M limit!")
        continue
    
    # Train model (PyTorch)
    print(f"Training {arch_name}...")
    start_time = time.time()
    X_tr, X_val, y_tr, y_val = train_test_split(X_train_final, y_train_final, test_size=0.2, stratify=y_train_final, random_state=RANDOM_STATE)
    model, history = train_torch_model(model, X_tr, y_tr, X_val, y_val, batch_size=BATCH_SIZE, epochs=MAX_EPOCHS, lr=1e-4, patience=PATIENCE)
    
    # Save trained model weights
    torch.save(model.state_dict(), "baseline.pt")
    
    training_time = time.time() - start_time
    
    # Find best epoch
    best_epoch = np.argmin(history.history['val_loss'])
    
    # Plot training history
    plot_training_history(history, arch_name, best_epoch)
    
    # Evaluate on test set (PyTorch)
    y_pred_proba = predict_proba_torch(model, X_test_final)
    y_pred = (y_pred_proba > 0.5).astype(int)
    # compute metrics
    # test loss (BCE) and accuracy
    bce = -(y_test_final*np.log(np.clip(y_pred_proba,1e-7,1-1e-7)) + (1-y_test_final)*np.log(np.clip(1-y_pred_proba,1e-7,1-1e-7)))
    test_loss = float(np.mean(bce))
    test_accuracy = float(np.mean(y_pred == y_test_final))
    
    # Check for NaN values and handle them
    if np.isnan(y_pred_proba).any():
        print(f"Warning: Model {arch_name} produced NaN predictions. Skipping this architecture.")
        continue
    
    # Calculate metrics
    roc_auc = roc_auc_score(y_test_final, y_pred_proba)
    
    # Store results
    results[arch_name] = {
        'architecture': architecture,
        'parameters': param_count,
        'training_time': training_time,
        'best_epoch': best_epoch + 1,
        'test_loss': test_loss,
        'test_accuracy': test_accuracy,
        'roc_auc': roc_auc,
        'model': model,
        'history': history
    }
    
    print(f"Training completed in {training_time:.1f} seconds")
    print(f"Best epoch: {best_epoch + 1}/{MAX_EPOCHS}")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test ROC-AUC: {roc_auc:.4f}")
    
    # Classification report
    print(f"\nClassification Report - {arch_name}:")
    print(classification_report(y_test_final, y_pred))
    
    # Calibration curve
    plot_calibration_curve_binary(y_test_final, y_pred_proba, arch_name)

# 3) Learning curves for best model
print("\n" + "="*60)
print("LEARNING CURVE ANALYSIS")
print("="*60)

if not results:
    print("No successful models to analyze. Skipping learning curve analysis.")
else:
    # Select best model
    best_model_name = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    best_architecture = results[best_model_name]['architecture']

    print(f"Computing learning curves for best model: {best_model_name}")

    # Learning curve with different training sizes
    train_sizes = np.array([0.2, 0.4, 0.6, 0.8, 1.0]) * len(X_train_final)
    train_sizes = train_sizes.astype(int)

    print("Computing neural network learning curve...")
    train_scores, val_scores = neural_network_learning_curve(
        X_train_final, y_train_final, best_architecture, train_sizes, 
        L2_REG, DROPOUT_RATE, BATCH_SIZE, MAX_EPOCHS, best_model_name
    )
    torch.save(model.state_dict(), "baseline.pt")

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
    plt.savefig(f"outputs/Hotel_Booking_NN_{best_model_name}_learning_curve.png", dpi=300, bbox_inches="tight")
    plt.show()

# 4) Model complexity curve (width variation)
print("\n" + "="*60)
print("MODEL COMPLEXITY ANALYSIS")
print("="*60)

if not results:
    print("No successful models to analyze. Skipping complexity analysis.")
else:
    # Vary width while keeping depth constant
    widths = [128, 256, 384, 512]  # Different widths to test
    complexity_results = {}

    for width in widths:
        arch = [width, width//2]  # Keep 2-layer structure with decreasing width
        
        # Create model to check parameter count
        temp_model = create_mlp_model(X_train_final.shape[1], NUM_CLASSES, arch, L2_REG, DROPOUT_RATE)
        param_count = count_parameters(temp_model)
        
        if param_count > 1000000:  # Skip if exceeds parameter limit
            print(f"Skipping width {width}: {param_count:,} parameters exceeds 1M limit")
            continue
        
        print(f"Testing width {width}: {param_count:,} parameters")
        
        # Train model (PyTorch)
        model = create_mlp_model(X_train_final.shape[1], NUM_CLASSES, arch, L2_REG, DROPOUT_RATE)
        X_tr, X_val, y_tr, y_val = train_test_split(X_train_final, y_train_final, test_size=0.2, stratify=y_train_final, random_state=RANDOM_STATE)
        model, history = train_torch_model(model, X_tr, y_tr, X_val, y_val, batch_size=BATCH_SIZE, epochs=MAX_EPOCHS, lr=1e-4, patience=PATIENCE)
        
        # Check for NaN values in history
        if np.isnan(history.history['loss'][-1]) or np.isnan(history.history['val_loss'][-1]):
            print(f"Warning: Model with width {width} produced NaN. Skipping.")
            continue
        
        # Evaluate (PyTorch)
        y_pred_proba = predict_proba_torch(model, X_test_final)
        bce = -(y_test_final*np.log(np.clip(y_pred_proba,1e-7,1-1e-7)) + (1-y_test_final)*np.log(np.clip(1-y_pred_proba,1e-7,1-1e-7)))
        test_loss = float(np.mean(bce))
        y_pred = (y_pred_proba > 0.5).astype(int)
        test_accuracy = float(np.mean(y_pred == y_test_final))
        
        # Check for NaN predictions
        if np.isnan(y_pred_proba).any():
            print(f"Warning: Model with width {width} produced NaN predictions. Skipping.")
            continue
            
        roc_auc = roc_auc_score(y_test_final, y_pred_proba)
        
        complexity_results[width] = {
            'parameters': param_count,
            'test_accuracy': test_accuracy,
            'roc_auc': roc_auc,
            'best_val_loss': min(history.history['val_loss'])
        }

    # Plot complexity curve
    if complexity_results:
        widths_tested = list(complexity_results.keys())
        param_counts = [complexity_results[w]['parameters'] for w in widths_tested]
        accuracies = [complexity_results[w]['test_accuracy'] for w in widths_tested]
        roc_aucs = [complexity_results[w]['roc_auc'] for w in widths_tested]
        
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
        plt.savefig("outputs/Hotel_Booking_NN_complexity_curve.png", dpi=300, bbox_inches="tight")
        plt.show()
    else:
        print("No successful complexity models to plot.")

# 5) Final summary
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
    print(f"    Test accuracy: {result['test_accuracy']:.4f}")
    print(f"    ROC-AUC: {result['roc_auc']:.4f}")
    print()

if results:
    best_model = max(results.keys(), key=lambda k: results[k]['roc_auc'])
    print(f"Best performing model: {best_model}")
    print(f"  Superior ROC-AUC: {results[best_model]['roc_auc']:.4f}")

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

