# Neural Network Training with Randomized Optimization - Modular Version

## 📁 Project Structure

```
CS-7641/
├── neural_network_utils.py       # Data preprocessing & model creation utilities
├── randomized_optimizers.py      # RO, RHC, SA algorithms
├── training_utils.py              # Training, validation, prediction functions
├── visualization_utils.py         # Plotting and visualization functions
├── example_usage.py               # Example script showing how to use modules
├── Hotel-Booking-NN.py           # Original comprehensive script
├── hotel_bookings.csv            # Dataset
├── outputs/                      # Generated plots and results
└── README_MODULES.md             # This file
```

## 🎯 Purpose

This modular structure makes it easy to:
- **Reuse code** across different datasets
- **Test individual components** separately
- **Maintain and debug** more efficiently
- **Extend functionality** without modifying core code
- **Share specific modules** with others

## 📦 Module Descriptions

### 1. `neural_network_utils.py`
**Purpose:** Data preprocessing and model creation utilities

**Key Functions:**
- `frequency_encoding()` - Encode categorical variables by frequency
- `target_encoding_cv()` - Target encoding with smoothing
- `create_mlp_torch()` - Create PyTorch MLP models
- `freeze_mlp_layers()` - Freeze layers for randomized optimization
- `count_parameters_torch()` - Count trainable parameters

**Example:**
```python
from neural_network_utils import create_mlp_torch, frequency_encoding

# Create a model
model = create_mlp_torch(input_dim=50, architecture=[128, 64, 32], 
                         dropout_rate=0.1, freeze_layers=2)

# Encode categorical features
X_train_enc, X_test_enc = frequency_encoding(X_train, X_test, categorical_cols)
```

### 2. `randomized_optimizers.py`
**Purpose:** Randomized optimization algorithms for neural network training

**Algorithms Included:**
- `randomized_optimization_training()` - Basic randomized optimization
- `randomized_hill_climbing()` - Hill climbing with restarts
- `simulated_annealing()` - SA with multiple cooling schedules

**Example:**
```python
from randomized_optimizers import simulated_annealing

# Train with simulated annealing
history = simulated_annealing(
    model, train_loader, val_loader, device,
    num_iterations=1000, initial_temp=1.0, final_temp=0.01,
    cooling_schedule='exponential', max_restarts=3
)
```

### 3. `training_utils.py`
**Purpose:** Standard training, validation, and evaluation functions

**Key Functions:**
- `train_validate()` - Train with backpropagation and early stopping
- `predict_proba_torch()` - Get probability predictions
- `evaluate_model()` - Comprehensive model evaluation
- `create_data_loaders()` - Create PyTorch data loaders

**Example:**
```python
from training_utils import train_validate, evaluate_model
import torch.nn as nn
import torch.optim as optim

# Train with backpropagation
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()
model, history = train_validate(model, optimizer, loss_fn, 
                                train_loader, val_loader, 
                                epochs=15, patience=3, device=DEVICE)

# Evaluate
results = evaluate_model(model, X_test, y_test, DEVICE)
```

### 4. `visualization_utils.py`
**Purpose:** Plotting and visualization functions

**Key Functions:**
- `plot_training_history()` - Plot loss and accuracy curves
- `plot_calibration_curve_binary()` - Calibration curve for binary classification
- `plot_learning_curve()` - Performance vs training size
- `plot_complexity_curve()` - Model size vs performance
- `plot_comparison_bar()` - Compare multiple models
- `plot_confusion_matrix()` - Confusion matrix heatmap

**Example:**
```python
from visualization_utils import plot_training_history, plot_calibration_curve_binary

# Plot training history
plot_training_history(history, "My Model", 
                     save_path="outputs/training_history.png")

# Plot calibration curve
plot_calibration_curve_binary(y_test, y_pred_proba, "My Model",
                             save_path="outputs/calibration.png")
```

## 🚀 Quick Start

### Option 1: Use the Example Script

The `example_usage.py` file demonstrates how to use all modules together:

```bash
python3 example_usage.py
```

This will:
1. Load and prepare the hotel bookings dataset
2. Train models with backpropagation and simulated annealing
3. Compare results and generate plots

### Option 2: Use Modules in Your Own Script

```python
import numpy as np
import torch
from sklearn.model_selection import train_test_split

# Import modules
from neural_network_utils import create_mlp_torch, frequency_encoding
from training_utils import train_validate, create_data_loaders, evaluate_model
from randomized_optimizers import simulated_annealing
from visualization_utils import plot_training_history

# Setup
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Load your data (pandas DataFrame)
# df = pd.read_csv('your_dataset.csv')
# X, y = prepare_your_data(df)

# 2. Preprocess
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
# ... apply encoding, scaling, etc.

# 3. Create model
model = create_mlp_torch(input_dim=X_train.shape[1], 
                        architecture=[128, 64], 
                        num_classes=2)
model = model.to(DEVICE)

# 4. Create data loaders
train_loader, val_loader = create_data_loaders(
    X_train, y_train, X_val, y_val, batch_size=1024
)

# 5. Train (choose your method)

# Option A: Backpropagation
import torch.optim as optim
import torch.nn as nn
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()
model, history = train_validate(model, optimizer, loss_fn, 
                                train_loader, val_loader, 
                                epochs=15, patience=3, device=DEVICE)

# Option B: Simulated Annealing
history = simulated_annealing(model, train_loader, val_loader, DEVICE,
                              num_iterations=500, cooling_schedule='exponential')

# 6. Evaluate
results = evaluate_model(model, X_test, y_test, DEVICE)

# 7. Visualize
plot_training_history(history, "My Model")
```

## 📊 Using with Different Datasets

The modular structure makes it easy to apply to any binary classification dataset:

```python
def apply_to_new_dataset(csv_path, target_column, categorical_cols, numerical_cols):
    """Template for applying to a new dataset."""
    
    # 1. Load data
    df = pd.read_csv(csv_path)
    y = df[target_column]
    X = df.drop(columns=[target_column])
    
    # 2. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    # 3. Encode categorical features
    from neural_network_utils import frequency_encoding
    X_train, X_test = frequency_encoding(X_train, X_test, categorical_cols)
    
    # 4. Scale numerical features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    # 5. Create model and train
    from neural_network_utils import create_mlp_torch
    model = create_mlp_torch(input_dim=X_train.shape[1], 
                            architecture=[256, 128, 64])
    
    # ... continue with training as shown above
    
    return model, results
```

### Example Datasets You Can Try:

1. **Credit Card Fraud Detection**
   - https://www.kaggle.com/mlg-ulb/creditcardfraud
   
2. **Telecom Churn Prediction**
   - https://www.kaggle.com/blastchar/telco-customer-churn
   
3. **Bank Marketing**
   - https://archive.ics.uci.edu/ml/datasets/bank+marketing

4. **Titanic Survival**
   - https://www.kaggle.com/c/titanic

## 🔧 Customization

### Adding a New Optimizer

To add a new randomized optimization algorithm:

1. Add your function to `randomized_optimizers.py`:

```python
def my_custom_optimizer(model, train_loader, val_loader, device, **kwargs):
    """Your custom optimizer implementation."""
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    
    # Your optimization logic here
    
    return history
```

2. Use it in your code:

```python
from randomized_optimizers import my_custom_optimizer
history = my_custom_optimizer(model, train_loader, val_loader, DEVICE)
```

### Adding New Visualization

To add a new plotting function to `visualization_utils.py`:

```python
def plot_my_custom_viz(data, save_path=None):
    """Your custom visualization."""
    plt.figure(figsize=(10, 6))
    # Your plotting code here
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
```

## 🎓 Best Practices

1. **Always set random seeds** for reproducibility:
   ```python
   import random, numpy as np, torch
   RANDOM_STATE = 42
   random.seed(RANDOM_STATE)
   np.random.seed(RANDOM_STATE)
   torch.manual_seed(RANDOM_STATE)
   ```

2. **Use GPU when available**:
   ```python
   DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   model = model.to(DEVICE)
   ```

3. **Save your best models**:
   ```python
   torch.save(model.state_dict(), 'outputs/best_model.pt')
   ```

4. **Create visualizations** to understand model behavior:
   ```python
   plot_training_history(history, "Model Name", save_path="outputs/plot.png")
   ```

5. **Use early stopping** to prevent overfitting:
   ```python
   model, history = train_validate(..., patience=3)
   ```

## 📝 Notes

- The original `Hotel-Booking-NN.py` file remains unchanged and fully functional
- All modules are independent and can be used separately
- The `example_usage.py` demonstrates best practices
- Check the `outputs/` folder for generated plots
- All functions include docstrings for easy reference

## 🐛 Troubleshooting

**Issue:** "RuntimeError: all elements of input should be between 0 and 1"
- **Solution:** Use `BCEWithLogitsLoss` instead of `BCELoss` (already fixed in modules)

**Issue:** NaN values during training
- **Solution:** 
  - Reduce learning rate
  - Clip gradients
  - Check for extreme values in data
  - Use smaller noise_scale in randomized optimizers

**Issue:** Out of memory
- **Solution:** 
  - Reduce batch_size
  - Reduce model size
  - Use CPU instead of GPU for large models
  - Subsample your dataset

## 📚 Further Reading

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Simulated Annealing](https://en.wikipedia.org/wiki/Simulated_annealing)
- [Randomized Optimization for ML](https://www.cc.gatech.edu/~isbell/tutorials/mimic-tutorial.pdf)

## 🤝 Contributing

Feel free to extend these modules with:
- Additional optimization algorithms (Genetic Algorithm, MIMIC, etc.)
- More preprocessing functions
- Additional visualization types
- Performance monitoring utilities
- Hyperparameter tuning helpers

---

**Happy Training! 🚀**

