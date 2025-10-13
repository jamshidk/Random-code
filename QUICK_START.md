# Quick Start Guide

## ✅ What We Created

Your code has been refactored into **5 modular files** that you can reuse for any dataset:

1. **`neural_network_utils.py`** - Data preprocessing & model creation
2. **`randomized_optimizers.py`** - RO, RHC, SA, GA algorithms  
3. **`training_utils.py`** - Training, validation, evaluation
4. **`visualization_utils.py`** - All plotting functions
5. **`example_usage.py`** - Complete working example

## 🚀 Test It Now

Run the example to see it in action:

```bash
# Activate your virtual environment first
source .venv/bin/activate  # or: . .venv/bin/activate

# Run the example
python3 example_usage.py
```

This will:
- Load the hotel bookings dataset
- Train with backpropagation
- Train with simulated annealing  
- Compare results
- Generate plots in `outputs/` folder

### Test the Genetic Algorithm

To specifically test the genetic algorithm implementation:

```bash
python3 test_genetic_algorithm.py
```

This will:
- Create a synthetic dataset
- Test GA with tournament selection
- Compare different hyperparameter configurations
- Generate training plots and performance metrics

## 🎯 Use on Your Own Dataset

Here's a minimal example:

```python
# my_experiment.py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Import the modules
from neural_network_utils import create_mlp_torch, frequency_encoding
from training_utils import train_validate, create_data_loaders, evaluate_model
from randomized_optimizers import simulated_annealing
from visualization_utils import plot_training_history
import torch.nn as nn
import torch.optim as optim

# Setup
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
np.random.seed(42)
torch.manual_seed(42)

# 1. Load YOUR data
df = pd.read_csv('YOUR_DATASET.csv')
y = df['YOUR_TARGET_COLUMN']
X = df.drop(columns=['YOUR_TARGET_COLUMN'])

# 2. Prepare data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

# Handle categorical columns (if any)
categorical_cols = ['cat_col1', 'cat_col2']  # Your categorical columns
if categorical_cols:
    X_train, X_test = frequency_encoding(X_train, X_test, categorical_cols)

# Scale numerical columns
numerical_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
if numerical_cols:
    scaler = StandardScaler()
    X_train[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test[numerical_cols] = scaler.transform(X_test[numerical_cols])

# Convert to numpy
X_train = X_train.values.astype(np.float32)
X_test = X_test.values.astype(np.float32)
y_train = y_train.values.astype(np.int32)
y_test = y_test.values.astype(np.int32)

# 3. Create model
model = create_mlp_torch(
    input_dim=X_train.shape[1],
    architecture=[128, 64, 32],  # Customize this
    dropout_rate=0.1,
    num_classes=2
)
model = model.to(DEVICE)

# 4. Split validation set and create loaders
from sklearn.model_selection import train_test_split as split
X_tr, X_val, y_tr, y_val = split(X_train, y_train, test_size=0.2, stratify=y_train)
train_loader, val_loader = create_data_loaders(X_tr, y_tr, X_val, y_val, batch_size=1024)

# 5. Train (Method A: Backpropagation)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.BCEWithLogitsLoss()
model, history = train_validate(
    model, optimizer, loss_fn, train_loader, val_loader,
    epochs=15, patience=3, device=DEVICE
)

# OR (Method B: Simulated Annealing)
# history = simulated_annealing(
#     model, train_loader, val_loader, DEVICE,
#     num_iterations=500, initial_temp=1.0, final_temp=0.01,
#     cooling_schedule='exponential'
# )

# OR (Method C: Genetic Algorithm)
# from randomized_optimizers import genetic_algorithm
# history = genetic_algorithm(
#     model, train_loader, val_loader, DEVICE,
#     num_generations=50, 
#     population_size=20,
#     mutation_rate=0.1, 
#     crossover_rate=0.7,
#     elitism_count=2,
#     tournament_size=3
# )

# 6. Evaluate
results = evaluate_model(model, X_test, y_test, DEVICE)

# 7. Visualize
plot_training_history(history, "My Model", save_path="outputs/my_model.png")

print(f"\nTest Accuracy: {results['accuracy']:.4f}")
print(f"Test ROC-AUC: {results['roc_auc']:.4f}")
```

## 📋 Key Benefits

✅ **Reusable** - Use the same code for any binary classification dataset  
✅ **Clean** - Each module has a single responsibility  
✅ **Testable** - Easy to debug individual components  
✅ **Extensible** - Add new optimizers or visualizations easily  
✅ **Well-documented** - Every function has docstrings

## 🔥 Next Steps

1. **Try the example**: Run `python3 example_usage.py`
2. **Read the docs**: Check `README_MODULES.md` for detailed documentation
3. **Test on new data**: Use the template above with your dataset
4. **Customize**: Add your own optimizers or visualizations

## 📂 Files Overview

| File | Purpose | Size |
|------|---------|------|
| `neural_network_utils.py` | Data preprocessing, model creation | ~160 lines |
| `randomized_optimizers.py` | RO, RHC, SA, GA algorithms | ~825 lines |
| `training_utils.py` | Training & evaluation | ~200 lines |
| `visualization_utils.py` | Plotting functions | ~250 lines |
| `example_usage.py` | Complete working example | ~320 lines |
| `test_genetic_algorithm.py` | GA testing & examples | ~300 lines |
| `Hotel-Booking-NN.py` | Original (still works!) | ~2100 lines |

## 💡 Tips

- Always activate your virtual environment: `source .venv/bin/activate`
- Check `outputs/` folder for generated plots
- Use `DEVICE = torch.device('cuda')` if you have a GPU
- Start with small models and scale up
- Use `freeze_layers` parameter for randomized optimization

## 🆘 Common Issues

**Q: Import errors?**  
A: Make sure all files are in the same directory and virtual environment is activated

**Q: Out of memory?**  
A: Reduce `batch_size` or model size in `architecture`

**Q: Training too slow?**  
A: Reduce `num_iterations` for randomized optimizers or `epochs` for backprop

**Q: Want to use multiclass?**  
A: Change `num_classes` parameter in `create_mlp_torch()` and adjust loss function

---

**You're all set! 🎉**

See `README_MODULES.md` for more details.

