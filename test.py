import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import warnings
warnings.filterwarnings('ignore')

def get_device():
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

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



# 0) Load baseline
model.load_state_dict(torch.load("baseline.pt", map_location="cpu"))
device = get_device(); model.to(device)

# 1) Build loaders (use your existing val split & batch size)
val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val).float(),
                                      torch.from_numpy(y_val).float()),
                        batch_size=4096, shuffle=False)

# 2) Choose tail modules (example for Deep_Narrow last 3)
tail_modules = [model[-4], model[-7], model[-10]]  # adjust indexes to your Sequential
theta0, shapes, refs = tail_params(model, tail_modules)
sigma0 = 0.05 * max(theta0.abs().median().item(), 1e-3)

# 3) Objective wrapper with regularization option
f = lambda th: objective(th, model, refs, shapes, val_loader, l2_lambda=1e-4, device=device)

# 4) Run each algorithm with same budget
budget = 5000
theta_rhc, f_rhc, tr_rhc = rhc(theta0, f, budget, sigma0, inc=1.05, dec=0.95, restart_patience=200, seed=42)
theta_sa,  f_sa,  tr_sa  = sa(theta0,  f, budget, sigma0, T0=1.0, alpha=0.99, step_cool=0.999, seed=42)
theta_ga,  f_ga,  tr_ga  = ga(theta0,  f, budget, pop=60, elite=2, pm=0.2, pc=0.7, sigma0=sigma0, seed=42)

# 5) Commit the best θ back to the model and evaluate on the test set if you want
set_theta(refs, shapes, torch.tensor(theta_rhc))
# ... compute test metrics (roc_auc_score, etc.) as in your script
