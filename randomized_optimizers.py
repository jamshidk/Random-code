"""
Randomized Optimization Algorithms for Neural Network Training
Includes: Randomized Optimization, Randomized Hill Climbing, Simulated Annealing, Genetic Algorithm
"""

import numpy as np
import torch
import torch.nn as nn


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
    
    Returns:
        History dictionary with training metrics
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
    
    Returns:
        History dictionary with training metrics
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
        initial_temp: Initial temperature
        final_temp: Final temperature
        patience: Early stopping patience
        cooling_schedule: 'exponential', 'linear', 'logarithmic', 'quadratic', 'adaptive'
        step_size_schedule: 'linear', 'adaptive', 'parameter_aware'
        restart_strategy: 'adaptive', 'fixed_interval', 'none'
        max_restarts: Maximum number of restarts
    
    Returns:
        History dictionary with training metrics
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("No trainable parameters found!")
        return {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    
    print(f"SA Training with {len(trainable_params)} trainable parameter tensors")
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    print(f"Cooling schedule: {cooling_schedule}, Step-size schedule: {step_size_schedule}")
    print(f"Restart strategy: {restart_strategy}, Max restarts: {max_restarts}")
    
    # Global best tracking
    global_best_val_loss = float('inf')
    global_best_params = None
    
    # Initialize history
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    loss_fn = nn.BCEWithLogitsLoss()
    
    # Parameter-aware step sizes
    param_scales = []
    if step_size_schedule == 'parameter_aware':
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
                     num_generations=100, population_size=20, 
                     mutation_rate=0.1, mutation_scale=0.1,
                     crossover_rate=0.7, elitism_count=2,
                     tournament_size=3, patience=20):
    """
    Genetic Algorithm optimization for frozen neural networks.
    
    Evolves neural network parameters through selection, crossover, and mutation.
    
    Core GA Components:
        - Population: Multiple candidate solutions evolved over generations
        - Selection: Tournament selection to choose parents
        - Crossover: Uniform crossover to combine parent parameters
        - Mutation: Random perturbations with adaptive scaling
        - Elitism: Best individuals preserved across generations
    
    Args:
        model: PyTorch model with frozen layers
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device to run on
        num_generations: Number of generations to evolve
        population_size: Number of individuals in population (should be even)
        mutation_rate: Probability of mutating each parameter [0, 1]
        mutation_scale: Scale of mutation noise
        crossover_rate: Probability of performing crossover [0, 1]
        elitism_count: Number of best individuals to preserve unchanged
        tournament_size: Number of individuals competing in tournament selection
        patience: Early stopping patience (generations without improvement)
    
    Returns:
        History dictionary with training metrics
    """
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        print("No trainable parameters found!")
        return {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    
    print(f"GA Training with {len(trainable_params)} trainable parameter tensors")
    print(f"Total trainable parameters: {sum(p.numel() for p in trainable_params):,}")
    print(f"Population size: {population_size}, Generations: {num_generations}")
    print(f"Mutation rate: {mutation_rate}, Crossover rate: {crossover_rate}, Elitism: {elitism_count}")
    
    # Initialize history
    history = {'loss': [], 'val_loss': [], 'binary_accuracy': [], 'val_binary_accuracy': []}
    loss_fn = nn.BCEWithLogitsLoss()
    
    # Initialize population with random parameter values
    print("Initializing population...")
    population = []
    for i in range(population_size):
        individual = []
        for param in trainable_params:
            param_copy = torch.nn.init.normal_(torch.empty_like(param), 0, 0.1)
            individual.append(param_copy.clone())
        population.append(individual)
    
    # Track best solution globally
    best_val_loss = float('inf')
    best_individual = None
    wait = 0
    
    # Main genetic algorithm loop
    for generation in range(num_generations):
        # ===== EVALUATION =====
        # Evaluate fitness of entire population
        fitness_scores = []
        population_metrics = []
        
        for individual in population:
            # Load individual's parameters into model
            for param, ind_param in zip(trainable_params, individual):
                param.data = ind_param.data.clone()
            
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
            
            fitness_scores.append(val_loss)
            population_metrics.append((train_loss, train_acc, val_loss, val_acc))
        
        # Track best individual in this generation
        best_idx = np.argmin(fitness_scores)
        gen_best_loss = fitness_scores[best_idx]
        gen_best_metrics = population_metrics[best_idx]
        
        # Update global best
        if gen_best_loss < best_val_loss - 1e-8:
            best_val_loss = gen_best_loss
            best_individual = [p.clone() for p in population[best_idx]]
            wait = 0
        else:
            wait += 1
        
        # Store metrics from best individual
        history['loss'].append(gen_best_metrics[0])
        history['binary_accuracy'].append(gen_best_metrics[1])
        history['val_loss'].append(gen_best_metrics[2])
        history['val_binary_accuracy'].append(gen_best_metrics[3])
        
        # Logging
        avg_fitness = np.mean(fitness_scores)
        print(f"Gen {generation+1}/{num_generations} - "
              f"Best: loss={gen_best_metrics[0]:.4f}, acc={gen_best_metrics[1]:.4f}, "
              f"val_loss={gen_best_metrics[2]:.4f}, val_acc={gen_best_metrics[3]:.4f} - "
              f"Avg fitness: {avg_fitness:.4f} - wait: {wait}")
        
        # Early stopping
        if wait >= patience:
            print(f"Early stopping at generation {generation+1}")
            break
        
        # ===== EVOLUTION =====
        # Create next generation
        new_population = []
        
        # ELITISM: Preserve best individuals unchanged
        sorted_indices = np.argsort(fitness_scores)
        for i in range(elitism_count):
            elite_idx = sorted_indices[i]
            new_population.append([p.clone() for p in population[elite_idx]])
        
        # Generate offspring through selection, crossover, and mutation
        while len(new_population) < population_size:
            # SELECTION: Tournament selection
            # Select parent 1
            indices1 = np.random.choice(len(population), tournament_size, replace=False)
            tournament_fitness1 = [fitness_scores[i] for i in indices1]
            parent1_idx = indices1[np.argmin(tournament_fitness1)]
            parent1 = population[parent1_idx]
            
            # Select parent 2
            indices2 = np.random.choice(len(population), tournament_size, replace=False)
            tournament_fitness2 = [fitness_scores[i] for i in indices2]
            parent2_idx = indices2[np.argmin(tournament_fitness2)]
            parent2 = population[parent2_idx]
            
            # CROSSOVER: Uniform crossover
            child1 = []
            child2 = []
            
            if np.random.random() < crossover_rate:
                # Perform crossover
                for p1_param, p2_param in zip(parent1, parent2):
                    mask = torch.rand_like(p1_param) > 0.5
                    c1_param = torch.where(mask, p1_param, p2_param).clone()
                    c2_param = torch.where(mask, p2_param, p1_param).clone()
                    child1.append(c1_param)
                    child2.append(c2_param)
            else:
                # No crossover, clone parents
                child1 = [p.clone() for p in parent1]
                child2 = [p.clone() for p in parent2]
            
            # MUTATION: Apply random perturbations with adaptive scaling
            # Adaptive mutation: reduce scale over generations
            adaptive_scale = mutation_scale * (1.0 - 0.5 * generation / num_generations)
            
            for i in range(len(child1)):
                # Mutate child1
                mutation_mask = torch.rand_like(child1[i]) < mutation_rate
                noise = torch.randn_like(child1[i]) * adaptive_scale
                child1[i] = torch.where(mutation_mask, child1[i] + noise, child1[i])
                
                # Mutate child2
                mutation_mask = torch.rand_like(child2[i]) < mutation_rate
                noise = torch.randn_like(child2[i]) * adaptive_scale
                child2[i] = torch.where(mutation_mask, child2[i] + noise, child2[i])
            
            # Add offspring to new population
            new_population.append(child1)
            if len(new_population) < population_size:
                new_population.append(child2)
        
        population = new_population
    
    # Load best individual into model
    if best_individual is not None:
        for param, best_param in zip(trainable_params, best_individual):
            param.data = best_param.data.clone()
        print(f"Final best validation loss: {best_val_loss:.6f}")
    else:
        print("Warning: No best individual found!")
    
    return history

