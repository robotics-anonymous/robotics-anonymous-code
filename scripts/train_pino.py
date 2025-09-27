#!/usr/bin/env python3
"""
Training script for PINO model
"""

import jax
import jax.numpy as jnp
import optax
import yaml
import argparse
import numpy as np
from pathlib import Path
import wandb
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent))

from pino.pino_model import create_pino_model, pino_loss_fn
from brax_envs.peg_in_slot import create_peg_in_slot_data


def train_pino(config_path: str):
    """Main training function"""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize wandb
    if config.get('use_wandb', False):
        wandb.init(
            project="gemini-pino",
            config=config,
            name=f"pino_training_{config['experiment_name']}"
        )
    
    # Create model
    model = create_pino_model(config['model'])
    
    # Initialize parameters
    key = jax.random.PRNGKey(config['seed'])
    dummy_state = jnp.ones((1, 32, 32, config['model']['state_dim']))
    dummy_action = jnp.ones((1, 32, 32, config['model']['action_dim']))
    
    params = model.init(key, dummy_state, dummy_action)
    
    # Setup optimizer
    optimizer = optax.adam(learning_rate=config['training']['learning_rate'])
    opt_state = optimizer.init(params)
    
    # Create training data
    print("Generating training data...")
    train_data = create_peg_in_slot_data(
        num_trajectories=config['data']['num_trajectories'],
        trajectory_length=config['data']['trajectory_length'],
        seed=config['seed']
    )
    
    # Training loop
    print("Starting training...")
    for epoch in tqdm(range(config['training']['num_epochs'])):
        
        epoch_loss = 0.0
        epoch_metrics = {}
        
        # Shuffle data
        key, subkey = jax.random.split(key)
        indices = jax.random.permutation(subkey, len(train_data['states']))
        
        # Mini-batch training
        batch_size = config['training']['batch_size']
        num_batches = len(train_data['states']) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            
            batch_indices = indices[start_idx:end_idx]
            
            # Get batch data
            batch_states = train_data['states'][batch_indices]
            batch_actions = train_data['actions'][batch_indices]
            batch_next_states = train_data['next_states'][batch_indices]
            
            # Reshape for PINO (add spatial dimensions)
            batch_states = batch_states[:, None, None, :]
            batch_actions = batch_actions[:, None, None, :]
            batch_next_states = batch_next_states[:, None, None, :]
            
            # Compute loss and gradients
            loss_fn = lambda p: pino_loss_fn(
                p, model, batch_states, batch_actions, batch_next_states, 
                config['training']['dt']
            )
            
            (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
            
            # Update parameters
            updates, opt_state = optimizer.update(grads, opt_state)
            params = optax.apply_updates(params, updates)
            
            epoch_loss += loss
            
            # Accumulate metrics
            for key, value in metrics.items():
                if key not in epoch_metrics:
                    epoch_metrics[key] = 0.0
                epoch_metrics[key] += value
        
        # Average metrics
        epoch_loss /= num_batches
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        # Logging
        print(f"Epoch {epoch}: Loss = {epoch_loss:.6f}")
        for key, value in epoch_metrics.items():
            print(f"  {key}: {value:.6f}")
        
        if config.get('use_wandb', False):
            wandb.log({
                'epoch': epoch,
                'loss': epoch_loss,
                **epoch_metrics
            })
        
        # Save checkpoint
        if (epoch + 1) % config['training']['save_every'] == 0:
            checkpoint_path = Path(config['training']['checkpoint_dir']) / f"pino_epoch_{epoch}.pkl"
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save using JAX serialization
            import pickle
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(params, f)
            
            print(f"Saved checkpoint to {checkpoint_path}")
    
    # Final save
    final_path = Path(config['training']['checkpoint_dir']) / "pino_final.pkl"
    with open(final_path, 'wb') as f:
        pickle.dump(params, f)
    
    print(f"Training complete! Final model saved to {final_path}")
    
    if config.get('use_wandb', False):
        wandb.finish()


def evaluate_pino(model_path: str, config_path: str):
    """Evaluate trained PINO model"""
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load model
    model = create_pino_model(config['model'])
    
    import pickle
    with open(model_path, 'rb') as f:
        params = pickle.load(f)
    
    # Create test data
    test_data = create_peg_in_slot_data(
        num_trajectories=100,
        trajectory_length=50,
        seed=42
    )
    
    # Evaluate
    predictions = []
    targets = []
    
    for i in range(len(test_data['states'])):
        state = test_data['states'][i:i+1, None, None, :]
        action = test_data['actions'][i:i+1, None, None, :]
        target = test_data['next_states'][i:i+1, None, None, :]
        
        pred, uncertainty, physics_loss = model.apply(params, state, action, config['training']['dt'])
        
        predictions.append(pred[0, 0, 0, :])
        targets.append(target[0, 0, 0, :])
    
    predictions = jnp.stack(predictions)
    targets = jnp.stack(targets)
    
    # Compute metrics
    mse = jnp.mean((predictions - targets) ** 2)
    rmse = jnp.sqrt(mse)
    mae = jnp.mean(jnp.abs(predictions - targets))
    
    print(f"Evaluation Results:")
    print(f"  MSE: {mse:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    print(f"  MAE: {mae:.6f}")
    
    return {
        'mse': float(mse),
        'rmse': float(rmse),
        'mae': float(mae)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PINO model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--eval", type=str, help="Path to model for evaluation")
    
    args = parser.parse_args()
    
    if args.eval:
        evaluate_pino(args.eval, args.config)
    else:
        train_pino(args.config)