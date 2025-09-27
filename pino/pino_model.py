"""
Physics-Informed Neural Operator (PINO) for Robotics
Implements the PINO architecture for contact-rich dynamics prediction
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Sequence, Callable
import numpy as np


class FourierLayer(nn.Module):
    """Fourier Neural Operator layer for PINO"""
    
    hidden_size: int
    num_modes: int = 16
    
    def setup(self):
        self.weights = self.param('weights', 
                                 nn.initializers.normal(0.02), 
                                 (self.num_modes, self.num_modes, self.hidden_size, self.hidden_size))
    
    def __call__(self, x):
        # FFT transform
        x_ft = jnp.fft.rfft2(x, axes=(1, 2))
        
        # Multiply by learnable weights in Fourier space
        out_ft = jnp.zeros_like(x_ft)
        out_ft = out_ft.at[:, :self.num_modes, :self.num_modes].set(
            jnp.einsum('ijkl,abkl->abij', self.weights, x_ft[:, :self.num_modes, :self.num_modes])
        )
        
        # Inverse FFT
        x = jnp.fft.irfft2(out_ft, s=(x.shape[1], x.shape[2]), axes=(1, 2))
        return x


class PINOBlock(nn.Module):
    """Single PINO block with physics constraints"""
    
    hidden_size: int
    num_modes: int = 16
    
    def setup(self):
        self.fourier_layer = FourierLayer(self.hidden_size, self.num_modes)
        self.conv = nn.Conv(self.hidden_size, kernel_size=(1, 1))
        self.norm = nn.LayerNorm()
        
    def __call__(self, x):
        # Fourier convolution
        x1 = self.fourier_layer(x)
        
        # Local convolution
        x2 = self.conv(x)
        
        # Residual connection with normalization
        out = self.norm(x + x1 + x2)
        out = nn.gelu(out)
        
        return out


class RigidBodyConstraints(nn.Module):
    """Physics constraints for rigid body dynamics"""
    
    def __call__(self, state, forces):
        """Apply rigid body physics constraints"""
        # Extract position, velocity, orientation
        pos = state[..., :3]
        vel = state[..., 3:6]
        quat = state[..., 6:10]
        ang_vel = state[..., 10:13]
        
        # Conservation of momentum (simplified)
        momentum = vel * 1.0  # mass = 1.0 for simplicity
        
        # Quaternion normalization constraint
        quat_normalized = quat / jnp.linalg.norm(quat, axis=-1, keepdims=True)
        
        # Angular momentum conservation
        ang_momentum = ang_vel * 0.1  # inertia = 0.1 for simplicity
        
        # Reconstruct constrained state
        constrained_state = jnp.concatenate([
            pos, momentum, quat_normalized, ang_momentum
        ], axis=-1)
        
        return constrained_state


class ComplementarityConstraints(nn.Module):
    """Contact complementarity constraints for collision handling"""
    
    def __call__(self, state, contact_forces):
        """Apply complementarity constraints for contact"""
        # Contact detection (simplified)
        pos = state[..., :3]
        height = pos[..., 2:3]  # z-coordinate
        
        # Ground contact constraint
        penetration = jnp.maximum(0.0, -height)  # penetration depth
        normal_force = contact_forces[..., 2:3]   # z-component of force
        
        # Complementarity: penetration * normal_force = 0
        # and penetration >= 0, normal_force >= 0
        complementarity_loss = penetration * normal_force
        
        # Enforce non-penetration
        corrected_pos = pos.at[..., 2:3].set(jnp.maximum(height, 0.0))
        corrected_state = state.at[..., :3].set(corrected_pos)
        
        return corrected_state, complementarity_loss


class PINOModel(nn.Module):
    """Main PINO model for robotics applications"""
    
    hidden_size: int = 64
    num_layers: int = 4
    num_modes: int = 16
    state_dim: int = 13  # pos(3) + vel(3) + quat(4) + ang_vel(3)
    action_dim: int = 6   # forces and torques
    
    def setup(self):
        # Input projection
        self.input_proj = nn.Dense(self.hidden_size)
        
        # PINO layers
        self.pino_layers = [PINOBlock(self.hidden_size, self.num_modes) 
                           for _ in range(self.num_layers)]
        
        # Physics constraints
        self.rigid_body_constraints = RigidBodyConstraints()
        self.complementarity_constraints = ComplementarityConstraints()
        
        # Output projection
        self.output_proj = nn.Dense(self.state_dim)
        
        # Uncertainty quantification
        self.uncertainty_head = nn.Dense(self.state_dim)
    
    def __call__(self, state, action, dt=0.001, training=True):
        """
        Forward pass of PINO model
        
        Args:
            state: Current robot state [batch, grid_x, grid_y, state_dim]
            action: Control actions [batch, grid_x, grid_y, action_dim]
            dt: Time step
            training: Whether in training mode
            
        Returns:
            next_state: Predicted next state
            uncertainty: Epistemic uncertainty estimate
            physics_loss: Physics constraint violation loss
        """
        # Concatenate state and action
        x = jnp.concatenate([state, action], axis=-1)
        
        # Input projection
        x = self.input_proj(x)
        x = nn.gelu(x)
        
        # Apply PINO layers
        for layer in self.pino_layers:
            x = layer(x)
        
        # Predict state delta
        delta_state = self.output_proj(x)
        
        # Predict uncertainty
        uncertainty = nn.softplus(self.uncertainty_head(x))
        
        # Apply physics constraints
        current_state = state.reshape(-1, self.state_dim)
        predicted_state = (current_state + delta_state.reshape(-1, self.state_dim) * dt)
        
        # Rigid body constraints
        constrained_state = self.rigid_body_constraints(predicted_state, action.reshape(-1, self.action_dim))
        
        # Contact constraints
        final_state, complementarity_loss = self.complementarity_constraints(
            constrained_state, action.reshape(-1, self.action_dim)
        )
        
        # Reshape back to grid
        next_state = final_state.reshape(state.shape)
        
        # Physics loss
        physics_loss = jnp.mean(complementarity_loss)
        
        return next_state, uncertainty, physics_loss


def create_pino_model(config):
    """Factory function to create PINO model"""
    return PINOModel(
        hidden_size=config.get('hidden_size', 64),
        num_layers=config.get('num_layers', 4),
        num_modes=config.get('num_modes', 16),
        state_dim=config.get('state_dim', 13),
        action_dim=config.get('action_dim', 6)
    )


# Training utilities
def pino_loss_fn(params, model, state, action, target_state, dt):
    """Loss function for PINO training"""
    predicted_state, uncertainty, physics_loss = model.apply(params, state, action, dt)
    
    # Prediction loss
    pred_loss = jnp.mean((predicted_state - target_state) ** 2)
    
    # Uncertainty loss (negative log-likelihood)
    uncertainty_loss = jnp.mean(0.5 * jnp.log(uncertainty) + 
                               0.5 * (predicted_state - target_state) ** 2 / uncertainty)
    
    # Total loss
    total_loss = pred_loss + 0.1 * uncertainty_loss + 0.01 * physics_loss
    
    return total_loss, {
        'pred_loss': pred_loss,
        'uncertainty_loss': uncertainty_loss,
        'physics_loss': physics_loss
    }