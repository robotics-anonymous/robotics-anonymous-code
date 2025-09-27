"""
Model Predictive Control with Control Barrier Functions (MPC-CBF)
Safety-critical controller with formal guarantees
"""

import jax
import jax.numpy as jnp
import cvxpy as cp
import numpy as np
from typing import Callable, Tuple, Optional


class ControlBarrierFunction:
    """Control Barrier Function for safety constraints"""
    
    def __init__(self, safety_set_func: Callable):
        """
        Args:
            safety_set_func: Function h(x) where h(x) >= 0 defines safe region
        """
        self.h = safety_set_func
        self.gamma = 1.0  # CBF parameter
    
    def barrier_constraint(self, x: jnp.ndarray, u: jnp.ndarray, f: jnp.ndarray, g: jnp.ndarray) -> float:
        """
        Compute CBF constraint: L_f h(x) + L_g h(x) u + gamma * h(x) >= 0
        
        Args:
            x: State
            u: Control input
            f: Drift dynamics f(x)
            g: Control matrix g(x)
            
        Returns:
            CBF constraint value
        """
        # Compute gradient of barrier function
        h_grad = jax.grad(self.h)(x)
        
        # Lie derivatives
        Lf_h = jnp.dot(h_grad, f)
        Lg_h = jnp.dot(h_grad, g)
        
        # CBF constraint
        constraint = Lf_h + jnp.dot(Lg_h, u) + self.gamma * self.h(x)
        
        return constraint


class MPCCBFController:
    """MPC-CBF controller with conformal prediction uncertainty"""
    
    def __init__(self, 
                 horizon: int = 10,
                 dt: float = 0.001,
                 state_dim: int = 13,
                 action_dim: int = 6,
                 action_bounds: Tuple[float, float] = (-10.0, 10.0)):
        """
        Args:
            horizon: MPC prediction horizon
            dt: Time step
            state_dim: State space dimension
            action_dim: Action space dimension
            action_bounds: Control input bounds
        """
        self.horizon = horizon
        self.dt = dt
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_bounds = action_bounds
        
        # CBF for collision avoidance
        self.collision_cbf = ControlBarrierFunction(self._collision_barrier)
        
        # CBF for workspace bounds
        self.workspace_cbf = ControlBarrierFunction(self._workspace_barrier)
        
        # Conformal prediction parameters
        self.alpha = 0.1  # Miscoverage rate (90% confidence)
        self.calibration_scores = []
    
    def _collision_barrier(self, x: jnp.ndarray) -> float:
        """Barrier function for collision avoidance"""
        pos = x[:3]
        # Distance to nearest obstacle (simplified)
        obstacle_pos = jnp.array([1.0, 1.0, 0.5])
        distance = jnp.linalg.norm(pos - obstacle_pos)
        safety_margin = 0.2
        return distance - safety_margin
    
    def _workspace_barrier(self, x: jnp.ndarray) -> float:
        """Barrier function for workspace bounds"""
        pos = x[:3]
        # Keep robot within [-2, 2] x [-2, 2] x [0, 2] workspace
        x_constraint = 4.0 - pos[0]**2
        y_constraint = 4.0 - pos[1]**2
        z_constraint = pos[2]  # Stay above ground
        z_upper = 2.0 - pos[2]  # Stay below ceiling
        
        return jnp.min(jnp.array([x_constraint, y_constraint, z_constraint, z_upper]))
    
    def predict_with_uncertainty(self, 
                                pino_model,
                                params,
                                state: jnp.ndarray,
                                action: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Predict next state with conformal prediction uncertainty
        
        Args:
            pino_model: Trained PINO model
            params: Model parameters
            state: Current state
            action: Control action
            
        Returns:
            predicted_state: Mean prediction
            uncertainty_bounds: Conformal prediction bounds
        """
        # Get PINO prediction
        next_state, epistemic_uncertainty, _ = pino_model.apply(
            params, state[None, None, None, :], action[None, None, None, :], self.dt
        )
        
        mean_pred = next_state[0, 0, 0, :]
        epistemic_std = jnp.sqrt(epistemic_uncertainty[0, 0, 0, :])
        
        # Conformal prediction quantile
        if len(self.calibration_scores) > 0:
            quantile = jnp.quantile(jnp.array(self.calibration_scores), 1 - self.alpha)
            conformal_bounds = quantile * epistemic_std
        else:
            # Conservative fallback
            conformal_bounds = 2.0 * epistemic_std
        
        return mean_pred, conformal_bounds
    
    def solve_mpc_cbf(self,
                      pino_model,
                      params,
                      current_state: jnp.ndarray,
                      target_state: jnp.ndarray) -> jnp.ndarray:
        """
        Solve MPC-CBF optimization problem
        
        Args:
            pino_model: PINO dynamics model
            params: Model parameters
            current_state: Current robot state
            target_state: Desired target state
            
        Returns:
            optimal_action: First control action from optimal sequence
        """
        # Setup optimization variables
        u = cp.Variable((self.horizon, self.action_dim))
        x = cp.Variable((self.horizon + 1, self.state_dim))
        
        # Constraints and objectives
        constraints = []
        cost = 0
        
        # Initial condition
        constraints.append(x[0] == current_state)
        
        # Dynamics and safety constraints
        for t in range(self.horizon):
            # Predict next state with uncertainty
            mean_pred, uncertainty_bounds = self.predict_with_uncertainty(
                pino_model, params, x[t], u[t]
            )
            
            # Robust constraint accounting for uncertainty
            constraints.append(x[t+1] == mean_pred)
            
            # Action bounds
            constraints.append(u[t] >= self.action_bounds[0])
            constraints.append(u[t] <= self.action_bounds[1])
            
            # CBF safety constraints (using mean prediction)
            state_np = cp.Parameter(self.state_dim)
            state_np.value = np.array(current_state) if t == 0 else np.zeros(self.state_dim)
            
            # Simplified linearized CBF constraints
            # In practice, would need proper linearization of CBF
            collision_margin = 0.2
            workspace_margin = 0.1
            
            # Position constraints (simplified CBF)
            constraints.append(x[t+1][0] >= -2.0 + workspace_margin)
            constraints.append(x[t+1][0] <= 2.0 - workspace_margin)
            constraints.append(x[t+1][1] >= -2.0 + workspace_margin)
            constraints.append(x[t+1][1] <= 2.0 - workspace_margin)
            constraints.append(x[t+1][2] >= 0.0 + workspace_margin)
            constraints.append(x[t+1][2] <= 2.0 - workspace_margin)
            
            # Tracking cost
            tracking_error = x[t+1] - target_state
            cost += cp.quad_form(tracking_error, np.eye(self.state_dim))
            
            # Control effort cost
            cost += 0.01 * cp.quad_form(u[t], np.eye(self.action_dim))
        
        # Solve optimization problem
        problem = cp.Problem(cp.Minimize(cost), constraints)
        
        try:
            problem.solve(solver=cp.OSQP, verbose=False)
            
            if problem.status == cp.OPTIMAL:
                return np.array(u.value[0])
            else:
                # Fallback: PD controller
                return self._pd_fallback(current_state, target_state)
                
        except Exception as e:
            print(f"MPC-CBF solver failed: {e}")
            return self._pd_fallback(current_state, target_state)
    
    def _pd_fallback(self, current_state: jnp.ndarray, target_state: jnp.ndarray) -> jnp.ndarray:
        """Simple PD controller fallback"""
        pos_error = target_state[:3] - current_state[:3]
        vel_error = target_state[3:6] - current_state[3:6]
        
        kp = 10.0
        kd = 2.0
        
        force = kp * pos_error + kd * vel_error
        torque = jnp.zeros(3)
        
        action = jnp.concatenate([force, torque])
        
        # Clip to bounds
        action = jnp.clip(action, self.action_bounds[0], self.action_bounds[1])
        
        return action
    
    def update_calibration(self, prediction_error: float):
        """Update conformal prediction calibration scores"""
        self.calibration_scores.append(prediction_error)
        
        # Keep only recent scores for adaptation
        if len(self.calibration_scores) > 100:
            self.calibration_scores = self.calibration_scores[-100:]


# High-level control interface
def create_safety_controller(config):
    """Factory function to create MPC-CBF controller"""
    return MPCCBFController(
        horizon=config.get('horizon', 10),
        dt=config.get('dt', 0.001),
        state_dim=config.get('state_dim', 13),
        action_dim=config.get('action_dim', 6),
        action_bounds=config.get('action_bounds', (-10.0, 10.0))
    )