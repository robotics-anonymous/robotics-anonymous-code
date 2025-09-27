"""
Peg-in-Slot Brax Environment
Contact-rich manipulation task for PINO training
"""

import jax
import jax.numpy as jnp
import brax
from brax import envs
from brax.envs import env as brax_env
from brax.physics import bodies, joints
import numpy as np
from typing import Dict, Tuple, Any


class PegInSlotEnv(brax_env.Env):
    """Peg-in-slot insertion task environment"""
    
    def __init__(self, **kwargs):
        """Initialize peg-in-slot environment"""
        
        # Task parameters
        self.peg_radius = 0.01
        self.slot_width = 0.012  # Slightly larger than peg
        self.slot_depth = 0.05
        self.insertion_tolerance = 0.002
        
        # Simulation parameters
        self.dt = 0.001
        self.action_repeat = 1
        self.episode_length = 1000
        
        # Physics parameters
        self.contact_stiffness = 10000.0
        self.contact_damping = 100.0
        self.friction_coeff = 0.6
        
        super().__init__()
    
    def reset(self, rng: jnp.ndarray) -> brax_env.State:
        """Reset environment to initial state"""
        
        # Initialize peg position (slightly above slot)
        peg_pos = jnp.array([0.0, 0.0, 0.05])
        peg_vel = jnp.zeros(3)
        peg_quat = jnp.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion
        peg_ang_vel = jnp.zeros(3)
        
        # Slot is fixed at origin
        slot_pos = jnp.array([0.0, 0.0, 0.0])
        
        # Add small random perturbations
        rng, key1, key2, key3 = jax.random.split(rng, 4)
        
        # Position perturbation
        pos_noise = jax.random.normal(key1, (3,)) * 0.005
        peg_pos = peg_pos + pos_noise
        
        # Orientation perturbation
        angle_noise = jax.random.normal(key2, (3,)) * 0.1
        # Convert to quaternion (simplified)
        quat_noise = jnp.array([
            jnp.cos(jnp.linalg.norm(angle_noise) / 2),
            *jnp.sin(jnp.linalg.norm(angle_noise) / 2) * angle_noise / (jnp.linalg.norm(angle_noise) + 1e-8)
        ])
        peg_quat = self._quat_multiply(peg_quat, quat_noise)
        peg_quat = peg_quat / jnp.linalg.norm(peg_quat)
        
        # Initial velocity perturbation
        vel_noise = jax.random.normal(key3, (3,)) * 0.01
        peg_vel = peg_vel + vel_noise
        
        # Construct state
        state = jnp.concatenate([
            peg_pos, peg_vel, peg_quat, peg_ang_vel
        ])
        
        # Initialize info
        info = {
            'peg_position': peg_pos,
            'slot_position': slot_pos,
            'insertion_depth': 0.0,
            'contact_force': 0.0,
            'success': False
        }
        
        return brax_env.State(
            qp=state,
            info=info,
            reward=0.0,
            done=False,
            metrics={}
        )
    
    def step(self, state: brax_env.State, action: jnp.ndarray) -> brax_env.State:
        """Step environment forward one timestep"""
        
        # Extract current state
        current_state = state.qp
        peg_pos = current_state[:3]
        peg_vel = current_state[3:6]
        peg_quat = current_state[6:10]
        peg_ang_vel = current_state[10:13]
        
        # Apply action (forces and torques)
        force = action[:3]
        torque = action[3:6]
        
        # Clip actions to reasonable bounds
        force = jnp.clip(force, -10.0, 10.0)
        torque = jnp.clip(torque, -1.0, 1.0)
        
        # Physics simulation step
        next_state = self._integrate_dynamics(
            current_state, force, torque, self.dt
        )
        
        next_peg_pos = next_state[:3]
        next_peg_vel = next_state[3:6]
        
        # Compute contact forces
        contact_force = self._compute_contact_forces(next_peg_pos, next_peg_vel)
        
        # Apply contact forces
        contact_acceleration = contact_force / 1.0  # mass = 1.0
        next_peg_vel = next_peg_vel + contact_acceleration * self.dt
        next_state = next_state.at[3:6].set(next_peg_vel)
        
        # Compute reward
        reward = self._compute_reward(next_peg_pos, next_peg_vel, contact_force)
        
        # Check success condition
        insertion_depth = max(0.0, -next_peg_pos[2])  # Negative z is insertion
        success = insertion_depth > 0.04  # 80% of slot depth
        
        # Check termination conditions
        done = success or self._check_failure(next_peg_pos)
        
        # Update info
        info = {
            'peg_position': next_peg_pos,
            'slot_position': jnp.array([0.0, 0.0, 0.0]),
            'insertion_depth': insertion_depth,
            'contact_force': jnp.linalg.norm(contact_force),
            'success': success
        }
        
        return brax_env.State(
            qp=next_state,
            info=info,
            reward=reward,
            done=done,
            metrics={'success': float(success)}
        )
    
    def _integrate_dynamics(self, state: jnp.ndarray, force: jnp.ndarray, 
                           torque: jnp.ndarray, dt: float) -> jnp.ndarray:
        """Integrate rigid body dynamics"""
        
        pos = state[:3]
        vel = state[3:6]
        quat = state[6:10]
        ang_vel = state[10:13]
        
        # Mass and inertia (simplified)
        mass = 1.0
        inertia = 0.1 * jnp.eye(3)
        
        # Linear dynamics
        acceleration = force / mass
        new_vel = vel + acceleration * dt
        new_pos = pos + new_vel * dt
        
        # Angular dynamics
        ang_acceleration = torque / jnp.diag(inertia)
        new_ang_vel = ang_vel + ang_acceleration * dt
        
        # Integrate quaternion
        quat_derivative = 0.5 * self._quat_multiply(
            quat, jnp.concatenate([jnp.array([0.0]), ang_vel])
        )
        new_quat = quat + quat_derivative * dt
        new_quat = new_quat / jnp.linalg.norm(new_quat)
        
        return jnp.concatenate([new_pos, new_vel, new_quat, new_ang_vel])
    
    def _compute_contact_forces(self, peg_pos: jnp.ndarray, peg_vel: jnp.ndarray) -> jnp.ndarray:
        """Compute contact forces for peg-slot interaction"""
        
        # Check if peg is near slot
        distance_to_slot = jnp.linalg.norm(peg_pos[:2])  # Distance in x-y plane
        
        contact_force = jnp.zeros(3)
        
        # Side wall contact
        if distance_to_slot > self.slot_width / 2:
            # Normal force pointing toward slot center
            normal_direction = -peg_pos[:2] / (distance_to_slot + 1e-8)
            penetration = distance_to_slot - self.slot_width / 2
            
            # Spring-damper contact model
            spring_force = self.contact_stiffness * penetration
            damping_force = self.contact_damping * jnp.dot(peg_vel[:2], normal_direction)
            
            force_magnitude = spring_force + damping_force
            contact_force = contact_force.at[:2].set(force_magnitude * normal_direction)
        
        # Bottom contact
        if peg_pos[2] < -self.slot_depth:
            penetration = -self.slot_depth - peg_pos[2]
            spring_force = self.contact_stiffness * penetration
            damping_force = self.contact_damping * (-peg_vel[2])
            
            contact_force = contact_force.at[2].set(spring_force + damping_force)
        
        # Add friction
        if jnp.linalg.norm(contact_force) > 1e-6:
            # Coulomb friction (simplified)
            normal_force_mag = jnp.linalg.norm(contact_force)
            max_friction = self.friction_coeff * normal_force_mag
            
            # Tangential velocity
            if distance_to_slot > self.slot_width / 2:
                # Friction opposes tangential motion
                tangent_vel = peg_vel[:2] - jnp.dot(peg_vel[:2], contact_force[:2] / jnp.linalg.norm(contact_force[:2] + 1e-8)) * contact_force[:2] / jnp.linalg.norm(contact_force[:2] + 1e-8)
                friction_force = -jnp.minimum(max_friction, jnp.linalg.norm(tangent_vel)) * tangent_vel / (jnp.linalg.norm(tangent_vel) + 1e-8)
                contact_force = contact_force.at[:2].set(contact_force[:2] + friction_force)
        
        return contact_force
    
    def _compute_reward(self, peg_pos: jnp.ndarray, peg_vel: jnp.ndarray, 
                       contact_force: jnp.ndarray) -> float:
        """Compute reward for peg insertion task"""
        
        # Insertion depth reward
        insertion_depth = max(0.0, -peg_pos[2])
        depth_reward = 10.0 * insertion_depth / self.slot_depth
        
        # Alignment reward (peg should be centered in slot)
        lateral_distance = jnp.linalg.norm(peg_pos[:2])
        alignment_reward = 1.0 / (1.0 + 10.0 * lateral_distance)
        
        # Velocity penalty (prefer slow, controlled insertion)
        velocity_penalty = -0.1 * jnp.linalg.norm(peg_vel)
        
        # Contact force penalty (avoid excessive forces)
        force_penalty = -0.01 * jnp.linalg.norm(contact_force)
        
        # Success bonus
        success_bonus = 100.0 if insertion_depth > 0.04 else 0.0
        
        total_reward = depth_reward + alignment_reward + velocity_penalty + force_penalty + success_bonus
        
        return total_reward
    
    def _check_failure(self, peg_pos: jnp.ndarray) -> bool:
        """Check if task has failed"""
        
        # Peg fell too far below slot
        if peg_pos[2] < -0.1:
            return True
        
        # Peg moved too far from slot
        if jnp.linalg.norm(peg_pos[:2]) > 0.1:
            return True
        
        return False
    
    def _quat_multiply(self, q1: jnp.ndarray, q2: jnp.ndarray) -> jnp.ndarray:
        """Multiply two quaternions"""
        w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
        w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
        
        w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
        z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2
        
        return jnp.array([w, x, y, z])
    
    @property
    def observation_size(self) -> int:
        """Size of observation space"""
        return 13  # pos(3) + vel(3) + quat(4) + ang_vel(3)
    
    @property
    def action_size(self) -> int:
        """Size of action space"""
        return 6  # forces(3) + torques(3)


def create_peg_in_slot_data(num_trajectories: int = 100, 
                           trajectory_length: int = 100,
                           seed: int = 42) -> Dict[str, jnp.ndarray]:
    """
    Generate training data from peg-in-slot environment
    
    Args:
        num_trajectories: Number of trajectories to collect
        trajectory_length: Length of each trajectory
        seed: Random seed
        
    Returns:
        Dataset with states, actions, and next_states
    """
    
    env = PegInSlotEnv()
    
    states = []
    actions = []
    next_states = []
    
    rng = jax.random.PRNGKey(seed)
    
    for traj in range(num_trajectories):
        rng, reset_rng = jax.random.split(rng)
        state = env.reset(reset_rng)
        
        for step in range(trajectory_length):
            # Random action for data collection
            rng, action_rng = jax.random.split(rng)
            action = jax.random.normal(action_rng, (6,)) * 2.0
            
            # Store current state and action
            states.append(state.qp)
            actions.append(action)
            
            # Step environment
            next_state = env.step(state, action)
            next_states.append(next_state.qp)
            
            state = next_state
            
            if state.done:
                break
    
    return {
        'states': jnp.stack(states),
        'actions': jnp.stack(actions),
        'next_states': jnp.stack(next_states)
    }


# Register environment
try:
    envs.register_environment('peg_in_slot', PegInSlotEnv)
except:
    pass  # Already registered