#!/usr/bin/env python3
"""
Run simulation with trained PINO model and MPC-CBF controller
"""

import jax
import jax.numpy as jnp
import pickle
import yaml
import argparse
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent))

from pino.pino_model import create_pino_model
from mpc_cbf.safety_controller import create_safety_controller
from brax_envs.peg_in_slot import PegInSlotEnv
from gemini_interface.gemini_client import GeminiRoboticsClient


def run_simulation(config_path: str, model_path: str, task_description: str = "Insert the peg into the slot carefully"):
    """Run complete simulation with Gemini + PINO + MPC-CBF"""
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load trained PINO model
    print("Loading PINO model...")
    pino_model = create_pino_model(config['model'])
    
    with open(model_path, 'rb') as f:
        pino_params = pickle.load(f)
    
    # Create MPC-CBF controller
    print("Initializing MPC-CBF controller...")
    mpc_cbf = create_safety_controller(config['controller'])
    
    # Initialize Gemini client (if API key available)
    gemini_client = None
    if config.get('gemini', {}).get('api_key'):
        print("Initializing Gemini Robotics-ER 1.5...")
        gemini_client = GeminiRoboticsClient(
            api_key=config['gemini']['api_key'],
            model_name=config['gemini']['model_name']
        )
    
    # Create environment
    print("Setting up simulation environment...")
    env = PegInSlotEnv()
    
    # Generate high-level plan with Gemini
    skill_graph = None
    if gemini_client:
        print(f"Generating skill graph for: '{task_description}'")
        skill_graph = gemini_client.generate_skill_graph(task_description)
        print(f"Generated {len(skill_graph['skills'])} skills")
        
        # Generate simulation parameters
        sim_params = gemini_client.generate_simulation_parameters(skill_graph)
        print("Generated edge-case simulation parameters")
    
    # Run simulation
    print("Starting simulation...")
    
    # Initialize
    rng = jax.random.PRNGKey(42)
    state = env.reset(rng)
    
    # Target: successful insertion
    target_state = jnp.array([
        0.0, 0.0, -0.04,  # Position (inserted)
        0.0, 0.0, 0.0,    # Velocity (zero)
        1.0, 0.0, 0.0, 0.0,  # Quaternion (upright)
        0.0, 0.0, 0.0     # Angular velocity (zero)
    ])
    
    # Simulation loop
    trajectory = []
    actions = []
    rewards = []
    times = []
    
    max_steps = 1000
    success = False
    
    for step in range(max_steps):
        current_time = step * config['training']['dt']
        
        # Get optimal action from MPC-CBF
        try:
            action = mpc_cbf.solve_mpc_cbf(
                pino_model, pino_params, state.qp, target_state
            )
        except Exception as e:
            print(f"MPC-CBF failed at step {step}: {e}")
            # Fallback to simple PD control
            pos_error = target_state[:3] - state.qp[:3]
            vel_error = target_state[3:6] - state.qp[3:6]
            action = 5.0 * pos_error + 1.0 * vel_error
            action = jnp.concatenate([action, jnp.zeros(3)])  # Add zero torques
            action = jnp.clip(action, -10.0, 10.0)
        
        # Store data
        trajectory.append(state.qp)
        actions.append(action)
        rewards.append(state.reward)
        times.append(current_time)
        
        # Step environment
        next_state = env.step(state, action)
        
        # Update conformal prediction calibration
        if step > 0:
            # Compute prediction error for calibration
            pred_state, _, _ = pino_model.apply(
                pino_params, 
                trajectory[-2][None, None, None, :], 
                actions[-2][None, None, None, :],
                config['training']['dt']
            )
            prediction_error = jnp.linalg.norm(pred_state[0, 0, 0, :] - state.qp)
            mpc_cbf.update_calibration(float(prediction_error))
        
        state = next_state
        
        # Check success
        if state.info['success']:
            success = True
            print(f"Task completed successfully at step {step}!")
            break
        
        # Check failure
        if state.done and not state.info['success']:
            print(f"Task failed at step {step}")
            break
        
        # Progress update
        if step % 100 == 0:
            insertion_depth = state.info['insertion_depth']
            contact_force = state.info['contact_force']
            print(f"Step {step}: depth={insertion_depth:.4f}, force={contact_force:.2f}")
    
    # Convert to numpy for analysis
    trajectory = np.array(trajectory)
    actions = np.array(actions)
    rewards = np.array(rewards)
    times = np.array(times)
    
    # Analysis and visualization
    print("\n=== Simulation Results ===")
    print(f"Success: {success}")
    print(f"Final insertion depth: {state.info['insertion_depth']:.4f} m")
    print(f"Total steps: {len(trajectory)}")
    print(f"Total reward: {np.sum(rewards):.2f}")
    print(f"Average contact force: {np.mean([state.info['contact_force'] for state in trajectory]):.2f} N")
    
    # Plot results
    plot_simulation_results(trajectory, actions, rewards, times, success)
    
    # Performance metrics
    metrics = {
        'success': success,
        'final_insertion_depth': float(state.info['insertion_depth']),
        'total_steps': len(trajectory),
        'total_reward': float(np.sum(rewards)),
        'execution_time': times[-1] if len(times) > 0 else 0.0,
        'max_contact_force': float(np.max([np.linalg.norm(a) for a in actions])),
        'path_smoothness': float(np.mean(np.diff(trajectory[:, :3], axis=0)**2)) if len(trajectory) > 1 else 0.0
    }
    
    print(f"\nPerformance Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    return metrics, trajectory, actions


def plot_simulation_results(trajectory, actions, rewards, times, success):
    """Plot simulation results"""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Peg-in-Slot Simulation Results (Success: {success})")
    
    # Position trajectory
    axes[0, 0].plot(times, trajectory[:, 0], label='X')
    axes[0, 0].plot(times, trajectory[:, 1], label='Y') 
    axes[0, 0].plot(times, trajectory[:, 2], label='Z')
    axes[0, 0].set_title('Position')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Position (m)')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Velocity trajectory
    axes[0, 1].plot(times, trajectory[:, 3], label='Vx')
    axes[0, 1].plot(times, trajectory[:, 4], label='Vy')
    axes[0, 1].plot(times, trajectory[:, 5], label='Vz')
    axes[0, 1].set_title('Velocity')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Velocity (m/s)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Control actions
    axes[0, 2].plot(times[:-1], actions[:, 0], label='Fx')
    axes[0, 2].plot(times[:-1], actions[:, 1], label='Fy')
    axes[0, 2].plot(times[:-1], actions[:, 2], label='Fz')
    axes[0, 2].set_title('Control Forces')
    axes[0, 2].set_xlabel('Time (s)')
    axes[0, 2].set_ylabel('Force (N)')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # Rewards
    axes[1, 0].plot(times, rewards)
    axes[1, 0].set_title('Reward')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Reward')
    axes[1, 0].grid(True)
    
    # 3D trajectory
    ax_3d = fig.add_subplot(2, 3, 5, projection='3d')
    ax_3d.plot(trajectory[:, 0], trajectory[:, 1], trajectory[:, 2])
    ax_3d.scatter(trajectory[0, 0], trajectory[0, 1], trajectory[0, 2], 
                  color='green', s=100, label='Start')
    ax_3d.scatter(trajectory[-1, 0], trajectory[-1, 1], trajectory[-1, 2], 
                  color='red', s=100, label='End')
    ax_3d.set_title('3D Trajectory')
    ax_3d.set_xlabel('X (m)')
    ax_3d.set_ylabel('Y (m)')
    ax_3d.set_zlabel('Z (m)')
    ax_3d.legend()
    
    # Insertion depth over time
    insertion_depths = np.maximum(0, -trajectory[:, 2])
    axes[1, 2].plot(times, insertion_depths)
    axes[1, 2].axhline(y=0.04, color='r', linestyle='--', label='Success threshold')
    axes[1, 2].set_title('Insertion Depth')
    axes[1, 2].set_xlabel('Time (s)')
    axes[1, 2].set_ylabel('Depth (m)')
    axes[1, 2].legend()
    axes[1, 2].grid(True)
    
    plt.tight_layout()
    plt.savefig('simulation_results.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PINO simulation")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--model", type=str, required=True, help="Path to trained PINO model")
    parser.add_argument("--task", type=str, default="Insert the peg into the slot carefully", 
                       help="Natural language task description")
    
    args = parser.parse_args()
    
    metrics, trajectory, actions = run_simulation(args.config, args.model, args.task)
    
    # Save results
    results = {
        'metrics': metrics,
        'trajectory': trajectory.tolist(),
        'actions': actions.tolist()
    }
    
    import json
    with open('simulation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\nResults saved to simulation_results.json and simulation_results.png")