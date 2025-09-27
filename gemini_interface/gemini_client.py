"""
Gemini Robotics-ER 1.5 Interface
High-level task planning via language models
"""

import json
import time
import google.generativeai as genai
from typing import Dict, List, Optional, Tuple
import asyncio


class GeminiRoboticsClient:
    """Client for Gemini Robotics-ER 1.5 API"""
    
    def __init__(self, api_key: str, model_name: str = "gemini-2.0-flash"):
        """
        Initialize Gemini client
        
        Args:
            api_key: Google AI Studio API key
            model_name: Gemini model to use
        """
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name)
        self.conversation_history = []
        
        # System prompt for robotics tasks
        self.system_prompt = """
        You are Gemini Robotics-ER 1.5, an expert robotics AI assistant.
        Your role is to interpret natural language commands and generate:
        1. JSON skill graphs describing task decomposition
        2. Edge-case simulation parameters for testing
        3. Prototype Python controllers for execution
        
        Always respond with valid JSON format and consider safety constraints.
        Focus on contact-rich manipulation tasks like peg-in-slot and press-fit assembly.
        """
    
    def generate_skill_graph(self, task_description: str) -> Dict:
        """
        Generate skill graph from natural language task description
        
        Args:
            task_description: Natural language description of the task
            
        Returns:
            skill_graph: JSON skill graph with hierarchical task structure
        """
        prompt = f"""
        {self.system_prompt}
        
        Task: {task_description}
        
        Generate a JSON skill graph that breaks down this task into executable skills.
        Include:
        - Skill hierarchy with dependencies
        - Pre/post conditions for each skill
        - Required sensory modalities
        - Safety constraints
        - Expected execution time
        
        Format as valid JSON with the following structure:
        {{
            "task_id": "unique_identifier",
            "skills": [
                {{
                    "skill_id": "skill_name",
                    "type": "manipulation|navigation|perception",
                    "dependencies": ["prerequisite_skills"],
                    "preconditions": ["state_requirements"],
                    "postconditions": ["expected_outcomes"],
                    "parameters": {{"key": "value"}},
                    "safety_constraints": ["constraint_descriptions"],
                    "estimated_duration": 2.5
                }}
            ],
            "execution_order": ["skill_sequence"]
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            
            # Extract JSON from response
            json_str = self._extract_json(response.text)
            skill_graph = json.loads(json_str)
            
            # Add to conversation history
            self.conversation_history.append({
                "type": "skill_graph",
                "input": task_description,
                "output": skill_graph,
                "timestamp": time.time()
            })
            
            return skill_graph
            
        except Exception as e:
            print(f"Error generating skill graph: {e}")
            return self._fallback_skill_graph(task_description)
    
    def generate_simulation_parameters(self, skill_graph: Dict) -> Dict:
        """
        Generate edge-case simulation parameters for testing
        
        Args:
            skill_graph: Task skill graph
            
        Returns:
            sim_params: Simulation parameters for edge-case testing
        """
        prompt = f"""
        {self.system_prompt}
        
        Skill Graph: {json.dumps(skill_graph, indent=2)}
        
        Generate edge-case simulation parameters to thoroughly test this skill graph.
        Include:
        - Object property variations (mass, friction, stiffness)
        - Environmental disturbances (forces, vibrations)
        - Sensor noise parameters
        - Initial condition variations
        - Failure mode scenarios
        
        Format as valid JSON:
        {{
            "object_variations": {{
                "mass_range": [0.1, 2.0],
                "friction_range": [0.1, 0.9],
                "stiffness_range": [100, 10000]
            }},
            "disturbances": {{
                "external_forces": [[-1, 1], [-1, 1], [-1, 1]],
                "vibration_frequency": [0, 50],
                "vibration_amplitude": [0, 0.01]
            }},
            "sensor_noise": {{
                "position_std": 0.001,
                "force_std": 0.1,
                "vision_blur": 0.5
            }},
            "initial_conditions": {{
                "position_offset": [[-0.05, 0.05], [-0.05, 0.05], [-0.01, 0.01]],
                "orientation_offset": [[-0.1, 0.1], [-0.1, 0.1], [-0.1, 0.1]]
            }},
            "failure_scenarios": [
                "object_slip",
                "sensor_failure",
                "actuator_saturation",
                "communication_delay"
            ]
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            json_str = self._extract_json(response.text)
            sim_params = json.loads(json_str)
            
            self.conversation_history.append({
                "type": "simulation_parameters",
                "input": skill_graph,
                "output": sim_params,
                "timestamp": time.time()
            })
            
            return sim_params
            
        except Exception as e:
            print(f"Error generating simulation parameters: {e}")
            return self._fallback_sim_params()
    
    def generate_controller_code(self, skill: Dict) -> str:
        """
        Generate Python controller code for a specific skill
        
        Args:
            skill: Individual skill from skill graph
            
        Returns:
            controller_code: Python code for skill execution
        """
        prompt = f"""
        {self.system_prompt}
        
        Skill: {json.dumps(skill, indent=2)}
        
        Generate Python controller code for this skill that:
        - Uses the PINO world model for prediction
        - Implements MPC-CBF for safety
        - Handles the specific manipulation task
        - Includes error handling and recovery
        
        Use this template structure:
        
        ```python
        class SkillController:
            def __init__(self, pino_model, mpc_cbf_controller):
                self.pino_model = pino_model
                self.controller = mpc_cbf_controller
                
            def execute(self, current_state, target_params):
                # Implementation here
                return action, success, error_msg
        ```
        """
        
        try:
            response = self.model.generate_content(prompt)
            
            # Extract Python code
            code = self._extract_code(response.text)
            
            self.conversation_history.append({
                "type": "controller_code",
                "input": skill,
                "output": code,
                "timestamp": time.time()
            })
            
            return code
            
        except Exception as e:
            print(f"Error generating controller code: {e}")
            return self._fallback_controller_code(skill)
    
    def _extract_json(self, text: str) -> str:
        """Extract JSON from response text"""
        # Find JSON blocks
        start_markers = ['{', '```json']
        end_markers = ['}', '```']
        
        for start_marker in start_markers:
            start_idx = text.find(start_marker)
            if start_idx != -1:
                if start_marker == '```json':
                    start_idx = text.find('{', start_idx)
                
                # Find matching closing brace
                brace_count = 0
                for i, char in enumerate(text[start_idx:]):
                    if char == '{':
                        brace_count += 1
                    elif char == '}':
                        brace_count -= 1
                        if brace_count == 0:
                            return text[start_idx:start_idx + i + 1]
        
        raise ValueError("No valid JSON found in response")
    
    def _extract_code(self, text: str) -> str:
        """Extract Python code from response text"""
        # Look for code blocks
        code_start = text.find('```python')
        if code_start != -1:
            code_start = text.find('\n', code_start) + 1
            code_end = text.find('```', code_start)
            if code_end != -1:
                return text[code_start:code_end].strip()
        
        # Fallback: look for class definition
        class_start = text.find('class ')
        if class_start != -1:
            return text[class_start:].strip()
        
        raise ValueError("No valid Python code found in response")
    
    def _fallback_skill_graph(self, task_description: str) -> Dict:
        """Fallback skill graph for basic manipulation"""
        return {
            "task_id": "fallback_task",
            "skills": [
                {
                    "skill_id": "approach",
                    "type": "manipulation",
                    "dependencies": [],
                    "preconditions": ["object_visible"],
                    "postconditions": ["near_object"],
                    "parameters": {"approach_distance": 0.1},
                    "safety_constraints": ["collision_avoidance"],
                    "estimated_duration": 2.0
                },
                {
                    "skill_id": "grasp",
                    "type": "manipulation", 
                    "dependencies": ["approach"],
                    "preconditions": ["near_object"],
                    "postconditions": ["object_grasped"],
                    "parameters": {"grasp_force": 5.0},
                    "safety_constraints": ["force_limits"],
                    "estimated_duration": 1.0
                }
            ],
            "execution_order": ["approach", "grasp"]
        }
    
    def _fallback_sim_params(self) -> Dict:
        """Fallback simulation parameters"""
        return {
            "object_variations": {
                "mass_range": [0.1, 1.0],
                "friction_range": [0.2, 0.8]
            },
            "disturbances": {
                "external_forces": [[-0.5, 0.5], [-0.5, 0.5], [-0.5, 0.5]]
            },
            "sensor_noise": {
                "position_std": 0.001
            }
        }
    
    def _fallback_controller_code(self, skill: Dict) -> str:
        """Fallback controller implementation"""
        return f"""
class {skill['skill_id'].title()}Controller:
    def __init__(self, pino_model, mpc_cbf_controller):
        self.pino_model = pino_model
        self.controller = mpc_cbf_controller
        
    def execute(self, current_state, target_params):
        try:
            # Simple PD control fallback
            target_pos = target_params.get('target_position', [0, 0, 0])
            current_pos = current_state[:3]
            
            error = target_pos - current_pos
            action = 10.0 * error  # Proportional control
            
            return action, True, None
            
        except Exception as e:
            return None, False, str(e)
"""


# Utility functions
def load_cached_responses(cache_file: str) -> List[Dict]:
    """Load cached Gemini responses for reproducibility"""
    try:
        with open(cache_file, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def save_cached_responses(responses: List[Dict], cache_file: str):
    """Save Gemini responses for reproducibility"""
    with open(cache_file, 'w') as f:
        json.dump(responses, f, indent=2)