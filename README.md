# Gemini Robotics-ER 1.5 × Physics-Informed Neural Operators

This repository contains the implementation code for the paper "Gemini Robotics-ER 1.5 × Physics-Informed Neural Operators: Toward Robots that Think in Language and React in Physics at Low Latency".

## Overview

A hierarchical architecture that couples the Gemini Robotics-ER 1.5 large-multimodal model with Physics-Informed Neural Operators (PINO) to build robots that think in language and react in physics at low latency.

## Repository Structure

```
├── pino/                    # Physics-Informed Neural Operator implementation
├── mpc_cbf/                # Model Predictive Control with Control Barrier Functions
├── brax_envs/              # Brax simulation environments
├── gemini_interface/       # Gemini Robotics-ER 1.5 API interface
├── data/                   # Training and evaluation datasets
├── configs/                # Configuration files
└── scripts/                # Training and evaluation scripts
```

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Training PINO Model

```bash
python scripts/train_pino.py --config configs/pino_config.yaml
```

### Running Simulation

```bash
python scripts/run_simulation.py --task peg_in_slot --model_path checkpoints/pino_model.pt
```

## Key Components

- **PINO World Model**: Physics-informed neural operator for contact-rich dynamics
- **MPC-CBF Controller**: Safety-critical control with formal guarantees
- **Gemini Interface**: High-level task planning via language models
- **Brax Environments**: Fast differentiable physics simulation

## Citation

```bibtex
@inproceedings{anonymousauthors2025gemini,
  title={Gemini Robotics-ER 1.5 × Physics-Informed Neural Operators: Toward Robots that Think in Language and React in Physics at Low Latency},
  author={Anonymous Author(s)},
  booktitle={IEEE International Conference on Robotics and Automation},
  year={2025}
}
```