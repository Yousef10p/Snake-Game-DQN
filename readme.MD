# Snake AI — Deep Q-Learning

A Snake game where an AI agent learns to play using Deep Q-Learning (DQN) with PyTorch and Pygame.

## What It Does

- Trains a neural network to play Snake autonomously
- Uses epsilon-greedy exploration that decays over time
- Saves and resumes checkpoints so training is never lost
- Displays live score, episode count, and epsilon on screen during training

## Project Structure

```
├── game.py       # Snake game environment (Pygame)
├── agent.py      # DQN agent: state, memory, action, checkpointing
├── model.py      # Neural network (LinearQNet) + QTrainer
└── train.py      # Training loop + live matplotlib score plot
```

## Requirements

- Python 3.9+
- PyTorch
- Pygame
- Matplotlib
- NumPy

## Installation

```bash
pip install torch pygame matplotlib numpy ipython
```

## Running

```bash
python train.py
```

Training will start immediately. If a checkpoint exists in `./model/checkpoint.pth`, it will resume from where it left off.

## How It Works

The agent observes an 11-value state vector (danger ahead/left/right, current direction, food location) and outputs one of 3 actions: go straight, turn right, or turn left. It uses two training phases — short memory (single step) and long memory (random replay batch of 1000) — with a simple two-layer network: `11 → 256 → 3`.

Rewards are `+10` for eating food, `-10` for dying, and `-0.05` per step to discourage stalling.

## Stopping

Press `Ctrl+C` in the terminal to stop. The last best score checkpoint is saved automatically in `./model/`.

## ⚠️ Known Limitation — Plateau

The agent hits a hard plateau and now always actually wins the game. It consistently gets stuck just before completing the board — the snake becomes long enough that it starts trapping itself in loops it can't navigate out of. The 11-feature state vector doesn't give the agent enough spatial awareness to plan around its own body at that scale, so scores plateau and stop improving regardless of how long training continues.
se.