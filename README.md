# Deep Q-Network (DQN) - Atari Breakout

A PyTorch implementation of the Deep Q-Network algorithm for playing Atari Breakout, based on the paper ["Playing Atari with Deep Reinforcement Learning"](https://arxiv.org/abs/1312.5602) by Mnih et al.

## Overview

This project implements a DQN agent that learns to play Atari Breakout using only visual input (raw pixels). The agent uses convolutional neural networks to approximate the Q-function and is trained using experience replay.

## Environment Setup

The project uses [Gymnasium](https://gymnasium.farama.org/) (formerly OpenAI Gym) with the [ALE (Arcade Learning Environment)](https://github.com/mgbellemare/Arcade-Learning-Environment) for the Breakout environment.

### Environment Wrappers

- **GrayscaleObservation**: Converts RGB to grayscale (3 channels → 1 channel)
- **ResizeObservation**: Resizes frames to 84×84 pixels
- **FrameStackObservation**: Stacks last 4 frames to capture ball motion
- **FireOnLifeLoss**: Auto-fires ball at start and after each life lost

## Architecture

The DQN network architecture consists of:

| Layer | Details |
|-------|---------|
| Conv1 | 16 filters, 8×8 kernel, stride 4, ReLU |
| Conv2 | 32 filters, 4×4 kernel, stride 2, ReLU |
| FC1 | 256 neurons, ReLU |
| Output | 4 neurons (one per action) |

Input shape: 4×84×84 (stacked grayscale frames)

## Algorithm

The implementation uses:
- **Q-learning** with neural network function approximation
- **Experience Replay** to break correlation between consecutive samples
- **ε-greedy policy** with linear decay from ε=1.0 to ε=0.1

## Dependencies

- Python 3.x
- PyTorch
- Gymnasium
- ALE (ale-py)
- NumPy