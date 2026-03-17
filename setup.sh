#!/bin/bash
# setup.sh - Environment Setup for Multimodal Presentation Evaluator

echo "Installing system dependencies..."
sudo apt-get update

# Install Python virtual environment package
sudo apt-get install -y python3-venv python3-pip

# Install ffmpeg for librosa, moviepy, and faster-whisper
sudo apt-get install -y ffmpeg

# Install dependencies for OpenCV
sudo apt-get install -y libgl1 libglib2.0-0

echo "Creating python virtual environment..."
python3 -m venv .venv

echo "Activating virtual environment and installing python packages..."
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "Setup Complete! To start working, activate the environment with:"
echo "source .venv/bin/activate"
