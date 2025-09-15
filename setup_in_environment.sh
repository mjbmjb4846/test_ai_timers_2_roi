#!/bin/bash

echo "Motion Capture System - Advanced Setup Script"

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 not found! Please install Python 3.7 or higher."
    exit 1
fi

# Create a virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    if [ $? -ne 0 ]; then
        echo "Error creating virtual environment."
        exit 1
    fi
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "Installing required packages..."
pip install --upgrade pip
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "Error installing requirements."
    exit 1
fi

# Make scripts executable
chmod +x run_motion_capture.sh
chmod +x install_and_run.sh

echo ""
echo "Setup complete! You can now run the program using:"
echo "1. ./run_motion_capture.sh - For standard operation"
echo ""
echo "Starting motion capture with recommended settings..."
python -m src.motion_capture --min-area 400 --min-pixels 800 --min-flow 0.5 --width 640 --height 480 --denoise median --preroll 3.0 --bg-alpha-still 0.08 --frame-stop-consec 1