#!/bin/bash

echo "Installing required Python packages..."
pip install -r requirements.txt

echo ""
echo "Installation complete. Starting Motion Capture..."
python -m src.motion_capture --min-area 400 --min-pixels 800 --min-flow 0.5 --width 640 --height 480 --denoise median --preroll 3.0