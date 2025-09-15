@echo off
echo Starting Motion Capture with optimized fast-response settings...
python -m src.motion_capture --min-area 400 --min-pixels 800 --min-flow 0.6 --width 640 --height 480 --denoise median --preroll 3.0 --bg-alpha-still 0.08 --frame-stop-pixels 80 --frame-stop-consec 1 --noise-floor-pixels 50
pause