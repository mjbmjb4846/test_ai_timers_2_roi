# High-FPS Motion Timer Capture (Polygon Zones)

Advanced OpenCV motion timing tool with multi-zone polygon motion detection:
- Select a webcam (`c` cycles before arming)
- Draw multiple polygon zones (click vertices, right-click or Enter to finish)
- Zones show state colors always (even when disarmed):
	- Green: motion currently detected
	- Yellow: motion ended within grace window (<= 3s)
	- Red: inactive (>3s since last motion or never active)
- Zones are lightly shaded (alpha fill) with their state color for clearer visual feedback
- Arm system (`a`) to begin timing/recording when ANY zone activates
- Recording stops after all zones inactive for grace period (3s tail)
- Video saved with frozen elapsed time overlay at stop
 - Recording uses the measured capture FPS for real-time playback (no speed-up)
- Save zone configurations (`z`) and load with `--zones path/to/file.json` (auto-locked)
- Lock/unlock zone editing (`l`)
- Undo / Redo vertices while drawing (Ctrl+Z / Ctrl+Y)
- Delete zone under cursor (`x`)
- Advanced motion detection with optical flow to distinguish true motion from stationary objects

Aimed performance: 60–100 FPS (depends on camera & system). Uses full-frame background model + per-zone masking plus threaded writer.

## Requirements
```
pip install -r requirements.txt
```

## Run
```
python -m src.motion_capture
```

Run with custom motion sensitivity thresholds:
```
python -m src.motion_capture --min-area 800 --min-pixels 2500
```

Fine tune quick stop responsiveness (example):
```
python -m src.motion_capture --frame-stop-pixels 120 --frame-stop-consec 1
```
Lower `--frame-stop-pixels` = easier to treat tiny residual changes as still motion. Increase it to force motion classification only for larger per-frame pixel changes.
`--frame-stop-consec` (default 2) controls how many consecutive low-motion frames are required before declaring a zone inactive (and freezing the elapsed display if all zones quiet).

## Resolution and Performance

Control capture resolution for better FPS or reduced noise:
```
python -m src.motion_capture --width 800 --height 600
```

For maximum FPS on weaker hardware:
```
python -m src.motion_capture --width 640 --height 480 --fast-mode
```

## Advanced Motion Detection

The system features multiple methods to distinguish true motion from sensor noise and to detect when an object has actually stopped moving:

### Optical Flow Detection
Use motion vector analysis to track actual movement velocity (not just difference from background):
```
# Default - detects true movement vs. stationary objects
python -m src.motion_capture --min-flow 0.5

# Disable optical flow for weaker CPUs (may cause lingering green zones)
python -m src.motion_capture --disable-flow
```

### Noise Reduction
Multiple techniques to reduce camera noise:
```
# Median filter (good for salt & pepper noise)
python -m src.motion_capture --denoise median

# Fast bilateral filter (edge preserving smoothing)
python -m src.motion_capture --denoise fast

# Remove tiny speckles with morphological opening
python -m src.motion_capture --open-kernel 3

# Subtract constant noise floor from pixel counts
python -m src.motion_capture --noise-floor-pixels 40
```

### Adaptive Background Learning
Configure how quickly background adapts to changes:
```
# Fast absorption of stationary objects (try 0.03-0.07)
python -m src.motion_capture --bg-alpha-still 0.05

# Slow adaptation for moving objects (try 0.0005-0.002)
python -m src.motion_capture --bg-alpha-moving 0.001
```

## Recommended Configurations

### Stationary Object Detection (Immediate Stop Recognition)
For scenarios where you need immediate recognition when objects stop moving:
```
python -m src.motion_capture --min-area 400 --min-pixels 800 --denoise median --min-flow 0.4 --bg-alpha-still 0.05 --frame-stop-consec 1
```

### High FPS/Performance Mode
For maximum frame rate on lower-end hardware:
```
python -m src.motion_capture --width 640 --height 480 --fast-mode --denoise fast --min-flow 0.6 --frame-stop-pixels 100
```

### Low Noise/High Precision
For noisy camera environments:
```
python -m src.motion_capture --denoise median --open-kernel 3 --noise-floor-pixels 50 --min-flow 0.5 --min-area 500 --min-pixels 1000
```

## Controls
| Key / Action | Purpose |
|--------------|---------|
| Left Click | Add polygon vertex |
| Right Click or Enter | Finalize current polygon (need ≥3 vertices) |
| Ctrl+Z / Ctrl+Y | Undo / Redo vertex while drawing |
| x | Delete zone under cursor |
| a | Arm / Disarm recording (requires at least one zone) |
| c | Cycle cameras (only when disarmed & not drawing) |
| l | Lock / Unlock zone editing |
| z | Save zones to `zones/` folder |
| q / ESC | Quit |

Note: Prefer `q` or `ESC` to exit. Ctrl+C is also caught and cleaned up.

## Recording Behavior
1. While armed, up to 3 seconds of pre-motion footage is kept in a buffer
2. Armed + motion inside ROI above area threshold -> motion start
3. Start time captured; writing begins to `motion_videos/X-YYYs_YYYYMMDD_HHMMSS_mmm.mp4` (where X-YYY is the elapsed time in seconds-milliseconds)
4. Pre-roll buffer (if enabled) is written first, followed by realtime frames
5. Elapsed time overlay updates live
6. When motion drops below threshold: freeze elapsed timer (stop time) but keep recording 3 more seconds
7. After grace period ends with no resumed motion: finalize file, auto-disarm
8. Command history and configuration are logged to `logs/command_history.txt`

## Fine-Tuning
The following parameters can be adjusted via CLI:

### Basic Parameters
- `--min-area INT`: Minimum contour area to consider motion active
- `--min-pixels INT`: Minimum changed pixels (post-threshold & masked) needed for motion
- `--frame-stop-pixels INT`: Per-frame pixel threshold below which frames count toward inactivity
- `--frame-stop-consec INT`: Consecutive low-motion frames required to mark zone inactive

### Resolution
- `--width INT`: Capture width override
- `--height INT`: Capture height override

### Noise Handling
- `--denoise {none|median|fast}`: Denoising method to apply
- `--open-kernel INT`: Kernel size for morphological opening (speckle removal)
- `--noise-floor-pixels INT`: Constant pixel noise floor to subtract from counts

### Motion Detection
- `--min-flow FLOAT`: Minimum optical flow magnitude for true motion
- `--disable-flow`: Disable optical flow motion vector estimation
- `--fast-mode`: Enable aggressive optimizations (lower quality, higher FPS)
- `--preroll FLOAT`: Seconds of footage to keep before motion is detected (default: 3.0)
- `--disable-preroll`: Disable preroll buffer (starts recording only when motion detected)

### Zone Filtering
- `--bw-filter`: Apply black and white filter to zones by default
- `--filter-mode {none|bw|edge}`: Default filter mode for zones

### Background Adaptation
- `--bg-alpha-moving FLOAT`: Background learning rate during motion (lower = preserve moving objects)
- `--bg-alpha-still FLOAT`: Background learning rate with no motion (higher = absorb stationary objects faster)

### Global Constants
The following constants are defined in the source:
- `MOTION_STOP_GRACE_SECONDS`: Tail seconds after last zone motion
- `DIFF_THRESHOLD`: Pixel intensity threshold for motion
- `FILL_ALPHA`: Transparency of zone shading overlay (0..1)

## Troubleshooting

### Problem: Zones stay green after object stops moving
Solutions:
- Try optical flow: `--min-flow 0.5` (already enabled by default)
- Increase bg-alpha-still: `--bg-alpha-still 0.05`
- Add more denoise: `--denoise median --open-kernel 3`
- Add noise floor: `--noise-floor-pixels 40`

### Problem: Low FPS
Solutions:
- Lower resolution: `--width 800 --height 600`
- Enable fast mode: `--fast-mode`
- Use faster denoise: `--denoise fast` (or none)
- Disable flow if needed: `--disable-flow`

### Problem: False motion detected
Solutions:
- Increase thresholds: `--min-area 600 --min-pixels 1000`
- Increase flow threshold: `--min-flow 0.7`
- Add noise reduction: `--denoise median --noise-floor-pixels 40`

## Performance Tips
- Use a USB 3.0 port and capable camera for >60 FPS.
- Reduce resolution to 640x480 or 800x600 if FPS is low.
- Keep zones tightly around expected moving objects.
- Close other heavy apps; ensure power mode = High Performance (Windows).
- If frames drop, consider changing `FOURCC` (e.g., `XVID`) or lowering `DESIRED_FPS`.
- Use `--fast-mode` for aggressive performance optimization.

## Output
Videos stored in `motion_videos/` with elapsed time overlay (time freezes at stop, persists until video ends 3s later).

Zone configs stored in `zones/` folder when saved.

## Per-Zone Configuration

Each zone can have its own parameters that override the global settings. This allows for:

- Different motion sensitivity thresholds per zone
- Zone-specific filters (black & white, etc.)
- Custom background adaptation rates

When you save zones, all current settings are stored in the zone file. You can then edit this file to customize individual zone parameters. See `docs/zone_config_guide.md` for detailed instructions.

## Future Ideas
- Add GUI checkbox for auto re-arm
- Add CSV log of start/stop times & durations
- Add adaptive thresholding

---
Feel free to request enhancements.
