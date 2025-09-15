import cv2
import numpy as np
import time
import threading
import queue
import os
import json
import argparse
from datetime import datetime

"""High-FPS motion capture with polygon motion zones.

Enhancements:
 - Multiple polygon zones (draw by clicking vertices; right-click or ENTER to finalize)
 - Zone state colors (always active even when disarmed):
            Green = motion now
            Yellow = motion ended within grace window
            Red = inactive > grace window (or never active)
 - Undo / Redo vertex placement (Ctrl+Z / Ctrl+Y) while drawing a polygon
 - Delete a zone (hover inside and press 'x')
 - Save zone configuration (press 'z') to `zones/` as JSON
 - Load zone configuration via `--zones <file.json>` (auto-locks editing)
 - Lock/unlock all zone editing with 'l' (lock persists until restart; loaded configs start locked)
 - Arming ('a') still controls recording logic: any zone motion starts timing; all zones quiet for grace -> finalize

Controls (summary):
    Left Click: add vertex (when not locked and not armed drawing)
    Right Click or ENTER: finalize polygon
    Ctrl+Z / Ctrl+Y: undo / redo vertex while drawing
    x: delete zone under cursor
    a: arm/disarm recording logic
    c: cycle camera (when disarmed and not drawing)
    l: lock/unlock zone editing (loaded config starts locked)
    z: save current zones config
    q / ESC: quit

Performance Tips:
 - Keep zones small & targeted
 - Lower resolution for higher FPS
 - Minimize number of zones if CPU bound
"""

# Configuration
MAX_CAMERAS_TO_PROBE = 8
DESIRED_FPS = 90  # attempt
FRAME_WIDTH = 1280  # default (override with --width)
FRAME_HEIGHT = 720  # default (override with --height)
MIN_MOTION_AREA = 500  # default min contour area inside zone to count as motion
MOTION_MIN_PIXELS = 1200  # default min changed pixels (after threshold & mask) to count as motion
MOTION_STOP_GRACE_SECONDS = 3.0
PREROLL_SECONDS = 3.0  # seconds of footage to save before motion is detected
FRAME_QUEUE_MAX = 300  # safety bound
OUTPUT_DIR = 'motion_videos'
FOURCC = 'mp4v'  # or 'XVID'
BLUR_KERNEL = (5, 5)
DIFF_THRESHOLD = 25
DILATE_ITER = 2
FILL_ALPHA = 0.18  # transparency for zone fill
USE_FLOW_DETECTION = True  # Whether to use optical flow to help distinguish real motion from stationary differences

ZONE_SAVE_DIR = 'zones'
LOG_DIR = 'logs'

class CircularBuffer:
    """Fixed-size circular buffer to store recent frames"""
    def __init__(self, max_size=180):  # Default ~3s at 60fps
        self.buffer = []
        self.max_size = max_size
        self.index = 0
        self.full = False

    def push(self, item):
        if len(self.buffer) < self.max_size:
            self.buffer.append(item)
        else:
            self.buffer[self.index] = item
            self.full = True
        self.index = (self.index + 1) % self.max_size

    def get_all(self):
        """Return all items in correct temporal order"""
        if not self.full:
            return list(self.buffer)
        return self.buffer[self.index:] + self.buffer[:self.index]

    def clear(self):
        """Reset the buffer"""
        self.buffer = []
        self.index = 0
        self.full = False

    def size(self):
        """Return current number of items"""
        return len(self.buffer) if not self.full else self.max_size


class AsyncVideoWriter(threading.Thread):
    def __init__(self, path, fps, frame_size):
        super().__init__(daemon=True)
        self.queue = queue.Queue(maxsize=FRAME_QUEUE_MAX)
        self.stopped = threading.Event()
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*FOURCC), fps, frame_size)

    def run(self):
        while not self.stopped.is_set() or not self.queue.empty():
            try:
                frame = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            self.writer.write(frame)
            self.queue.task_done()
        self.writer.release()

    def push(self, frame):
        if not self.stopped.is_set():
            try:
                self.queue.put_nowait(frame)
            except queue.Full:
                # Drop frame to maintain realtime behavior
                pass
    
    def push_many(self, frames):
        """Push multiple frames to the queue"""
        if not self.stopped.is_set():
            for frame in frames:
                try:
                    self.queue.put_nowait(frame.copy())  # Copy to ensure frame isn't modified
                except queue.Full:
                    # If queue is full, skip remaining pre-roll frames
                    break

    def stop(self):
        self.stopped.set()


class Zone:
    """Represents a polygon zone for motion detection with customizable parameters."""
    def __init__(self, points, params=None):
        self.points = points  # list of (x,y)
        self.last_motion_time = None
        self.active = False
        self.mask = None  # lazily built
        self.inactive_frames = 0  # consecutive frames below per-frame threshold
        self.active_frames = 0    # consecutive frames meeting threshold
        self.flow_magnitude = 0.0  # average motion vector magnitude (optical flow)
        
        # Customizable parameters (per-zone)
        self.params = params or {}
        
        # Zone specific filtering options
        self.bw_filter = self.params.get('bw_filter', False)  # Black and white filter
        self.filter_mode = self.params.get('filter_mode', 'none')  # none, bw, edge, etc.

    def build_mask(self, shape):
        mask = np.zeros(shape[:2], dtype=np.uint8)
        if len(self.points) >= 3:
            pts = np.array(self.points, dtype=np.int32)
            cv2.fillPoly(mask, [pts], 255)
        self.mask = mask
        return mask

    def contains(self, x, y):
        if len(self.points) < 3:
            return False
        pts = np.array(self.points, dtype=np.int32)
        return cv2.pointPolygonTest(pts, (x, y), False) >= 0

    def state_color(self, now):
        if self.active:
            return (0, 255, 0)  # green
        if self.last_motion_time is None:
            return (0, 0, 255)  # red (never motion)
        idle = now - self.last_motion_time
        if idle <= MOTION_STOP_GRACE_SECONDS:
            return (0, 255, 255)  # yellow
        return (0, 0, 255)  # red
        
    def get_param(self, name, default_value):
        """Get a parameter value, falling back to default if not specified"""
        return self.params.get(name, default_value)
        
    def apply_filter(self, frame):
        """Apply zone-specific filters to the frame area"""
        if not self.mask is not None:
            return frame  # No mask yet
            
        # Only process if filtering is enabled
        if self.filter_mode == 'none' and not self.bw_filter:
            return frame
            
        # Create a copy of the frame for filtering
        result = frame.copy()
        
        # Apply black and white filter (grayscale)
        if self.bw_filter or self.filter_mode == 'bw':
            # Extract the zone
            masked_area = cv2.bitwise_and(frame, frame, mask=self.mask)
            # Convert to grayscale
            gray = cv2.cvtColor(masked_area, cv2.COLOR_BGR2GRAY)
            # Convert back to BGR
            gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            # Replace the area in the original frame
            mask_inv = cv2.bitwise_not(self.mask)
            result = cv2.bitwise_and(result, result, mask=mask_inv)
            result = cv2.add(result, gray_bgr)
        
        return result


def list_cameras(max_test=MAX_CAMERAS_TO_PROBE):
    cams = []
    for idx in range(max_test):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            cams.append(idx)
            cap.release()
    return cams


def open_camera(index, width=None, height=None):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open camera {index}')
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    else:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, DESIRED_FPS)
    return cap


def log_command_config(args, zone_file=None):
    """Log the current command configuration to a txt file"""
    os.makedirs('logs', exist_ok=True)
    log_file = os.path.join('logs', 'command_history.txt')
    
    # Build command string
    cmd = "python -m src.motion_capture"
    for arg, value in vars(args).items():
        if arg == 'zones' and zone_file:  # Use the newly saved zone file if available
            cmd += f" --zones {zone_file}"
        elif value is not None and value is not False:  # Skip None values and False flags
            if isinstance(value, bool) and value is True:
                cmd += f" --{arg.replace('_', '-')}"
            elif not isinstance(value, bool):
                cmd += f" --{arg.replace('_', '-')} {value}"
    
    # Add timestamp and append to log file
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{timestamp}] {cmd}\n")
    
    return cmd

def save_zones(zones, args=None):
    if not zones:
        print('No zones to save.')
        return
    os.makedirs(ZONE_SAVE_DIR, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Extract default parameter values from args to include in zone file
    default_params = {}
    if args:
        # Core motion detection parameters
        default_params.update({
            'min_area': args.min_area,
            'min_pixels': args.min_pixels,
            'frame_stop_pixels': args.frame_stop_pixels,
            'frame_stop_consec': args.frame_stop_consec,
            'noise_floor_pixels': args.noise_floor_pixels,
            'min_flow': args.min_flow,
            'use_flow': not args.disable_flow,
            'bg_alpha_moving': args.bg_alpha_moving,
            'bg_alpha_still': args.bg_alpha_still,
            'denoise': args.denoise,
            'open_kernel': args.open_kernel,
            'bw_filter': False  # Default for black and white filter
        })
    
    # Create zone data with parameters
    zone_data = []
    for z in zones:
        # For each zone, save points and any custom parameters
        zone_info = {
            'points': z.points,
            'params': z.params if hasattr(z, 'params') and z.params else default_params.copy()
        }
        zone_data.append(zone_info)
    
    data = {
        'saved_at': stamp,
        'default_params': default_params,
        'zones': zone_data
    }
    
    path = os.path.join(ZONE_SAVE_DIR, f'zones_{stamp}.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)
    print(f'Zones saved to {path}')
    
    # Log command with the newly saved zone file
    if args:
        cmd = log_command_config(args, path)
        print(f'Command logged: {cmd}')


def load_zones(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    zones = []
    default_params = data.get('default_params', {})
    
    # Handle both old and new format zone files
    zone_data = data.get('zones', [])
    for zone_info in zone_data:
        # Check if this is the new format (dict with points and params)
        if isinstance(zone_info, dict) and 'points' in zone_info:
            points = zone_info['points']
            params = zone_info.get('params', default_params.copy())
            zones.append(Zone([(int(x), int(y)) for x, y in points], params))
        else:
            # Old format - just points
            zones.append(Zone([(int(x), int(y)) for x, y in zone_info], default_params.copy()))
    
    print(f'Loaded {len(zones)} zones from {path}')
    return zones


def parse_args():
    parser = argparse.ArgumentParser(description='High-FPS Motion Capture with Polygon Zones')
    parser.add_argument('--zones', type=str, help='Path to a saved zone configuration JSON')
    parser.add_argument('--min-area', type=int, default=MIN_MOTION_AREA, help='Minimum contour area to count motion (per zone)')
    parser.add_argument('--min-pixels', type=int, default=MOTION_MIN_PIXELS, help='Minimum changed pixels (masked) to count motion')
    parser.add_argument('--frame-stop-pixels', type=int, default=150, help='Per-frame pixel change threshold to consider zone still moving (below -> potential stop)')
    parser.add_argument('--frame-stop-consec', type=int, default=2, help='Consecutive low-motion frames required to mark zone inactive')
    # New noise & performance controls
    parser.add_argument('--width', type=int, help='Capture width override')
    parser.add_argument('--height', type=int, help='Capture height override')
    parser.add_argument('--denoise', type=str, default='none', choices=['none', 'median', 'fast'], help='Denoise: none | median (5x5) | fast (bilateral)')
    parser.add_argument('--open-kernel', type=int, default=0, help='Odd kernel size for morphological opening (0 disables)')
    parser.add_argument('--noise-floor-pixels', type=int, default=0, help='Constant pixel noise floor subtraction per zone')
    parser.add_argument('--bg-alpha-moving', type=float, default=0.0015, help='Background learning rate while movement present (smaller preserves moving objects)')
    parser.add_argument('--bg-alpha-still', type=float, default=0.02, help='Background learning rate while no movement present (larger adapts to new static scene faster)')
    parser.add_argument('--disable-flow', action='store_true', help='Disable optical flow motion vector estimation')
    parser.add_argument('--min-flow', type=float, default=0.5, help='Minimum average flow magnitude to consider true motion')
    parser.add_argument('--fast-mode', action='store_true', help='Enable faster processing with some quality trade-offs')
    parser.add_argument('--preroll', type=float, default=PREROLL_SECONDS, help=f'Seconds of footage to keep before motion detected (default: {PREROLL_SECONDS})')
    parser.add_argument('--disable-preroll', action='store_true', help='Disable preroll buffer (starts recording only when motion detected)')
    # Zone filter options
    parser.add_argument('--bw-filter', action='store_true', help='Apply black and white filter to all zones by default')
    parser.add_argument('--filter-mode', choices=['none', 'bw', 'edge'], default='none', help='Default filter mode for zones (none, bw=black/white, edge=edge detection)')
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # Log the initial command configuration
    log_command_config(args)
    
    available = list_cameras()
    if not available:
        print('No cameras found.')
        return

    cam_idx_pos = 0
    cap_width = args.width if args.width else FRAME_WIDTH
    cap_height = args.height if args.height else FRAME_HEIGHT
    cap = open_camera(available[cam_idx_pos], cap_width, cap_height)

    # Zones
    zones = []
    drawing = False
    current_points = []
    undo_stack = []  # list of lists (points states)
    redo_stack = []
    zones_locked = False
    if args.zones:
        if os.path.isfile(args.zones):
            zones = load_zones(args.zones)
            zones_locked = True
        else:
            print(f'Zone config {args.zones} not found.')

    armed = False
    motion_active = False
    start_time = None
    last_motion_time = None
    elapsed_frozen = None

    writer = None
    recording = False
    
    # Create pre-roll buffer
    use_preroll = not args.disable_preroll
    preroll_frames = int(args.preroll * DESIRED_FPS) if use_preroll else 0
    frame_buffer = CircularBuffer(max_size=preroll_frames)

    bg_frame = None

    window = 'Motion Capture'
    cv2.namedWindow(window)

    mouse_pos = [-1, -1]

    def mouse(event, x, y, flags, param):
        nonlocal drawing, current_points, undo_stack, redo_stack, mouse_pos
        mouse_pos[0], mouse_pos[1] = x, y
        if zones_locked:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            if not drawing:
                drawing = True
                current_points = []
                undo_stack = []
                redo_stack = []
            current_points.append((x, y))
            undo_stack.append(list(current_points))
            redo_stack.clear()
        elif event == cv2.EVENT_RBUTTONDOWN and drawing:
            finalize_polygon()

    def finalize_polygon():
        nonlocal drawing, current_points, zones, rebuild_zone_masks, bg_frame
        if drawing and len(current_points) >= 3:
            # Create default parameters for this zone based on command line args
            default_params = {
                'min_area': min_area,
                'min_pixels': min_pixels, 
                'frame_stop_pixels': frame_stop_pixels,
                'frame_stop_consec': frame_stop_consec,
                'noise_floor_pixels': noise_floor,
                'min_flow': min_flow_magnitude,
                'use_flow': use_flow,
                'bg_alpha_moving': bg_alpha_moving,
                'bg_alpha_still': bg_alpha_still,
                'denoise': denoise_mode,
                'open_kernel': open_kernel,
                'bw_filter': args.bw_filter,
                'filter_mode': args.filter_mode
            }
            zones.append(Zone(current_points.copy(), params=default_params))
        drawing = False
        current_points = []
        rebuild_zone_masks = True  # ensure mask built next loop
        bg_frame = None  # force background reset so new zone picks up motion cleanly
        return

    cv2.setMouseCallback(window, mouse)

    print('Instructions: Click to add polygon vertices; right-click or ENTER to finalize. a=arm, l=lock, z=save, x=delete zone under cursor, c=cycle cam, q=quit.')

    prev_frame_time = time.time()
    fps = 0.0
    rebuild_zone_masks = True
    
    # For optical flow
    prev_gray = None
    flow = None

    # Override thresholds from CLI
    min_area = max(1, args.min_area)
    min_pixels = max(1, args.min_pixels)
    frame_stop_pixels = max(1, args.frame_stop_pixels)
    frame_stop_consec = max(1, args.frame_stop_consec)
    noise_floor = max(0, args.noise_floor_pixels)
    denoise_mode = args.denoise
    open_kernel = args.open_kernel if args.open_kernel and args.open_kernel > 1 else 0
    bg_alpha_moving = max(1e-5, float(args.bg_alpha_moving))
    bg_alpha_still = max(1e-5, float(args.bg_alpha_still))
    min_flow_magnitude = max(0.1, float(args.min_flow))
    use_flow = USE_FLOW_DETECTION and not args.disable_flow
    fast_mode = args.fast_mode  # Use faster processing when enabled
    prev_moving = False  # motion presence in previous frame (per-zone), used for background update decision
    if open_kernel and open_kernel % 2 == 0:
        open_kernel += 1
    open_struct = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel)) if open_kernel else None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Frame grab failed, attempting reopen...')
                cap.release()
                time.sleep(0.5)
                cap = open_camera(available[cam_idx_pos], cap_width, cap_height)
                continue

            # Compute instantaneous FPS
            now = time.time()
            dt = now - prev_frame_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_frame_time = now

            display = frame.copy()

            # Build/rebuild masks if needed
            if rebuild_zone_masks:
                for z in zones:
                    z.build_mask(display.shape)
                rebuild_zone_masks = False

            # Draw existing zones with state colors
            now_time = now
            for z in zones:
                if len(z.points) >= 3:
                    pts = np.array(z.points, dtype=np.int32)
                    color = z.state_color(now_time)
                    # Fill (alpha blend) then outline
                    overlay = display.copy()
                    cv2.fillPoly(overlay, [pts], color)
                    cv2.addWeighted(overlay, FILL_ALPHA, display, 1 - FILL_ALPHA, 0, display)
                    cv2.polylines(display, [pts], True, color, 2, cv2.LINE_AA)

            # Draw in-progress polygon
            if drawing and current_points:
                pts = np.array(current_points, dtype=np.int32)
                cv2.polylines(display, [pts], False, (255, 255, 255), 1, cv2.LINE_AA)
                for p in current_points:
                    cv2.circle(display, p, 3, (200, 200, 200), -1, cv2.LINE_AA)

            # Motion detection within ROI when armed
            # Motion detection full-frame (single background) then zone mask intersections
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Optical flow calculation (if enabled)
            # For performance reasons, downsample images for optical flow
            if use_flow:
                # Dynamic scaling based on resolution and fast_mode
                flow_scale = 0.25 if fast_mode else 0.5  # More aggressive downscaling in fast mode
                
                # Skip frames in fast mode (process every other frame for flow)
                process_this_frame = True
                if fast_mode and hasattr(main, 'frame_counter'):
                    main.frame_counter += 1
                    process_this_frame = (main.frame_counter % 2 == 0)
                else:
                    main.frame_counter = 0
                    
                if process_this_frame or flow is None:  # Always process if we don't have flow yet
                    # Downscale for optical flow calculation (better performance)
                    small_gray = cv2.resize(gray_full, None, fx=flow_scale, fy=flow_scale)
                    
                    if prev_gray is not None:
                        # Adjust parameters based on mode
                        if fast_mode:
                            # Very fast but less accurate parameters
                            flow = cv2.calcOpticalFlowFarneback(
                                prev_gray, small_gray, None, 
                                0.4,  # pyramid scale
                                1,    # levels
                                8,    # window size (smaller is faster)
                                1,    # iterations (minimum)
                                5,    # poly_n
                                1.1,  # poly_sigma
                                0     # flags
                            )
                        else:
                            # Balanced parameters (still faster than original)
                            flow = cv2.calcOpticalFlowFarneback(
                                prev_gray, small_gray, None, 
                                0.4,  # pyramid scale
                                1,    # levels
                                10,   # window size
                                2,    # iterations
                                5,    # poly_n
                                1.1,  # poly_sigma
                                0     # flags
                            )
                        
                        # Upscale flow to match original frame size
                        flow = cv2.resize(flow, (gray_full.shape[1], gray_full.shape[0]))
                        # Scale the flow vectors to compensate for the resize
                        flow = flow * (1.0/flow_scale)
                    
                    # Store current downsized frame for next iteration
                    prev_gray = small_gray
                
            if denoise_mode == 'median':
                gray_full = cv2.medianBlur(gray_full, 5)
            elif denoise_mode == 'fast':
                gray_full = cv2.bilateralFilter(gray_full, 5, 50, 50)
            else:
                gray_full = cv2.GaussianBlur(gray_full, BLUR_KERNEL, 0)
            if bg_frame is None:
                bg_frame = gray_full.copy().astype('float')
            else:
                # Adaptive background learning with stronger absorption for stationary objects
                # Use a higher learning rate for pixels with low flow magnitude
                if use_flow and flow is not None:
                    # Calculate flow magnitude
                    flow_mag = cv2.magnitude(flow[...,0], flow[...,1])
                    # Create an adaptive alpha map based on flow magnitude
                    # High flow = slower learning (preserve moving objects)
                    # Low flow = faster learning (absorb stationary objects faster)
                    alpha_map = np.ones_like(flow_mag) * bg_alpha_still
                    moving_mask = flow_mag > min_flow_magnitude
                    alpha_map[moving_mask] = bg_alpha_moving
                    
                    # Apply the adaptive alpha map - note bg_frame is 2D for grayscale
                    # Simple element-wise operations with broadcasting
                    bg_frame = (1.0 - alpha_map) * bg_frame + alpha_map * gray_full
                else:
                    # Fallback to global alpha based on overall motion state
                    alpha = bg_alpha_moving if prev_moving else bg_alpha_still
                    cv2.accumulateWeighted(gray_full, bg_frame, alpha)
            delta_full = cv2.absdiff(gray_full, cv2.convertScaleAbs(bg_frame))
            _, thresh_full = cv2.threshold(delta_full, DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)
            if open_struct is not None:
                thresh_full = cv2.morphologyEx(thresh_full, cv2.MORPH_OPEN, open_struct)
            thresh_full = cv2.dilate(thresh_full, None, iterations=DILATE_ITER)

            any_zone_motion = False
            zone_debug_lines = []
            # Apply zone filters if specified and create filtered display
            filtered_display = display.copy()
            for z in zones:
                if hasattr(z, 'bw_filter') and (z.bw_filter or z.filter_mode != 'none'):
                    filtered_display = z.apply_filter(filtered_display)
            
            for z in zones:
                if z.mask is None:
                    continue
                
                # Use zone-specific parameters if available
                z_min_area = z.get_param('min_area', min_area)
                z_min_pixels = z.get_param('min_pixels', min_pixels)
                z_noise_floor = z.get_param('noise_floor_pixels', noise_floor)
                z_frame_stop_pixels = z.get_param('frame_stop_pixels', frame_stop_pixels)
                z_frame_stop_consec = z.get_param('frame_stop_consec', frame_stop_consec)
                z_min_flow = z.get_param('min_flow', min_flow_magnitude)
                z_use_flow = z.get_param('use_flow', use_flow)
                
                zone_activity = cv2.bitwise_and(thresh_full, thresh_full, mask=z.mask)
                # Count motion pixels
                raw_pixels = int(cv2.countNonZero(zone_activity))
                pixel_count = max(0, raw_pixels - z_noise_floor)
                
                # Calculate flow magnitude if enabled and flow exists
                z.flow_magnitude = 0.0
                if z_use_flow and flow is not None and z.mask is not None:
                    # Apply mask to flow
                    flow_x = cv2.bitwise_and(flow[..., 0], flow[..., 0], mask=z.mask)
                    flow_y = cv2.bitwise_and(flow[..., 1], flow[..., 1], mask=z.mask)
                    
                    # Calculate magnitude and average where mask is active
                    if raw_pixels > 0:  # Avoid division by zero
                        mag = np.sqrt(flow_x**2 + flow_y**2)
                        z.flow_magnitude = np.sum(mag) / raw_pixels
                
                contours, _ = cv2.findContours(zone_activity, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                max_area = 0
                for c in contours:
                    area = cv2.contourArea(c)
                    if area < z_min_area:
                        continue
                    max_area = max(max_area, area)
                # Determine candidate activity by zone-specific thresholds
                threshold_active = (max_area >= z_min_area) and (pixel_count >= z_min_pixels)
                
                # If flow detection is enabled, require minimum flow magnitude for true activity
                # This helps distinguish between stationary objects (residual background differences)
                # and actual movement
                if z_use_flow and threshold_active:
                    threshold_active = threshold_active and (z.flow_magnitude >= z_min_flow)
                # Per-frame quick stop logic: if pixel_count < frame_stop_pixels, increment inactive frames
                if threshold_active:
                    z.active_frames += 1
                    z.inactive_frames = 0
                else:
                    z.inactive_frames += 1
                    z.active_frames = 0

                # Decide active/inactive with hysteresis: require threshold_active and minimal pixel presence OR immediate decay on low frames
                if threshold_active:
                    if not z.active:
                        z.active = True
                    z.last_motion_time = now
                    any_zone_motion = True
                else:
                    if z.active and z.inactive_frames >= z_frame_stop_consec:
                        z.active = False
                zone_debug_lines.append(f'A:{max_area} P:{pixel_count}(raw:{raw_pixels}) F:{z.flow_magnitude:.2f} AF:{z.active_frames} IF:{z.inactive_frames}')
            motion_detected = any_zone_motion
            # Update prev_moving for next iteration background learning decision
            prev_moving = any_zone_motion

            # Add current frame to buffer if preroll is enabled
            if use_preroll and armed:
                frame_buffer.push(display.copy())
                
            # State transitions
            if armed and motion_detected and not motion_active:
                motion_active = True
                if start_time is None:
                    start_time = now
                last_motion_time = now
                elapsed_frozen = None  # ensure display running
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                # Format will be determined later when recording completes
                runtime_prefix = "0-000s"  # Default/placeholder
                outfile = os.path.join(OUTPUT_DIR, f'{runtime_prefix}_{stamp}.mp4')
                # Use current smoothed fps estimate or fallback to camera FPS
                capture_fps = fps if fps > 5 else cap.get(cv2.CAP_PROP_FPS) or DESIRED_FPS
                # Use actual frame size so writer matches overrides
                h, w = frame.shape[:2]
                writer = AsyncVideoWriter(outfile, capture_fps, (w, h))
                writer.start()
                
                # Write preroll frames if available
                if use_preroll and frame_buffer.size() > 0:
                    preroll_frames = frame_buffer.get_all()
                    print(f"Adding {len(preroll_frames)} preroll frames ({args.preroll}s buffer)")
                    writer.push_many(preroll_frames)
                    
                recording = True
                print(f'Motion started -> recording {outfile}')
            elif armed and motion_detected and motion_active:
                last_motion_time = now
                if elapsed_frozen is not None:
                    # resume display (background time kept accumulating)
                    elapsed_frozen = None
            elif armed and motion_active and not motion_detected:
                # freeze display at last_motion_time but do not stop background accumulation
                if elapsed_frozen is None:
                    elapsed_frozen = last_motion_time - start_time
                if (now - last_motion_time) >= MOTION_STOP_GRACE_SECONDS:
                    motion_active = False
                    armed = False
                    print('Motion stopped, finalizing clip.')
                    if writer:
                        writer.stop()
                        writer.join(timeout=2.0)
                        writer = None
                        
                        # Rename file with actual runtime
                        if outfile and os.path.exists(outfile) and elapsed_frozen is not None:
                            # Format runtime as X-YYYs (seconds-milliseconds)
                            seconds = int(elapsed_frozen)
                            milliseconds = int((elapsed_frozen - seconds) * 1000)
                            runtime_str = f"{seconds}-{milliseconds:03d}s"
                            
                            # Get the filename and replace the placeholder prefix
                            dir_name = os.path.dirname(outfile)
                            base_name = os.path.basename(outfile)
                            new_name = base_name.replace("0-000s", runtime_str)
                            new_path = os.path.join(dir_name, new_name)
                            
                            try:
                                os.rename(outfile, new_path)
                                print(f"Renamed file to include runtime: {new_name}")
                                outfile = new_path
                            except Exception as e:
                                print(f"Failed to rename file: {e}")
                                
                    recording = False
                    bg_frame = None
                    # Preserve start_time so duration remains available until next arm (optional reset could happen when re-armed)
                    # Keep elapsed_frozen as final display value until re-armed

            # Overlay text
            status_text = 'ARMED' if armed else 'DISARMED'
            cv2.putText(display, f'Status: {status_text}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if armed else (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(display, f'FPS: {fps:.1f}', (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
            flow_status = f"flow:{min_flow_magnitude:.1f}" if use_flow else "flow:off"
            cv2.putText(display, f'Th area>={min_area} pix>={min_pixels} {flow_status} frameStop<{frame_stop_pixels}x{frame_stop_consec}', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 255), 1, cv2.LINE_AA)
            current_alpha = bg_alpha_moving if prev_moving else bg_alpha_still
            cv2.putText(display, f'Res {int(cap_width)}x{int(cap_height)} denoise:{denoise_mode} nf:{noise_floor} open:{open_kernel or 0} bgA:{current_alpha:.4f}', (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 200, 255), 1, cv2.LINE_AA)
            edit_text = 'LOCKED' if zones_locked else ('DRAWING' if drawing else 'READY')
            cv2.putText(display, f'Zones: {edit_text}', (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1, cv2.LINE_AA)

            if start_time and (motion_active or elapsed_frozen is not None):
                # Background elapsed always uses current time; display uses frozen value if inactivity
                background_elapsed = now - start_time
                if elapsed_frozen is None:
                    shown = background_elapsed
                else:
                    shown = elapsed_frozen
                cv2.putText(display, f'Elapsed: {shown:.3f}s', (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                            cv2.LINE_AA)
            # Debug lines for zones (first few)
            for i, line in enumerate(zone_debug_lines[:4]):
                cv2.putText(display, line, (10, 135 + i*15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

            # Add filter status to display
            any_filter_active = any(hasattr(z, 'filter_mode') and (z.filter_mode != 'none' or z.bw_filter) for z in zones)
            if any_filter_active:
                cv2.putText(display, "Filters active", (10, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1, cv2.LINE_AA)
                # Use filtered display for viewing
                cv2.imshow(window, filtered_display)
            else:
                cv2.imshow(window, display)

            if recording and writer:
                # Always record the filtered view if filters are active
                if any_filter_active:
                    writer.push(filtered_display)
                else:
                    writer.push(display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('c') and not armed and not motion_active and not drawing:
                cam_idx_pos = (cam_idx_pos + 1) % len(available)
                cap.release()
                cap = open_camera(available[cam_idx_pos], cap_width, cap_height)
                bg_frame = None
                print(f'Switched to camera {available[cam_idx_pos]}')
            elif key == ord('a') and not drawing and zones:
                # Toggle arm; if disarming during recording, finalize immediately
                if armed:
                    # Disarming
                    armed = False
                    if motion_active:
                        # Freeze display at last motion time
                        if elapsed_frozen is None and last_motion_time and start_time:
                            elapsed_frozen = last_motion_time - start_time
                        print('System disarmed: finalizing current recording.')
                        if writer:
                            writer.stop()
                            writer.join(timeout=2.0)
                            writer = None
                            
                            # Rename file with actual runtime on manual disarm too
                            if outfile and os.path.exists(outfile) and elapsed_frozen is not None:
                                # Format runtime as X-YYYs (seconds-milliseconds)
                                seconds = int(elapsed_frozen)
                                milliseconds = int((elapsed_frozen - seconds) * 1000)
                                runtime_str = f"{seconds}-{milliseconds:03d}s"
                                
                                # Get the filename and replace the placeholder prefix
                                dir_name = os.path.dirname(outfile)
                                base_name = os.path.basename(outfile)
                                new_name = base_name.replace("0-000s", runtime_str)
                                new_path = os.path.join(dir_name, new_name)
                                
                                try:
                                    os.rename(outfile, new_path)
                                    print(f"Renamed file to include runtime: {new_name}")
                                    outfile = new_path
                                except Exception as e:
                                    print(f"Failed to rename file: {e}")
                            
                        recording = False
                        motion_active = False
                        bg_frame = None
                    else:
                        print('System disarmed.')
                else:
                    # Arming
                    armed = True
                    start_time = None
                    last_motion_time = None
                    elapsed_frozen = None
                    motion_active = False
                    bg_frame = None
                    # Clear preroll buffer to start fresh
                    if use_preroll:
                        frame_buffer.clear()
                    print('System armed (timer reset).')
            elif key == ord('z'):
                save_zones(zones, args)
            elif key == ord('l'):
                zones_locked = not zones_locked
                state = 'locked' if zones_locked else 'unlocked'
                print(f'Zones {state}.')
            elif key == 13:  # ENTER finalize
                if drawing:
                    finalize_polygon()
            elif key == ord('x') and not drawing:
                mx, my = mouse_pos
                deleted = False
                for i, z in enumerate(zones):
                    if z.contains(mx, my):
                        zones.pop(i)
                        rebuild_zone_masks = True
                        print('Zone deleted.')
                        deleted = True
                        break
                if not deleted:
                    print('No zone under cursor to delete.')
            elif key == 26:  # Ctrl+Z typically sends 26
                if drawing and undo_stack:
                    if undo_stack:
                        if len(undo_stack) > 1:
                            redo_stack.append(undo_stack.pop())
                            current_points = list(undo_stack[-1])
                        else:
                            redo_stack.append(undo_stack.pop())
                            current_points = []
                
            elif key == 25:  # Ctrl+Y sends 25
                if drawing and redo_stack:
                    restored = redo_stack.pop()
                    current_points = list(restored)
                    undo_stack.append(list(current_points))
    except KeyboardInterrupt:
        print('\nKeyboardInterrupt received: shutting down gracefully...')

    # Cleanup
    if writer:
        writer.stop()
        writer.join(timeout=2.0)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
