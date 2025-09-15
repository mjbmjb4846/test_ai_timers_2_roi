# Zone Configuration Files

Zone configuration files store both the geometric shape of each detection zone and their individual parameters.

## File Format

The JSON zone file stores:
- Polygon vertex coordinates for each zone
- Default parameters that apply to all zones
- Individual zone parameters that override the defaults

### Per-Zone Parameters

Each zone can have its own detection parameters, which override global settings:

```json
{
  "saved_at": "20250914_123456",
  "default_params": {
    "min_area": 400,
    "min_pixels": 800,
    "frame_stop_pixels": 80,
    "frame_stop_consec": 1,
    "noise_floor_pixels": 50,
    "min_flow": 0.6,
    "use_flow": true,
    "bg_alpha_moving": 0.0015,
    "bg_alpha_still": 0.08,
    "denoise": "median",
    "open_kernel": 0,
    "bw_filter": false
  },
  "zones": [
    {
      "points": [[x1, y1], [x2, y2], ...],
      "params": {
        "min_area": 200,  
        "min_pixels": 500,
        "bw_filter": true  
      }
    },
    {
      "points": [[x3, y3], [x4, y4], ...],
      "params": {} 
    }
  ]
}
```

## Customizing Zones

You can edit the zone file to:
1. Set different motion detection thresholds per zone
2. Apply black and white filter to specific zones
3. Disable optical flow for zones with chaotic background
4. Fine-tune background adaptation rates per zone

When loading a zone configuration, the zones are automatically locked to prevent accidental edits. Use the `l` key to unlock.