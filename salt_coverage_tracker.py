"""
Video ROI Tracker with Manual Adjustment

This script combines video processing capabilities with advanced ROI tracking and adjustment.
It allows users to:
1. Select a video file
2. Define ROIs on the first frame
3. Manually adjust ROIs throughout the video processing
4. Calculate light/dark ratios for each ROI
5. Export results to CSV

Features:
- Manual ROI adjustment with fine-grained control (2% steps)
- Ellipticity adjustment capabilities
- Multiple thresholding methods for light/dark analysis
- Interactive frame-by-frame processing
- Comprehensive error handling and user guidance

Dependencies: opencv-python, numpy, tkinter
"""

import sys
import os
import csv
import time
from typing import List, Tuple, Dict, Optional, Union
import math

# Dependency checks
try:
    import cv2
    import numpy as np
except ImportError as e:
    print("Error: This script requires 'opencv-python' and 'numpy'. Install via:")
    print("  pip install opencv-python numpy")
    sys.exit(1)

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox
except ImportError:
    print("Error: This script requires 'tkinter' for file dialogs.")
    sys.exit(1)


# ------------------------- Type Definitions -------------------------

Point = Tuple[int, int]
Polygon = List[Point]


# ------------------------- ROI Class -------------------------

class ROI:
    """
    Represents an elliptical ROI with manual adjustment capabilities.
    
    Attributes:
        center: (x, y) center coordinates
        axes: (major_axis, minor_axis) semi-axes lengths
        angle: rotation angle in degrees
        roi_id: unique identifier for the ROI
    """
    
    def __init__(self, center: Tuple[float, float], axes: Tuple[float, float], 
                 angle: float = 0.0, roi_id: int = 0):
        self.center = center
        self.axes = axes
        self.angle = angle
        self.roi_id = roi_id
        
    def get_bbox(self) -> Tuple[int, int, int, int]:
        """Get bounding box for the ROI accounting for rotation."""
        cx, cy = self.center
        w, h = self.axes
        
        # Account for rotation
        cos_a = abs(np.cos(np.radians(self.angle)))
        sin_a = abs(np.sin(np.radians(self.angle)))
        bbox_w = w * cos_a + h * sin_a
        bbox_h = w * sin_a + h * cos_a
        
        x = int(cx - bbox_w / 2)
        y = int(cy - bbox_h / 2)
        return (x, y, int(bbox_w), int(bbox_h))
    
    def to_polygon(self, num_points: int = 32) -> Polygon:
        """Convert ellipse to polygon approximation for mask creation."""
        points = []
        for i in range(num_points):
            theta = 2 * np.pi * i / num_points
            # Ellipse in local coordinates
            x_local = self.axes[0] * np.cos(theta)
            y_local = self.axes[1] * np.sin(theta)
            
            # Rotate and translate
            angle_rad = np.radians(self.angle)
            x = x_local * np.cos(angle_rad) - y_local * np.sin(angle_rad) + self.center[0]
            y = x_local * np.sin(angle_rad) + y_local * np.cos(angle_rad) + self.center[1]
            
            points.append((int(x), int(y)))
        return points
    
    def draw(self, image: np.ndarray, color: Tuple[int, int, int] = (0, 255, 0), 
             thickness: int = 1, highlight: bool = False):
        """Draw the ROI on an image."""
        center = (int(self.center[0]), int(self.center[1]))
        axes = (int(self.axes[0]), int(self.axes[1]))
        
        # Use thicker line and different color if highlighted
        if highlight:
            color = (255, 255, 255)
            thickness = 2
            
        cv2.ellipse(image, center, axes, self.angle, 0, 360, color, thickness)
        
        # Draw center point
        cv2.circle(image, center, 3, color, -1)
        
        # Draw ID label
        cv2.putText(image, f"ROI {self.roi_id}", 
                   (center[0] + 10, center[1] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    def translate(self, dx: float, dy: float):
        """Move ROI center by offset."""
        self.center = (self.center[0] + dx, self.center[1] + dy)
    
    def rotate(self, angle_delta: float):
        """Rotate ROI by angle delta (degrees)."""
        self.angle = (self.angle + angle_delta) % 360
    
    def resize(self, scale_factor: float):
        """Resize ROI axes by scale factor."""
        self.axes = (self.axes[0] * scale_factor, self.axes[1] * scale_factor)
    
    def adjust_ellipticity(self, factor: float):
        """
        Adjust ellipticity by changing the ratio between axes.
        Factor > 1: more elliptical, Factor < 1: more circular
        """
        major_axis = max(self.axes)
        minor_axis = min(self.axes)
        
        # Determine which axis is which
        if self.axes[0] >= self.axes[1]:
            # axes[0] is major, axes[1] is minor
            new_minor = minor_axis / factor
            self.axes = (major_axis, max(new_minor, 1.0))  # Ensure minimum size
        else:
            # axes[1] is major, axes[0] is minor
            new_minor = minor_axis / factor
            self.axes = (max(new_minor, 1.0), major_axis)  # Ensure minimum size
    
    def get_ellipticity(self) -> float:
        """Get current ellipticity (ratio of major to minor axis)."""
        return max(self.axes) / min(self.axes) if min(self.axes) > 0 else 1.0


# ------------------------- File Dialog Functions -------------------------

def ask_video_file() -> Optional[str]:
    """Prompt user to select a video file."""
    root = tk.Tk()
    root.withdraw()
    root.update()
    
    filetypes = [
        ("Video files", "*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.flv *.webm"),
        ("All files", "*.*"),
    ]
    
    path = filedialog.askopenfilename(
        title="Select video file", 
        filetypes=filetypes
    )
    
    root.update()
    root.destroy()
    return path if path and os.path.isfile(path) else None


def ask_save_csv(video_path: Optional[str] = None) -> Optional[str]:
    """Prompt user to select CSV save location."""
    root = tk.Tk()
    root.withdraw()
    root.update()
    
    # Generate default filename based on video file
    if video_path and os.path.isfile(video_path):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        default_name = f"{video_name}_salt_coverage.csv"
    else:
        default_name = "salt_coverage_ratios.csv"
    
    path = filedialog.asksaveasfilename(
        title="Save results to CSV",
        defaultextension=".csv",
        initialfile=default_name,
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
    )
    
    root.update()
    root.destroy()
    return path if path else None

# ------------------------- ROI Selection -------------------------

class PolygonDrawer:
    """Interactive polygon drawer using OpenCV mouse callbacks."""
    
    def __init__(self, window_name: str, image: np.ndarray):
        self.window = window_name
        self.image = image.copy()
        self.base = image.copy()
        self.points: Polygon = []
        self.finished = False
        self.cancelled = False
        
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window, 1280, 720)
        cv2.setMouseCallback(self.window, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for polygon drawing."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            self._redraw()

    def _redraw(self):
        """Redraw the image with current polygon points."""
        self.image = self.base.copy()
        
        # Draw existing points and lines
        for i, point in enumerate(self.points):
            cv2.circle(self.image, point, 4, (0, 255, 0), -1)
            if i > 0:
                cv2.line(self.image, self.points[i - 1], point, (0, 255, 0), 2)
        
        # Draw closing line preview
        if len(self.points) > 2:
            cv2.line(self.image, self.points[-1], self.points[0], (0, 200, 200), 1)
        
        cv2.imshow(self.window, self.image)

    def run(self) -> Tuple[Optional[Polygon], bool]:
        """Run the polygon drawing interface."""
        self._redraw()
        
        while True:
            cv2.imshow(self.window, self.image)
            key = cv2.waitKey(20) & 0xFF
            
            if key in (13, 32):  # Enter or Space to finish
                if len(self.points) >= 3:
                    self.finished = True
                    break
            elif key == 27:  # Esc to cancel
                self.cancelled = True
                break
            elif key in (ord('z'), ord('Z')):  # Undo last point
                if self.points:
                    self.points.pop()
                    self._redraw()
            elif key in (ord('c'), ord('C')):  # Clear all points
                self.points.clear()
                self._redraw()
        
        cv2.destroyWindow(self.window)
        return (self.points if self.finished else None), self.cancelled


def manual_select_rois(first_frame: np.ndarray, expected_count: int) -> List[Polygon]:
    """Let user manually draw ROI polygons on the first frame."""
    rois: List[Polygon] = []
    
    instructions = (
        "Manual ROI selection:\n"
        "- Left click: add point\n"
        "- 'z': undo last point, 'c': clear\n"
        "- Enter/Space: finish polygon (min 3 points)\n"
        "- Esc: cancel current polygon\n"
    )
    print(instructions)
    
    for i in range(expected_count):
        title = f"Draw ROI {i+1}/{expected_count}"
        drawer = PolygonDrawer(title, first_frame)
        polygon, cancelled = drawer.run()
        
        if cancelled or polygon is None or len(polygon) < 3:
            print("ROI selection cancelled or invalid.")
            return rois  # Return what we have so far
            
        rois.append(polygon)
        print(f"ROI {i+1} completed with {len(polygon)} points")
    
    return rois


def polygon_to_ellipse(polygon: Polygon) -> ROI:
    """Convert polygon to elliptical ROI using cv2.fitEllipse."""
    if len(polygon) < 5:
        # Need at least 5 points for fitEllipse
        # Calculate centroid and average distance for circular approximation
        points = np.array(polygon)
        center = np.mean(points, axis=0)
        distances = np.linalg.norm(points - center, axis=1)
        radius = np.mean(distances)
        return ROI(center=(center[0], center[1]), axes=(radius, radius), angle=0.0)
    
    points = np.array(polygon, dtype=np.float32)
    try:
        (center_x, center_y), (width, height), angle = cv2.fitEllipse(points)
        # OpenCV returns full axes, we need semi-axes
        return ROI(center=(center_x, center_y), 
                  axes=(width/2, height/2), 
                  angle=angle)
    except cv2.error:
        # Fallback to circular approximation
        points = np.array(polygon)
        center = np.mean(points, axis=0)
        distances = np.linalg.norm(points - center, axis=1)
        radius = np.mean(distances)
        return ROI(center=(center[0], center[1]), axes=(radius, radius), angle=0.0)


# ------------------------- Mask and Analysis Functions -------------------------

def polygon_to_mask(shape_hw: Tuple[int, int], polygon: Polygon) -> np.ndarray:
    """Create binary mask from polygon."""
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(polygon, dtype=np.int32)], 255)
    return mask


def roi_to_mask(shape_hw: Tuple[int, int], roi: ROI) -> np.ndarray:
    """Create binary mask from ROI ellipse."""
    polygon = roi.to_polygon(num_points=64)  # Higher resolution for better mask
    return polygon_to_mask(shape_hw, polygon)


def adaptive_light_ratio(gray: np.ndarray, mask: np.ndarray, 
                        method: str = "global", percentile: float = 70.0) -> Tuple[float, np.ndarray]:
    """
    Compute ratio of light pixels within masked region using global thresholding.
    
    Args:
        gray: Grayscale image
        mask: Binary mask defining ROI
        method: Thresholding method (only 'global' supported)
        percentile: Threshold value (0-255)
    
    Returns:
        Tuple of (light_ratio, thresholded_image)
    """
    roi_vals = gray[mask > 0]
    if roi_vals.size == 0:
        return 0.0, np.zeros_like(gray)

    # Apply global threshold to entire image
    _, th = cv2.threshold(gray, int(percentile), 255, cv2.THRESH_BINARY)
    # Extract only the thresholded values within the mask
    roi_bin_vals = th[mask > 0]
    # Calculate ratio of white (255) to total pixels in ROI
    bin_roi = (roi_bin_vals > 0).astype(np.uint8)
    th_im = th  # Keep for visualization if needed

    light_ratio = float(bin_roi.mean()) if bin_roi.size > 0 else 0.0
    return light_ratio, th_im


# ------------------------- Video ROI Tracker -------------------------

class VideoROITracker:
    """
    Main class for tracking ROIs across video frames with manual adjustment capabilities.
    """
    
    def __init__(self, video_path: str, frame_step: int = 5, time_interval_minutes: float = 1.0):
        self.video_path = video_path
        self.frame_step = frame_step
        self.time_interval_minutes = time_interval_minutes  # Real-world minutes between frames
        self.rois: List[ROI] = []
        self.current_frame_idx = 0
        self.current_roi_idx = 0
        self.video_cap = None
        self.total_frames = 0
        self.fps = 30.0
        self.results: Dict[str, List[Tuple[float, float, float]]] = {}  # (video_time, real_time, ratio)
        
        # UI state
        self.paused = True
        self.mouse_pos = (0, 0)
        self.show_help = True
        
    def initialize_video(self) -> bool:
        """Initialize video capture and get basic properties."""
        try:
            self.video_cap = cv2.VideoCapture(self.video_path)
            if not self.video_cap.isOpened():
                return False
            
            self.fps = self.video_cap.get(cv2.CAP_PROP_FPS) or 30.0
            self.total_frames = int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT)) or -1
            
            return True
        except Exception as e:
            print(f"Error initializing video: {e}")
            return False
    
    def get_first_frame(self) -> Optional[np.ndarray]:
        """Get the first frame for ROI selection."""
        if not self.video_cap:
            return None
            
        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = self.video_cap.read()
        return frame if ret else None
    
    def initialize_rois_from_polygons(self, polygons: List[Polygon]):
        """Convert polygons to ROI objects."""
        self.rois = []
        for i, polygon in enumerate(polygons):
            roi = polygon_to_ellipse(polygon)
            roi.roi_id = i
            self.rois.append(roi)
        
        # Initialize results storage
        self.results = {f"ROI {i+1}": [] for i in range(len(self.rois))}
        print(f"Initialized {len(self.rois)} ROIs")
    
    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get frame at current index."""
        if not self.video_cap:
            return None
            
        self.video_cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame_idx)
        ret, frame = self.video_cap.read()
        return frame if ret else None
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for ROI adjustment."""
        self.mouse_pos = (x, y)
        
        if event == cv2.EVENT_LBUTTONDOWN and self.paused:
            # Move current ROI center to clicked position
            if 0 <= self.current_roi_idx < len(self.rois):
                self.rois[self.current_roi_idx].center = (float(x), float(y))
    
    def draw_frame_with_rois(self, frame: np.ndarray) -> np.ndarray:
        """Draw current frame with ROIs and UI elements."""
        display_frame = frame.copy()
        
        # Convert to BGR if grayscale
        if len(display_frame.shape) == 2:
            display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)
        
        # Draw all ROIs
        colors = [(0, 255, 0), (0, 255, 255), (255, 0, 0), (255, 0, 255), (255, 255, 0)]
        for i, roi in enumerate(self.rois):
            color = colors[i % len(colors)]
            highlight = (i == self.current_roi_idx and self.paused)
            roi.draw(display_frame, color, thickness=2, highlight=highlight)
        
        # Draw UI information
        self._draw_ui_info(display_frame)
        
        return display_frame
    
    def _draw_ui_info(self, frame: np.ndarray):
        """Draw UI information on the frame."""
        h, w = frame.shape[:2]
        
        # Status information
        video_time_sec = self.current_frame_idx / self.fps
        real_time_minutes = self.current_frame_idx * self.time_interval_minutes
        real_time_hours = real_time_minutes / 60.0
        
        status_text = [
            f"Frame: {self.current_frame_idx + 1}/{self.total_frames}",
            f"Video Time: {video_time_sec:.1f}s",
            f"Real Time: {real_time_hours:.2f}h ({real_time_minutes:.1f}min)",
            f"Current ROI: {self.current_roi_idx + 1}/{len(self.rois)}" if self.rois else "No ROIs",
            f"Status: {'PAUSED' if self.paused else 'PLAYING'}",
            f"Frame Step: {self.frame_step}",
            f"Time Interval: {self.time_interval_minutes:.1f} min/frame",
        ]
        
        if self.rois and 0 <= self.current_roi_idx < len(self.rois):
            roi = self.rois[self.current_roi_idx]
            status_text.extend([
                f"ROI Center: ({roi.center[0]:.1f}, {roi.center[1]:.1f})",
                f"ROI Size: ({roi.axes[0]:.1f}, {roi.axes[1]:.1f})",
                f"ROI Angle: {roi.angle:.1f}°",
                f"Ellipticity: {roi.get_ellipticity():.2f}",
            ])
        
        # Draw status in top-left
        y_offset = 25
        for line in status_text:
            cv2.putText(frame, line, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, line, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
            y_offset += 25
        
        # Draw help if enabled
        if self.show_help:
            self._draw_help(frame)
    
    def _draw_help(self, frame: np.ndarray):
        """Draw help text on the frame."""
        h, w = frame.shape[:2]
        help_text = [
            "CONTROLS:",
            "Space: Play/Pause",
            "Tab: Next ROI",
            "Left Click: Move ROI center",
            "Arrow Keys: Fine move ROI",
            "R/T: Rotate ROI ±2°",
            "=/- : Resize ROI ±2%",
            "E/Shift+E: Adjust ellipticity ±2%",
            "N: Next frame",
            "P: Previous frame",
            "A: Process & analyze current frame & advance",
            "S: Save current results",
            "H: Toggle this help",
            "Q/Esc: Quit",
        ]
        
        # Draw help box background
        help_w = 300
        help_h = len(help_text) * 20 + 20
        start_x = w - help_w - 10
        start_y = 10
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (start_x, start_y), 
                     (start_x + help_w, start_y + help_h), 
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Draw help text
        y_offset = start_y + 20
        for line in help_text:
            cv2.putText(frame, line, (start_x + 10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            y_offset += 20
    
    def process_current_frame(self, method: str = "global", percentile: float = 70.0):
        """Process current frame and calculate light ratios for all ROIs."""
        frame = self.get_current_frame()
        if frame is None:
            print("Could not get current frame")
            return
        
        # Convert to grayscale for analysis
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        h, w = gray.shape
        video_time_sec = self.current_frame_idx / self.fps
        real_time_minutes = self.current_frame_idx * self.time_interval_minutes
        real_time_hours = real_time_minutes / 60.0
        
        print(f"\nProcessing frame {self.current_frame_idx} (video: {video_time_sec:.3f}s, real: {real_time_hours:.2f}h):")
        
        for roi in self.rois:
            # Create mask for current ROI
            mask = roi_to_mask((h, w), roi)
            
            # Calculate light ratio
            try:
                ratio, _ = adaptive_light_ratio(gray, mask, method=method, percentile=percentile)
                self.results[f"ROI {roi.roi_id + 1}"].append((video_time_sec, real_time_hours, ratio))
                print(f"  ROI {roi.roi_id + 1}: light ratio = {ratio:.4f}")
            except Exception as e:
                print(f"  ROI {roi.roi_id + 1}: Error calculating ratio - {e}")
                self.results[f"ROI {roi.roi_id + 1}"].append((video_time_sec, real_time_hours, 0.0))
    
    def run_interactive_session(self, method: str = "global", percentile: float = 70.0):
        """Run the main interactive ROI adjustment and processing session."""
        if not self.rois:
            print("No ROIs defined!")
            return
        
        window_name = "Video ROI Tracker - Press H for help"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        cv2.setMouseCallback(window_name, self.mouse_callback)
        
        print("\nInteractive session started!")
        print("Press 'H' to toggle help, 'Space' to start processing")
        
        # Start paused on first frame
        self.current_frame_idx = 0
        
        while True:
            frame = self.get_current_frame()
            if frame is None:
                print("End of video reached")
                break
            
            display_frame = self.draw_frame_with_rois(frame)
            cv2.imshow(window_name, display_frame)
            
            key = cv2.waitKey(30) & 0xFF
            
            # Handle key presses
            if key in (ord('q'), ord('Q'), 27):  # Quit
                break
            elif key == ord(' '):  # Play/Pause
                self.paused = not self.paused
                if not self.paused:
                    print("Processing started...")
                else:
                    print("Paused")
            elif key == 9:  # Tab - next ROI
                if self.rois:
                    self.current_roi_idx = (self.current_roi_idx + 1) % len(self.rois)
            elif key in (ord('h'), ord('H')):  # Toggle help
                self.show_help = not self.show_help
            elif key in (ord('n'), ord('N')):  # Next frame
                if self.current_frame_idx < self.total_frames - 1:
                    self.current_frame_idx += self.frame_step
                    if self.current_frame_idx >= self.total_frames:
                        self.current_frame_idx = self.total_frames - 1
                    print(f"Advanced to frame {self.current_frame_idx + 1}")
            elif key in (ord('p'), ord('P')):  # Previous frame
                if self.current_frame_idx > 0:
                    self.current_frame_idx -= self.frame_step
                    if self.current_frame_idx < 0:
                        self.current_frame_idx = 0
                    print(f"Back to frame {self.current_frame_idx + 1}")
            elif key in (ord('a'), ord('A')):  # Analyze current frame and advance
                self.process_current_frame(method, percentile)
                # Advance to next frame after processing
                if self.current_frame_idx < self.total_frames - 1:
                    self.current_frame_idx += self.frame_step
                    if self.current_frame_idx >= self.total_frames:
                        self.current_frame_idx = self.total_frames - 1
                    print(f"Advanced to frame {self.current_frame_idx + 1}")
                else:
                    print("Already at last frame")
            elif key in (ord('s'), ord('S')):  # Save results
                self.save_results()
            
            # ROI adjustment keys (only when paused)
            if self.paused and self.rois and 0 <= self.current_roi_idx < len(self.rois):
                roi = self.rois[self.current_roi_idx]
                
                # Arrow keys for fine movement
                if key == 82:  # Up arrow
                    roi.translate(0, -1)
                elif key == 84:  # Down arrow
                    roi.translate(0, 1)
                elif key == 81:  # Left arrow
                    roi.translate(-1, 0)
                elif key == 83:  # Right arrow
                    roi.translate(1, 0)
                elif key == ord('r'):  # Rotate clockwise (lowercase r)
                    roi.rotate(2.0)
                elif key == ord('t'):  # Rotate counter-clockwise (t key as alternative to Shift+R)
                    roi.rotate(-2.0)
                elif key == ord('='):  # Increase size
                    roi.resize(1.01)  # 2% increase
                elif key == ord('-'):  # Decrease size
                    roi.resize(0.99)  # 2% decrease
                elif key in (ord('e'), ord('E')):  # Adjust ellipticity
                    factor = 1.01 if key == ord('e') else 0.99
                    roi.adjust_ellipticity(factor)
            
            # Auto-advance when playing
            if not self.paused:
                # Process current frame
                self.process_current_frame(method, percentile)
                
                # Advance to next frame
                self.current_frame_idx += self.frame_step
                if self.current_frame_idx >= self.total_frames:
                    print("\nVideo processing completed!")
                    self.paused = True
                    break
        
        cv2.destroyAllWindows()
    
    def save_results(self, filename: Optional[str] = None):
        """Save current results to CSV."""
        if not self.results or not any(self.results.values()):
            print("No results to save")
            return
        
        if filename is None:
            filename = ask_save_csv(self.video_path)
            if not filename:
                print("Save cancelled")
                return
        
        try:
            self._write_results_csv(filename)
            print(f"Results saved to: {filename}")
        except Exception as e:
            print(f"Error saving results: {e}")
    
    def _write_results_csv(self, filename: str):
        """Write results to CSV file."""
        roi_names = list(self.results.keys())
        
        if not roi_names:
            raise ValueError("No ROI data to save")
        
        # Find maximum number of data points
        max_points = max(len(self.results[roi]) for roi in roi_names)
        
        if max_points == 0:
            raise ValueError("No data points to save")
        
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            
            # Write header
            writer.writerow(["video_time_sec", "real_time_hours"] + roi_names)
            
            # Write data
            for i in range(max_points):
                row = []
                video_time_sec = None
                real_time_hours = None
                
                # Get time from first available ROI data
                for roi_name in roi_names:
                    if i < len(self.results[roi_name]):
                        video_time_sec = self.results[roi_name][i][0]
                        real_time_hours = self.results[roi_name][i][1]
                        break
                
                if video_time_sec is None or real_time_hours is None:
                    continue
                
                row.append(f"{video_time_sec:.6f}")
                row.append(f"{real_time_hours:.6f}")
                
                # Get ratio for each ROI at this time point
                for roi_name in roi_names:
                    if i < len(self.results[roi_name]):
                        ratio = self.results[roi_name][i][2]  # Now the third element
                        row.append(f"{ratio:.6f}")
                    else:
                        row.append("")  # Empty if no data
                
                writer.writerow(row)
    
    def print_results_summary(self):
        """Print a summary of the analysis results."""
        if not self.results:
            print("No results to display")
            return
        
        print("\n" + "="*60)
        print("ANALYSIS RESULTS SUMMARY")
        print("="*60)
        
        for roi_name, data in self.results.items():
            if not data:
                print(f"\n{roi_name}: No data")
                continue
            
            video_times, real_times, ratios = zip(*data)
            print(f"\n{roi_name}:")
            print(f"  Data points: {len(data)}")
            print(f"  Video time range: {min(video_times):.3f}s - {max(video_times):.3f}s")
            print(f"  Real time range: {min(real_times):.3f}h - {max(real_times):.3f}h")
            print(f"  Light ratio range: {min(ratios):.4f} - {max(ratios):.4f}")
            print(f"  Average light ratio: {np.mean(ratios):.4f}")
    
    def cleanup(self):
        """Clean up resources."""
        if self.video_cap:
            self.video_cap.release()
        cv2.destroyAllWindows()


# ------------------------- Main Application -------------------------

def main():
    """Main application entry point."""
    print("Video ROI Tracker with Manual Adjustment")
    print("=" * 50)
    
    # Step 1: Video Selection
    print("\nStep 1: Select video file")
    video_path = ask_video_file()
    if not video_path:
        print("No video selected. Exiting.")
        return
    
    print(f"Selected video: {os.path.basename(video_path)}")
    
    # Step 2: Initialize tracker
    print("\nStep 2: Initialize video tracker")
    
    # Get frame step parameter
    try:
        frame_step_input = input("Process every N frames [default=5]: ").strip()
        frame_step = int(frame_step_input) if frame_step_input else 5
        frame_step = max(1, frame_step)  # Ensure minimum of 1
    except ValueError:
        frame_step = 5
    
    # Get time interval parameter for time-lapse
    try:
        time_interval_input = input("Time between pictures (minutes) [default=1.0]: ").strip()
        time_interval_minutes = float(time_interval_input) if time_interval_input else 1.0
        time_interval_minutes = max(0.01, time_interval_minutes)  # Ensure minimum of 0.01 minutes
    except ValueError:
        time_interval_minutes = 1.0
    
    tracker = VideoROITracker(video_path, frame_step, time_interval_minutes)
    
    if not tracker.initialize_video():
        print("Failed to initialize video. Exiting.")
        return
    
    print(f"Video initialized: {tracker.total_frames} frames at {tracker.fps:.1f} fps")
    print(f"Time-lapse settings: {time_interval_minutes:.1f} min/frame, total duration: {tracker.total_frames * time_interval_minutes / 60.0:.1f} hours")
    
    # Step 3: ROI Selection
    print("\nStep 3: ROI selection on first frame")
    first_frame = tracker.get_first_frame()
    if first_frame is None:
        print("Could not read first frame. Exiting.")
        tracker.cleanup()
        return
    
    # Get number of ROIs
    try:
        roi_count_input = input("How many ROIs to track? [default=4]: ").strip()
        roi_count = int(roi_count_input) if roi_count_input else 4
        roi_count = max(1, roi_count)  # Ensure minimum of 1
    except ValueError:
        roi_count = 4
    
    # Manual ROI selection
    polygons = manual_select_rois(first_frame, roi_count)
    if not polygons:
        print("No ROIs selected. Exiting.")
        tracker.cleanup()
        return
    
    tracker.initialize_rois_from_polygons(polygons)
    
    # Step 4: Configure analysis method
    print("\nStep 4: Using global threshold method")
    
    method = "global"
    try:
        threshold_input = input("Threshold value [0-255, default=70]: ").strip()
        percentile = float(threshold_input) if threshold_input else 70.0
        percentile = max(0, min(255, percentile))  # Ensure valid range
    except ValueError:
        percentile = 70.0
    
    print(f"Using method: {method} (threshold: {percentile})")
    
    # Step 5: Run interactive session
    print("\nStep 5: Starting interactive processing session")
    print("The video will start paused. Use controls to adjust ROIs and process frames.")
    
    try:
        tracker.run_interactive_session(method, percentile)
        
        # Step 6: Show results and save
        print("\nStep 6: Results summary")
        tracker.print_results_summary()
        
        # Ask to save results
        save_choice = input("\nSave results to CSV? (y/n) [default=n]: ").strip().lower()
        if save_choice == 'y':
            tracker.save_results()
        
    except KeyboardInterrupt:
        print("\nSession interrupted by user")
    except Exception as e:
        print(f"\nError during processing: {e}")
    finally:
        tracker.cleanup()
    
    print("\nSession completed. Thank you!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nProgram interrupted by user")
    except Exception as e:
        print(f"\nUnexpected error: {e}")
        sys.exit(1)