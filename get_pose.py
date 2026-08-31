#!/usr/bin/env python3

import argparse
import json
import signal
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pyrealsense2 as rs
import rospy
from std_msgs.msg import String


REPO_ROOT = Path("/home/hsuanhao/ITS_REAL_TO_ME")
ULTRALYTICS_ROOT = REPO_ROOT / "ultralytics"
if str(ULTRALYTICS_ROOT) not in sys.path:
    sys.path.insert(0, str(ULTRALYTICS_ROOT))

from ultralytics import YOLO  # noqa: E402


DEFAULT_MODEL = REPO_ROOT / "ultralytics" / "runs" / "detect" / "train4" / "weights" / "reducer_tool.pt"
DEFAULT_TRACKER = REPO_ROOT / "ultralytics" / "ultralytics" / "cfg" / "trackers" / "bytetrack.yaml"
DEFAULT_TOPIC = "/tracked_objects"
DEFAULT_CAMERA_FRAME = "camera_color_optical_frame"
DEFAULT_WINDOW_NAME = "YOLO + ByteTrack + RealSense D455"

CLASS_NAMES = {
    0: "adjustable_wrench",
    1: "box",
    2: "gear_subassembly",
    3: "hammer",
    4: "harmonic_drive",
    5: "pliers",
    6: "screwdriver",
    7: "spirit_level",
    8: "spur_gear",
    9: "tape_measure",
    10: "wave_generator",
}


@dataclass
class TrackedObject:
    tracker_id: int
    class_id: int
    class_name: str
    confidence: float
    position_m: Optional[Dict[str, float]]
    raw_position_m: Optional[Dict[str, float]]
    bbox_xyxy: List[int]
    last_seen_ros: float
    last_seen_iso: str
    status: str
    used_fallback: bool


@dataclass
class TrackState:
    smoothed_position_m: Optional[Dict[str, float]] = None
    last_raw_position_m: Optional[Dict[str, float]] = None
    last_valid_ros: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Track objects with YOLO + ByteTrack and publish 3D positions to ROS.")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Path to the YOLO weights.")
    parser.add_argument("--tracker", type=str, default=str(DEFAULT_TRACKER), help="Path to the ByteTrack YAML.")
    parser.add_argument("--topic", type=str, default=DEFAULT_TOPIC, help="ROS topic name for JSON output.")
    parser.add_argument("--camera-frame", type=str, default=DEFAULT_CAMERA_FRAME, help="Frame ID used in the payload.")
    parser.add_argument("--width", type=int, default=640, help="RealSense color/depth stream width.")
    parser.add_argument("--height", type=int, default=480, help="RealSense color/depth stream height.")
    parser.add_argument("--fps", type=int, default=30, help="RealSense stream FPS.")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO IoU threshold.")
    parser.add_argument("--depth-min", type=float, default=0.10, help="Minimum valid depth in meters.")
    parser.add_argument("--depth-max", type=float, default=2.50, help="Maximum valid depth in meters.")
    parser.add_argument(
        "--close-warning-depth",
        type=float,
        default=0.18,
        help="Show a warning when an object is closer than this depth in meters.",
    )
    parser.add_argument(
        "--center-ratio",
        type=float,
        default=0.4,
        help="Use the center portion of each bbox to compute median depth. Range should be in (0, 1].",
    )
    parser.add_argument(
        "--stale-timeout",
        type=float,
        default=1.0,
        help="Keep objects in the published cache for this many seconds after they disappear.",
    )
    parser.add_argument(
        "--position-jump-thresh",
        type=float,
        default=0.15,
        help="Reject position updates whose 3D distance from the last stable pose exceeds this threshold in meters.",
    )
    parser.add_argument(
        "--depth-jump-thresh",
        type=float,
        default=0.12,
        help="Reject updates whose z distance changes more than this threshold in meters in one frame.",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=0.35,
        help="Exponential smoothing factor for stable position updates. Larger is more responsive.",
    )
    parser.add_argument(
        "--use-depth-filters",
        action="store_true",
        help="Enable RealSense spatial/temporal/hole-filling filters before depth-to-position estimation.",
    )
    parser.add_argument("--device", type=str, default="0", help='Ultralytics device, e.g. "0" or "cpu".')
    parser.add_argument("--window-name", type=str, default=DEFAULT_WINDOW_NAME, help="OpenCV window title.")
    return parser.parse_args()


def ros_time_to_iso(stamp: rospy.Time) -> str:
    return datetime.fromtimestamp(stamp.to_sec(), tz=timezone.utc).isoformat()


def clamp_bbox(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> List[int]:
    return [
        int(np.clip(round(x1), 0, width - 1)),
        int(np.clip(round(y1), 0, height - 1)),
        int(np.clip(round(x2), 0, width - 1)),
        int(np.clip(round(y2), 0, height - 1)),
    ]


def compute_depth_roi(bbox_xyxy: List[int], shape: tuple, center_ratio: float) -> List[int]:
    x1, y1, x2, y2 = bbox_xyxy
    width = max(x2 - x1, 1)
    height = max(y2 - y1, 1)
    ratio = float(np.clip(center_ratio, 0.05, 1.0))
    crop_w = max(int(width * ratio), 1)
    crop_h = max(int(height * ratio), 1)
    cx = x1 + width // 2
    cy = y1 + height // 2
    rx1 = max(cx - crop_w // 2, 0)
    ry1 = max(cy - crop_h // 2, 0)
    rx2 = min(rx1 + crop_w, shape[1])
    ry2 = min(ry1 + crop_h, shape[0])
    return [rx1, ry1, rx2, ry2]


def estimate_position(
    bbox_xyxy: List[int],
    depth_m: np.ndarray,
    intrinsics: rs.intrinsics,
    depth_min: float,
    depth_max: float,
    center_ratio: float,
) -> Optional[Dict[str, float]]:
    rx1, ry1, rx2, ry2 = compute_depth_roi(bbox_xyxy, depth_m.shape, center_ratio)
    depth_roi = depth_m[ry1:ry2, rx1:rx2]
    if depth_roi.size == 0:
        return None

    valid = depth_roi[(depth_roi >= depth_min) & (depth_roi <= depth_max) & np.isfinite(depth_roi)]
    if valid.size == 0:
        return None

    depth_value = float(np.median(valid))
    x1, y1, x2, y2 = bbox_xyxy
    center_u = float((x1 + x2) * 0.5)
    center_v = float((y1 + y2) * 0.5)
    point_xyz = rs.rs2_deproject_pixel_to_point(intrinsics, [center_u, center_v], depth_value)
    return {
        "x": float(point_xyz[0]),
        "y": float(point_xyz[1]),
        "z": float(point_xyz[2]),
    }


def position_distance(a: Dict[str, float], b: Dict[str, float]) -> float:
    return float(np.sqrt((a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 + (a["z"] - b["z"]) ** 2))


def smooth_position(previous: Dict[str, float], current: Dict[str, float], alpha: float) -> Dict[str, float]:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return {
        "x": previous["x"] * (1.0 - alpha) + current["x"] * alpha,
        "y": previous["y"] * (1.0 - alpha) + current["y"] * alpha,
        "z": previous["z"] * (1.0 - alpha) + current["z"] * alpha,
    }


def get_status_style(status: str) -> tuple:
    if status == "ok":
        return (0, 255, 255), ""
    if status == "too_close":
        return (0, 165, 255), "TOO CLOSE"
    if status == "depth_invalid":
        return (0, 0, 255), "DEPTH INVALID"
    if status == "jump_hold":
        return (0, 0, 255), "DEPTH JUMP"
    return (255, 255, 255), status.upper()


def draw_position(
    frame: np.ndarray,
    bbox_xyxy: List[int],
    tracker_id: int,
    position_m: Optional[Dict[str, float]],
    status: str,
    used_fallback: bool,
) -> None:
    x1, y1, x2, y2 = bbox_xyxy
    color, status_text = get_status_style(status)
    if position_m is None:
        label = f"ID {tracker_id} | depth unavailable"
    else:
        label = f"ID {tracker_id} | x={position_m['x']:.3f} y={position_m['y']:.3f} z={position_m['z']:.3f} m"
    if status_text:
        label = f"{label} | {status_text}"
    if used_fallback:
        label = f"{label} | HOLD"
    text_y = y2 + 18 if y2 + 18 < frame.shape[0] else max(y1 - 10, 20)
    cv2.putText(frame, label, (x1, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)


class YoloByteTrackRosNode:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.running = True
        self.publisher = rospy.Publisher(args.topic, String, queue_size=10)
        self.model = YOLO(args.model)
        self.tracked_cache: Dict[int, TrackedObject] = {}
        self.track_states: Dict[int, TrackState] = {}

        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        self.config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        self.align = rs.align(rs.stream.color)
        self.profile = self.pipeline.start(self.config)

        depth_sensor = self.profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()

        color_stream = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
        self.intrinsics = color_stream.get_intrinsics()
        self.spatial_filter = rs.spatial_filter()
        self.temporal_filter = rs.temporal_filter()
        self.hole_filling_filter = rs.hole_filling_filter()
        self.spatial_filter.set_option(rs.option.filter_magnitude, 2)
        self.spatial_filter.set_option(rs.option.filter_smooth_alpha, 0.5)
        self.spatial_filter.set_option(rs.option.filter_smooth_delta, 20)
        self.temporal_filter.set_option(rs.option.filter_smooth_alpha, 0.4)
        self.temporal_filter.set_option(rs.option.filter_smooth_delta, 20)

        rospy.loginfo("Loaded model: %s", args.model)
        rospy.loginfo("Publishing tracked objects to: %s", args.topic)
        rospy.loginfo("RealSense depth scale: %.8f m/unit", self.depth_scale)

    def shutdown(self) -> None:
        if not self.running:
            return
        self.running = False
        try:
            self.pipeline.stop()
        except Exception:
            pass
        cv2.destroyAllWindows()

    def fetch_aligned_frames(self) -> tuple[np.ndarray, np.ndarray]:
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Failed to get aligned color/depth frames from RealSense.")
        if self.args.use_depth_filters:
            depth_frame = self.spatial_filter.process(depth_frame)
            depth_frame = self.temporal_filter.process(depth_frame)
            depth_frame = self.hole_filling_filter.process(depth_frame)
        color = np.asanyarray(color_frame.get_data())
        depth_raw = np.asanyarray(depth_frame.get_data())
        depth_m = depth_raw.astype(np.float32) * self.depth_scale
        return color, depth_m

    def stabilize_position(
        self,
        tracker_id: int,
        raw_position_m: Optional[Dict[str, float]],
        stamp: rospy.Time,
    ) -> tuple[Optional[Dict[str, float]], str, bool]:
        state = self.track_states.setdefault(tracker_id, TrackState())

        if raw_position_m is None:
            if state.smoothed_position_m is not None:
                return state.smoothed_position_m, "depth_invalid", True
            return None, "depth_invalid", False

        if raw_position_m["z"] <= self.args.close_warning_depth:
            state.last_raw_position_m = raw_position_m
            state.smoothed_position_m = raw_position_m if state.smoothed_position_m is None else smooth_position(
                state.smoothed_position_m, raw_position_m, self.args.ema_alpha
            )
            state.last_valid_ros = stamp.to_sec()
            return state.smoothed_position_m, "too_close", False

        if state.smoothed_position_m is not None:
            delta_3d = position_distance(raw_position_m, state.smoothed_position_m)
            delta_z = abs(raw_position_m["z"] - state.smoothed_position_m["z"])
            if delta_3d > self.args.position_jump_thresh or delta_z > self.args.depth_jump_thresh:
                return state.smoothed_position_m, "jump_hold", True
            state.smoothed_position_m = smooth_position(state.smoothed_position_m, raw_position_m, self.args.ema_alpha)
        else:
            state.smoothed_position_m = raw_position_m

        state.last_raw_position_m = raw_position_m
        state.last_valid_ros = stamp.to_sec()
        return state.smoothed_position_m, "ok", False

    def update_tracks(self, result, depth_m: np.ndarray, stamp: rospy.Time) -> List[TrackedObject]:
        active_tracks: List[TrackedObject] = []
        boxes = result.boxes
        if boxes is None or not boxes.is_track or len(boxes) == 0:
            return active_tracks

        xyxy = boxes.xyxy.cpu().numpy()
        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        height, width = depth_m.shape
        for bbox, track_id, class_id, confidence in zip(xyxy, track_ids, class_ids, confidences):
            tracker_id = int(track_id)
            bbox_xyxy = clamp_bbox(bbox[0], bbox[1], bbox[2], bbox[3], width, height)
            raw_position_m = estimate_position(
                bbox_xyxy=bbox_xyxy,
                depth_m=depth_m,
                intrinsics=self.intrinsics,
                depth_min=self.args.depth_min,
                depth_max=self.args.depth_max,
                center_ratio=self.args.center_ratio,
            )
            position_m, status, used_fallback = self.stabilize_position(tracker_id, raw_position_m, stamp)
            tracked = TrackedObject(
                tracker_id=tracker_id,
                class_id=int(class_id),
                class_name=CLASS_NAMES.get(int(class_id), str(int(class_id))),
                confidence=float(confidence),
                position_m=position_m,
                raw_position_m=raw_position_m,
                bbox_xyxy=bbox_xyxy,
                last_seen_ros=stamp.to_sec(),
                last_seen_iso=ros_time_to_iso(stamp),
                status=status,
                used_fallback=used_fallback,
            )
            self.tracked_cache[tracked.tracker_id] = tracked
            active_tracks.append(tracked)
        return active_tracks

    def prune_stale_tracks(self, now_sec: float) -> None:
        stale_ids = [
            tracker_id
            for tracker_id, tracked in self.tracked_cache.items()
            if (now_sec - tracked.last_seen_ros) > self.args.stale_timeout
        ]
        for tracker_id in stale_ids:
            self.tracked_cache.pop(tracker_id, None)
            self.track_states.pop(tracker_id, None)

    def publish_tracks(self, stamp: rospy.Time) -> None:
        payload = {
            "header": {
                "stamp": stamp.to_sec(),
                "stamp_iso": ros_time_to_iso(stamp),
                "frame_id": self.args.camera_frame,
            },
            "objects": [
                {
                    "tracker_id": tracked.tracker_id,
                    "class_id": tracked.class_id,
                    "class_name": tracked.class_name,
                    "confidence": tracked.confidence,
                    "position_m": tracked.position_m,
                    "raw_position_m": tracked.raw_position_m,
                    "bbox_xyxy": tracked.bbox_xyxy,
                    "last_seen": tracked.last_seen_ros,
                    "last_seen_iso": tracked.last_seen_iso,
                    "status": tracked.status,
                    "used_fallback": tracked.used_fallback,
                }
                for tracked in sorted(self.tracked_cache.values(), key=lambda item: item.tracker_id)
            ],
        }
        self.publisher.publish(String(data=json.dumps(payload, ensure_ascii=True)))

    def annotate_frame(self, plotted_frame: np.ndarray, active_tracks: List[TrackedObject]) -> np.ndarray:
        frame = plotted_frame.copy()
        for tracked in active_tracks:
            draw_position(
                frame,
                tracked.bbox_xyxy,
                tracked.tracker_id,
                tracked.position_m,
                tracked.status,
                tracked.used_fallback,
            )
        cv2.putText(
            frame,
            f"Published objects: {len(self.tracked_cache)}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Press q to quit",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return frame

    def run(self) -> None:
        cv2.namedWindow(self.args.window_name, cv2.WINDOW_NORMAL)
        while self.running and not rospy.is_shutdown():
            color, depth_m = self.fetch_aligned_frames()
            results = self.model.track(
                source=color,
                persist=True,
                tracker=self.args.tracker,
                conf=self.args.conf,
                iou=self.args.iou,
                device=self.args.device,
                verbose=False,
            )
            result = results[0]
            stamp = rospy.Time.now()

            active_tracks = self.update_tracks(result, depth_m, stamp)
            self.prune_stale_tracks(stamp.to_sec())
            self.publish_tracks(stamp)

            plotted = result.plot()
            annotated = self.annotate_frame(plotted, active_tracks)
            cv2.imshow(self.args.window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                rospy.loginfo("Exit requested from OpenCV window.")
                break


def main() -> None:
    args = parse_args()
    rospy.init_node("yolo_bytetrack_realsense_publisher", anonymous=False)

    node = YoloByteTrackRosNode(args)

    def handle_signal(signum, _frame) -> None:
        rospy.loginfo("Received signal %s, shutting down.", signum)
        node.shutdown()
        rospy.signal_shutdown(f"signal {signum}")

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    rospy.on_shutdown(node.shutdown)

    try:
        node.run()
    finally:
        node.shutdown()


if __name__ == "__main__":
    main()
