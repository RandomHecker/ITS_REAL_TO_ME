#!/usr/bin/env python3
import time
import cv2
import numpy as np
import pyrealsense2 as rs
import rospy
from geometry_msgs.msg import PoseStamped
import W_detectAPI
from collections import deque
import torch

from yolox.tracker.byte_tracker import BYTETracker
from argparse import Namespace

class YOLOPosePublisher:
    def __init__(self):
        rospy.init_node("yolo_pose_publisher")
        self.pub = rospy.Publisher("/object_relative_pose", PoseStamped, queue_size=10)

        # RealSense 初始化
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.profile = self.pipeline.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.hole_filling = rs.hole_filling_filter()
        self.colorizer = rs.colorizer()

        # YOLOv9 偵測器
        self.detector = W_detectAPI.DetectAPI(weights='runs/train/exp5/weights/best.pt',
                                              conf_thres=0.65)

        # ByteTrack 初始化
        self.tracker = BYTETracker(
            args=Namespace(
                track_thresh=0.10,
                match_thresh=0.85,
                buffer_size=60,
                track_buffer=60,
                min_box_area=100,
                mot20=False
            ),
            frame_rate=30
        )

        self.track_histories = {}

        cv2.namedWindow('RGB Detection', cv2.WINDOW_NORMAL)
        cv2.namedWindow('Depth Detection', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('RGB Detection', 768, 576)
        cv2.resizeWindow('Depth Detection', 768, 576)

    def get_frames(self):
        frames = self.pipeline.wait_for_frames()
        aligned = self.align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        if not depth_frame or not color_frame:
            return None, None, None
        filled = self.hole_filling.process(depth_frame)
        return (np.asanyarray(color_frame.get_data()),
                np.asanyarray(filled.get_data()),
                depth_frame)

    def run(self):
        rate = rospy.Rate(30)
        camera_frame = "camera_depth_optical_frame"
        try:
            while not rospy.is_shutdown():
                color, depth_img, depth_frame = self.get_frames()
                if color is None:
                    continue

                # YOLO 偵測
                canvas, cls_ids, boxes, confs = self.detector.detect([color])
                depth_colorized = np.asanyarray(self.colorizer.colorize(depth_frame).get_data())

                # Debug 分數
                for idx, (box, score) in enumerate(zip(boxes, confs)):
                    val = score.detach().cpu().item() if isinstance(score, torch.Tensor) else float(score)
                    print(f"[Det] #{idx} box={box} score={val:.3f}")

                # 轉純 Python
                boxes = [tuple(map(int, b)) for b in boxes]
                confs = [float(c.detach().cpu().item()) if isinstance(c, torch.Tensor) else float(c)
                         for c in confs]

                # 準備 tlbr+score
                dets = []
                for (x1,y1,x2,y2), score in zip(boxes, confs):
                    if score >= self.tracker.args.track_thresh:
                        dets.append([x1, y1, x2, y2, score])
                dets_np = np.array(dets, dtype=np.float32).reshape(-1,5) if dets else np.zeros((0,5),dtype=np.float32)

                # ByteTrack update
                online_targets = self.tracker.update(
                    dets_np,
                    [color.shape[0], color.shape[1]],
                    [color.shape[0], color.shape[1]]
                )
                print(f"[Debug] Detections: {len(dets_np)} | Tracks: {len(online_targets)}")

                # 處理每個 track：畫框 + 發 PoseStamped (只寫 frame_id = camera_frame|track_id)
                for track in online_targets:
                    if not track.is_activated:
                        continue
                    x1, y1, x2, y2 = map(int, track.tlbr)
                    cx, cy = (x1+x2)//2, (y1+y2)//2
                    dist = depth_frame.get_distance(cx, cy)
                    if dist == 0.0:
                        continue
                    xyz = rs.rs2_deproject_pixel_to_point(
                        depth_frame.profile.as_video_stream_profile().intrinsics,
                        (cx, cy), dist)
                    xyz_mm = [coord*1000.0 for coord in xyz]

                    tid = track.track_id
                    if tid not in self.track_histories:
                        self.track_histories[tid] = deque(maxlen=5)
                    hist = self.track_histories[tid]
                    if hist and any(abs(xyz_mm[i]-hist[-1][i])>100.0 for i in range(3)):
                        continue
                    hist.append(xyz_mm)
                    avg = [sum(v)/len(v) for v in zip(*hist)]

                    # publish (orientation 用 identity, spawn_model 會改寫成 world-up)
                    pose = PoseStamped()
                    pose.header.stamp = rospy.Time.now()
                    pose.header.frame_id = f"{camera_frame}|{tid}"
                    pose.pose.position.x = avg[0]/1000.0
                    pose.pose.position.y = avg[1]/1000.0
                    pose.pose.position.z = avg[2]/1000.0
                    pose.pose.orientation.x = 0.0
                    pose.pose.orientation.y = 0.0
                    pose.pose.orientation.z = 0.0
                    pose.pose.orientation.w = 1.0
                    self.pub.publish(pose)

                    # 畫框
                    cv2.rectangle(depth_colorized, (x1, y1), (x2, y2), (255, 255, 255), 2)
                    cv2.putText(depth_colorized, f"ID{tid}", (x1, y1 - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                cv2.putText(depth_colorized, f"Tracks: {len(online_targets)}", (10,20),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255, 255, 255),2)
                cv2.imshow('RGB Detection', canvas)
                cv2.imshow('Depth Detection', depth_colorized)

                if cv2.waitKey(1)&0xFF in (ord('q'),27):
                    rospy.signal_shutdown("User Exit")
                    break

                rate.sleep()
        finally:
            self.pipeline.stop()
            cv2.destroyAllWindows()

if __name__=="__main__":
    try:
        YOLOPosePublisher().run()
    except rospy.ROSInterruptException:
        pass