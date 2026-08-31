#!/usr/bin/env python3
import time
import cv2
import numpy as np
import pyrealsense2 as rs
import rospy
from geometry_msgs.msg import PoseStamped
import W_detectAPI
from collections import deque, namedtuple
import math

# 一個用來追蹤物件的簡易 Track 類別
Track = namedtuple("Track", ["id", "last_center", "hist", "miss_count"])

class YOLOPosePublisher:
    def __init__(self):
        rospy.init_node("yolo_pose_publisher")

        # 單一 topic，所有物件的 PoseStamped 都發到這裡
        self.pub = rospy.Publisher("/object_relative_pose", PoseStamped, queue_size=10)

        # RealSense pipeline
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        self.profile = self.pipeline.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.hole_filling = rs.hole_filling_filter()
        self.colorizer = rs.colorizer()

        # YOLO 初始化
        self.detector = W_detectAPI.DetectAPI(weights='gelan-c-det/best.pt',
                                              conf_thres=0.65)

        # 深度平滑參數
        self.window_size = 5
        self.threshold_mm = 100.0  # mm，兩幀允許最大變動
        self.match_thresh_px = 100  # px，同物件追蹤中心點最大距離

        # 物件追蹤列表
        self.tracks = []
        self.next_id = 0

        # 建立顯示視窗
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
        depth_img = np.asanyarray(filled.get_data())
        color_img = np.asanyarray(color_frame.get_data())
        return color_img, depth_img, depth_frame

    def run(self):
        rate = rospy.Rate(30)
        try:
            while not rospy.is_shutdown():
                color, depth_img, depth_frame = self.get_frames()
                if color is None:
                    continue

                # YOLO 偵測
                canvas, cls_ids, boxes, confs = self.detector.detect([color])
                depth_colorized = np.asanyarray(self.colorizer.colorize(depth_frame).get_data())

                detections = []
                for i, cls in enumerate(cls_ids):
                    x1, y1, x2, y2 = map(int, boxes[i])
                    ux = (x1 + x2)//2
                    uy = (y1 + y2)//2
                    dist = depth_frame.get_distance(ux, uy)
                    if dist == 0.0:
                        continue
                    xyz = rs.rs2_deproject_pixel_to_point(
                        depth_frame.profile.as_video_stream_profile().intrinsics,
                        (ux, uy), dist)
                    xyz_mm = [coord*1000.0 for coord in xyz]
                    detections.append({
                        "center": (ux, uy),
                        "xyz_mm": xyz_mm,
                        "box": (x1, y1, x2, y2),
                        "class": cls
                    })

                # 1. 物件追蹤：將 detections 分配給現有 tracks 或新建
                assignments = {}  # det_idx -> track_idx
                used_tracks = set()
                for di, det in enumerate(detections):
                    ux, uy = det["center"]
                    best_t, best_dist = None, None
                    for ti, tr in enumerate(self.tracks):
                        tx, ty = tr.last_center
                        d = math.hypot(ux-tx, uy-ty)
                        if d < self.match_thresh_px and (best_dist is None or d<best_dist):
                            best_t, best_dist = ti, d
                    if best_t is not None and best_dist < self.match_thresh_px:
                        assignments[di] = best_t
                        used_tracks.add(best_t)
                    else:
                        # 新 track
                        new_hist = deque(maxlen=self.window_size)
                        self.tracks.append(Track(id=self.next_id, last_center=det["center"],
                                                 hist=new_hist, miss_count=0))
                        assignments[di] = len(self.tracks)-1
                        self.next_id += 1

                # 更新每個 track：深度平滑與發布
                for di, ti in assignments.items():
                    det = detections[di]
                    tr = self.tracks[ti]
                    ux, uy = det["center"]
                    xyz_mm = det["xyz_mm"]
                    hist = tr.hist

                    # 過濾異常深度
                    if hist and any(abs(xyz_mm[j]-hist[-1][j])>self.threshold_mm for j in range(3)):
                        continue
                    hist.append(xyz_mm)

                    # 更新 track 狀態
                    self.tracks[ti] = Track(id=tr.id, last_center=det["center"],
                                             hist=hist, miss_count=0)

                    # 如果至少有一筆就平均並發布
                    if hist:
                        avg = [sum(vals)/len(vals) for vals in zip(*hist)]
                        self.publish_pose(avg, tr.id)

                        # 在畫面上標示
                        x1,y1,x2,y2 = det["box"]
                        label = f"ID{tr.id}:{self.detector.names[det['class']]} {confs[di]:.2f}"
                        cv2.rectangle(depth_colorized, (x1,y1), (x2,y2), (0,255,128), 2)
                        cv2.putText(canvas, label, (x1, y1-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 2)
                        cv2.circle(canvas, det["center"], 4, (0,0,255), -1)
                        cv2.putText(canvas, f"{avg}", (ux+10, uy+10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)

                # 移除過久未匹配的 tracks
                for ti, tr in enumerate(self.tracks):
                    if ti not in used_tracks:
                        miss = tr.miss_count + 1
                        if miss > self.window_size:
                            self.tracks[ti] = tr._replace(miss_count=miss)
                self.tracks = [tr for tr in self.tracks if tr.miss_count <= self.window_size]

                # 顯示視窗
                cv2.putText(canvas, f"Tracks: {len(self.tracks)}", (10,20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                cv2.imshow('RGB Detection', canvas)
                cv2.imshow('Depth Detection', depth_colorized)

                # 按鍵：q 或 Esc 離開
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    rospy.signal_shutdown("User Exit")
                    break

                rate.sleep()

        finally:
            self.pipeline.stop()
            cv2.destroyAllWindows()

    def publish_pose(self, xyz_mm, track_id):
        pose = PoseStamped()
        pose.header.stamp = rospy.Time.now()
        pose.header.frame_id = "camera_depth_optical_frame"
        pose.header.seq = track_id           # 利用 seq 欄位標示 track ID
        pose.pose.position.x = xyz_mm[0]/1000.0
        pose.pose.position.y = xyz_mm[1]/1000.0
        pose.pose.position.z = xyz_mm[2]/1000.0
        pose.pose.orientation.w = 1.0
        self.pub.publish(pose)
        rospy.loginfo(f"[ID{track_id}] pose {pose.pose.position}")

if __name__ == "__main__":
    try:
        node = YOLOPosePublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass
