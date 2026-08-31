#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import json
from dataclasses import dataclass

# -----------------------------
# 設定: 依需求調整
# -----------------------------
ROS_ENABLED = True
DUMMY_MODE = False  # 沒有 ROS 的純 UI 測試

IMAGE_TOPIC = "/virtual_env/image"
CHAT_PUB_TOPIC = "/user_order"
REPLY_SUB_TOPIC = "/gpt_arrange_tasks"

TASK_CONFIRM_TOPIC = "/task_confirmed"
TASK_LIST_TOPIC = "/task_list"
# STOP_END_TOPIC = "/true_stop"
STOP_END_TOPIC = "/stop_end"

BATTERY_ALERT_TOPIC = "/battery_low"
OBSTACLE_ALERT_TOPIC = "/obstacle_detected"
CUSTOM_ALERT_TOPIC = "/custom_alert"
SYSTEM_MSG_TOPIC = "/system_message"

# -----------------------------
# 確保 /opt/ros/noetic 的 Python 模組在 sys.path
# -----------------------------
ros_distro = os.environ.get("ROS_DISTRO", "noetic")
ros_py_path = f"/opt/ros/{ros_distro}/lib/python3/dist-packages"
if ros_py_path not in sys.path:
    sys.path.append(ros_py_path)

# -----------------------------
# 嘗試載入 Qt
# -----------------------------
try:
    from python_qt_binding.QtCore import Qt, QSize, Signal as pyqtSignal, QThread, QTimer
    from python_qt_binding.QtGui import QFont, QPixmap, QImage
    from python_qt_binding.QtWidgets import (
        QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QLineEdit,
        QPushButton, QScrollArea, QSizePolicy, QFrame, QSplitter, QMessageBox,
        QFileDialog
    )
    QT_BINDING_OK = True
except Exception:
    from PyQt5.QtCore import Qt, QSize, pyqtSignal, QThread, QTimer
    from PyQt5.QtGui import QFont, QPixmap, QImage
    from PyQt5.QtWidgets import (
        QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QLineEdit,
        QPushButton, QScrollArea, QSizePolicy, QFrame, QSplitter, QMessageBox,
        QFileDialog
    )
    QT_BINDING_OK = False

# -----------------------------
# 嘗試載入 ROS
# -----------------------------
ROS_OK = False
if ROS_ENABLED:
    try:
        import rospy
        from sensor_msgs.msg import Image as RosImage
        from std_msgs.msg import String as RosString
        from std_msgs.msg import Bool
        from cv_bridge import CvBridge
        ROS_OK = True
    except Exception as e:
        print("[WARN] ROS 模組載入失敗:", e)
        ROS_OK = False

# -----------------------------
# 嘗試載入 RViz 嵌入（可選）
# -----------------------------
RVIZ_OK = False
rvizb = None
try:
    from rviz import bindings as rvizb
    RVIZ_OK = hasattr(rvizb, "VisualizationFrame")
    print("[DEBUG] rviz file:", getattr(rvizb, "__file__", None))
    print("[DEBUG] RVIZ_OK:", RVIZ_OK)
except Exception as e:
    print("[DEBUG] import rviz failed:", e)
    RVIZ_OK = False


# -----------------------------
# 工具函式：從子任務生成大任務標題
# -----------------------------
def generate_task_title(subtasks: list) -> str:
    if not subtasks:
        return "Task"

    item = None
    destination = None

    for t in subtasks:
        text = str(t).strip().lower()

        if "pick up" in text:
            item = text.replace("pick up", "").strip()

        if "move to" in text:
            destination = text.replace("move to", "").strip()

        if "place" in text and not destination:
            place_target = text.replace("place", "").strip()
            if place_target:
                destination = place_target

    if item and destination:
        if not item.startswith("the "):
            return f"take the {item} to {destination}"
        return f"take {item} to {destination}"

    if item:
        if not item.startswith("the "):
            return f"handle the {item}"
        return f"handle {item}"

    if destination:
        return f"go to {destination}"

    return "Execute task sequence"


# -----------------------------
# 泡泡訊息資料結構
# -----------------------------
@dataclass
class ChatMessage:
    text: str
    sender: str  # 'user', 'LLM', 'bot', 'system'


# -----------------------------
# 左上：異常狀態
# -----------------------------
class AlertCard(QFrame):
    clicked = pyqtSignal()

    def __init__(self, title: str, icon: str = "●"):
        super().__init__()
        self.title_text = title
        self.active = False
        self.blink_on = False
        self.state_text = "normal"

        self.setObjectName("alertCard")
        self.setMinimumHeight(95)
        self.setCursor(Qt.PointingHandCursor)

        self.blink_timer = QTimer(self)
        self.blink_timer.timeout.connect(self._toggle_blink)

        v = QVBoxLayout(self)
        v.setContentsMargins(12, 10, 12, 10)
        v.setSpacing(6)

        self.icon_label = QLabel(icon)
        self.icon_label.setProperty("class", "icon")
        self.icon_label.setAlignment(Qt.AlignCenter)

        self.name_label = QLabel(title)
        self.name_label.setProperty("class", "name")
        self.name_label.setAlignment(Qt.AlignCenter)
        self.name_label.setWordWrap(True)

        self.state_label = QLabel("normal")
        self.state_label.setProperty("class", "state")
        self.state_label.setAlignment(Qt.AlignCenter)

        v.addWidget(self.icon_label)
        v.addWidget(self.name_label)
        v.addWidget(self.state_label)

        self._apply_normal_style()

    def set_title(self, title: str):
        self.title_text = title
        self.name_label.setText(title)

    def set_active(self, active: bool, state_text: str = None):
        self.active = active
        self.state_text = state_text if state_text else ("alarm" if active else "normal")
        self.state_label.setText(self.state_text)

        if active:
            self.start_blink()
        else:
            self.stop_blink()
            self._apply_normal_style()

    def start_blink(self):
        self.blink_on = False
        if not self.blink_timer.isActive():
            self.blink_timer.start(400)
        self._toggle_blink()

    def stop_blink(self):
        self.blink_timer.stop()
        self.blink_on = False

    def reset(self):
        self.active = False
        self.state_text = "normal"
        self.state_label.setText("normal")
        self.stop_blink()
        self._apply_normal_style()

    def _toggle_blink(self):
        if not self.active:
            return
        self.blink_on = not self.blink_on
        if self.blink_on:
            self._apply_alert_style_bright()
        else:
            self._apply_alert_style_dim()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.reset()
            self.clicked.emit()
        super().mousePressEvent(event)

    def _apply_normal_style(self):
        self.setStyleSheet("""
        QFrame#alertCard {
            background: #F5F5F5;
            border: 1px solid #E0E0E0;
            border-radius: 14px;
        }
        QLabel[class="name"] {
            font-size: 14px;
            font-weight: 600;
            color: #37474F;
        }
        QLabel[class="icon"] {
            font-size: 24px;
            font-weight: 700;
            color: #90A4AE;
        }
        QLabel[class="state"] {
            font-size: 12px;
            color: #78909C;
        }
        """)

    def _apply_alert_style_bright(self):
        self.setStyleSheet("""
        QFrame#alertCard {
            background: #FFF3E0;
            border: 3px solid #FF3D00;
            border-radius: 14px;
        }
        QLabel[class="name"] {
            font-size: 14px;
            font-weight: 700;
            color: #BF360C;
        }
        QLabel[class="icon"] {
            font-size: 24px;
            font-weight: 700;
            color: #FF3D00;
        }
        QLabel[class="state"] {
            font-size: 12px;
            color: #E64A19;
        }
        """)

    def _apply_alert_style_dim(self):
        self.setStyleSheet("""
        QFrame#alertCard {
            background: #FFCDD2;
            border: 2px solid #E57373;
            border-radius: 14px;
        }
        QLabel[class="name"] {
            font-size: 14px;
            font-weight: 700;
            color: #B71C1C;
        }
        QLabel[class="icon"] {
            font-size: 24px;
            font-weight: 700;
            color: #C62828;
        }
        QLabel[class="state"] {
            font-size: 12px;
            color: #C62828;
        }
        """)


class AlertPanel(QWidget):
    alertCleared = pyqtSignal(str)

    def __init__(self):
        super().__init__()

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QLabel("異常狀態")
        header.setStyleSheet("""
            padding:8px 12px;
            background:#FAFAFA;
            border-bottom:1px solid #E0E0E0;
            font-weight:600;
            color:#263238;
        """)
        root.addWidget(header)

        row = QHBoxLayout()
        row.setSpacing(10)

        self.card_battery = AlertCard("battery", "🔋")
        self.card_obstacle = AlertCard("obstacle", "⚠️")
        self.card_custom = AlertCard("localization", "📍")

        row.addWidget(self.card_battery, 1)
        row.addWidget(self.card_obstacle, 1)
        row.addWidget(self.card_custom, 1)

        root.addLayout(row)

        self.card_battery.clicked.connect(lambda: self.alertCleared.emit("battery"))
        self.card_obstacle.clicked.connect(lambda: self.alertCleared.emit("obstacle"))
        self.card_custom.clicked.connect(lambda: self.alertCleared.emit("localization"))

    def set_battery_alert(self, active: bool):
        self.card_battery.set_active(active, "low battery" if active else "normal")

    def set_obstacle_alert(self, active: bool):
        self.card_obstacle.set_active(active, "obstacle alert" if active else "normal")

    def set_custom_alert(self, active: bool, label: str = "alarm!!!"):
        self.card_custom.set_active(active, label if active else "normal")

    def set_custom_title(self, title: str):
        self.card_custom.set_title(title)


# -----------------------------
# 泡泡對話元件
# -----------------------------
class BubbleLabel(QLabel):
    def __init__(self, text: str, sender: str):
        super().__init__(text)
        self.setWordWrap(True)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.setMargin(10)
        self.setFont(QFont("Noto Sans CJK TC", 11))
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Maximum)
        self.setMaximumWidth(420)

        if sender == 'user':
            self.setStyleSheet(
                "background:#E0F7FA;border-radius:12px;padding:8px;color:#004D40;"
            )
        elif sender in ('LLM', 'bot'):
            self.setStyleSheet(
                "background:#E5E5EA;border-radius:12px;padding:8px;color:#263238;"
            )
        else:
            self.setStyleSheet(
                "background:transparent;border-radius:12px;padding:8px;color:#263238;"
            )

    def sizeHint(self) -> QSize:
        w = super().sizeHint().width()
        h = super().sizeHint().height()
        return QSize(min(w, 420), h)


class ChatBubble(QWidget):
    def __init__(self, msg: ChatMessage):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(8)

        bubble = BubbleLabel(msg.text, msg.sender)

        if msg.sender == 'user':
            layout.addStretch(1)
            layout.addWidget(bubble, 0, Qt.AlignRight)
        elif msg.sender in ('LLM', 'bot'):
            layout.addWidget(bubble, 0, Qt.AlignLeft)
            layout.addStretch(1)
        else:
            layout.addStretch(1)
            layout.addWidget(bubble, 0, Qt.AlignCenter)
            layout.addStretch(1)


class ChatPanel(QWidget):
    sendText = pyqtSignal(str)
    confirmTask = pyqtSignal()

    def __init__(self):
        super().__init__()

        header = QLabel("對話區")
        header.setStyleSheet("""
            padding:8px 12px;
            background:#FAFAFA;
            border-bottom:1px solid #E0E0E0;
            font-weight:600;
            color:#263238;
        """)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.NoFrame)

        self.container = QWidget()
        self.vbox = QVBoxLayout(self.container)
        self.vbox.setContentsMargins(12, 12, 12, 12)
        self.vbox.setSpacing(6)
        self.vbox.addStretch(1)

        self.scroll_area.setWidget(self.container)

        self.input = QLineEdit()
        self.input.setPlaceholderText("輸入訊息…")
        self.input.returnPressed.connect(self._on_send)

        self.btn_send = QPushButton("送出")
        self.btn_send.setFixedHeight(36)
        self.btn_send.clicked.connect(self._on_send)

        self.btn_confirm = QPushButton("確認任務")
        self.btn_confirm.setFixedHeight(32)
        self.btn_confirm.clicked.connect(self._on_confirm_task)

        btn_col = QVBoxLayout()
        btn_col.setContentsMargins(0, 0, 0, 0)
        btn_col.setSpacing(6)
        btn_col.addWidget(self.btn_send)
        btn_col.addWidget(self.btn_confirm)

        input_row = QHBoxLayout()
        input_row.addWidget(self.input, 1)
        input_row.addLayout(btn_col)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(header)
        root.addWidget(self.scroll_area, 1)
        root.addLayout(input_row)

    def add_message(self, msg: ChatMessage):
        item = ChatBubble(msg)
        self.vbox.insertWidget(self.vbox.count() - 1, item)
        QApplication.processEvents()
        self.scroll_area.verticalScrollBar().setValue(
            self.scroll_area.verticalScrollBar().maximum()
        )

    def _on_send(self):
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        self.sendText.emit(text)

    def _on_confirm_task(self):
        self.add_message(ChatMessage("confirmed tasks", 'system'))
        self.confirmTask.emit()


# -----------------------------
# 右下：子任務泡泡
# -----------------------------
class SubTaskBubbleWidget(QFrame):
    def __init__(self, text: str, index: int):
        super().__init__()
        self.index = index
        self.text = text
        self.state = "queued"

        self.setObjectName("taskBubble")
        self.setStyleSheet("""
        QFrame#taskBubble {
            background:#ECEFF1; border-radius:12px; padding:10px;
            border:1px solid #E0E0E0;
        }
        QLabel[class="title"] { font-weight:600; color:#263238; }
        QLabel[class="badge"] { padding:2px 8px; border-radius:10px; background:#CFD8DC; color:#37474F; font-size:11px; }
        """)

        v = QVBoxLayout(self)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(8)

        self.badge = QLabel(f"#{index+1}")
        self.badge.setProperty("class", "badge")

        self.title = QLabel(text)
        self.title.setProperty("class", "title")
        self.title.setWordWrap(True)

        top.addWidget(self.badge, 0)
        top.addWidget(self.title, 1)
        v.addLayout(top)

        self.status = QLabel("待執行")
        self.status.setStyleSheet("color:#607D8B; font-size:11px;")
        v.addWidget(self.status)

        self._apply_state()

    def set_state(self, state: str):
        self.state = state
        self._apply_state()

    def _apply_state(self):
        if self.state == "queued":
            self.setStyleSheet("""
            QFrame#taskBubble {
                background:#ECEFF1; border-radius:12px; padding:10px; border:1px solid #E0E0E0;
            }
            QLabel[class="title"] { font-weight:600; color:#263238; }
            QLabel[class="badge"] { padding:2px 8px; border-radius:10px; background:#CFD8DC; color:#37474F; font-size:11px; }
            """)
            self.status.setText("待執行")

        elif self.state == "active":
            self.setStyleSheet("""
            QFrame#taskBubble {
                background:#E0F7FA; border-radius:12px; padding:10px; border:1px solid #80DEEA;
            }
            QLabel[class="title"] { font-weight:700; color:#004D40; }
            QLabel[class="badge"] { padding:2px 8px; border-radius:10px; background:#B2EBF2; color:#004D40; font-size:11px; }
            """)
            self.status.setText("執行中…")

        elif self.state == "done":
            self.setStyleSheet("""
            QFrame#taskBubble {
                background:#E8F5E9; border-radius:12px; padding:10px; border:1px solid #A5D6A7;
            }
            QLabel[class="title"] { font-weight:600; color:#1B5E20; }
            QLabel[class="badge"] { padding:2px 8px; border-radius:10px; background:#C8E6C9; color:#1B5E20; font-size:11px; }
            """)
            self.status.setText("完成 ✓")


# -----------------------------
# 右下：大任務群組卡片
# -----------------------------
class TaskGroupWidget(QFrame):
    def __init__(self, title: str, subtasks: list, group_index: int = 0):
        super().__init__()
        self.title_text = title
        self.subtasks_text = subtasks or []
        self.group_index = group_index
        self.expanded = False
        self.subtask_widgets = []
        self.current_subtask_index = 0
        self.finished = False

        self.setObjectName("taskGroup")
        self.setStyleSheet("""
        QFrame#taskGroup {
            background: #FAFAFA;
            border: 1px solid #DADCE0;
            border-radius: 14px;
        }
        QPushButton[class="toggleBtn"] {
            border: none;
            font-size: 14px;
            font-weight: 700;
            color: #37474F;
            text-align: left;
            padding: 0;
        }
        QLabel[class="groupBadge"] {
            background: #E3F2FD;
            color: #1565C0;
            border-radius: 10px;
            padding: 2px 8px;
            font-size: 11px;
            font-weight: 600;
        }
        QLabel[class="groupStatus"] {
            color: #607D8B;
            font-size: 12px;
        }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)

        self.badge = QLabel(f"Task {group_index+1}")
        self.badge.setProperty("class", "groupBadge")

        self.toggle_btn = QPushButton(f"▶ {title}")
        self.toggle_btn.setProperty("class", "toggleBtn")
        self.toggle_btn.clicked.connect(self.toggle_expand)

        header_row.addWidget(self.badge, 0)
        header_row.addWidget(self.toggle_btn, 1)
        root.addLayout(header_row)

        self.group_status = QLabel("點擊展開子任務")
        self.group_status.setProperty("class", "groupStatus")
        root.addWidget(self.group_status)

        self.subtask_container = QWidget()
        self.subtask_layout = QVBoxLayout(self.subtask_container)
        self.subtask_layout.setContentsMargins(8, 4, 8, 4)
        self.subtask_layout.setSpacing(8)

        for i, text in enumerate(self.subtasks_text):
            w = SubTaskBubbleWidget(text, i)
            self.subtask_widgets.append(w)
            self.subtask_layout.addWidget(w)

        self.subtask_container.setVisible(False)
        root.addWidget(self.subtask_container)

    def toggle_expand(self):
        self.expanded = not self.expanded
        self.subtask_container.setVisible(self.expanded)
        arrow = "▼" if self.expanded else "▶"
        self.toggle_btn.setText(f"{arrow} {self.title_text}")

    def set_group_index(self, idx: int):
        self.group_index = idx
        self.badge.setText(f"Task {idx+1}")

    def total_subtasks(self):
        return len(self.subtask_widgets)

    def is_done(self):
        return self.finished

    def set_active_subtask(self, idx: int):
        total = len(self.subtask_widgets)
        self.current_subtask_index = idx

        for i, w in enumerate(self.subtask_widgets):
            if idx >= total:
                w.set_state("done")
            elif i == idx:
                w.set_state("active")
            elif i < idx:
                w.set_state("done")
            else:
                w.set_state("queued")

        if total == 0:
            self.group_status.setText("無子任務")
            self.finished = True
        elif idx >= total:
            self.group_status.setText("大任務完成 ✓")
            self.finished = True
        else:
            self.group_status.setText(f"執行中：子任務 {idx+1}/{total}")
            self.finished = False

    def mark_all_done(self):
        for w in self.subtask_widgets:
            w.set_state("done")
        self.group_status.setText("大任務完成 ✓")
        self.finished = True
        self.current_subtask_index = len(self.subtask_widgets)


# -----------------------------
# 右下：待辦任務區
# -----------------------------
class TodoPanel(QWidget):
    def __init__(self):
        super().__init__()

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        header = QLabel("待辦任務")
        header.setStyleSheet("""
            padding:6px 10px;
            background:#F7F7F7;
            border-top:1px solid #E0E0E0;
            border-bottom:1px solid #E0E0E0;
            font-weight:600;
        """)
        v.addWidget(header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)

        self.container = QWidget()
        self.list_layout = QVBoxLayout(self.container)
        self.list_layout.setContentsMargins(12, 12, 12, 12)
        self.list_layout.setSpacing(10)
        self.list_layout.addStretch(1)

        self.scroll.setWidget(self.container)
        v.addWidget(self.scroll, 1)

        self.group_widgets = []
        self.active_group_index = 0

    def _refresh_group_indices(self):
        for i, group in enumerate(self.group_widgets):
            group.set_group_index(i)

    def _append_group_widget(self, title: str, subtasks: list):
        w = TaskGroupWidget(title, subtasks, len(self.group_widgets))
        self.group_widgets.append(w)
        self.list_layout.insertWidget(self.list_layout.count() - 1, w)

    def set_task_groups(self, groups, append=False):
        if not append:
            self.clear_todos()

        for group in groups or []:
            title = str(group.get("title", f"Task {len(self.group_widgets)+1}"))
            subtasks = [str(x) for x in group.get("subtasks", [])]
            self._append_group_widget(title, subtasks)

        self._refresh_group_indices()

        if self.group_widgets and self.get_active_group() is not None:
            active_group = self.get_active_group()
            if active_group.current_subtask_index == 0 and not active_group.is_done():
                active_group.set_active_subtask(0)

    def set_todos(self, items, append=False):
        """
        支援：
        1. 舊格式 ["move...", "pick...", ...]
        2. 新格式 [{"title": "...", "subtasks": [...]}]
        """
        if not items:
            return

        if isinstance(items, list) and len(items) > 0 and isinstance(items[0], dict):
            self.set_task_groups(items, append=append)
        else:
            title = generate_task_title(items)
            groups = [{
                "title": title,
                "subtasks": [str(x) for x in items]
            }]
            self.set_task_groups(groups, append=append)

    def has_unfinished_tasks(self):
        return any(not g.is_done() for g in self.group_widgets)

    def clear_todos(self):
        for w in self.group_widgets:
            w.setParent(None)
            w.deleteLater()
        self.group_widgets.clear()
        self.active_group_index = 0

    def get_active_group(self):
        if not self.group_widgets:
            return None

        while self.active_group_index < len(self.group_widgets) and self.group_widgets[self.active_group_index].is_done():
            self.active_group_index += 1

        if self.active_group_index >= len(self.group_widgets):
            return None

        return self.group_widgets[self.active_group_index]

    def set_active(self, idx: int):
        group = self.get_active_group()
        if group is None:
            return

        group.set_active_subtask(idx)
        self.scroll.verticalScrollBar().setValue(
            self.scroll.verticalScrollBar().maximum()
        )

    def mark_all_done(self):
        group = self.get_active_group()
        if group is None:
            return

        group.mark_all_done()

        self.active_group_index += 1
        next_group = self.get_active_group()
        if next_group is not None:
            next_group.set_active_subtask(0)

    def current_total_subtasks(self):
        group = self.get_active_group()
        if group is None:
            return 0
        return group.total_subtasks()


# -----------------------------
# 右上：虛擬環境顯示面板
# -----------------------------
class VirtualEnvPanel(QWidget):
    def __init__(self, rviz_config_path: str = None):
        super().__init__()
        self.rviz_config_path = rviz_config_path

        self.vbox = QVBoxLayout(self)
        self.vbox.setContentsMargins(0, 0, 0, 0)
        self.vbox.setSpacing(0)

        header_row = QHBoxLayout()
        self.header = QLabel("虛擬環境視圖")
        self.header.setStyleSheet("""
            padding:8px 12px;
            background:#FAFAFA;
            border-bottom:1px solid #E0E0E0;
            font-weight:600;
        """)
        header_row.addWidget(self.header)
        header_row.addStretch(1)

        if RVIZ_OK:
            self.btn_load_cfg = QPushButton("載入 RViz 佈局…")
            self.btn_load_cfg.setFixedHeight(28)
            self.btn_load_cfg.clicked.connect(self._choose_and_load_rviz_config)
            header_row.addWidget(self.btn_load_cfg)

        header_wrap = QWidget()
        header_wrap.setLayout(header_row)
        header_wrap.setStyleSheet("background:#FAFAFA;border-bottom:1px solid #E0E0E0;")
        self.vbox.addWidget(header_wrap)

        self.splitter = QSplitter(Qt.Vertical)
        self.splitter.setHandleWidth(6)

        self.top_holder = QWidget()
        self.top_layout = QVBoxLayout(self.top_holder)
        self.top_layout.setContentsMargins(0, 0, 0, 0)
        self.top_layout.setSpacing(0)

        self.todo_panel = TodoPanel()

        self.splitter.addWidget(self.top_holder)
        self.splitter.addWidget(self.todo_panel)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 1)

        self.vbox.addWidget(self.splitter, 1)

        if RVIZ_OK:
            self._init_rviz()
        else:
            self.image_label = QLabel("等待影像…")
            self.image_label.setAlignment(Qt.AlignCenter)
            self.image_label.setStyleSheet("background:#111;color:#DDD;")
            self.top_layout.addWidget(self.image_label, 1)

    def _init_rviz(self):
        self.rviz_frame = rvizb.VisualizationFrame()
        self.rviz_frame.initialize()
        self.rviz_frame.setSplashPath("")
        self.rviz_frame.setMenuBar(None)
        self.rviz_frame.setStatusBar(None)
        self.rviz_frame.setHideButtonVisibility(False)

        self.manager = self.rviz_frame.getManager()

        try:
            self.manager.setFixedFrame("map")
        except Exception:
            pass

        if self.rviz_config_path and os.path.exists(self.rviz_config_path):
            self._load_rviz_config(self.rviz_config_path)
        else:
            def add_display(class_id, name, enabled=True, props=None):
                disp = self.manager.createDisplay(class_id, name, enabled)
                if props:
                    for k, v in props.items():
                        try:
                            disp.subProp(k).setValue(v)
                        except Exception:
                            pass
                return disp

            add_display("rviz/TF", "TF", True)
            add_display("rviz/Grid", "Grid", True)
            add_display("rviz/Map", "Map", False, {"Topic": "/map"})
            add_display("rviz/LaserScan", "Scan", False, {"Topic": "/scan"})
            add_display("rviz/Path", "GlobalPath", False, {"Topic": "/global_path"})
            add_display("rviz/Image", "Camera", False, {"Image Topic": IMAGE_TOPIC})

        self.top_layout.addWidget(self.rviz_frame, 1)

    def set_todos(self, items, append=False):
        self.todo_panel.set_todos(items, append=append)

    def add_todo(self, text: str):
        pass

    def clear_todos(self):
        self.todo_panel.clear_todos()

    def _choose_and_load_rviz_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "選擇 RViz 佈局檔", "", "RViz Config (*.rviz)"
        )
        if not path:
            return
        self._load_rviz_config(path, show_message=True)

    def _load_rviz_config(self, path: str, show_message: bool = False):
        try:
            reader = rvizb.YamlConfigReader()
            config = rvizb.Config()
            reader.readFile(config, path)
            self.rviz_frame.load(config)
            self.rviz_config_path = path
            if show_message:
                QMessageBox.information(self, "完成", f"已載入 RViz 佈局:\n{path}")
        except Exception as e:
            QMessageBox.warning(self, "RViz 佈局載入失敗", f"{e}\n檔案: {path}")

    def set_pixmap(self, pix: QPixmap):
        if RVIZ_OK:
            return
        if hasattr(self, 'image_label'):
            self.image_label.setPixmap(
                pix.scaled(
                    self.image_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not RVIZ_OK and hasattr(self, "image_label"):
            pm = self.image_label.pixmap()
            if pm is not None:
                self.image_label.setPixmap(
                    pm.scaled(
                        self.image_label.size(),
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation
                    )
                )


# -----------------------------
# ROS Worker Thread
# -----------------------------
class ROSWorker(QThread):
    rosImage = pyqtSignal(QPixmap)
    rosReply = pyqtSignal(str)

    taskList = pyqtSignal(list, bool)
    taskAdvance = pyqtSignal(int)

    batteryAlert = pyqtSignal(bool)
    obstacleAlert = pyqtSignal(bool)
    customAlert = pyqtSignal(bool, str)

    def __init__(self, use_ros: bool, parent=None):
        super().__init__(parent)
        self.use_ros = use_ros and ROS_OK
        self.bridge = CvBridge() if self.use_ros else None
        self.running = True
        self._pub = None
        self._confirm_pub = None
        self._active_index = -1
        self._last_tasks = None

    def run(self):
        if not self.use_ros:
            while self.running:
                time.sleep(0.1)
            return

        rospy.init_node('ui_chat_virtualenv', anonymous=True, disable_signals=True)

        self._pub = rospy.Publisher(CHAT_PUB_TOPIC, RosString, queue_size=10)
        self._confirm_pub = rospy.Publisher(TASK_CONFIRM_TOPIC, Bool, queue_size=10)

        def on_task_list(msg: RosString):
            try:
                tasks = json.loads(msg.data)
                if isinstance(tasks, list):
                    print("[task_list] received:", tasks)

                    if tasks == self._last_tasks:
                        print("[task_list] same task list -> ignore")
                        return

                    self._last_tasks = tasks

                    append_mode = (self._active_index >= 0)
                    print("[task_list] append_mode =", append_mode)

                    self.taskList.emit(tasks, append_mode)

                    if self._active_index < 0 and len(tasks) > 0:
                        self._active_index = 0
                        self.taskAdvance.emit(self._active_index)

            except Exception as e:
                rospy.logwarn(f"{TASK_LIST_TOPIC} parse error: {e}")

        def on_stop_end(msg: Bool):
            print("[stop_end] received:", msg.data, "before index =", self._active_index)
            if msg.data and self._active_index >= 0:
                self._active_index += 1
                print("[stop_end] advance to index =", self._active_index)
                self.taskAdvance.emit(self._active_index)

        def arm_task(msg: Bool):
            print("arm_task:", msg.data, "before index =", self._active_index)
            if msg.data and self._active_index >= 0:
                self._active_index += 1
                print("arm_task advance to index =", self._active_index)
                self.taskAdvance.emit(self._active_index)

        def image_cb(msg: RosImage):
            try:
                import cv2
                cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                h, w = cv_img.shape[:2]

                max_w = 960
                if w > max_w:
                    ratio = max_w / w
                    cv_img = cv2.resize(cv_img, (int(w * ratio), int(h * ratio)))

                rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
                qimg = QImage(
                    rgb.data,
                    rgb.shape[1],
                    rgb.shape[0],
                    rgb.strides[0],
                    QImage.Format_RGB888
                )
                self.rosImage.emit(QPixmap.fromImage(qimg))
            except Exception as e:
                rospy.logwarn(f"image_cb error: {e}")

        def reply_cb(msg: RosString):
            self.rosReply.emit(msg.data)
            
        def system_cb(msg: RosString):
            self.rosReply.emit(msg.data)

        def battery_cb(msg: Bool):
            self.batteryAlert.emit(bool(msg.data))

        def obstacle_cb(msg: Bool):
            self.obstacleAlert.emit(bool(msg.data))

        def custom_cb(msg: RosString):
            try:
                data = msg.data.strip()
                if not data:
                    self.customAlert.emit(False, "正常")
                    return

                if data.startswith("{"):
                    obj = json.loads(data)
                    active = bool(obj.get("active", False))
                    label = str(obj.get("label", "異常"))
                    self.customAlert.emit(active, label)
                else:
                    self.customAlert.emit(True, data)
            except Exception:
                self.customAlert.emit(True, msg.data)

        rospy.Subscriber(TASK_LIST_TOPIC, RosString, on_task_list, queue_size=1)
        rospy.Subscriber(STOP_END_TOPIC, Bool, on_stop_end, queue_size=10)
        rospy.Subscriber("/subtask_finish", Bool, arm_task, queue_size=10)
        rospy.Subscriber(IMAGE_TOPIC, RosImage, image_cb, queue_size=1)
        rospy.Subscriber(REPLY_SUB_TOPIC, RosString, reply_cb, queue_size=10)
        rospy.Subscriber(SYSTEM_MSG_TOPIC, RosString, system_cb, queue_size=10)


        try:
            rospy.Subscriber(BATTERY_ALERT_TOPIC, Bool, battery_cb, queue_size=10)
        except Exception:
            pass

        try:
            rospy.Subscriber(OBSTACLE_ALERT_TOPIC, Bool, obstacle_cb, queue_size=10)
        except Exception:
            pass

        try:
            rospy.Subscriber(CUSTOM_ALERT_TOPIC, RosString, custom_cb, queue_size=10)
        except Exception:
            pass

        rate = rospy.Rate(30)
        while not rospy.is_shutdown() and self.running:
            rate.sleep()

    def publish_user_text(self, text: str):
        if self.use_ros and self._pub is not None:
            self._pub.publish(text)

    def publish_task_confirm(self):
        if self.use_ros and self._confirm_pub is not None:
            self._confirm_pub.publish(Bool(data=True))

    def stop(self):
        self.running = False
        try:
            if ROS_OK:
                rospy.signal_shutdown('UI closing')
        except Exception:
            pass


# -----------------------------
# 主視窗
# -----------------------------
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AMR/DT 對話介面 + 虛擬環境視圖")
        self.resize(1400, 850)

        self.alert_panel = AlertPanel()
        self.alert_panel.alertCleared.connect(self.on_alert_cleared)

        self.chat = ChatPanel()

        self.view = VirtualEnvPanel(
            rviz_config_path="/home/alpaca/mapnloc/src/navigation-noetic-devel/amcl/rviz/amcl.rviz"
            #rviz_config_path="/home/syslab/nav/src/Astar-master/rviz/astar.rviz"
        )

        left_splitter = QSplitter(Qt.Vertical)
        left_splitter.setHandleWidth(6)
        left_splitter.addWidget(self.alert_panel)
        left_splitter.addWidget(self.chat)
        left_splitter.setStretchFactor(0, 0)
        left_splitter.setStretchFactor(1, 1)
        left_splitter.setSizes([180, 620])

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)
        splitter.addWidget(left_splitter)
        splitter.addWidget(self.view)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([500, 900])

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addWidget(splitter, 1)

        self.worker = ROSWorker(use_ros=ROS_ENABLED and not DUMMY_MODE)
        self.worker.rosImage.connect(self.on_ros_image)
        self.worker.rosReply.connect(self.on_ros_reply)
        self.worker.taskList.connect(lambda items, append: self.view.set_todos(items, append))
        self.worker.taskAdvance.connect(self._on_task_advance)

        self.worker.batteryAlert.connect(self.alert_panel.set_battery_alert)
        self.worker.obstacleAlert.connect(self.alert_panel.set_obstacle_alert)
        self.worker.customAlert.connect(self.alert_panel.set_custom_alert)

        self.worker.start()

        self.chat.sendText.connect(self.on_user_send)
        self.chat.confirmTask.connect(self.on_confirm_task)

        self.alert_panel.set_custom_title("localization")
        self.alert_panel.set_battery_alert(False)
        self.alert_panel.set_obstacle_alert(False)
        self.alert_panel.set_custom_alert(False)

    def on_ros_image(self, pix: QPixmap):
        self.view.set_pixmap(pix)

    def on_ros_reply(self, text: str):
        #self.chat.add_message(ChatMessage(text, 'LLM'))
        if text.startswith("[SYSTEM]"):
            self.chat.add_message(ChatMessage(text.replace("[SYSTEM]", ""), 'system'))
        else:
            self.chat.add_message(ChatMessage(text, 'LLM'))

    def on_user_send(self, text: str):
        self.chat.add_message(ChatMessage(text, 'user'))
        try:
            self.worker.publish_user_text(text)
        except Exception as e:
            QMessageBox.warning(self, "Publish 失敗", str(e))

    def on_confirm_task(self):
        try:
            self.worker.publish_task_confirm()
        except Exception as e:
            QMessageBox.warning(self, "任務確認發送失敗", str(e))

    def on_alert_cleared(self, name: str):
        self.chat.add_message(ChatMessage(f"{name} alert cleared", "system"))

    def _on_task_advance(self, idx: int):
        total = self.view.todo_panel.current_total_subtasks()
        print(f"[MainWindow] _on_task_advance idx={idx}, total={total}")

        if idx < 0:
            self.view.clear_todos()
            return

        if total == 0:
            return

        if idx >= total:
            self.view.todo_panel.mark_all_done()

            active_group = self.view.todo_panel.get_active_group()
            if active_group is not None:
                self.worker._active_index = 0
            else:
                self.worker._active_index = -1
        else:
            self.view.todo_panel.set_active(idx)

    def closeEvent(self, event):
        try:
            self.worker.stop()
            self.worker.wait(1000)
        except Exception:
            pass
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec_())
