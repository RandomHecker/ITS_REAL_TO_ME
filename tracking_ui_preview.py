#!/usr/bin/env python3

import argparse
import sys

try:
    from python_qt_binding.QtCore import Qt, QRect, QTimer
    from python_qt_binding.QtGui import QColor, QFont, QPainter, QPen
    from python_qt_binding.QtWidgets import (
        QApplication,
        QFrame,
        QGraphicsDropShadowEffect,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QScrollArea,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )
except Exception:
    from PyQt5.QtCore import Qt, QRect, QTimer
    from PyQt5.QtGui import QColor, QFont, QPainter, QPen
    from PyQt5.QtWidgets import (
        QApplication,
        QFrame,
        QGraphicsDropShadowEffect,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QScrollArea,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )


SAMPLE_RECORDS = [
    {
        "class_id": "gear assembly",
        "tracker_id": "1",
        "pose_to_map": "(-0.200, 0.701, 70.3, 0, 180, 0)",
        "last_seen": "still exist",
        "accent": "#26A69A",
    },
    {
        "class_id": "wave generator",
        "tracker_id": "2",
        "pose_to_map": "(-0.370, 0.801, 70.3, 0, 0, 0)",
        "last_seen": "still exist",
        "accent": "#42A5F5",
    },
]


def panel_header(title: str) -> QLabel:
    label = QLabel(title)
    label.setStyleSheet(
        """
        padding:8px 12px;
        background:#FAFAFA;
        border-bottom:1px solid #E0E0E0;
        font-weight:600;
        color:#263238;
        """
    )
    return label


def add_soft_shadow(widget: QWidget) -> None:
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(20)
    shadow.setOffset(0, 6)
    shadow.setColor(QColor(38, 50, 56, 28))
    widget.setGraphicsEffect(shadow)


class StatCard(QFrame):
    def __init__(self, title: str, value: str, tint: str):
        super().__init__()
        self.setObjectName("statCard")
        self.setStyleSheet(
            f"""
            QFrame#statCard {{
                background:#FAFAFA;
                border:1px solid #E0E0E0;
                border-radius:14px;
            }}
            QLabel[class="title"] {{
                color:#607D8B;
                font-size:12px;
                font-weight:600;
            }}
            QLabel[class="value"] {{
                color:{tint};
                font-size:26px;
                font-weight:700;
            }}
            """
        )
        add_soft_shadow(self)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(4)

        title_label = QLabel(title)
        title_label.setProperty("class", "title")

        value_label = QLabel(value)
        value_label.setProperty("class", "value")

        root.addWidget(title_label)
        root.addWidget(value_label)


class EventBubble(QFrame):
    def __init__(self, text: str):
        super().__init__()
        self.setStyleSheet(
            """
            QFrame {
                background:#E5E5EA;
                border-radius:12px;
            }
            QLabel {
                color:#263238;
                padding:10px 12px;
                font-size:12px;
            }
            """
        )
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel(text))


class CameraMockView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        painter.fillRect(self.rect(), QColor("#0F1419"))

        grid_pen = QPen(QColor(255, 255, 255, 18), 1)
        painter.setPen(grid_pen)
        for x in range(0, self.width(), 36):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), 36):
            painter.drawLine(0, y, self.width(), y)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(255, 255, 255, 20))
        painter.drawRoundedRect(24, 20, 180, 34, 17, 17)
        painter.drawRoundedRect(self.width() - 220, 20, 196, 34, 17, 17)

        painter.setPen(QColor("#ECEFF1"))
        painter.setFont(QFont("Noto Sans CJK TC", 11, QFont.Bold))
        painter.drawText(QRect(38, 20, 160, 34), Qt.AlignVCenter, "CAMERA FEED")
        painter.drawText(QRect(self.width() - 205, 20, 180, 34), Qt.AlignVCenter, "Map frame sync OK")

        boxes = [
            (110, 110, 280, 180, QColor("#26A69A"), "gear assembly  |  ID 1"),
            (330, 150, 245, 165, QColor("#42A5F5"), "wave generator  |  ID 2"),
        ]

        for x, y, w, h, color, label in boxes:
            scale_x = self.width() / 900.0
            scale_y = self.height() / 520.0
            rx = int(x * scale_x)
            ry = int(y * scale_y)
            rw = int(w * scale_x)
            rh = int(h * scale_y)

            painter.setPen(QPen(color, 3))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(rx, ry, rw, rh, 14, 14)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), 210))
            painter.drawRoundedRect(rx + 10, ry + 10, min(rw - 20, 240), 30, 15, 15)

            painter.setPen(QColor("#FFFFFF"))
            painter.setFont(QFont("Noto Sans CJK TC", 10, QFont.Bold))
            painter.drawText(QRect(rx + 22, ry + 10, max(rw - 40, 180), 30), Qt.AlignVCenter, label)

        painter.setPen(QColor(255, 255, 255, 120))
        painter.setFont(QFont("Noto Sans CJK TC", 12))
        painter.drawText(
            QRect(24, self.height() - 48, self.width() - 48, 28),
            Qt.AlignLeft | Qt.AlignVCenter,
            "Preview only: future camera result area",
        )


class ObjectCard(QFrame):
    def __init__(self, record: dict):
        super().__init__()
        accent = record["accent"]
        self.setObjectName("objectCard")
        self.setStyleSheet(
            f"""
            QFrame#objectCard {{
                background:#FAFAFA;
                border:1px solid #DADCE0;
                border-radius:14px;
            }}
            QLabel[class="name"] {{
                color:#263238;
                font-size:18px;
                font-weight:700;
            }}
            QLabel[class="label"] {{
                color:#78909C;
                font-size:11px;
                font-weight:600;
                text-transform:uppercase;
            }}
            QLabel[class="value"] {{
                color:#37474F;
                font-size:13px;
                font-weight:600;
            }}
            QLabel[class="tracker"] {{
                background:#E3F2FD;
                color:#1565C0;
                border-radius:10px;
                padding:4px 10px;
                font-size:11px;
                font-weight:700;
            }}
            QLabel[class="status"] {{
                background:#E8F5E9;
                color:#1B5E20;
                border-radius:10px;
                padding:4px 10px;
                font-size:11px;
                font-weight:700;
            }}
            QFrame[class="accentBar"] {{
                background:{accent};
                border-radius:4px;
            }}
            """
        )
        add_soft_shadow(self)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        accent_bar = QFrame()
        accent_bar.setProperty("class", "accentBar")
        accent_bar.setFixedWidth(8)
        root.addWidget(accent_bar)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(16, 14, 16, 14)
        content_layout.setSpacing(12)

        top = QHBoxLayout()
        top.setSpacing(10)

        title = QLabel(record["class_id"])
        title.setProperty("class", "name")

        tracker = QLabel(f"Tracker ID  {record['tracker_id']}")
        tracker.setProperty("class", "tracker")

        status = QLabel(record["last_seen"])
        status.setProperty("class", "status")

        top.addWidget(title, 1)
        top.addWidget(tracker, 0)
        top.addWidget(status, 0)
        content_layout.addLayout(top)

        bottom = QHBoxLayout()
        bottom.setSpacing(24)

        pose_col = QVBoxLayout()
        pose_col.setSpacing(4)
        pose_label = QLabel("Pose To Map")
        pose_label.setProperty("class", "label")
        pose_value = QLabel(record["pose_to_map"])
        pose_value.setProperty("class", "value")
        pose_col.addWidget(pose_label)
        pose_col.addWidget(pose_value)

        class_col = QVBoxLayout()
        class_col.setSpacing(4)
        class_label = QLabel("Class ID")
        class_label.setProperty("class", "label")
        class_value = QLabel(record["class_id"])
        class_value.setProperty("class", "value")
        class_col.addWidget(class_label)
        class_col.addWidget(class_value)

        seen_col = QVBoxLayout()
        seen_col.setSpacing(4)
        seen_label = QLabel("Last-Seen")
        seen_label.setProperty("class", "label")
        seen_value = QLabel(record["last_seen"])
        seen_value.setProperty("class", "value")
        seen_col.addWidget(seen_label)
        seen_col.addWidget(seen_value)

        bottom.addLayout(class_col, 1)
        bottom.addLayout(pose_col, 2)
        bottom.addLayout(seen_col, 1)
        content_layout.addLayout(bottom)

        root.addWidget(content, 1)


class TrackingPreviewWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Tracking UI Preview")
        self.resize(1480, 920)

        root = QWidget()
        self.setCentralWidget(root)

        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background:#ECEFF1;
                color:#263238;
                font-family:'Noto Sans CJK TC';
            }
            """
        )

        page = QVBoxLayout(root)
        page.setContentsMargins(18, 18, 18, 18)
        page.setSpacing(14)

        topbar = QFrame()
        topbar.setStyleSheet("background:#FAFAFA;border:1px solid #E0E0E0;border-radius:16px;")
        add_soft_shadow(topbar)
        topbar_row = QHBoxLayout(topbar)
        topbar_row.setContentsMargins(18, 14, 18, 14)
        topbar_row.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Camera Result Monitor")
        title.setStyleSheet("font-size:24px;font-weight:700;color:#263238;")
        subtitle = QLabel("new260323.py inspired preview for tracked object results")
        subtitle.setStyleSheet("font-size:12px;color:#607D8B;")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)

        chip = QLabel("Preview Dataset  2 objects")
        chip.setStyleSheet(
            "background:#E0F2F1;color:#00695C;border-radius:12px;padding:7px 12px;font-size:11px;font-weight:700;"
        )

        topbar_row.addLayout(title_col, 1)
        topbar_row.addWidget(chip, 0, Qt.AlignVCenter)
        page.addWidget(topbar)

        body = QHBoxLayout()
        body.setSpacing(14)
        page.addLayout(body, 1)

        left_col = QVBoxLayout()
        left_col.setSpacing(14)
        body.addLayout(left_col, 1)

        summary_panel = QFrame()
        summary_panel.setStyleSheet("background:#FFFFFF;border:1px solid #E0E0E0;border-radius:16px;")
        add_soft_shadow(summary_panel)
        summary_layout = QVBoxLayout(summary_panel)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_layout.setSpacing(0)
        summary_layout.addWidget(panel_header("系統摘要"))

        stats_wrap = QWidget()
        stats_layout = QVBoxLayout(stats_wrap)
        stats_layout.setContentsMargins(12, 12, 12, 12)
        stats_layout.setSpacing(10)
        stats_layout.addWidget(StatCard("Tracked Objects", "2", "#1565C0"))
        stats_layout.addWidget(StatCard("Still Existing", "2", "#2E7D32"))
        stats_layout.addWidget(StatCard("Map Pose Ready", "YES", "#00695C"))
        summary_layout.addWidget(stats_wrap)
        left_col.addWidget(summary_panel)

        event_panel = QFrame()
        event_panel.setStyleSheet("background:#FFFFFF;border:1px solid #E0E0E0;border-radius:16px;")
        add_soft_shadow(event_panel)
        event_layout = QVBoxLayout(event_panel)
        event_layout.setContentsMargins(0, 0, 0, 0)
        event_layout.setSpacing(0)
        event_layout.addWidget(panel_header("事件紀錄"))

        event_body = QWidget()
        event_body_layout = QVBoxLayout(event_body)
        event_body_layout.setContentsMargins(12, 12, 12, 12)
        event_body_layout.setSpacing(8)
        event_body_layout.addWidget(EventBubble("Tracker #1 stays stable in map frame."))
        event_body_layout.addWidget(EventBubble("Tracker #2 still exists and pose is available."))
        event_body_layout.addWidget(EventBubble("Design note: green means active, blue means metadata."))
        event_body_layout.addStretch(1)
        event_layout.addWidget(event_body)
        left_col.addWidget(event_panel, 1)

        right_col = QVBoxLayout()
        right_col.setSpacing(14)
        body.addLayout(right_col, 2)

        camera_panel = QFrame()
        camera_panel.setStyleSheet("background:#FFFFFF;border:1px solid #E0E0E0;border-radius:16px;")
        add_soft_shadow(camera_panel)
        camera_layout = QVBoxLayout(camera_panel)
        camera_layout.setContentsMargins(0, 0, 0, 0)
        camera_layout.setSpacing(0)
        camera_layout.addWidget(panel_header("相機結果預覽"))
        camera_body = QWidget()
        camera_body_layout = QVBoxLayout(camera_body)
        camera_body_layout.setContentsMargins(12, 12, 12, 12)
        camera_body_layout.addWidget(CameraMockView(), 1)
        camera_layout.addWidget(camera_body, 1)
        right_col.addWidget(camera_panel, 3)

        object_panel = QFrame()
        object_panel.setStyleSheet("background:#FFFFFF;border:1px solid #E0E0E0;border-radius:16px;")
        add_soft_shadow(object_panel)
        object_layout = QVBoxLayout(object_panel)
        object_layout.setContentsMargins(0, 0, 0, 0)
        object_layout.setSpacing(0)
        object_layout.addWidget(panel_header("已追蹤物件"))

        object_scroll = QScrollArea()
        object_scroll.setWidgetResizable(True)
        object_scroll.setFrameShape(QFrame.NoFrame)
        object_scroll.setStyleSheet("border:none;background:transparent;")

        object_container = QWidget()
        object_list = QVBoxLayout(object_container)
        object_list.setContentsMargins(12, 12, 12, 12)
        object_list.setSpacing(12)
        for record in SAMPLE_RECORDS:
            object_list.addWidget(ObjectCard(record))
        object_list.addStretch(1)

        object_scroll.setWidget(object_container)
        object_layout.addWidget(object_scroll, 1)
        right_col.addWidget(object_panel, 2)


def save_preview(window: QMainWindow, path: str) -> None:
    window.show()
    window.repaint()
    QApplication.processEvents()
    pixmap = window.grab()
    pixmap.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview a tracking dashboard inspired by new260323.py.")
    parser.add_argument("--save-preview", type=str, default="", help="Optional output PNG path.")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    window = TrackingPreviewWindow()

    if args.save_preview:
        def _capture():
            save_preview(window, args.save_preview)
            app.quit()

        QTimer.singleShot(200, _capture)
        sys.exit(app.exec_())

    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
