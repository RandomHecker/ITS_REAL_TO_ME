#!/usr/bin/env python3

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from python_qt_binding.QtCore import Qt, QTimer
    from python_qt_binding.QtGui import QColor, QFont, QPixmap
    from python_qt_binding.QtWidgets import (
        QApplication,
        QFrame,
        QGraphicsDropShadowEffect,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QScrollArea,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )
except Exception:
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QColor, QFont, QPixmap
    from PyQt5.QtWidgets import (
        QApplication,
        QFrame,
        QGraphicsDropShadowEffect,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QMainWindow,
        QScrollArea,
        QSizePolicy,
        QVBoxLayout,
        QWidget,
    )


DEMO_TRACKED_OBJECTS = [
    {
        "class_id": "screwdriver",
        "tracker_id": 4,
        "pose_to_map": (11.6020, 18.5236, 73.1220, 0.0621, -0.0103, 124.2811),
        "last_seen": "Apr 21 2026 00:30:27.52 (1776702627.52)",
        "accent": "#FF8A3D",
    },
    {
        "class_id": "adjustable_wrench",
        "tracker_id": 5,
        "pose_to_map": (11.6023, 18.5237, 73.1860, 0.1017, 0.0774, 37.4310),
        "last_seen": "Apr 21 2026 00:30:27.52 (1776702627.52)",
        "accent": "#57D6A1",
    },
]

SECTION_ANCHORS = {
    "packaging area": (11.6057, 18.5241),
}

DEMO_OVERLAP_IMAGE = "/home/hsuanhao/ITS_REAL_TO_ME/overlap.png"


def pose_to_string(pose: Tuple[float, ...]) -> str:
    return "(" + ", ".join(f"{v:.4f}".rstrip("0").rstrip(".") for v in pose) + ")"


def find_target_object(question: str, tracked_objects: List[Dict]) -> Optional[Dict]:
    q = (question or "").lower()
    for obj in tracked_objects:
        if obj["class_id"].lower() in q:
            return obj
    return tracked_objects[0] if tracked_objects else None


def nearest_section_name(pose_xyzrpy: Tuple[float, ...]) -> Tuple[str, Tuple[float, float], float]:
    x, y = float(pose_xyzrpy[0]), float(pose_xyzrpy[1])
    best_name, best_xy, best_dist = None, None, 1e9
    for name, sec_xy in SECTION_ANCHORS.items():
        dist = float(np.hypot(x - sec_xy[0], y - sec_xy[1]))
        if dist < best_dist:
            best_name, best_xy, best_dist = name, sec_xy, dist
    return best_name, best_xy, best_dist


def craft_tracking_vlm_answer(question: str, tracked_objects: List[Dict]) -> Tuple[str, Dict]:
    target = find_target_object(question, tracked_objects)
    if target is None:
        answer = (
            f"Instruction: {question}\n"
            "Scene description: No tracked object records are currently available.\n"
            "Reasoning: I cannot localize the requested tool because there is no valid tracking evidence.\n"
            "Plan: 1. Refresh object tracking.\n2. Re-run map localization.\n3. Keep the AMR waiting.\n"
            "What I have done: Checked the current tracked object list.\n"
            "Now I need to: Wait for a valid screwdriver localization result."
        )
        return answer, {"target_object": None}

    section_name, section_xy, section_dist = nearest_section_name(target["pose_to_map"])
    pose_str = pose_to_string(target["pose_to_map"])
    section_xy_str = f"({section_xy[0]:.4f}, {section_xy[1]:.4f})"
    answer = (
        f"Instruction: {question}\n"
        f"Scene description: An adjustable wrench and a screwdriver are on a white table. And the {target['class_id']} with tracker ID {target['tracker_id']} is under the adjustable wrench.\n"
        f"Reasoning: The {target['class_id']} pose {pose_str} is very close to {section_name} {section_xy_str}. "
        f"It is very likely on the table in {section_name}.\n"
        "Plan: 1. Use overlap.png as navigation evidence.\n"
        f"2. Verify the {target['class_id']} is nearest to {section_name}.\n"
        f"3. Call the AMR to {section_name}.\n"
        f"4. Pick the {target['class_id']} from the {section_name} table.\n"
        "What I have done: Compared the tracked object pose with the section anchors.\n"
        f"Now I need to: Call the AMR to {section_name}."
    )
    meta = {
        "target_object": target["class_id"],
        "target_tracker_id": target["tracker_id"],
        "target_pose": pose_str,
        "section_name": section_name,
        "section_pose": section_xy_str,
        "section_distance_m": section_dist,
        "decision": f"Call AMR to {section_name}",
    }
    return answer, meta


def build_demo_vla_payload(question: Optional[str] = None) -> Dict:
    question = question or "User need screwdriver. How can I get the screwdriver."
    tracked_objects = [dict(x) for x in DEMO_TRACKED_OBJECTS]
    final_answer, decision_meta = craft_tracking_vlm_answer(question, tracked_objects)
    meta = {
        "mode": "tracked_object_demo",
        "tracked_objects": tracked_objects,
        "evidence_image": DEMO_OVERLAP_IMAGE,
        "title": "Ops Retrieval Board",
        "subtitle": "VLM evidence, object localization, and AMR dispatch",
    }
    meta.update(decision_meta)
    return {
        "image_path": DEMO_OVERLAP_IMAGE,
        "user_prompt": question,
        "final_answer": final_answer,
        "meta": meta,
    }


def add_shadow(widget: QWidget) -> None:
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setBlurRadius(28)
    shadow.setOffset(0, 10)
    shadow.setColor(QColor(0, 0, 0, 65))
    widget.setGraphicsEffect(shadow)


def mono_label(text: str, color: str = '#D7DEE5', size: int = 11, bold: bool = False) -> QLabel:
    label = QLabel(text)
    font = QFont('DejaVu Sans Mono', size)
    font.setBold(bold)
    label.setFont(font)
    label.setStyleSheet(f'color:{color}; background:transparent;')
    label.setWordWrap(True)
    return label


class BoardFrame(QFrame):
    def __init__(self, title: str, eyebrow: str = ''):
        super().__init__()
        self.setObjectName('boardFrame')
        self.setStyleSheet(
            """
            QFrame#boardFrame {
                background:#171B20;
                border:1px solid #2A313A;
                border-radius:20px;
            }
            QLabel[class="eyebrow"] {
                color:#7E8C99;
                font-size:10px;
                font-weight:700;
                letter-spacing:1px;
            }
            QLabel[class="title"] {
                color:#F3F5F7;
                font-size:17px;
                font-weight:700;
            }
            """
        )
        add_shadow(self)
        self.root = QVBoxLayout(self)
        self.root.setContentsMargins(18, 16, 18, 16)
        self.root.setSpacing(14)
        if eyebrow:
            eye = QLabel(eyebrow)
            eye.setProperty('class', 'eyebrow')
            self.root.addWidget(eye)
        title_label = QLabel(title)
        title_label.setProperty('class', 'title')
        self.root.addWidget(title_label)


class BannerCard(QFrame):
    def __init__(self, title: str, subtitle: str, chip: str):
        super().__init__()
        self.setObjectName('bannerCard')
        self.setStyleSheet(
            """
            QFrame#bannerCard {
                background:#111417;
                border:1px solid #242B33;
                border-radius:24px;
            }
            QLabel[class="title"] {
                color:#F6F7F8;
                font-size:28px;
                font-weight:800;
            }
            QLabel[class="subtitle"] {
                color:#95A1AC;
                font-size:12px;
            }
            QLabel[class="chip"] {
                background:#FF8A3D;
                color:#111417;
                border-radius:15px;
                padding:8px 12px;
                font-size:11px;
                font-weight:800;
            }
            """
        )
        add_shadow(self)
        row = QHBoxLayout(self)
        row.setContentsMargins(22, 18, 22, 18)
        col = QVBoxLayout()
        t = QLabel(title)
        t.setProperty('class', 'title')
        s = QLabel(subtitle)
        s.setProperty('class', 'subtitle')
        col.addWidget(t)
        col.addWidget(s)
        row.addLayout(col, 1)
        c = QLabel(chip)
        c.setProperty('class', 'chip')
        row.addWidget(c, 0, Qt.AlignVCenter)


class ImageBoard(QFrame):
    def __init__(self, image_path: str, target_text: str, section_text: str):
        super().__init__()
        self.setObjectName('imageBoard')
        self.pix = QPixmap(image_path) if image_path and os.path.exists(image_path) else QPixmap()
        self.target_text = target_text
        self.section_text = section_text
        self.setStyleSheet(
            """
            QFrame {
                background:#0D1013;
                border:1px solid #2B3138;
                border-radius:18px;
            }
            QLabel[class="overlay"] {
                background:rgba(17,20,23,210);
                color:#E9EDF1;
                border:1px solid #313844;
                border-radius:14px;
                padding:7px 12px;
                font-size:11px;
                font-weight:700;
            }
            QLabel[class="bottom"] {
                color:#9AA7B3;
                font-size:12px;
            }
            """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)
        overlays = QHBoxLayout()
        left = QLabel(target_text)
        left.setProperty('class', 'overlay')
        right = QLabel(section_text)
        right.setProperty('class', 'overlay')
        overlays.addWidget(left, 0, Qt.AlignLeft)
        overlays.addStretch(1)
        overlays.addWidget(right, 0, Qt.AlignRight)
        root.addLayout(overlays)
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumHeight(430)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self.image_label, 1)
        self._update_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self):
        if self.pix.isNull():
            self.image_label.setText('No evidence image')
            self.image_label.setStyleSheet('color:#9AA7B3;')
            return
        scaled = self.pix.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)


class SmallMetric(QFrame):
    def __init__(self, label: str, value: str, accent: str):
        super().__init__()
        self.setObjectName('smallMetric')
        self.setStyleSheet(
            f"""
            QFrame#smallMetric {{
                background:#12161B;
                border:1px solid #2A313A;
                border-radius:16px;
            }}
            QLabel[class="label"] {{
                color:#7E8C99;
                font-size:10px;
                font-weight:700;
            }}
            QLabel[class="value"] {{
                color:{accent};
                font-size:21px;
                font-weight:800;
            }}
            """
        )
        body = QVBoxLayout(self)
        body.setContentsMargins(14, 12, 14, 12)
        l = QLabel(label)
        l.setProperty('class', 'label')
        v = QLabel(value)
        v.setProperty('class', 'value')
        body.addWidget(l)
        body.addWidget(v)


class PromptStrip(QFrame):
    def __init__(self, text: str):
        super().__init__()
        self.setObjectName('promptStrip')
        self.setStyleSheet(
            """
            QFrame#promptStrip {
                background:#1E252D;
                border:1px solid #353E49;
                border-radius:16px;
            }
            QLabel[class="eyebrow"] {
                color:#FF8A3D;
                font-size:10px;
                font-weight:800;
            }
            QLabel[class="body"] {
                color:#F4F6F8;
                font-size:14px;
                font-weight:700;
            }
            """
        )
        body = QVBoxLayout(self)
        body.setContentsMargins(14, 12, 14, 12)
        e = QLabel('INCOMING REQUEST')
        e.setProperty('class', 'eyebrow')
        b = QLabel(text)
        b.setProperty('class', 'body')
        b.setWordWrap(True)
        body.addWidget(e)
        body.addWidget(b)


class ReasonBlock(QFrame):
    def __init__(self, title: str, content: str, accent: str = '#57D6A1'):
        super().__init__()
        self.setObjectName('reasonBlock')
        self.setStyleSheet(
            f"""
            QFrame#reasonBlock {{
                background:#11161B;
                border:1px solid #2B333D;
                border-radius:16px;
            }}
            QLabel[class="title"] {{
                color:{accent};
                font-size:11px;
                font-weight:800;
            }}
            QLabel[class="body"] {{
                color:#D8DFE6;
                font-size:13px;
            }}
            """
        )
        body = QVBoxLayout(self)
        body.setContentsMargins(14, 12, 14, 12)
        t = QLabel(title)
        t.setProperty('class', 'title')
        c = QLabel(content)
        c.setProperty('class', 'body')
        c.setWordWrap(True)
        body.addWidget(t)
        body.addWidget(c)


class ActionRail(QFrame):
    def __init__(self, decision: str, target_pose: str, section_name: str, section_pose: str):
        super().__init__()
        self.setObjectName('actionRail')
        self.setStyleSheet(
            """
            QFrame#actionRail {
                background:#0F1318;
                border:1px solid #2A313A;
                border-radius:18px;
            }
            QLabel[class="label"] {
                color:#7E8C99;
                font-size:10px;
                font-weight:700;
            }
            QLabel[class="value"] {
                color:#F5F7F8;
                font-size:13px;
                font-weight:700;
            }
            QLabel[class="decision"] {
                color:#111417;
                background:#FF8A3D;
                border-radius:14px;
                padding:9px 12px;
                font-size:12px;
                font-weight:800;
            }
            """
        )
        body = QVBoxLayout(self)
        body.setContentsMargins(14, 14, 14, 14)
        decision_chip = QLabel(decision)
        decision_chip.setProperty('class', 'decision')
        body.addWidget(decision_chip)
        info = [
            ('TARGET POSE', target_pose),
            ('NEAREST SECTION', section_name),
            ('SECTION ANCHOR', section_pose),
        ]
        for label, value in info:
            row = QVBoxLayout()
            l = QLabel(label)
            l.setProperty('class', 'label')
            v = QLabel(value)
            v.setProperty('class', 'value')
            v.setWordWrap(True)
            row.addWidget(l)
            row.addWidget(v)
            body.addLayout(row)


class ObjectTicket(QFrame):
    def __init__(self, record: Dict):
        super().__init__()
        self.setObjectName('objectTicket')
        accent = record.get('accent', '#FF8A3D')
        self.setStyleSheet(
            f"""
            QFrame#objectTicket {{
                background:#12171D;
                border:1px solid #2B333D;
                border-radius:18px;
            }}
            QFrame[class="accent"] {{
                background:{accent};
                border-radius:4px;
            }}
            QLabel[class="name"] {{
                color:#F4F6F8;
                font-size:17px;
                font-weight:800;
            }}
            QLabel[class="tag"] {{
                color:#111417;
                background:#DCE5EC;
                border-radius:11px;
                padding:5px 9px;
                font-size:10px;
                font-weight:800;
            }}
            QLabel[class="label"] {{
                color:#73808C;
                font-size:10px;
                font-weight:700;
            }}
            QLabel[class="value"] {{
                color:#E0E6EB;
                font-size:12px;
            }}
            """
        )
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        bar = QFrame()
        bar.setProperty('class', 'accent')
        bar.setFixedWidth(8)
        root.addWidget(bar)
        content = QWidget()
        content.setStyleSheet('background:transparent;')
        body = QVBoxLayout(content)
        body.setContentsMargins(16, 14, 16, 14)
        head = QHBoxLayout()
        name = QLabel(record['class_id'])
        name.setProperty('class', 'name')
        tid = QLabel(f"TRACKER {record['tracker_id']}")
        tid.setProperty('class', 'tag')
        head.addWidget(name, 1)
        head.addWidget(tid, 0)
        body.addLayout(head)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        fields = [
            ('POSE TO MAP', pose_to_string(record['pose_to_map'])),
            ('LAST-SEEN', record['last_seen']),
        ]
        for idx, (label, value) in enumerate(fields):
            l = QLabel(label)
            l.setProperty('class', 'label')
            v = mono_label(value, '#D7DEE5', 11, False)
            grid.addWidget(l, idx, 0)
            grid.addWidget(v, idx, 1)
        body.addLayout(grid)
        root.addWidget(content, 1)


class OpsRetrievalBoard(QMainWindow):
    def __init__(self, image_path: str, user_prompt: str, final_answer: str, meta: Optional[Dict] = None):
        super().__init__()
        self.meta = meta or {}
        self.setWindowTitle(self.meta.get('title', 'Ops Retrieval Board'))
        self.resize(1540, 980)
        root = QWidget()
        root.setObjectName('boardRoot')
        self.setCentralWidget(root)
        self.setStyleSheet(
            """
            QMainWindow {
                background:#0D1115;
                color:#E8EDF1;
                font-family:'Noto Sans CJK TC';
            }
            QWidget#boardRoot {
                background:#0D1115;
                color:#E8EDF1;
                font-family:'Noto Sans CJK TC';
            }
            QScrollArea {
                border:none;
                background:transparent;
            }
            QScrollArea > QWidget > QWidget {
                background:transparent;
            }
            """
        )
        page = QVBoxLayout(root)
        page.setContentsMargins(18, 18, 18, 18)
        page.setSpacing(16)

        banner = BannerCard(
            self.meta.get('title', 'Ops Retrieval Board'),
            self.meta.get('subtitle', 'VLM evidence, object localization, and AMR dispatch'),
            self.meta.get('decision', 'AMR pending'),
        )
        page.addWidget(banner)

        body = QHBoxLayout()
        body.setSpacing(16)
        page.addLayout(body, 1)

        left = QVBoxLayout()
        left.setSpacing(16)
        body.addLayout(left, 2)

        evidence_frame = BoardFrame('Evidence Map', 'PRIMARY BOARD')
        evidence_frame.root.addWidget(
            ImageBoard(
                image_path=image_path,
                target_text=f"Target  {self.meta.get('target_object', 'unknown').upper()}  |  Tracker {self.meta.get('target_tracker_id', '-')}",
                section_text=f"Nearest  {self.meta.get('section_name', 'unknown').upper()}  {self.meta.get('section_pose', '')}",
            ),
            1,
        )
        left.addWidget(evidence_frame, 3)

        reasoning_frame = BoardFrame('Decision Logic', 'VLM ANALYSIS')
        reasoning_frame.root.addWidget(PromptStrip(user_prompt))
        parsed = []
        for line in final_answer.splitlines():
            if ':' in line:
                k, v = line.split(':', 1)
                parsed.append((k.strip(), v.strip()))
        interesting = {'Scene description', 'Reasoning', 'Now I need to'}
        for k, v in parsed:
            if k in interesting:
                accent = '#57D6A1' if k != 'Now I need to' else '#FF8A3D'
                reasoning_frame.root.addWidget(ReasonBlock(k, v, accent))
        left.addWidget(reasoning_frame, 2)

        right = QVBoxLayout()
        right.setSpacing(16)
        body.addLayout(right, 1)

        summary_frame = BoardFrame('Mission Snapshot', 'STATUS')
        summary_grid = QWidget()
        summary_grid.setStyleSheet('background:transparent;')
        summary_layout = QGridLayout(summary_grid)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_layout.setHorizontalSpacing(12)
        summary_layout.setVerticalSpacing(12)
        tracked = self.meta.get('tracked_objects', [])
        cards = [
            SmallMetric('TRACKED OBJECTS', str(len(tracked)), '#FF8A3D'),
            SmallMetric('TARGET', self.meta.get('target_object', 'N/A').upper(), '#57D6A1'),
            SmallMetric('SECTION', self.meta.get('section_name', 'N/A').upper(), '#7DD3FC'),
            SmallMetric('DISPATCH', 'READY', '#FACC15'),
        ]
        for idx, card in enumerate(cards):
            summary_layout.addWidget(card, idx // 2, idx % 2)
        summary_frame.root.addWidget(summary_grid)
        right.addWidget(summary_frame)

        action_frame = BoardFrame('Action Rail', 'NEXT MOVE')
        action_frame.root.addWidget(
            ActionRail(
                decision=self.meta.get('decision', 'Call AMR'),
                target_pose=self.meta.get('target_pose', ''),
                section_name=self.meta.get('section_name', ''),
                section_pose=self.meta.get('section_pose', ''),
            )
        )
        right.addWidget(action_frame)

        object_frame = BoardFrame('Tracked Objects', 'LOCALIZED TOOLS')
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        container.setStyleSheet('background:transparent;')
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)
        for record in tracked:
            box.addWidget(ObjectTicket(record))
        box.addStretch(1)
        scroll.setWidget(container)
        object_frame.root.addWidget(scroll, 1)
        right.addWidget(object_frame, 2)


def launch_vla_dashboard_gui(image_path: str, user_prompt: str, final_answer: str, feedback_out: str = '', meta: Optional[Dict] = None):
    _ = feedback_out
    app = QApplication.instance() or QApplication(sys.argv)
    w = OpsRetrievalBoard(image_path=image_path, user_prompt=user_prompt, final_answer=final_answer, meta=meta)
    w.show()
    app.exec_()


def save_vla_dashboard_preview(
    image_path: str,
    user_prompt: str,
    final_answer: str,
    output_path: str,
    meta: Optional[Dict] = None,
) -> str:
    app = QApplication.instance() or QApplication(sys.argv)
    window = OpsRetrievalBoard(image_path=image_path, user_prompt=user_prompt, final_answer=final_answer, meta=meta)
    saved = {"ok": False}

    def _capture():
        window.show()
        app.processEvents()
        pixmap = window.grab()
        saved["ok"] = pixmap.save(output_path)
        window.close()
        app.quit()

    QTimer.singleShot(250, _capture)
    app.exec_()
    if not saved["ok"]:
        raise RuntimeError(f"Failed to save preview image to {output_path}")
    return output_path
