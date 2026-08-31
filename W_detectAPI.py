import os
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, MyLoadImages
from utils.general import (LOGGER, Profile, check_img_size, scale_boxes, non_max_suppression)
from utils.plots import Annotator
from utils.torch_utils import select_device


class YoloOpt:
    def __init__(self, weights='gelan-c-det/best.pt',
                 imgsz=(640, 640), conf_thres=0.25,
                 iou_thres=0.45, device='cuda:0', view_img=False,
                 classes=None, agnostic_nms=False,
                 augment=False, update=False, exist_ok=False,
                 project='/detect/result', name='result_exp',
                 save_csv=True):
        self.weights = weights
        self.source = None
        self.imgsz = imgsz if imgsz else (640, 640)
        self.conf_thres = conf_thres
        self.iou_thres = iou_thres
        self.device = device
        self.view_img = view_img
        self.classes = classes
        self.agnostic_nms = agnostic_nms
        self.augment = augment
        self.update = update
        self.exist_ok = exist_ok
        self.project = project
        self.name = name
        self.save_csv = save_csv


class DetectAPI:
    def __init__(self, weights, imgsz=640, conf_thres=0.25):
        self.opt = YoloOpt(weights=weights, imgsz=imgsz, conf_thres=conf_thres)

        # 检查设备参数
        if self.opt.device.lower() == 'cuda':
            self.opt.device = 'cuda:0'
        self.device = select_device(self.opt.device)
        self.half = self.device.type != 'cpu'

        # 加载模型
        self.model = DetectMultiBackend(weights, device=self.device, dnn=False)
        self.stride = self.model.stride
        self.names = self.model.names
        self.pt = self.model.pt
        self.imgsz = check_img_size(imgsz, s=self.stride)

        if self.half:
            self.model.half()

        self.names = self.model.module.names if hasattr(self.model, 'module') else self.model.names
        self.colors = [(0, 255, 128)] * len(self.names)  # 固定为青绿色 (BGR: (0, 255, 128))

    def detect(self, source):
        if not isinstance(source, list):
            raise TypeError('Source must be a list containing images read by cv2.')

        dataset = MyLoadImages(source)
        bs = 1

        if self.device.type != 'cpu':
            self.model(torch.zeros(1, 3, self.imgsz, self.imgsz).to(self.device).type_as(
                next(self.model.parameters())))

        dt = Profile(), Profile(), Profile()
        for im, im0s in dataset:
            with dt[0]:
                im = torch.from_numpy(im).to(self.device)
                im = im.half() if self.half else im.float()
                im /= 255.0
                if len(im.shape) == 3:
                    im = im[None]

                pred = self.model(im, augment=self.opt.augment)[0]

                with dt[2]:
                    pred = non_max_suppression(pred, self.opt.conf_thres, self.opt.iou_thres,
                                               self.opt.classes, self.opt.agnostic_nms)

                det = pred[0]
                im0 = im0s.copy()
                xyxy_list = []
                conf_list = []
                class_id_list = []
                annotator = Annotator(im0, line_width=3, example=str(self.names))
                if len(det):
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()
                    for *xyxy, conf, cls in reversed(det):
                        xyxy_list.append(xyxy)
                        conf_list.append(conf.item())  # 转换为普通 Python 浮点数
                        class_id_list.append(int(cls))
                        label = f'{self.names[int(cls)]} {conf:.2f}'
                        annotator.box_label(xyxy, label, color=self.colors[int(cls)])

            return im0, class_id_list, xyxy_list, conf_list

