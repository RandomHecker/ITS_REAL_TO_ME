from ultralytics import YOLO

model = YOLO("yolo11x.pt")

results = model.train(
    data="/home/hsuanhao/vision/image_data_20260721/YOLODataset/dataset.yaml",
    epochs=150,
    imgsz=640,
    device=0,
    batch=8,
    patience=15
)
