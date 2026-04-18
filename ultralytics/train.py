from ultralytics import YOLO

model = YOLO("yolo11x.pt")

results = model.train(
    data="/home/hsuanhao/dataset/reducer_tool_combined/dataset.yaml",
    epochs=150,
    imgsz=640,
    device=0,
    batch=8,
    patience=15
)
