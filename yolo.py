from ultralytics import YOLO


def yolo_learning():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device="cpu",
        augment=False,
        mosaic=False,
        mixup=False
    )