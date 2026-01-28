from ultralytics import YOLO


def yolo_training():
    data_yaml_files = [
        #"data1.yaml",
        #"data2.yaml",
        #"data3.yaml",
        #"data4.yaml",
        #"data5.yaml",
        "data.yaml"
    ]

    epochs = 5
    img_size = 400

    for fold_idx, data_yaml in enumerate(data_yaml_files):
        model = YOLO("runs_kfold/fold_05/weights/best.pt")

        model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=img_size,
            device="cpu",
            project="runs_kfold",
            #name=f"fold_{fold_idx}",
            name=f"wynik",
            exist_ok=False,
            batch = 32,
            augment = False,
            mosaic = False,
            mixup = False
        )


def yolo_testing():
    img_size = 400

    model = YOLO("runs_kfold/wynik/weights/best.pt")

    metrics = model.val(
        data="test.yaml",
        split="test",
        imgsz=img_size,
        device="cpu",
        batch=32,
        conf=0.5,
        save=True
    )

    print(metrics)