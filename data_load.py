import os
import json
import pandas as pd
import cv2

def load_json_yolo(directory):
    data = []

    for filename in os.listdir(directory):
        if not filename.endswith(".json"):
            continue

        json_path = os.path.join(directory, filename)
        with open(json_path, "r") as f:
            label = json.load(f)

        img_name = filename.replace(".json", ".png")
        img_path = os.path.join(directory, img_name)

        img_width = label["size"]["width"]
        img_height = label["size"]["height"]

        for obj in label["objects"]:
            class_id = obj["classId"]
            exterior = obj["points"]["exterior"]

            x1, y1 = exterior[0]
            x2, y2 = exterior[1]

            x_center = (x1 + x2) / 2 / img_width
            y_center = (y1 + y2) / 2 / img_height
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height

            data.append({
                "image": img_path,
                "class_id": class_id,
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height
            })

    df = pd.DataFrame(data)
    #show_yolo_bbox(df, 10710)
    return df

def show_yolo_bbox(df, row_idx=0):
    row = df.iloc[row_idx]

    img_path = row["image"]
    img = cv2.imread(img_path)
    if img is None:
        print(f"Nie można wczytać obrazu: {img_path}")
        return

    h, w = img.shape[:2]

    x_center = row["x_center"] * w
    y_center = row["y_center"] * h
    bbox_w = row["width"] * w
    bbox_h = row["height"] * h

    x1 = int(x_center - bbox_w / 2)
    y1 = int(y_center - bbox_h / 2)
    x2 = int(x_center + bbox_w / 2)
    y2 = int(y_center + bbox_h / 2)

    color = (0, 255, 0)
    thickness = 2
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    cv2.putText(img, str(row["class_id"]), (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("YOLO BBox Check", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()