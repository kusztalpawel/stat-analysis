import json
import math

import cv2
import pandas as pd

from PIL import Image, ImageEnhance, ImageOps, ImageDraw
import random
import numpy as np
from copy import deepcopy

from PIL.ImagePath import Path

def horizontal_flip(aug_img, aug_json):
    aug_img = ImageOps.mirror(aug_img)
    width = aug_img.width
    for obj in aug_json["objects"]:
        x_min, y_min = obj["points"]["exterior"][0]
        x_max, y_max = obj["points"]["exterior"][1]
        obj["points"]["exterior"][0][0] = width - x_max
        obj["points"]["exterior"][1][0] = width - x_min
    return aug_img, aug_json

def vertical_flip(aug_img, aug_json):
    aug_img = ImageOps.flip(aug_img)
    height = aug_img.height
    for obj in aug_json["objects"]:
        x_min, y_min = obj["points"]["exterior"][0]
        x_max, y_max = obj["points"]["exterior"][1]
        obj["points"]["exterior"][0][1] = height - y_max
        obj["points"]["exterior"][1][1] = height - y_min
    return aug_img, aug_json

def rotate_point(x, y, cx, cy, angle_deg):
    angle_rad = math.radians(angle_deg)
    tx = x - cx
    ty = y - cy
    rx = tx * math.cos(angle_rad) - ty * math.sin(angle_rad)
    ry = tx * math.sin(angle_rad) + ty * math.cos(angle_rad)
    return rx, ry

def rotate_bbox(bbox, img_width, img_height, angle_deg, offset_x, offset_y):
    (x1, y1), (x2, y2) = bbox
    cx = img_width / 2
    cy = img_height / 2

    points = [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]
    rotated = [rotate_point(x, y, cx, cy, angle_deg) for (x, y) in points]

    rotated = [(x + offset_x, y + offset_y) for (x, y) in rotated]

    xs = [p[0] for p in rotated]
    ys = [p[1] for p in rotated]
    new_bbox = [[int(min(xs)), int(min(ys))], [int(max(xs)), int(max(ys))]]
    return new_bbox

def rotation(aug_img, aug_json):
    angle_deg = random.randint(0, 360)
    w, h = aug_img.size
    rotated_img = aug_img.rotate(-angle_deg, expand=True)
    new_w, new_h = rotated_img.size
    aug_json["size"] = {"width": new_w, "height": new_h}

    for obj in aug_json["objects"]:
        x_min, y_min = obj["points"]["exterior"][0]
        x_max, y_max = obj["points"]["exterior"][1]
        bbox = [[x_min, y_min], [x_max, y_max]]
        rotated_bbox = rotate_bbox(bbox, w, h, angle_deg, new_w/2, new_h/2)
        obj["points"]["exterior"][0] = rotated_bbox[0]
        obj["points"]["exterior"][1] = rotated_bbox[1]

    return rotated_img, aug_json

def gaussian(aug_img):
    img = cv2.cvtColor(np.array(aug_img), cv2.COLOR_RGBA2BGR)
    gauss = np.random.normal(0, 15, (img.shape[0], img.shape[1]))

    noisy_image = np.zeros(img.shape, np.float32)

    noisy_image[:, :, 0] = img[:, :, 0] + gauss
    noisy_image[:, :, 1] = img[:, :, 1] + gauss
    noisy_image[:, :, 2] = img[:, :, 2] + gauss

    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)

    rgb = cv2.cvtColor(noisy_image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    return pil_img

def brightening(aug_img):
    enhancer = ImageEnhance.Brightness(aug_img)
    factor = random.uniform(1.5, 2.5)
    aug_img = enhancer.enhance(factor)
    return aug_img


def zoom_image_and_bboxes(img: Image.Image, json_data: dict, scale: float):
    if scale <= 0:
        raise ValueError("Skala musi być większa od 0")

    w, h = img.size
    new_w = int(w * scale)
    new_h = int(h * scale)

    img_resized = img.resize((new_w, new_h), resample=Image.Resampling.BICUBIC)

    left = (new_w - w) // 2
    top = (new_h - h) // 2

    for obj in json_data["objects"]:
        x_min, y_min = obj["points"]["exterior"][0]
        x_max, y_max = obj["points"]["exterior"][1]

        x_min = x_min * scale
        y_min = y_min * scale
        x_max = x_max * scale
        y_max = y_max * scale

        x_min -= left
        x_max -= left
        y_min -= top
        y_max -= top

        x_min = max(0, min(w, x_min))
        x_max = max(0, min(w, x_max))
        y_min = max(0, min(h, y_min))
        y_max = max(0, min(h, y_max))

        obj["points"]["exterior"][0] = [x_min, y_min]
        obj["points"]["exterior"][1] = [x_max, y_max]

    img_cropped = img_resized.crop((left, top, left + w, top + h))

    return img_cropped, json_data


def shift_image_and_bboxes(img: Image.Image, json_data: dict, shift_x: int, shift_y: int):
    w, h = img.size

    if img.mode != "RGBA":
        img = img.convert("RGBA")

    new_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))

    src_left = max(-shift_x, 0)
    src_top = max(-shift_y, 0)
    src_right = min(w, w - shift_x)
    src_bottom = min(h, h - shift_y)

    cropped = img.crop((src_left, src_top, src_right, src_bottom))

    dest_x = max(shift_x, 0)
    dest_y = max(shift_y, 0)

    new_img.paste(cropped, (dest_x, dest_y), mask=cropped)

    for obj in json_data["objects"]:
        x_min, y_min = obj["points"]["exterior"][0]
        x_max, y_max = obj["points"]["exterior"][1]

        x_min += shift_x
        x_max += shift_x
        y_min += shift_y
        y_max += shift_y

        x_min = max(0, min(w, x_min))
        x_max = max(0, min(w, x_max))
        y_min = max(0, min(h, y_min))
        y_max = max(0, min(h, y_max))

        obj["points"]["exterior"][0] = [x_min, y_min]
        obj["points"]["exterior"][1] = [x_max, y_max]

    return new_img, json_data

def augment_image_and_json(image_path, json_path, output_dir, class_counts, repetition_number):
    img = Image.open(image_path)
    with open(json_path) as f:
        data = json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)

    one_time_variants = [
        "flip_horizontal",
        "flip_vertical"
    ]

    many_time_variants = [
        "rotate",
        "brightness",
        "zoom",
        "shift",
        "gaussian_noise"
    ]

    aug_variants = []
    aug_variants.extend(one_time_variants)

    for i in range(repetition_number):
        aug_variants.extend(many_time_variants)

    suffix_counters = {}

    for aug in aug_variants:
        aug_img = img.copy()
        aug_json = deepcopy(data)
        suffix = aug

        if aug == "flip_horizontal":
            aug_img, aug_json = vertical_flip(aug_img, aug_json)
        elif aug == "flip_vertical":
            aug_img, aug_json = horizontal_flip(aug_img, aug_json)
        elif aug == "rotate":
            aug_img, aug_json = rotation(aug_img, aug_json)
        elif aug == "brightness":
            aug_img = brightening(aug_img)
        elif aug == "gaussian_noise":
            aug_img = gaussian(aug_img)
        elif aug == "zoom":
            aug_img, aug_json = zoom_image_and_bboxes(aug_img, aug_json, random.uniform(1.05, 1.3))
        elif aug == "shift":
            aug_img, aug_json = shift_image_and_bboxes(aug_img, aug_json, random.randint(0, 40), random.randint(0, 40))

        if suffix not in suffix_counters:
            suffix_counters[suffix] = 1
        else:
            suffix_counters[suffix] += 1

        repetition_suffix = suffix_counters[suffix]

        new_image_name = f"{image_path.stem}_{suffix}_{repetition_suffix}{image_path.suffix}"
        aug_img.save(output_dir / new_image_name)

        name = json_path.stem
        base_name = name.split(".")[0]

        new_json_name = f"{base_name}_{suffix}_{repetition_suffix}.json"
        with open(output_dir / new_json_name, "w") as f:
            json.dump(aug_json, f, indent=4)

        for obj in aug_json["objects"]:
            class_counts[obj["classTitle"]] = class_counts.get(obj["classTitle"], 0) + 1


def show_image_with_bboxes(img: Image.Image, bbox_list):
    draw = ImageDraw.Draw(img)

    if len(bbox_list) == 2 and all(isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in bbox_list):
        bbox_list = [bbox_list]

    for bbox in bbox_list:
        if len(bbox) != 2:
            raise ValueError(f"Wrong bbox: {bbox}")
        (x_min, y_min), (x_max, y_max) = bbox
        draw.rectangle([x_min, y_min, x_max, y_max], outline="red", width=2)

    img.show()

def augment(class_count, images_dir, jsons_dir, augmented_dir, output_dir: Path):
    biggest_group = max(class_count.values())
    class_counts = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    for img_path in sorted(images_dir.glob("*.png")):
        json_path = jsons_dir / f"{img_path.stem}.png.json"
        if json_path.exists():
            with open(json_path) as f:
                data = json.load(f)
            r_values = [
                round(biggest_group / class_count[obj["classTitle"]])
                for obj in data["objects"]
                if class_count.get(obj["classTitle"], 0) > 0
            ]
            repetitions_number = 1 if 1 in r_values else int(max(r_values, default=1) * 1.5)

            augment_image_and_json(img_path, json_path, augmented_dir, class_counts, repetitions_number)

    df_counts = pd.DataFrame([
        {"classTitle": k, "count": v} for k, v in sorted(class_counts.items(), key=lambda x: x[0])
    ])
    df_counts.to_csv(output_dir / "class_counts_aug.csv", index=False)

    return class_counts