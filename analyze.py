import json
from pathlib import Path
from typing import Dict, List, Tuple, Any
from PIL import Image, UnidentifiedImageError
import pandas as pd
from pandas import DataFrame

VALID_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def load_meta(meta_path: Path) -> Dict[int, str]:
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    classes = meta.get("classes", [])
    mapping = {c["id"]: c["title"] for c in classes}
    return mapping


def find_files(images_dir: Path, jsons_dir: Path) -> Tuple[Dict[str, Path], Dict[str, Path]]:
    img_map = {}
    for p in images_dir.iterdir():
        if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXT:
            img_map[p.stem] = p
    json_map = {}
    for p in jsons_dir.iterdir():
        if p.is_file() and p.suffix.lower() == ".json":
            json_map[p.stem.split(".")[0]] = p
    return img_map, json_map


def validate_annotation(json_path: Path, image_size: Tuple[int, int], class_map: Dict[int, str]) -> Tuple[bool, List[str], List[Dict[str, Any]]]:
    errors = []
    valid_objects = []
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return False, [f"JSON decode error: {e}"], []

    objects = data.get("objects", [])
    if not isinstance(objects, list):
        return False, ["'objects' not a list"], []

    width, height = image_size

    for idx, obj in enumerate(objects):
        obj_errors = []
        class_id = obj.get("classId")
        if class_id is None:
            obj_errors.append("missing classId")
        elif class_id not in class_map:
            obj_errors.append(f"classId {class_id} not in meta.json")
        points = obj.get("points", {})
        exterior = points.get("exterior")
        size = data.get("size")
        width_json, height_json = size["width"], size["height"]
        if width_json != width or height_json != height:
            obj_errors.append(f"invalid size values: {width_json} (width {width}), {height_json} (height {height})")

        if not exterior or not isinstance(exterior, list) or len(exterior) != 2:
            obj_errors.append("invalid exterior format (expected [[x1,y1],[x2,y2]])")
        else:
            try:
                (x1, y1), (x2, y2) = exterior
                x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))
                if not (0 <= x1 < x2 <= width):
                    obj_errors.append(f"x coords out of bounds or order: {x1}, {x2} (width {width})")
                if not (0 <= y1 < y2 <= height):
                    obj_errors.append(f"y coords out of bounds or order: {y1}, {y2} (height {height})")
            except Exception as e:
                obj_errors.append(f"invalid coordinate values: {e}")

        if obj_errors:
            errors.append({"object_index": idx, "errors": obj_errors})
        else:
            valid_objects.append({
                "classId": class_id,
                "classTitle": class_map[class_id],
                "bbox": [x1, y1, x2, y2]
            })

    is_valid = len(errors) == 0 and len(objects) > 0
    if not objects:
        errors.append("no objects in JSON")
        is_valid = False
    return is_valid, errors, valid_objects


def analyze_dataset(root: Path, output_dir: Path) -> tuple[
    DataFrame, dict[str, Path], dict[str, Path], dict[str, int], list[Any]]:
    images_dir = root / "img"
    jsons_dir = root / "ann"
    meta_path = root / "meta.json"

    if not images_dir.exists() or not jsons_dir.exists() or not meta_path.exists():
        raise FileNotFoundError("Upewnij się, że katalogi img/ i ann/ oraz meta.json istnieją w katalogu root.")

    class_map = load_meta(meta_path)

    img_map, json_map = find_files(images_dir, jsons_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    invalid_records = []
    summary_rows = []
    class_counts: Dict[str, int] = {title: 0 for title in class_map.values()}

    all_keys = sorted(set(img_map.keys()) | set(json_map.keys()))

    for key in all_keys:
        img_path = img_map.get(key)
        json_path = json_map.get(key)
        row = {
            "basename": key,
            "image_path": str(img_path) if img_path else None,
            "json_path": str(json_path) if json_path else None,
            "image_openable": False,
            "image_size_width": None,
            "image_size_height": None,
            "json_valid": False,
            "num_objects": 0,
            "object_errors": []
        }

        if img_path and img_path.exists():
            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    width, height = im.size
                row["image_openable"] = True
                row["image_size_width"] = width
                row["image_size_height"] = height
            except UnidentifiedImageError:
                row["image_openable"] = False
                row["object_errors"] = "image cannot be opened (corrupt or unsupported)"
            except Exception as e:
                row["image_openable"] = False
                row["object_errors"] = f"image open error: {e}"
        else:
            row["object_errors"] = ["missing image file"]

        if json_path and json_path.exists() and row["image_openable"]:
            is_valid, errors, valid_objects = validate_annotation(json_path,
                                                                 (row["image_size_width"], row["image_size_height"]),
                                                                 class_map)
            row["json_valid"] = is_valid
            row["num_objects"] = len(valid_objects)
            if errors:
                row["object_errors"] = errors
            for obj in valid_objects:
                class_counts[obj["classTitle"]] = class_counts.get(obj["classTitle"], 0) + 1
        else:
            if not json_path:
                row["object_errors"] = (row["object_errors"] or []) + ["missing json file"]
            elif not row["image_openable"]:
                row["object_errors"] = (row["object_errors"] or []) + ["skipped json validation because image not openable"]

        if not (row["image_openable"] and row["json_valid"]):
            invalid_records.append(row)

        for record in invalid_records:
            img_path = record.get("image_path")
            if img_path:
                img_path = Path(img_path)
                if img_path.exists():
                    print(f"Deleted: {img_path}")
                    img_path.unlink()

            json_path = record.get("json_path")
            if json_path:
                json_path = Path(json_path)
                if json_path.exists():
                    print(f"Deleted: {json_path}")
                    json_path.unlink()

        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(output_dir / "summary.csv", index=False)

    df_invalid = pd.DataFrame(invalid_records)
    df_invalid.to_csv(output_dir / "invalid_records.csv", index=False)

    df_counts = pd.DataFrame([
        {"classTitle": k, "count": v} for k, v in sorted(class_counts.items(), key=lambda x: x[0])
    ])
    df_counts.to_csv(output_dir / "class_counts.csv", index=False)

    return df_counts, img_map, json_map, class_counts, invalid_records

def main():
    root = Path("raw_dataset")
    output = Path("output")

    analyze_dataset(root, output)

if __name__ == "__main__":
    main()