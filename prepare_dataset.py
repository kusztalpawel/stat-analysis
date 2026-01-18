import numpy as np
from pathlib import Path
import shutil

from pathlib import Path
from sklearn.model_selection import KFold

def prepare_dataset(df, output_dir, class_names, test_ratio=0.1, random_seed=42):
    output_dir = Path(output_dir)

    class_id_map = {old_id: new_id for new_id, old_id in enumerate(sorted(class_names.keys()))}
    df = df.copy()
    df["class_id"] = df["class_id"].map(class_id_map)

    all_images = df["image"].unique()
    rng = np.random.default_rng(random_seed)
    shuffled_images = rng.permutation(all_images)
    split_idx = int(len(shuffled_images) * (1 - test_ratio))
    train_images = shuffled_images[:split_idx]
    test_images = shuffled_images[split_idx:]

    train_df = df[df["image"].isin(train_images)].reset_index(drop=True)
    test_df = df[df["image"].isin(test_images)].reset_index(drop=True)

    print(f"Liczba obrazów train: {len(train_images)}, test: {len(test_images)}")

    for folder in ["images/train", "images/val", "labels/train", "labels/val"]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    def save_subset(subset_df, image_list, img_folder, label_folder):
        for img_name in image_list:
            objects = subset_df[subset_df["image"] == img_name]

            if objects.empty:
                continue

            label_path = label_folder / (Path(img_name).stem + ".txt")
            with open(label_path, "w") as f:
                for _, row in objects.iterrows():
                    f.write(f"{row['class_id']} "f"{row['x_center']:.5f} "f"{row['y_center']:.5f} "f"{row['width']:.5f} "f"{row['height']:.5f}\n")

            src_img_path = img_name
            dst_img_path = img_folder / Path(img_name).name
            shutil.copy(src_img_path, dst_img_path)

    save_subset(train_df, train_images,
                img_folder=output_dir / "images/train",
                label_folder=output_dir / "labels/train")

    save_subset(test_df, test_images,
                img_folder=output_dir / "images/val",
                label_folder=output_dir / "labels/val")


def kfold(images_dir, labels_dir, output_dir, k=5):
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    output_dir = Path(output_dir)

    image_files = sorted(images_dir.glob("*.png"))

    kf = KFold(n_splits=k, shuffle=True)

    for fold_idx, (_, fold_indices) in enumerate(kf.split(image_files)):
        fold_path = output_dir / f"fold_{fold_idx}"
        fold_images = fold_path / "images"
        fold_labels = fold_path / "labels"

        fold_images.mkdir(parents=True, exist_ok=True)
        fold_labels.mkdir(parents=True, exist_ok=True)

        for idx in fold_indices:
            img_path = image_files[idx]
            label_path = labels_dir / f"{img_path.stem}.txt"
            if not label_path.exists():
                print("Błąd ścieżki: ", label_path)

            shutil.copy(img_path, fold_images / img_path.name)

            if label_path.exists():
                shutil.copy(label_path, fold_labels / label_path.name)