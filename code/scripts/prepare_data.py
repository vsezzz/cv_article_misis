# C:\Users\CifronPro\Desktop\cv\cv_article3\scripts\prepare_data.py
from pathlib import Path
import csv
import json
import os
import shutil
import cv2
import numpy as np
from PIL import Image

try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass

SRC_ROOT = Path(r"C:\Users\CifronPro\Desktop\cv\cv_article2\script\real_dataset\split_data")
DST_ROOT = Path(r"C:\Users\CifronPro\Desktop\cv\cv_article3")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".avif"}
SPLITS = ["train_aug", "val", "test"]
RFDETR_SPLIT_MAP = {"train_aug": "train", "val": "valid", "test": "test"}

# Точная ручная разметка подтипа rainbow на val (13) и test (11)
MANUAL_RAINBOW_PREFIXES = {
    "test": (
        "16_jpg", "1_jpg", "21_jpg", "32_jpeg", "42_jpeg", "63_jpg",
        "istockphoto-537245", "oil890_jpg", "oils3_jpg", "os33_jpg", "os55_jpg",
    ),
    "val": (
        "5_jpg", "7_jpg", "10_jpg", "11_jpg", "65_jpg",
        "istockphoto-1312601533", "istockphoto-1347334860",
        "o15_jpg", "oil7_jpg", "oil78_webp", "oil567_jpg", "oils67_jpg", "os4_jpg",
    ),
}


def imread_any(path: Path) -> np.ndarray:
    """Читает изображения любых форматов, включая .avif и пути с кириллицей."""
    if path.suffix.lower() != ".avif":
        raw = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is not None:
            return img
    with Image.open(path) as pil_img:
        rgb = np.array(pil_img.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def imwrite_unicode(path: Path, img: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise RuntimeError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def link_or_convert_image(src: Path, dst_dir: Path, img_bgr: np.ndarray) -> Path:
    """Создаёт hardlink (0 байт) или конвертирует .avif -> .png в рабочую папку."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() == ".avif":
        dst = dst_dir / f"{src.stem}.png"
        if not dst.exists():
            imwrite_unicode(dst, img_bgr)
        return dst
    dst = dst_dir / src.name
    if not dst.exists():
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return dst


def parse_yolo_polygons(label_path: Path, w: int, h: int) -> list[np.ndarray]:
    polys = []
    if not label_path.exists():
        return polys
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return polys
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
        coords[:, 0] = np.clip(coords[:, 0] * w, 0.0, float(w - 1))
        coords[:, 1] = np.clip(coords[:, 1] * h, 0.0, float(h - 1))
        if len(coords) >= 3:
            polys.append(coords)
    return polys


def polygon_area(pts: np.ndarray) -> float:
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def area_bucket(ratio_pct: float) -> str:
    if ratio_pct <= 0.0:
        return "empty"
    if ratio_pct < 1.0:
        return "<1%"
    if ratio_pct < 5.0:
        return "1-5%"
    if ratio_pct < 15.0:
        return "5-15%"
    if ratio_pct < 35.0:
        return "15-35%"
    return ">35%"


def estimate_optical_metrics(img_bgr: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    fg = mask > 0
    if not np.any(fg):
        return 0.0, 0.0, 0.0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h_rad = hsv[..., 0][fg] * (2.0 * np.pi / 180.0)
    s_norm = hsv[..., 1][fg] / 255.0
    v_norm = hsv[..., 2][fg] / 255.0
    w_sum = float(np.sum(s_norm) + 1e-6)
    c_mean = float(np.sum(s_norm * np.cos(h_rad)) / w_sum)
    s_mean = float(np.sum(s_norm * np.sin(h_rad)) / w_sum)
    circ_var = float(1.0 - np.hypot(c_mean, s_mean))
    return float(np.mean(v_norm)), float(np.mean(s_norm)), circ_var


def process_split(split_name: str):
    img_dir = SRC_ROOT / split_name / "images"
    lbl_dir = SRC_ROOT / split_name / "labels"

    mask_out_dir = DST_ROOT / "data" / "masks" / split_name
    rf_split_dir = DST_ROOT / "data" / "rfdetr_coco" / RFDETR_SPLIT_MAP[split_name]
    yolo_split_img_dir = DST_ROOT / "data" / "yolo_clean" / split_name / "images"
    yolo_split_lbl_dir = DST_ROOT / "data" / "yolo_clean" / split_name / "labels"
    coco_out_path = DST_ROOT / "data" / "coco" / f"{split_name}.json"
    meta_out_path = DST_ROOT / "data" / f"{split_name}_meta.csv"

    for d in (mask_out_dir, rf_split_dir, yolo_split_img_dir, yolo_split_lbl_dir, coco_out_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    img_files = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS
    )

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "oil_spill", "supercategory": "spill"}],
    }
    ann_id = 1
    meta_rows = []
    nosyn_clean_paths = []
    avif_found = []

    for img_id, img_path in enumerate(img_files, start=1):
        img = imread_any(img_path)
        h, w = img.shape[:2]
        if img_path.suffix.lower() == ".avif":
            avif_found.append(img_path.name)

        # Рабочие копии (hardlink или png для .avif) для RF-DETR и YOLO
        rf_img_path = link_or_convert_image(img_path, rf_split_dir, img)
        yolo_img_path = link_or_convert_image(img_path, yolo_split_img_dir, img)

        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        yolo_lbl_dst = yolo_split_lbl_dir / f"{yolo_img_path.stem}.txt"
        if not yolo_lbl_dst.exists():
            if lbl_path.exists():
                shutil.copy2(lbl_path, yolo_lbl_dst)
            else:
                yolo_lbl_dst.write_text("", encoding="utf-8")

        polys = parse_yolo_polygons(lbl_path, w, h)

        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in polys:
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
        mask_path = mask_out_dir / f"{img_path.stem}.png"
        imwrite_unicode(mask_path, mask)

        coco["images"].append(
            {
                "id": img_id,
                "file_name": rf_img_path.name,
                "width": w,
                "height": h,
            }
        )

        for poly in polys:
            area = polygon_area(poly)
            if area < 1.0:
                continue
            x_min, y_min = float(poly[:, 0].min()), float(poly[:, 1].min())
            x_max, y_max = float(poly[:, 0].max()), float(poly[:, 1].max())
            bw, bh = max(1.0, x_max - x_min), max(1.0, y_max - y_min)
            seg_flat = [round(float(v), 2) for v in poly.reshape(-1)]
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 0,
                    "segmentation": [seg_flat],
                    "area": round(area, 2),
                    "bbox": [round(x_min, 2), round(y_min, 2), round(bw, 2), round(bh, 2)],
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        is_empty = int(len(polys) == 0)
        is_syn = int(img_path.name.lower().startswith("syn_"))
        area_pct = float(np.mean(mask > 0) * 100.0)
        mean_v, mean_s, circ_var = estimate_optical_metrics(img, mask)

        if is_empty:
            opt_type = "empty"
        elif split_name in MANUAL_RAINBOW_PREFIXES:
            is_rb = any(img_path.name.startswith(pref) for pref in MANUAL_RAINBOW_PREFIXES[split_name])
            opt_type = "rainbow" if is_rb else "dark"
        else:
            opt_type = "rainbow" if ((mean_s >= 0.24 and mean_v >= 0.35) or (mean_s >= 0.18 and circ_var >= 0.22)) else "dark"

        if split_name == "train_aug" and not is_syn:
            nosyn_clean_paths.append(str(yolo_img_path))

        meta_rows.append(
            {
                "image_id": img_id,
                "split": split_name,
                "filename": img_path.name,
                "clean_filename": yolo_img_path.name,
                "image_path": str(yolo_img_path),
                "mask_path": str(mask_path),
                "width": w,
                "height": h,
                "num_polygons": len(polys),
                "is_empty": is_empty,
                "is_syn": is_syn,
                "mask_area_pct": round(area_pct, 4),
                "area_bucket": area_bucket(area_pct),
                "mean_v": round(mean_v, 4),
                "mean_s": round(mean_s, 4),
                "hue_circ_var": round(circ_var, 4),
                "optical_type": opt_type,
            }
        )

    coco_text = json.dumps(coco, ensure_ascii=False, indent=2)
    coco_out_path.write_text(coco_text, encoding="utf-8")
    (rf_split_dir / "_annotations.coco.json").write_text(coco_text, encoding="utf-8")

    with meta_out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
        writer.writeheader()
        writer.writerows(meta_rows)

    n_empty = sum(r["is_empty"] for r in meta_rows)
    n_syn_pos = sum(1 for r in meta_rows if r["is_syn"] and not r["is_empty"])
    n_syn_emp = sum(1 for r in meta_rows if r["is_syn"] and r["is_empty"])
    n_rainbow = sum(1 for r in meta_rows if r["optical_type"] == "rainbow")
    n_dark = sum(1 for r in meta_rows if r["optical_type"] == "dark")

    print(
        f"[{split_name:9s}] total={len(meta_rows):4d} | pos={len(meta_rows)-n_empty:3d} "
        f"(dark={n_dark:3d}, rainbow={n_rainbow:3d}) | empty={n_empty:3d} | "
        f"syn_pos={n_syn_pos:3d}, syn_empty={n_syn_emp:2d} | polys={ann_id-1:4d}"
    )
    if avif_found:
        print(f"  -> converted .avif to .png: {avif_found}")

    return nosyn_clean_paths


def write_yolo_configs(nosyn_paths: list[str]):
    cfg_dir = DST_ROOT / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    clean_root = DST_ROOT / "data" / "yolo_clean"

    full_yaml = (
        f"path: {clean_root.as_posix()}\n"
        f"train: train_aug/images\n"
        f"val: val/images\n"
        f"test: test/images\n"
        f"names:\n"
        f"  0: oil_spill\n"
    )
    (cfg_dir / "data_yolo.yaml").write_text(full_yaml, encoding="utf-8")

    nosyn_txt = DST_ROOT / "data" / "train_aug_nosyn.txt"
    nosyn_txt.write_text("\n".join(nosyn_paths) + "\n", encoding="utf-8")

    nosyn_yaml = (
        f"train: {nosyn_txt.as_posix()}\n"
        f"val: {(clean_root / 'val' / 'images').as_posix()}\n"
        f"test: {(clean_root / 'test' / 'images').as_posix()}\n"
        f"names:\n"
        f"  0: oil_spill\n"
    )
    (cfg_dir / "data_yolo_nosyn.yaml").write_text(nosyn_yaml, encoding="utf-8")
    print(f"YOLO configs written using yolo_clean (incl. converted .avif). No-syn count: {len(nosyn_paths)}")


def main():
    nosyn_paths = []
    for sp in SPLITS:
        res = process_split(sp)
        if sp == "train_aug":
            nosyn_paths = res
    write_yolo_configs(nosyn_paths)


if __name__ == "__main__":
    main()