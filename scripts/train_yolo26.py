# C:\Users\CifronPro\Desktop\cv\cv_article3\scripts\train_yolo26.py
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.evaluator import compute_val_score, evaluate_predictions, load_split_meta


def imread_bgr(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return img


def predict_raw_yolo(model: YOLO, rows: list[dict], imgsz: int = 640, min_conf: float = 0.05) -> dict:
    raw_by_id = {}
    for row in rows:
        img = imread_bgr(Path(row["image_path"]))
        h, w = img.shape[:2]
        # retina_masks=True возвращает полноразмерные маски (N, H, W) без потери вторичных контуров
        res = model.predict(img, imgsz=imgsz, conf=min_conf, retina_masks=True, verbose=False, half=True)[0]

        dets = []
        if res.boxes is not None and len(res.boxes) > 0 and res.masks is not None and res.masks.data is not None:
            confs = res.boxes.conf.detach().cpu().numpy()
            xyxys = res.boxes.xyxy.detach().cpu().numpy()
            masks_np = res.masks.data.detach().cpu().numpy()
            for conf, box, m_f in zip(confs, xyxys, masks_np):
                m = (m_f > 0.5).astype(np.uint8)
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                if int(m.sum()) == 0:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box]
                dets.append(
                    {
                        "mask": m,
                        "bbox": [x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)],
                        "score": float(conf),
                    }
                )
        raw_by_id[row["image_id"]] = {"h": h, "w": w, "dets": dets}
    return raw_by_id


def filter_yolo_preds(raw_by_id: dict, conf_thr: float) -> dict:
    preds = {}
    for img_id, rec in raw_by_id.items():
        h, w = rec["h"], rec["w"]
        union_m = np.zeros((h, w), dtype=np.uint8)
        kept = []
        for d in rec["dets"]:
            if d["score"] >= conf_thr:
                union_m |= d["mask"]
                kept.append(d)
        preds[img_id] = {"mask": union_m, "instances": kept}
    return preds


def tune_conf_on_val(raw_by_id: dict, val_rows: list[dict]) -> dict:
    best = {"val_score": -1e9, "conf": 0.25}
    for conf in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
        preds = filter_yolo_preds(raw_by_id, conf)
        m = compute_val_score(preds, val_rows)
        if m["val_score"] > best["val_score"]:
            best = {"conf": conf, **m}
    return best


def benchmark_e2e_fps(model: YOLO, imgsz: int = 640, warmup: int = 15, iters: int = 80) -> tuple[float, float]:
    dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    for _ in range(warmup):
        _ = model.predict(dummy, imgsz=imgsz, retina_masks=True, verbose=False, half=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model.predict(dummy, imgsz=imgsz, retina_masks=True, verbose=False, half=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return round((elapsed / iters) * 1000.0, 2), round(iters / elapsed, 2)


def train_one(args):
    tag = "yolo26s_seg" + ("_nosyn" if args.exclude_syn else "") + f"_seed{args.seed}"
    run_dir = ROOT / "results" / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n==================== {tag} ====================")

    if not args.eval_only:
        data_yaml = ROOT / "configs" / ("data_yolo_nosyn.yaml" if args.exclude_syn else "data_yolo.yaml")
        model = YOLO("yolo26s-seg.pt")
        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch_size,
            workers=2,
            cache=False,
            device=0,
            seed=args.seed,
            deterministic=True,
            project=str(ROOT / "results" / "runs"),
            name=tag,
            exist_ok=True,
            degrees=0.0,
            flipud=0.0,
            fliplr=0.0,
            hsv_h=0.0,
            hsv_s=0.08,
            hsv_v=0.08,
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            erasing=0.0,
            scale=0.15,
            translate=0.06,
            verbose=True,
        )

    best_pt = run_dir / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))
    params_m = round(sum(p.numel() for p in best_model.model.parameters()) / 1e6, 2)

    val_meta = ROOT / "data" / "val_meta.csv"
    test_meta = ROOT / "data" / "test_meta.csv"
    val_coco = ROOT / "data" / "coco" / "val.json"
    test_coco = ROOT / "data" / "coco" / "test.json"
    val_rows = load_split_meta(val_meta)
    test_rows = load_split_meta(test_meta)

    val_raw = predict_raw_yolo(best_model, val_rows, imgsz=args.imgsz)
    best_cfg = tune_conf_on_val(val_raw, val_rows)
    print(f"Best val conf config: {best_cfg}")

    val_preds = filter_yolo_preds(val_raw, best_cfg["conf"])
    val_full = evaluate_predictions(val_meta, val_coco, val_preds, save_json=run_dir / "val_metrics.json")

    test_raw = predict_raw_yolo(best_model, test_rows, imgsz=args.imgsz)
    test_preds = filter_yolo_preds(test_raw, best_cfg["conf"])
    test_full = evaluate_predictions(test_meta, test_coco, test_preds, save_json=None)

    latency_ms, fps = benchmark_e2e_fps(best_model, imgsz=args.imgsz)
    test_full["meta_run"] = {
        "tag": tag,
        "seed": args.seed,
        "exclude_syn": args.exclude_syn,
        "imgsz": args.imgsz,
        "params_total_m": params_m,
        "latency_ms_e2e": latency_ms,
        "fps_e2e": fps,
        "val_tuned_cfg": best_cfg,
        "val_global_dice_tuned": val_full["global_dice"],
        "val_empty_fpr_tuned": val_full["empty_fpr"],
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(test_full, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_vis or args.seed == 42:
        arrays = {f"id_{img_id}_mask": p["mask"].astype(np.uint8) for img_id, p in test_preds.items()}
        np.savez_compressed(str(run_dir / "test_preds.npz"), **arrays)

    short_keys = [
        "global_iou", "global_dice", "boundary_f1",
        "dark_mean_iou", "rainbow_mean_iou",
        "empty_fpr", "empty_fp_frames", "empty_fp_area_pct",
        "box_mAP50", "mask_mAP50", "mask_mAP50_95",
    ]
    print(f"[TEST {tag}] E2E_FPS={fps} ({latency_ms} ms) | " + " | ".join(f"{k}={test_full[k]}" for k in short_keys))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--exclude-syn", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-vis", action="store_true")
    args = parser.parse_args()

    for s in args.seeds:
        args.seed = s
        train_one(args)


if __name__ == "__main__":
    main()