# C:\Users\CifronPro\Desktop\cv\cv_article3\scripts\train_rfdetr.py
import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import torch
from PIL import Image
from rfdetr import RFDETRSegSmall

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.evaluator import compute_val_score, evaluate_predictions, load_split_meta


def imread_pil_rgb(path: Path) -> tuple[Image.Image, int, int]:
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return Image.fromarray(rgb), h, w


def count_rfdetr_params_m(rf_model) -> float:
    for candidate in (
        getattr(getattr(rf_model, "model", None), "model", None),
        getattr(rf_model, "model", None),
    ):
        if isinstance(candidate, torch.nn.Module):
            return round(sum(p.numel() for p in candidate.parameters()) / 1e6, 2)
    return 0.0


def find_best_checkpoint(run_dir: Path) -> Path | None:
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "checkpoint.pth"):
        p = run_dir / name
        if p.exists():
            return p
    return None


def predict_raw_rfdetr(model: RFDETRSegSmall, rows: list[dict], min_conf: float = 0.05) -> dict:
    raw_by_id = {}
    for row in rows:
        pil_img, h, w = imread_pil_rgb(Path(row["image_path"]))
        det = model.predict(pil_img, threshold=min_conf)

        dets = []
        if det is not None and len(det) > 0 and getattr(det, "mask", None) is not None:
            for m_bool, box, conf in zip(det.mask, det.xyxy, det.confidence):
                m = m_bool.astype(np.uint8)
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


def filter_rfdetr_preds(raw_by_id: dict, conf_thr: float) -> dict:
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
    best = {"val_score": -1e9, "conf": 0.30}
    for conf in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        preds = filter_rfdetr_preds(raw_by_id, conf)
        m = compute_val_score(preds, val_rows)
        if m["val_score"] > best["val_score"]:
            best = {"conf": conf, **m}
    return best


def benchmark_e2e_fps(model: RFDETRSegSmall, warmup: int = 10, iters: int = 50) -> tuple[float, float]:
    dummy = Image.fromarray(np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8))
    for _ in range(warmup):
        _ = model.predict(dummy, threshold=0.3)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = model.predict(dummy, threshold=0.3)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return round((elapsed / iters) * 1000.0, 2), round(iters / elapsed, 2)


def train_one(args):
    tag = f"rfdetr_seg_small_seed{args.seed}"
    run_dir = ROOT / "results" / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n==================== {tag} ====================")

    if not args.eval_only:
        dataset_dir = ROOT / "data" / "rfdetr_coco"
        model = RFDETRSegSmall()
        model.train(
            dataset_dir=str(dataset_dir),
            output_dir=str(run_dir),
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            lr=args.lr,
            lr_encoder=args.lr_encoder,
            num_workers=2,
            pin_memory=True,
            persistent_workers=False,
            aug_config={},
            scale_jitter=False,
            multi_scale=False,
            early_stopping=True,
            early_stopping_patience=args.patience,
            skip_best_epochs=2,
            checkpoint_interval=10,
            seed=args.seed,
            run_test=False,
            tensorboard=False,
            wandb=False,
        )
        del model
        torch.cuda.empty_cache()

    best_ckpt = find_best_checkpoint(run_dir)
    if best_ckpt is None:
        raise FileNotFoundError(f"No checkpoint found in {run_dir}")
    print(f"Loading best checkpoint: {best_ckpt.name}")
    try:
        eval_model = RFDETRSegSmall(pretrain_weights=str(best_ckpt), trust_checkpoint=True)
    except Exception:
        eval_model = RFDETRSegSmall(pretrain_weights=str(best_ckpt), num_classes=1, trust_checkpoint=True)

    params_m = count_rfdetr_params_m(eval_model)

    val_meta = ROOT / "data" / "val_meta.csv"
    test_meta = ROOT / "data" / "test_meta.csv"
    val_coco = ROOT / "data" / "coco" / "val.json"
    test_coco = ROOT / "data" / "coco" / "test.json"
    val_rows = load_split_meta(val_meta)
    test_rows = load_split_meta(test_meta)

    val_raw = predict_raw_rfdetr(eval_model, val_rows, min_conf=0.05)
    best_cfg = tune_conf_on_val(val_raw, val_rows)
    print(f"Best val conf config: {best_cfg}")

    val_preds = filter_rfdetr_preds(val_raw, best_cfg["conf"])
    val_full = evaluate_predictions(val_meta, val_coco, val_preds, save_json=run_dir / "val_metrics.json")

    test_raw = predict_raw_rfdetr(eval_model, test_rows, min_conf=0.05)
    test_preds = filter_rfdetr_preds(test_raw, best_cfg["conf"])
    test_full = evaluate_predictions(test_meta, test_coco, test_preds, save_json=None)

    latency_ms, fps = benchmark_e2e_fps(eval_model)
    test_full["meta_run"] = {
        "tag": tag,
        "seed": args.seed,
        "best_ckpt": best_ckpt.name,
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
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-encoder", type=float, default=1.5e-4)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-vis", action="store_true")
    args = parser.parse_args()

    for s in args.seeds:
        args.seed = s
        train_one(args)


if __name__ == "__main__":
    main()