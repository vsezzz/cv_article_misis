# C:\Users\CifronPro\Desktop\cv\cv_article3\scripts\train_op_edl_dino.py
import argparse
import json
import random
import sys
import time
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval.evaluator import (
    MIN_AREA_PX,
    compute_val_score,
    evaluate_predictions,
    extract_instances_from_prob_map,
    imread_mask,
    load_split_meta,
)
from src.models.evidential_head import EvidentialSegmentationLoss, soft_dice_loss
from src.models.op_edl_dino import OPEDLDinoSegmenter
from src.models.op_moe import routing_alignment_loss


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def imread_rgb(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class SpillSegDataset(Dataset):
    def __init__(self, meta_csv: Path, img_size: int = 504, is_train: bool = False, exclude_syn: bool = False):
        rows = load_split_meta(meta_csv)
        if exclude_syn:
            rows = [r for r in rows if int(r["is_syn"]) == 0]
        self.rows = rows
        self.img_size = img_size

        if is_train:
            self.tf = A.Compose(
                [
                    A.Affine(
                        scale=(0.90, 1.12),
                        translate_percent=(-0.05, 0.05),
                        rotate=(0, 0),
                        border_mode=cv2.BORDER_CONSTANT,
                        fill=(120, 120, 120),
                        fill_mask=0,
                        p=0.5,
                    ),
                    A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR),
                ]
            )
        else:
            self.tf = A.Compose([A.Resize(img_size, img_size, interpolation=cv2.INTER_LINEAR)])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img = imread_rgb(Path(row["image_path"]))
        mask = imread_mask(Path(row["mask_path"]))

        aug = self.tf(image=img, mask=mask)
        img_t = torch.from_numpy(aug["image"]).permute(2, 0, 1).float() / 255.0
        mask_t = torch.from_numpy(aug["mask"]).unsqueeze(0).float()

        return {
            "image": img_t,
            "mask": mask_t,
            "image_id": int(row["image_id"]),
            "orig_h": int(row["height"]),
            "orig_w": int(row["width"]),
            "mask_path": row["mask_path"],
            "is_empty": int(row["is_empty"]),
        }


def topk_candidate_uncertainty(prob_hw: np.ndarray, unc_hw: np.ndarray, top_ratio: float = 0.02) -> float:
    flat_p = prob_hw.reshape(-1)
    flat_u = unc_hw.reshape(-1)
    k = max(64, int(top_ratio * flat_p.size))
    idx = np.argpartition(flat_p, -k)[-k:]
    return float(flat_u[idx].mean())


@torch.no_grad()
def predict_raw_maps(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_evidential: bool,
    collect_vis: bool = False,
) -> dict:
    model.eval()
    raw_by_id = {}
    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(imgs)

        probs = out["prob_oil"].float().cpu().numpy()
        uncs = out["uncertainty"].float().cpu().numpy()
        gates = out["gates"].float().cpu().numpy() if "gates" in out else None
        priors = out["priors"].float().cpu().numpy() if collect_vis else None

        for i in range(imgs.shape[0]):
            img_id = int(batch["image_id"][i])
            oh, ow = int(batch["orig_h"][i]), int(batch["orig_w"][i])

            prob_hw = cv2.resize(probs[i, 0], (ow, oh), interpolation=cv2.INTER_LINEAR)
            unc_hw = cv2.resize(uncs[i, 0], (ow, oh), interpolation=cv2.INTER_LINEAR)

            rec = {
                "prob": prob_hw,
                "unc": unc_hw,
                "unc_mean": topk_candidate_uncertainty(prob_hw, unc_hw, top_ratio=0.02) if use_evidential else None,
                "gate_int_fg": None,
            }
            if gates is not None:
                gate_int_hw = cv2.resize(gates[i, 1], (ow, oh), interpolation=cv2.INTER_LINEAR)
                if collect_vis:
                    rec["gate_int"] = gate_int_hw
                gt_m = imread_mask(Path(batch["mask_path"][i]))
                if int(gt_m.sum()) > 0:
                    rec["gate_int_fg"] = float(gate_int_hw[gt_m > 0].mean())

            if collect_vis and priors is not None:
                rec["p_int"] = cv2.resize(priors[i, 0], (ow, oh), interpolation=cv2.INTER_LINEAR)
                rec["p_abs"] = cv2.resize(priors[i, 2], (ow, oh), interpolation=cv2.INTER_LINEAR)
                rec["p_spec"] = cv2.resize(priors[i, 3], (ow, oh), interpolation=cv2.INTER_LINEAR)
            raw_by_id[img_id] = rec
    return raw_by_id


def build_preds_from_raw(
    raw_by_id: dict,
    threshold: float,
    min_area_px: int = MIN_AREA_PX,
    frame_unc_max: float | None = None,
) -> dict:
    preds = {}
    for img_id, rec in raw_by_id.items():
        cm, insts = extract_instances_from_prob_map(
            rec["prob"],
            threshold=threshold,
            unc_map=rec["unc"] if rec["unc_mean"] is not None else None,
            min_area_px=min_area_px,
            frame_unc_max=frame_unc_max,
        )
        preds[img_id] = {
            "mask": cm,
            "instances": insts,
            "unc_mean": rec["unc_mean"],
            "gate_int_fg": rec["gate_int_fg"],
        }
    return preds


def tune_thresholds_on_val(raw_by_id: dict, val_rows: list[dict], use_evidential: bool) -> dict:
    thrs = (0.45, 0.50, 0.55, 0.60, 0.65)
    unc_maxs = (None, 0.30, 0.22, 0.16, 0.12) if use_evidential else (None,)
    best = {"val_score": -1e9, "threshold": 0.50, "min_area_px": MIN_AREA_PX, "frame_unc_max": None}

    for thr in thrs:
        for umax in unc_maxs:
            preds = build_preds_from_raw(raw_by_id, threshold=thr, min_area_px=MIN_AREA_PX, frame_unc_max=umax)
            m = compute_val_score(preds, val_rows)
            if m["val_score"] > best["val_score"]:
                best = {"threshold": thr, "min_area_px": MIN_AREA_PX, "frame_unc_max": umax, **m}
    return best


@torch.no_grad()
def benchmark_e2e_fps(model: nn.Module, img_size: int, device: torch.device, warmup: int = 15, iters: int = 80) -> tuple[float, float]:
    """Сквозной замер задержки (CPU 480x640 uint8 -> resize -> GPU BF16 -> бинарная маска 480x640)."""
    model.eval()
    dummy_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    def _step():
        rsz = cv2.resize(dummy_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(rsz).permute(2, 0, 1).unsqueeze(0).to(device, non_blocking=True).float() / 255.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(t)
        prob = out["prob_oil"][0, 0].float().cpu().numpy()
        _ = (cv2.resize(prob, (640, 480), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.uint8)

    for _ in range(warmup):
        _step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return round((elapsed / iters) * 1000.0, 2), round(iters / elapsed, 2)


def save_test_vis_npz(out_path: Path, raw_by_id: dict, preds_by_id: dict):
    arrays = {}
    for img_id, rec in raw_by_id.items():
        arrays[f"id_{img_id}_prob"] = rec["prob"].astype(np.float16)
        arrays[f"id_{img_id}_unc"] = rec["unc"].astype(np.float16)
        arrays[f"id_{img_id}_mask"] = preds_by_id[img_id]["mask"].astype(np.uint8)
        for opt_k in ("gate_int", "p_int", "p_abs", "p_spec"):
            if opt_k in rec:
                arrays[f"id_{img_id}_{opt_k}"] = rec[opt_k].astype(np.float16)
    np.savez_compressed(str(out_path), **arrays)


def train_one(args):
    seed_everything(args.seed)
    device = torch.device("cuda")

    use_op_moe = args.mode in ("op_moe", "op_edl")
    use_evidential = args.mode == "op_edl"

    tag = f"dino_{args.mode}" + ("_nosyn" if args.exclude_syn else "") + f"_seed{args.seed}"
    run_dir = ROOT / "results" / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n==================== {tag} ====================")

    train_meta = ROOT / "data" / "train_aug_meta.csv"
    val_meta = ROOT / "data" / "val_meta.csv"
    test_meta = ROOT / "data" / "test_meta.csv"
    val_coco = ROOT / "data" / "coco" / "val.json"
    test_coco = ROOT / "data" / "coco" / "test.json"

    train_ds = SpillSegDataset(train_meta, img_size=args.img_size, is_train=True, exclude_syn=args.exclude_syn)
    val_ds = SpillSegDataset(val_meta, img_size=args.img_size, is_train=False)
    test_ds = SpillSegDataset(test_meta, img_size=args.img_size, is_train=False)

    g_loader = torch.Generator()
    g_loader.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=g_loader,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    val_rows = load_split_meta(val_meta)

    model = OPEDLDinoSegmenter(
        img_size=args.img_size,
        use_op_moe=use_op_moe,
        use_evidential=use_evidential,
        pretrained=True,
    ).to(device)

    total_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    train_params_m = round(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6, 2)
    print(f"Samples: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} | Params: {total_params_m}M (trainable {train_params_m}M)")

    best_epoch = -1
    if not args.eval_only:
        optimizer = torch.optim.AdamW(
            model.get_param_groups(lr_backbone=args.lr_backbone, lr_head=args.lr_head, weight_decay=3e-2)
        )

        def lr_lambda(ep: int):
            if ep < 2:
                return float(ep + 1) / 2.0
            prog = float(ep - 2) / float(max(1, args.epochs - 2))
            return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        edl_criterion = EvidentialSegmentationLoss(anneal_epochs=min(5, args.epochs))
        bce_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.6], device=device))

        best_score = -1e9
        no_improve = 0
        history = []
        min_save_ep = min(4, args.epochs) if use_evidential else 1

        for epoch in range(args.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            t_ep = time.perf_counter()
            ep_loss = 0.0
            n_steps = 0

            for step, batch in enumerate(train_loader):
                imgs = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(imgs)

                if use_evidential:
                    loss = edl_criterion(out, masks, out["priors"], epoch=epoch)["loss"]
                else:
                    bce = bce_criterion(out["logits"].float(), masks.float())
                    dice = soft_dice_loss(out["prob_oil"].float(), masks.float())
                    loss = bce + 0.75 * dice

                if use_op_moe and "gates" in out:
                    loss = loss + 0.10 * routing_alignment_loss(out["gates"].float(), out["priors"].float(), masks.float())

                (loss / args.grad_accum).backward()

                if ((step + 1) % args.grad_accum == 0) or (step + 1 == len(train_loader)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                ep_loss += float(loss.item())
                n_steps += 1

            scheduler.step()
            avg_loss = ep_loss / max(1, n_steps)

            val_raw = predict_raw_maps(model, val_loader, device, use_evidential=use_evidential, collect_vis=False)
            val_p50 = build_preds_from_raw(val_raw, threshold=0.50, min_area_px=MIN_AREA_PX, frame_unc_max=None)
            qm = compute_val_score(val_p50, val_rows)
            if use_evidential:
                val_pu = build_preds_from_raw(val_raw, threshold=0.50, min_area_px=MIN_AREA_PX, frame_unc_max=0.22)
                qm_u = compute_val_score(val_pu, val_rows)
                if qm_u["val_score"] > qm["val_score"]:
                    qm = qm_u

            dt = time.perf_counter() - t_ep
            rec = {"epoch": epoch + 1, "train_loss": round(avg_loss, 4), "sec": round(dt, 1), **qm}
            history.append(rec)
            print(
                f"Ep {epoch+1:02d}/{args.epochs} | loss={avg_loss:.4f} | "
                f"val_dice={qm['val_global_dice']:.4f} | val_iou={qm['val_global_iou']:.4f} | "
                f"val_fpr={qm['val_empty_fpr']:.2f} | fpA={qm['val_empty_fp_area_pct']:.2f}% | "
                f"score={qm['val_score']:.4f} | {dt:.1f}s"
            )

            if (epoch + 1) >= min_save_ep and qm["val_score"] > best_score:
                best_score = qm["val_score"]
                best_epoch = epoch + 1
                no_improve = 0
                torch.save(model.state_dict(), run_dir / "best.pt")
            elif (epoch + 1) >= min_save_ep:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch+1} (best epoch {best_epoch}, score={best_score:.4f})")
                    break

        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    val_raw = predict_raw_maps(model, val_loader, device, use_evidential=use_evidential, collect_vis=False)
    best_cfg = tune_thresholds_on_val(val_raw, val_rows, use_evidential=use_evidential)
    print(f"Best val post-proc config: {best_cfg}")

    val_preds = build_preds_from_raw(val_raw, best_cfg["threshold"], best_cfg["min_area_px"], best_cfg["frame_unc_max"])
    val_full = evaluate_predictions(val_meta, val_coco, val_preds, save_json=run_dir / "val_metrics.json")

    test_raw = predict_raw_maps(model, test_loader, device, use_evidential=use_evidential, collect_vis=True)
    test_preds = build_preds_from_raw(test_raw, best_cfg["threshold"], best_cfg["min_area_px"], best_cfg["frame_unc_max"])
    test_full = evaluate_predictions(test_meta, test_coco, test_preds, save_json=None)

    latency_ms, fps = benchmark_e2e_fps(model, args.img_size, device)
    test_full["meta_run"] = {
        "tag": tag,
        "mode": args.mode,
        "seed": args.seed,
        "exclude_syn": args.exclude_syn,
        "img_size": args.img_size,
        "best_epoch": best_epoch,
        "params_total_m": total_params_m,
        "params_trainable_m": train_params_m,
        "latency_ms_e2e": latency_ms,
        "fps_e2e": fps,
        "val_tuned_cfg": best_cfg,
        "val_global_dice_tuned": val_full["global_dice"],
        "val_empty_fpr_tuned": val_full["empty_fpr"],
    }
    (run_dir / "test_metrics.json").write_text(json.dumps(test_full, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_vis or args.seed == 42:
        save_test_vis_npz(run_dir / "test_preds.npz", test_raw, test_preds)

    short_keys = [
        "global_iou", "global_dice", "boundary_f1",
        "dark_mean_iou", "rainbow_mean_iou",
        "empty_fpr", "empty_fp_frames", "empty_fp_area_pct",
        "box_mAP50", "mask_mAP50", "mask_mAP50_95",
        "unc_mean_pos", "unc_mean_empty",
        "gate_int_dark", "gate_int_rainbow",
    ]
    print(f"[TEST {tag}] E2E_FPS={fps} ({latency_ms} ms) | " + " | ".join(f"{k}={test_full[k]}" for k in short_keys))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["base", "op_moe", "op_edl"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--img-size", type=int, default=504)
    parser.add_argument("--lr-backbone", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=1.5e-4)
    parser.add_argument("--exclude-syn", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--save-vis", action="store_true")
    args = parser.parse_args()

    for s in args.seeds:
        args.seed = s
        train_one(args)


if __name__ == "__main__":
    main()