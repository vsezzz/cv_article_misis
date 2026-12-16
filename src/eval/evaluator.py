# C:\Users\CifronPro\Desktop\cv\cv_article3\src\eval\evaluator.py
from pathlib import Path
import contextlib
import csv
import io
import json
import math
import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as mask_utils

MIN_AREA_PX = 300


def imread_mask(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    m = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise RuntimeError(f"Cannot read mask: {path}")
    return (m > 127).astype(np.uint8)


def load_split_meta(meta_csv: Path) -> list[dict]:
    rows = []
    with meta_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            row["image_id"] = int(row["image_id"])
            row["width"] = int(row["width"])
            row["height"] = int(row["height"])
            row["is_empty"] = int(row["is_empty"])
            row["mask_area_pct"] = float(row["mask_area_pct"])
            rows.append(row)
    return rows


def compute_val_score(preds_by_id: dict[int, dict], val_rows: list[dict]) -> dict[str, float]:
    """Единый критерий отбора порогов и чекпоинтов на val для всех архитектур."""
    g_tp = g_fp = g_fn = 0
    empty_fp = 0
    empty_tot = 0
    empty_areas = []

    for row in val_rows:
        gt = imread_mask(Path(row["mask_path"]))
        pm = (preds_by_id[row["image_id"]]["mask"] > 0).astype(np.uint8)
        if pm.shape != gt.shape:
            pm = cv2.resize(pm, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        g_tp += int((pm & gt).sum())
        g_fp += int((pm & (1 - gt)).sum())
        g_fn += int(((1 - pm) & gt).sum())
        if row["is_empty"] == 1:
            empty_tot += 1
            if int(pm.sum()) > 0:
                empty_fp += 1
            empty_areas.append(float(pm.mean() * 100.0))

    dice = float(2 * g_tp / (2 * g_tp + g_fp + g_fn)) if (2 * g_tp + g_fp + g_fn) > 0 else 0.0
    iou = float(g_tp / (g_tp + g_fp + g_fn)) if (g_tp + g_fp + g_fn) > 0 else 0.0
    fpr = float(empty_fp / empty_tot) if empty_tot > 0 else 0.0
    fp_area = float(np.mean(empty_areas)) if empty_areas else 0.0
    score = dice - 0.15 * fpr - 0.015 * fp_area
    return {
        "val_global_dice": round(dice, 4),
        "val_global_iou": round(iou, 4),
        "val_empty_fpr": round(fpr, 4),
        "val_empty_fp_area_pct": round(fp_area, 4),
        "val_score": round(score, 4),
    }


def boundary_f1_score(pred_bin: np.ndarray, gt_bin: np.ndarray, diag_ratio: float = 0.0075) -> float:
    """Boundary F1 (BF-score) со стандартным допуском, пропорциональным диагонали кадра (0.75%)."""
    h, w = gt_bin.shape[:2]
    tol_px = max(2, int(round(diag_ratio * math.hypot(h, w))))

    k3 = np.ones((3, 3), np.uint8)
    gt_b = gt_bin ^ cv2.erode(gt_bin, k3, iterations=1)
    pr_b = pred_bin ^ cv2.erode(pred_bin, k3, iterations=1)

    n_gt = int(gt_b.sum())
    n_pr = int(pr_b.sum())
    if n_gt == 0 and n_pr == 0:
        return 1.0
    if n_gt == 0 or n_pr == 0:
        return 0.0

    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    gt_dil = cv2.dilate(gt_b, k_tol, iterations=1)
    pr_dil = cv2.dilate(pr_b, k_tol, iterations=1)

    prec = float((pr_b & gt_dil).sum()) / float(n_pr)
    rec = float((gt_b & pr_dil).sum()) / float(n_gt)
    return 0.0 if (prec + rec) == 0.0 else (2.0 * prec * rec / (prec + rec))


def extract_instances_from_prob_map(
    prob_map: np.ndarray,
    threshold: float = 0.5,
    unc_map: np.ndarray | None = None,
    min_area_px: int = MIN_AREA_PX,
    frame_unc_max: float | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """
    Преобразует попиксельную карту вероятностей (+ карту неопределённости u)
    в бинарную маску и список инстансов {mask, bbox, score} для оценки детекции и mAP.
    """
    prob_f = prob_map.astype(np.float32)
    raw_bin = (prob_f >= threshold).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_bin, connectivity=8)

    clean_bin = np.zeros_like(raw_bin, dtype=np.uint8)
    instances = []

    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        comp_mask = (labels == cid).astype(np.uint8)
        comp_bool = comp_mask > 0

        comp_unc = float(unc_map[comp_bool].mean()) if unc_map is not None else 0.0
        if unc_map is not None and frame_unc_max is not None and comp_unc > frame_unc_max:
            continue

        x = float(stats[cid, cv2.CC_STAT_LEFT])
        y = float(stats[cid, cv2.CC_STAT_TOP])
        w = float(stats[cid, cv2.CC_STAT_WIDTH])
        h = float(stats[cid, cv2.CC_STAT_HEIGHT])
        # Уверенность инстанса учитывает эпистемическую неопределённость (при u=0 равна mean(prob))
        score = float((prob_f[comp_bool] * np.clip(1.0 - comp_unc, 0.0, 1.0)).mean())

        clean_bin |= comp_mask
        instances.append(
            {
                "mask": comp_mask,
                "bbox": [x, y, w, h],
                "score": score,
            }
        )

    instances.sort(key=lambda d: d["score"], reverse=True)
    return clean_bin, instances


def encode_binary_mask_rle(mask_u8: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask_u8.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def compute_coco_map(coco_gt_path: Path, pred_by_id: dict[int, dict]) -> dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(coco_gt_path))

    dt_records = []
    for img_id, pred in pred_by_id.items():
        for inst in pred.get("instances", []):
            m = inst["mask"].astype(np.uint8)
            if int(m.sum()) == 0:
                continue
            dt_records.append(
                {
                    "image_id": int(img_id),
                    "category_id": 0,
                    "bbox": [float(v) for v in inst["bbox"]],
                    "segmentation": encode_binary_mask_rle(m),
                    "score": float(inst["score"]),
                }
            )

    if not dt_records:
        return {
            "box_mAP50": 0.0,
            "box_mAP50_95": 0.0,
            "mask_mAP50": 0.0,
            "mask_mAP50_95": 0.0,
        }

    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dt_records)
        for iou_type, pref in (("bbox", "box"), ("segm", "mask")):
            ev = COCOeval(coco_gt, coco_dt, iouType=iou_type)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            out[f"{pref}_mAP50_95"] = float(ev.stats[0])
            out[f"{pref}_mAP50"] = float(ev.stats[1])
    return out


def evaluate_predictions(
    meta_csv: Path,
    coco_gt_path: Path,
    pred_by_id: dict[int, dict],
    save_json: Path | None = None,
) -> dict:
    rows = load_split_meta(meta_csv)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(coco_gt_path))

    g_tp = g_fp = g_fn = 0
    pos_ious, pos_dices, pos_bfs = [], [], []
    group_ious = {"dark": [], "rainbow": []}
    group_dices = {"dark": [], "rainbow": []}
    bucket_ious: dict[str, list[float]] = {}

    empty_fp_frames = 0
    empty_total = 0
    empty_fp_area_pcts = []

    img_tp = img_fp = img_fn = img_tn = 0
    obj_tp = obj_fp = obj_fn = 0

    unc_pos_vals, unc_empty_vals = [], []
    gate_int_groups = {"dark": [], "rainbow": []}
    per_image = []

    for row in rows:
        img_id = row["image_id"]
        gt_mask = imread_mask(Path(row["mask_path"]))
        pred = pred_by_id.get(img_id, {"mask": np.zeros_like(gt_mask), "instances": []})
        pr_mask = (pred["mask"] > 0).astype(np.uint8)
        if pr_mask.shape != gt_mask.shape:
            pr_mask = cv2.resize(pr_mask, (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)

        tp = int((pr_mask & gt_mask).sum())
        fp = int((pr_mask & (1 - gt_mask)).sum())
        fn = int(((1 - pr_mask) & gt_mask).sum())
        g_tp += tp
        g_fp += fp
        g_fn += fn

        has_gt = row["is_empty"] == 0
        has_pr = int(pr_mask.sum()) > 0

        if has_gt and has_pr:
            img_tp += 1
        elif (not has_gt) and has_pr:
            img_fp += 1
        elif has_gt and (not has_pr):
            img_fn += 1
        else:
            img_tn += 1

        if "unc_mean" in pred and pred["unc_mean"] is not None:
            (unc_pos_vals if has_gt else unc_empty_vals).append(float(pred["unc_mean"]))

        frame_iou = None
        frame_dice = None
        frame_bf = None

        if has_gt:
            denom_iou = tp + fp + fn
            frame_iou = float(tp / denom_iou) if denom_iou > 0 else 1.0
            denom_dice = 2 * tp + fp + fn
            frame_dice = float(2 * tp / denom_dice) if denom_dice > 0 else 1.0
            frame_bf = boundary_f1_score(pr_mask, gt_mask)

            pos_ious.append(frame_iou)
            pos_dices.append(frame_dice)
            pos_bfs.append(frame_bf)

            opt_t = row["optical_type"]
            if opt_t in group_ious:
                group_ious[opt_t].append(frame_iou)
                group_dices[opt_t].append(frame_dice)
                if "gate_int_fg" in pred and pred["gate_int_fg"] is not None:
                    gate_int_groups[opt_t].append(float(pred["gate_int_fg"]))

            bkt = row["area_bucket"]
            bucket_ious.setdefault(bkt, []).append(frame_iou)
        else:
            empty_total += 1
            if has_pr:
                empty_fp_frames += 1
            empty_fp_area_pcts.append(float(pr_mask.mean() * 100.0))

        ann_ids = coco_gt.getAnnIds(imgIds=[img_id])
        anns = coco_gt.loadAnns(ann_ids)
        gt_insts = [coco_gt.annToMask(a).astype(np.uint8) for a in anns]
        pr_insts = sorted(pred.get("instances", []), key=lambda d: d["score"], reverse=True)

        matched_gt = set()
        for inst in pr_insts:
            pm = (inst["mask"] > 0).astype(np.uint8)
            if pm.shape != gt_mask.shape:
                pm = cv2.resize(pm, (gt_mask.shape[1], gt_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
            best_iou, best_j = 0.0, -1
            for j, gm in enumerate(gt_insts):
                if j in matched_gt:
                    continue
                inter = int((pm & gm).sum())
                union = int((pm | gm).sum())
                iou = float(inter / union) if union > 0 else 0.0
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.5 and best_j >= 0:
                obj_tp += 1
                matched_gt.add(best_j)
            else:
                obj_fp += 1
        obj_fn += len(gt_insts) - len(matched_gt)

        per_image.append(
            {
                "image_id": img_id,
                "filename": row["filename"],
                "optical_type": row["optical_type"],
                "area_bucket": row["area_bucket"],
                "iou": frame_iou,
                "dice": frame_dice,
                "bf": frame_bf,
                "fp_area_pct": float(fp / gt_mask.size * 100.0),
                "has_pred": int(has_pr),
            }
        )

    global_iou = float(g_tp / (g_tp + g_fp + g_fn)) if (g_tp + g_fp + g_fn) > 0 else 0.0
    global_dice = float(2 * g_tp / (2 * g_tp + g_fp + g_fn)) if (2 * g_tp + g_fp + g_fn) > 0 else 0.0
    global_prec = float(g_tp / (g_tp + g_fp)) if (g_tp + g_fp) > 0 else 0.0
    global_rec = float(g_tp / (g_tp + g_fn)) if (g_tp + g_fn) > 0 else 0.0

    img_prec = float(img_tp / (img_tp + img_fp)) if (img_tp + img_fp) > 0 else 0.0
    img_rec = float(img_tp / (img_tp + img_fn)) if (img_tp + img_fn) > 0 else 0.0
    img_f1 = float(2 * img_prec * img_rec / (img_prec + img_rec)) if (img_prec + img_rec) > 0 else 0.0
    img_spec = float(img_tn / (img_tn + img_fp)) if (img_tn + img_fp) > 0 else 0.0

    obj_prec = float(obj_tp / (obj_tp + obj_fp)) if (obj_tp + obj_fp) > 0 else 0.0
    obj_rec = float(obj_tp / (obj_tp + obj_fn)) if (obj_tp + obj_fn) > 0 else 0.0
    obj_f1 = float(2 * obj_prec * obj_rec / (obj_prec + obj_rec)) if (obj_prec + obj_rec) > 0 else 0.0

    coco_metrics = compute_coco_map(coco_gt_path, pred_by_id)

    summary = {
        "global_iou": round(global_iou, 4),
        "global_dice": round(global_dice, 4),
        "global_precision": round(global_prec, 4),
        "global_recall": round(global_rec, 4),
        "pos_mean_iou": round(float(np.mean(pos_ious)) if pos_ious else 0.0, 4),
        "pos_mean_dice": round(float(np.mean(pos_dices)) if pos_dices else 0.0, 4),
        "boundary_f1": round(float(np.mean(pos_bfs)) if pos_bfs else 0.0, 4),
        "dark_mean_iou": round(float(np.mean(group_ious["dark"])) if group_ious["dark"] else 0.0, 4),
        "dark_mean_dice": round(float(np.mean(group_dices["dark"])) if group_dices["dark"] else 0.0, 4),
        "rainbow_mean_iou": round(float(np.mean(group_ious["rainbow"])) if group_ious["rainbow"] else 0.0, 4),
        "rainbow_mean_dice": round(float(np.mean(group_dices["rainbow"])) if group_dices["rainbow"] else 0.0, 4),
        "empty_fpr": round(float(empty_fp_frames / empty_total) if empty_total > 0 else 0.0, 4),
        "empty_fp_frames": f"{empty_fp_frames}/{empty_total}",
        "empty_fp_area_pct": round(float(np.mean(empty_fp_area_pcts)) if empty_fp_area_pcts else 0.0, 4),
        "image_f1": round(img_f1, 4),
        "image_specificity": round(img_spec, 4),
        "obj_precision_50": round(obj_prec, 4),
        "obj_recall_50": round(obj_rec, 4),
        "obj_f1_50": round(obj_f1, 4),
        **{k: round(v, 4) for k, v in coco_metrics.items()},
        "bucket_mean_iou": {k: round(float(np.mean(v)), 4) for k, v in sorted(bucket_ious.items())},
        "unc_mean_pos": round(float(np.mean(unc_pos_vals)), 4) if unc_pos_vals else None,
        "unc_mean_empty": round(float(np.mean(unc_empty_vals)), 4) if unc_empty_vals else None,
        "gate_int_dark": round(float(np.mean(gate_int_groups["dark"])), 4) if gate_int_groups["dark"] else None,
        "gate_int_rainbow": round(float(np.mean(gate_int_groups["rainbow"])), 4) if gate_int_groups["rainbow"] else None,
        "per_image": per_image,
    }

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary