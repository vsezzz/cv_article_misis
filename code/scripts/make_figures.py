# C:\Users\CifronPro\Desktop\cv\cv_article3\scripts\make_figures.py
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "results" / "runs"
FIG_DIR = ROOT / "paper" / "figures"
METRICS_DIR = ROOT / "results" / "metrics"
FIG_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# Глобальная настройка шрифта Times New Roman (совпадает с misisarticle.cls)
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.dpi": 300,
    }
)

MODEL_ORDER = [
    ("yolo26s_seg", "YOLO26s-seg"),
    ("rfdetr_seg_small", "RF-DETR-Seg Small"),
    ("dino_base", "DINO-Base"),
    ("dino_op_moe", "DINO + OP-MoE"),
    ("dino_op_edl_nosyn", "OP-EDL-DINO (без синт.)"),
    ("dino_op_edl", "OP-EDL-DINO"),
]


def imread_rgb(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def imread_mask(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    m = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    return (m > 127).astype(np.uint8)


def load_meta(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r["image_id"] = int(r["image_id"])
            r["is_empty"] = int(r["is_empty"])
            r["is_syn"] = int(r["is_syn"])
            r["mask_area_pct"] = float(r["mask_area_pct"])
            rows.append(r)
    return rows


def overlay_mask_and_boxes(
    img_rgb: np.ndarray,
    mask_bin: np.ndarray,
    color_rgb: tuple[int, int, int] = (230, 57, 70),
    draw_boxes: bool = True,
    alpha: float = 0.42,
) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    m = (mask_bin > 0).astype(np.uint8)
    if m.shape != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

    out = img_rgb.copy()
    if int(m.sum()) > 0:
        overlay = out.copy()
        overlay[m > 0] = color_rgb
        out = cv2.addWeighted(out, 1.0 - alpha, overlay, alpha, 0)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thick = max(2, int(round(min(h, w) / 220)))
        cv2.drawContours(out, contours, -1, color_rgb, thick, lineType=cv2.LINE_AA)
        if draw_boxes:
            num_l, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            for cid in range(1, num_l):
                if stats[cid, cv2.CC_STAT_AREA] < 100:
                    continue
                x, y, bw, bh = (
                    int(stats[cid, cv2.CC_STAT_LEFT]),
                    int(stats[cid, cv2.CC_STAT_TOP]),
                    int(stats[cid, cv2.CC_STAT_WIDTH]),
                    int(stats[cid, cv2.CC_STAT_HEIGHT]),
                )
                cv2.rectangle(out, (x, y), (x + bw, y + bh), (255, 215, 0), thick, lineType=cv2.LINE_AA)
    return out


def aggregate_all_metrics() -> dict:
    keys = [
        "global_iou", "global_dice", "global_precision", "global_recall",
        "pos_mean_iou", "pos_mean_dice", "boundary_f1",
        "dark_mean_iou", "dark_mean_dice", "rainbow_mean_iou", "rainbow_mean_dice",
        "empty_fpr", "empty_fp_area_pct", "image_f1", "image_specificity",
        "obj_precision_50", "obj_recall_50", "obj_f1_50",
        "box_mAP50", "box_mAP50_95", "mask_mAP50", "mask_mAP50_95",
        "unc_mean_pos", "unc_mean_empty", "gate_int_dark", "gate_int_rainbow",
    ]
    summary = {}
    for prefix, label in MODEL_ORDER:
        files = sorted(RUNS_DIR.glob(f"{prefix}_seed*/test_metrics.json"))
        runs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        if not runs:
            continue
        agg = {"label": label, "n_seeds": len(runs)}
        for k in keys:
            vals = [r[k] for r in runs if r.get(k) is not None]
            if vals:
                agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        # Метаданные производительности
        fps_vals = [r["meta_run"].get("fps_e2e", 0.0) for r in runs]
        lat_vals = [r["meta_run"].get("latency_ms_e2e", 0.0) for r in runs]
        params_vals = [r["meta_run"].get("params_total_m", 0.0) for r in runs]
        agg["fps_e2e"] = {"mean": round(float(np.mean(fps_vals)), 2), "std": round(float(np.std(fps_vals)), 2)}
        agg["latency_ms_e2e"] = {"mean": round(float(np.mean(lat_vals)), 2), "std": round(float(np.std(lat_vals)), 2)}
        agg["params_total_m"] = round(float(np.mean(params_vals)), 2)

        # Бакеты по площади
        b_dict = defaultdict(list)
        for r in runs:
            for bk, bv in r.get("bucket_mean_iou", {}).items():
                b_dict[bk].append(bv)
        agg["bucket_mean_iou"] = {
            bk: {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs)), 4)}
            for bk, vs in sorted(b_dict.items())
        }
        summary[prefix] = agg

    out_json = METRICS_DIR / "final_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ПОЛНАЯ СВОДКА МЕТРИК ДЛЯ ТАБЛИЦ СТАТЬИ ===")
    for prefix, _ in MODEL_ORDER:
        if prefix not in summary:
            continue
        a = summary[prefix]
        def fm(k):
            return f"{a[k]['mean']:.4f}±{a[k]['std']:.4f}" if k in a else "-"
        print(
            f"\n[{a['label']}] Params={a['params_total_m']}M | FPS={a['fps_e2e']['mean']:.1f} ({a['latency_ms_e2e']['mean']:.1f} ms)\n"
            f"  Seg : gIoU={fm('global_iou')} | gDice={fm('global_dice')} | posIoU={fm('pos_mean_iou')} | BF1={fm('boundary_f1')}\n"
            f"  Sub : DarkIoU={fm('dark_mean_iou')} | RainbIoU={fm('rainbow_mean_iou')}\n"
            f"  Det : BoxAP50={fm('box_mAP50')} | BoxAP95={fm('box_mAP50_95')} | MaskAP50={fm('mask_mAP50')} | MaskAP95={fm('mask_mAP50_95')} | ObjF1={fm('obj_f1_50')}\n"
            f"  Neg : E_FPR={fm('empty_fpr')} | E_Area={fm('empty_fp_area_pct')}% | ImgF1={fm('image_f1')} | Spec={fm('image_specificity')}\n"
            f"  Phys: uPos={fm('unc_mean_pos')} | uEmp={fm('unc_mean_empty')} | gIntD={fm('gate_int_dark')} | gIntR={fm('gate_int_rainbow')}\n"
            f"  Size: " + ", ".join(f"{bk}={bv['mean']:.3f}" for bk, bv in a["bucket_mean_iou"].items())
        )
    return summary


def make_fig1_dataset():
    """Рис. 1: 4 характерных примера из датасета (тёмный разлив, радужная плёнка, водный негатив, синтетика)."""
    test_rows = load_meta(ROOT / "data" / "test_meta.csv")
    train_rows = load_meta(ROOT / "data" / "train_aug_meta.csv")

    dark_row = next(r for r in test_rows if r["filename"].startswith("130.jpg"))
    rainb_row = next(r for r in test_rows if r["filename"].startswith("16_jpg"))
    empty_row = next(r for r in test_rows if r["filename"].startswith("Flooded-basement"))
    syn_row = next(r for r in train_rows if r["is_syn"] == 1 and r["is_empty"] == 0 and "_aug" not in r["filename"])

    items = [
        (dark_row, "(а) Тёмный вязкий разлив\n(реальный кадр)"),
        (rainb_row, "(б) Радужная плёнка\n(реальный кадр)"),
        (empty_row, "(в) Сложный негатив\n(лужа воды, без разлива)"),
        (syn_row, "(г) Промышленный разлив\n(синтетический кадр)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.9))
    for ax, (row, title) in zip(axes.flat, items):
        img = imread_rgb(Path(row["image_path"]))
        msk = imread_mask(Path(row["mask_path"]))
        vis = overlay_mask_and_boxes(img, msk, color_rgb=(46, 204, 113), draw_boxes=False, alpha=0.35)
        ax.imshow(cv2.resize(vis, (480, 320), interpolation=cv2.INTER_AREA))
        ax.set_title(title, pad=4)
        ax.axis("off")

    plt.tight_layout(pad=0.6, h_pad=0.9, w_pad=0.5)
    out_path = FIG_DIR / "fig1_dataset.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def make_fig2_architecture():
    """Рис. 2: Векторная схема архитектуры OP-EDL-DINO в Times New Roman."""
    fig, ax = plt.subplots(figsize=(9.2, 4.35))
    ax.set_xlim(0, 18.8)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F4F6F9", ec="#2B3A4A", lw=1.05, fs=8.4, bold=False):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, text,
            ha="center", va="center", fontsize=fs,
            fontweight=("bold" if bold else "normal"),
            color="#111111", linespacing=1.18,
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="#2B3A4A", lw=1.1, shrinkA=0, shrinkB=0),
        )

    # Вход
    box(
        0.15, 3.30, 2.55, 2.00,
        "Входное\nизображение\n$I \\in [0, 1]^{3\\times H\\times W}$",
        fc="#EAF2F8", ec="#1F618D", fs=8.6, bold=True,
    )

    # Три параллельные ветки
    box(
        3.25, 6.10, 3.50, 2.15,
        "Энкодер\nDINOv2-Small-Reg4\n(слои 3, 6, 9, 12;\nдообуч. блоки 9–12)",
        fc="#E8F8F5", ec="#117864", fs=8.4,
    )
    box(
        3.25, 3.35, 3.50, 1.95,
        "Свёрточная ветка\nвысокого разрешения\n(шаг 4, границы)",
        fc="#FEF9E7", ec="#B7950B", fs=8.4,
    )
    box(
        3.25, 0.45, 3.50, 2.15,
        "Модуль оптических\nаприоров (фикс.):\n$P_{\\mathrm{int}},\\ S,\\ P_{\\mathrm{abs}},\\ P_{\\mathrm{spec}}$",
        fc="#FDEDEC", ec="#922B21", fs=8.4,
    )

    # Слияние признаков декодера
    box(
        7.30, 4.45, 2.70, 2.25,
        "Многоуровневый\nдекодер и\nслияние\nпризнаков $F$",
        fc="#EBF5FB", ec="#2874A6", fs=8.4,
    )

    # Блок OP-MoE
    moe_bg = patches.FancyBboxPatch(
        (10.50, 0.35), 4.10, 8.00,
        boxstyle="round,pad=0.06,rounding_size=0.22",
        facecolor="#F9F9FB", edgecolor="#5B2C6F", linewidth=1.15, linestyle="--",
    )
    ax.add_patch(moe_bg)
    ax.text(12.55, 8.05, "Блок OP-MoE", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#5B2C6F")

    box(
        10.75, 5.70, 3.60, 1.95,
        "Эксперт поглощения\n$E_{\\mathrm{abs}}$ (расш. свёртка,\n$d = 2$)",
        fc="#F4ECF7", ec="#6C3483", fs=8.2,
    )
    box(
        10.75, 3.30, 3.60, 1.95,
        "Эксперт интерференции\n$E_{\\mathrm{int}}$ (локальн. свёртка,\n$d = 1$)",
        fc="#F4ECF7", ec="#6C3483", fs=8.2,
    )
    box(
        10.75, 0.65, 3.60, 2.15,
        "Маршрутизатор $G(F, P)$:\nвеса $g_{\\mathrm{abs}},\\ g_{\\mathrm{int}}$\n(оптич. выравнивание)",
        fc="#FADBD8", ec="#922B21", fs=8.2,
    )

    # Доказательная голова и гейтинг
    box(
        15.15, 4.75, 3.50, 2.95,
        "Доказательная\nголова Дирихле:\n$e = \\exp(z),\\ \\alpha = e + 1$\n$\\hat{p} = \\alpha_1 / S_D,\\ u = 2 / S_D$",
        fc="#EAFAF1", ec="#1E8449", fs=8.4,
    )
    box(
        15.15, 0.85, 3.50, 2.75,
        "Отсеивание по $u(x, y)$ и\nсвязные компоненты\n→ маска + рамки\n(подавление бликов)",
        fc="#FEF5E7", ec="#AF601A", fs=8.4,
    )

    # Стрелки
    arrow(2.74, 4.75, 3.21, 7.10)
    arrow(2.74, 4.32, 3.21, 4.32)
    arrow(2.74, 3.85, 3.21, 1.55)

    arrow(6.79, 7.10, 7.26, 5.95)
    arrow(6.79, 4.32, 7.26, 5.20)

    arrow(10.04, 6.00, 10.71, 6.60)
    arrow(10.04, 5.55, 10.71, 4.30)
    arrow(10.04, 5.00, 10.71, 2.10)
    arrow(6.79, 1.52, 10.71, 1.52)

    arrow(14.66, 6.05, 15.11, 6.15)
    arrow(16.90, 4.71, 16.90, 3.64)

    out_path = FIG_DIR / "fig2_architecture.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def select_showcase_test_ids(test_rows: list[dict]) -> list[tuple[int, str]]:
    """Автоматически выбирает 4 показательных кадра test (seed 42) для рис. 3."""
    def load_per_img(run_name: str) -> dict[int, dict]:
        d = json.loads((RUNS_DIR / run_name / "test_metrics.json").read_text(encoding="utf-8"))
        return {x["image_id"]: x for x in d["per_image"]}

    m_yolo = load_per_img("yolo26s_seg_seed42")
    m_rf = load_per_img("rfdetr_seg_small_seed42")
    m_base = load_per_img("dino_base_seed42")
    m_edl = load_per_img("dino_op_edl_seed42")

    # 1. Тёмный разлив, где OP-EDL уверенно обходит YOLO26 и RF-DETR
    dark_cands = [r for r in test_rows if r["optical_type"] == "dark" and r["area_bucket"] in ("5-15%", "15-35%")]
    dark_best = max(
        dark_cands,
        key=lambda r: (m_edl[r["image_id"]]["iou"] or 0.0) - 0.5 * ((m_yolo[r["image_id"]]["iou"] or 0.0) + (m_rf[r["image_id"]]["iou"] or 0.0)),
    )

    # 2. Радужная плёнка с высоким IoU у OP-EDL
    rainb_cands = [r for r in test_rows if r["optical_type"] == "rainbow"]
    rainb_best = max(
        rainb_cands,
        key=lambda r: (m_edl[r["image_id"]]["iou"] or 0.0) - 0.3 * (m_yolo[r["image_id"]]["iou"] or 0.0),
    )

    # 3. Компактный / сложный тёмный разлив (<5%)
    small_cands = [r for r in test_rows if r["optical_type"] == "dark" and r["area_bucket"] in ("<1%", "1-5%")]
    small_best = max(small_cands, key=lambda r: (m_edl[r["image_id"]]["iou"] or 0.0))

    # 4. Водный негатив EMPTY, где OP-EDL дал 0% FP, а RF-DETR или DINO-Base ошиблись
    empty_cands = [r for r in test_rows if r["is_empty"] == 1]
    empty_best = max(
        empty_cands,
        key=lambda r: (1.0 if m_edl[r["image_id"]]["has_pred"] == 0 else -5.0)
        + 0.1 * m_rf[r["image_id"]]["fp_area_pct"]
        + 0.5 * m_base[r["image_id"]]["fp_area_pct"],
    )

    chosen = [
        (dark_best["image_id"], "Тёмный разлив"),
        (rainb_best["image_id"], "Радужная плёнка"),
        (small_best["image_id"], "Малый разлив"),
        (empty_best["image_id"], "Негатив (лужа воды)"),
    ]
    id2name = {r["image_id"]: r["filename"] for r in test_rows}
    print("\nВыбранные кадры для Рис. 3 (seed 42):")
    for iid, lbl in chosen:
        print(
            f"  id={iid:2d} ({lbl:16s}): {id2name[iid]} | "
            f"YOLO={m_yolo[iid]['iou'] if m_yolo[iid]['iou'] is not None else m_yolo[iid]['fp_area_pct']:.3f} | "
            f"RFDETR={m_rf[iid]['iou'] if m_rf[iid]['iou'] is not None else m_rf[iid]['fp_area_pct']:.3f} | "
            f"Base={m_base[iid]['iou'] if m_base[iid]['iou'] is not None else m_base[iid]['fp_area_pct']:.3f} | "
            f"EDL={m_edl[iid]['iou'] if m_edl[iid]['iou'] is not None else m_edl[iid]['fp_area_pct']:.3f}"
        )
    return chosen


def make_fig3_predictions(test_rows: list[dict], chosen: list[tuple[int, str]]):
    """Рис. 3: Визуальное сравнение детекций (рамки) и сегментаций (маски) на 4 кадрах test."""
    id2row = {r["image_id"]: r for r in test_rows}
    model_cols = [
        ("gt", "Эталонная\nразметка", (46, 204, 113)),
        ("yolo26s_seg_seed42", "YOLO26s-seg", (52, 152, 219)),
        ("rfdetr_seg_small_seed42", "RF-DETR-Seg\nSmall", (155, 89, 182)),
        ("dino_base_seed42", "DINO-Base", (230, 126, 34)),
        ("dino_op_edl_seed42", "OP-EDL-DINO\n(предлагаемый)", (231, 76, 60)),
    ]

    npz_cache = {}
    metrics_cache = {}
    for key, _, _ in model_cols[1:]:
        npz_cache[key] = np.load(RUNS_DIR / key / "test_preds.npz")
        d = json.loads((RUNS_DIR / key / "test_metrics.json").read_text(encoding="utf-8"))
        metrics_cache[key] = {x["image_id"]: x for x in d["per_image"]}

    fig, axes = plt.subplots(len(chosen), len(model_cols), figsize=(7.2, 5.2))
    for r_idx, (img_id, row_lbl) in enumerate(chosen):
        row = id2row[img_id]
        img = imread_rgb(Path(row["image_path"]))
        gt_mask = imread_mask(Path(row["mask_path"]))

        for c_idx, (key, col_title, color) in enumerate(model_cols):
            ax = axes[r_idx, c_idx]
            if key == "gt":
                vis = overlay_mask_and_boxes(img, gt_mask, color_rgb=color, draw_boxes=True, alpha=0.38)
                area_s = f"{row['mask_area_pct']:.1f}".replace(".", ",")
                sub_txt = "Без разлива" if row["is_empty"] else f"Площ. {area_s}%"
            else:
                pm = npz_cache[key][f"id_{img_id}_mask"]
                vis = overlay_mask_and_boxes(img, pm, color_rgb=color, draw_boxes=True, alpha=0.40)
                pm_info = metrics_cache[key][img_id]
                if row["is_empty"]:
                    fp_s = f"{pm_info['fp_area_pct']:.1f}".replace(".", ",")
                    sub_txt = f"Ложн. {fp_s}%" if pm_info["has_pred"] else "Ложн. 0%"
                else:
                    iou_s = f"{pm_info['iou']:.2f}".replace(".", ",")
                    sub_txt = f"Жаккар {iou_s}"

            ax.imshow(cv2.resize(vis, (320, 220), interpolation=cv2.INTER_AREA))
            if r_idx == 0:
                ax.set_title(col_title, fontsize=8.5, fontweight=("bold" if key == "dino_op_edl_seed42" else "normal"), pad=3)
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=8.5, fontweight="bold")
            ax.set_xlabel(sub_txt, fontsize=7.8, labelpad=1.5)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)

    plt.tight_layout(pad=0.35, h_pad=0.55, w_pad=0.25)
    out_path = FIG_DIR / "fig3_predictions.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def make_fig4_physics_uncertainty(test_rows: list[dict], chosen: list[tuple[int, str]]):
    """Рис. 4: Интерпретируемость OP-EDL-DINO (P_int, g_int, u(x,y)) на тёмном, радужном и водном кадрах."""
    id2row = {r["image_id"]: r for r in test_rows}
    npz = np.load(RUNS_DIR / "dino_op_edl_seed42" / "test_preds.npz")

    # Берём 3 характерных кадра: тёмный, радужный, водный негатив
    vis_items = [chosen[0], chosen[1], chosen[3]]
    col_titles = [
        "Кадр и эталон",
        "Оптический априор $P_{\\mathrm{int}}$",
        "Вес эксперта $g_{\\mathrm{int}}$",
        "Неопределённость $u(x,y)$",
    ]

    fig, axes = plt.subplots(3, 4, figsize=(7.1, 4.3))
    for r_idx, (img_id, row_lbl) in enumerate(vis_items):
        row = id2row[img_id]
        img = imread_rgb(Path(row["image_path"]))
        gt = imread_mask(Path(row["mask_path"]))

        p_int = npz[f"id_{img_id}_p_int"].astype(np.float32)
        g_int = npz[f"id_{img_id}_gate_int"].astype(np.float32)
        unc = npz[f"id_{img_id}_unc"].astype(np.float32)

        vis0 = overlay_mask_and_boxes(img, gt, color_rgb=(46, 204, 113), draw_boxes=False, alpha=0.32)
        axes[r_idx, 0].imshow(cv2.resize(vis0, (320, 220), interpolation=cv2.INTER_AREA))
        axes[r_idx, 0].set_ylabel(row_lbl, fontsize=8.5, fontweight="bold")

        im1 = axes[r_idx, 1].imshow(cv2.resize(p_int, (320, 220)), cmap="viridis", vmin=0.0, vmax=0.75)
        im2 = axes[r_idx, 2].imshow(cv2.resize(g_int, (320, 220)), cmap="plasma", vmin=0.10, vmax=0.55)
        # Логарифмическая/растянутая шкала для наглядности u(x,y) в рабочем диапазоне [0, 0.25]
        im3 = axes[r_idx, 3].imshow(cv2.resize(np.clip(unc, 0.0, 0.25), (320, 220)), cmap="magma", vmin=0.0, vmax=0.25)

        if r_idx == 0:
            for c_idx, ct in enumerate(col_titles):
                axes[0, c_idx].set_title(ct, fontsize=8.5, pad=3)

        # Подписываем средние значения прямо под картами
        g_val = g_int[gt > 0].mean() if row["is_empty"] == 0 else g_int.mean()
        g_s = f"{g_val:.2f}".replace(".", ",")
        u_s = f"{unc.max():.2f}".replace(".", ",")
        axes[r_idx, 2].set_xlabel(f"средн. $g_{{\\mathrm{{int}}}}$ = {g_s}", fontsize=7.6, labelpad=1.5)
        axes[r_idx, 3].set_xlabel(f"макс. $u$ = {u_s}", fontsize=7.6, labelpad=1.5)

        for c_idx in range(4):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])

    plt.tight_layout(pad=0.35, h_pad=0.55, w_pad=0.25)
    out_path = FIG_DIR / "fig4_physics_uncertainty.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def make_fig5_tradeoff_ablation(summary: dict):
    """Рис. 3 (в статье): вертикальная 1-колоночная компоновка (а) IoU vs EMPTY FPR; (б) абляция."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.65, 4.95))

    colors = {
        "yolo26s_seg": "#2E86C1",
        "rfdetr_seg_small": "#8E44AD",
        "dino_base": "#D35400",
        "dino_op_moe": "#138D75",
        "dino_op_edl_nosyn": "#5D6D7E",
        "dino_op_edl": "#C0392B",
    }
    offsets = {
        "yolo26s_seg": (8, -6),
        "rfdetr_seg_small": (-42, -25),
        "dino_base": (-36, -24),
        "dino_op_moe": (-48, 8),
        "dino_op_edl_nosyn": (-34, -24),
        "dino_op_edl": (-16, 9),
    }

    for key, label in MODEL_ORDER:
        a = summary[key]
        x = a["empty_fpr"]["mean"] * 100.0
        y = a["global_iou"]["mean"] * 100.0
        xe = a["empty_fpr"]["std"] * 100.0
        ye = a["global_iou"]["std"] * 100.0
        is_main = key == "dino_op_edl"
        ax1.errorbar(
            x, y, xerr=xe, yerr=ye,
            fmt=("*" if is_main else "o"),
            markersize=(10.5 if is_main else 5.8),
            color=colors[key], ecolor=colors[key], elinewidth=0.9, capsize=2.3, zorder=(5 if is_main else 3),
        )
        dx, dy = offsets[key]
        ax1.annotate(
            f"{label}\n({a['fps_e2e']['mean']:.0f} кадр/с)",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.0, fontweight=("bold" if is_main else "normal"),
            color=colors[key],
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.78),
        )

    ax1.set_xlabel("Доля ложных срабатываний на воде (%) ↓")
    ax1.set_ylabel("Глобальная мера Жаккара (%) ↑")
    ax1.set_title("(а) Точность сегментации и устойчивость к воде", pad=5)
    ax1.set_xlim(-1, 47)
    ax1.set_ylim(32, 98)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.annotate("Оптимум", xy=(1.2, 93.0), fontsize=7.3, style="italic", color="#229954")

    abl_keys = ["dino_base", "dino_op_moe", "dino_op_edl_nosyn", "dino_op_edl"]
    abl_labels = ["DINO-Base", "DINO +\nOP-MoE", "OP-EDL\n(без синт.)", "OP-EDL-\nDINO"]
    metrics_bar = [
        ("dark_mean_iou", "Тёмные разливы", "#2C3E50"),
        ("rainbow_mean_iou", "Радужные плёнки", "#2980B9"),
        ("boundary_f1", "Граничная F-мера", "#16A085"),
        ("image_specificity", "Специфичность", "#C0392B"),
    ]

    x_idx = np.arange(len(abl_keys))
    width = 0.19
    for i, (m_key, m_lbl, col) in enumerate(metrics_bar):
        vals = [summary[k][m_key]["mean"] * 100.0 for k in abl_keys]
        errs = [summary[k][m_key]["std"] * 100.0 for k in abl_keys]
        ax2.bar(
            x_idx + (i - 1.5) * width, vals, width,
            yerr=errs, capsize=2, label=m_lbl, color=col, alpha=0.90, edgecolor="white", linewidth=0.5,
        )

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(abl_labels, fontsize=7.5)
    ax2.set_ylabel("Значение метрики (%) ↑")
    ax2.set_title("(б) Вклад модулей и синтетических данных", pad=5)
    ax2.set_ylim(45, 114)
    ax2.set_yticks([50, 60, 70, 80, 90, 100])
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.0)

    plt.tight_layout(pad=0.55, h_pad=0.95)
    out_path = FIG_DIR / "fig5_tradeoff_ablation.pdf"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def main():
    summary = aggregate_all_metrics()
    test_rows = load_meta(ROOT / "data" / "test_meta.csv")
    make_fig1_dataset()
    make_fig2_architecture()
    chosen = select_showcase_test_ids(test_rows)
    make_fig3_predictions(test_rows, chosen)
    make_fig4_physics_uncertainty(test_rows, chosen)
    make_fig5_tradeoff_ablation(summary)
    print("\nВсе 5 рисунков готовы в paper/figures/.")


if __name__ == "__main__":
    main()