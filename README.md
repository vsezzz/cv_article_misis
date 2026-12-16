# OP-EDL-DINO: детекция и сегментация разливов нефтепродуктов на суше

Репозиторий научной статьи и программной реализации метода **OP-EDL-DINO** (маршрутизация оптических экспертов `OP-MoE` и доказательное глубокое обучение на базе распределения Дирихле поверх визуального трансформера `DINOv2-Small-Reg4`) для совместной детекции и сегментации разливов нефтепродуктов на суше в условиях водных помех.

- **Датасет (Hugging Face):** [vsezzz/misis-cv-article-spill-segmentation-dataset](https://huggingface.co/datasets/vsezzz/misis-cv-article-spill-segmentation-dataset)
- **Статья (LaTeX):** `article.tex` (класс `misisarticle.cls`, компиляция через Tectonic / XeLaTeX)

## Структура репозитория

- `article.tex`, `misisarticle.cls`, `figures/` — исходники научной статьи и иллюстрации
- `src/models/` — модули `OpticalPriorsModule`, `OpticalPriorMoE`, `EvidentialDirichletHead` и `OPEDLDinoSegmenter`
- `src/eval/evaluator.py` — единый модуль расчёта метрик сегментации, COCO mAP, устойчивости к негативам и сводного критерия `Q`
- `scripts/` — подготовка данных (`prepare_data.py`), обучение и оценка моделей (`train_op_edl_dino.py`, `train_yolo26.py`, `train_rfdetr.py`), генерация иллюстраций (`make_figures.py`)
- `configs/` — конфигурации наборов данных
- `results/metrics/final_summary.json` — агрегированные метрики по трём запускам (`seed 42, 123, 2026`)

## Основные результаты на тестовой выборке (48 реальных кадров, среднее ± ст. откл. по 3 запускам)

| Архитектура | Глоб. мера Жаккара | Глоб. коэф. Дайса | Граничная F-мера | Средн. точн. масок (0,5) | Площ. ложн. сраб., % | Сводный критерий Q | Кадр/с (RTX 5060) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLO26s-seg | 0,4508 ± 0,0990 | 0,6146 ± 0,0992 | 0,4800 ± 0,0801 | 0,5286 | 2,36 | 0,5593 | **94,8** |
| RF-DETR-Seg Small | 0,6166 ± 0,1063 | 0,7577 ± 0,0781 | 0,6371 ± 0,0080 | 0,6528 | 7,16 | 0,6003 | 42,8 |
| DINO-Base | 0,8416 ± 0,0021 | 0,9140 ± 0,0012 | 0,6747 ± 0,0147 | **0,8284** | 1,12 | 0,8472 | 76,7 |
| DINO + OP-MoE | **0,8427 ± 0,0103** | **0,9146 ± 0,0061** | 0,6577 ± 0,0214 | 0,8161 | 0,95 | 0,8454 | 57,8 |
| OP-EDL-DINO (без синт.) | 0,8121 ± 0,0358 | 0,8959 ± 0,0218 | 0,5744 ± 0,0467 | 0,7501 | **0,35** | 0,8706 | 59,0 |
| **OP-EDL-DINO (полный)** | **0,8427 ± 0,0072** | **0,9146 ± 0,0042** | **0,6748 ± 0,0136** | 0,7918 | 0,57 | **0,8811** | 60,4 |

## Воспроизведение экспериментов

~~~bash
python scripts/prepare_data.py
python scripts/train_op_edl_dino.py --mode base --seeds 42 123 2026
python scripts/train_op_edl_dino.py --mode op_moe --seeds 42 123 2026
python scripts/train_op_edl_dino.py --mode op_edl --seeds 42 123 2026
python scripts/train_op_edl_dino.py --mode op_edl --exclude-syn --seeds 42 123 2026
python scripts/train_yolo26.py --seeds 42 123 2026
python scripts/train_rfdetr.py --seeds 42 123 2026
python scripts/make_figures.py
~~~

## Сборка статьи

~~~bash
tectonic article.tex
~~~