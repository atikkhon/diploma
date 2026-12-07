# Независимые эксперименты сегментации на Cityscapes

Проект обучает и оценивает один запуск одной модели. Сейчас доступны U-Net,
DeepLabV3+, PSPNet и SegFormer-B2. Для ручной проверки устойчивости доступны `darkness`,
`brightness`, `gaussian_blur`, `gaussian_noise`, `jpeg_compression` и `fog`. Каждый запуск имеет
собственные параметры, checkpoint, CSV и qualitative export, поэтому
эксперименты не перезаписывают друг друга.

Основной сценарий находится в `notebooks/run_all_colab.ipynb`. Разделы 1–9
подготавливают GPU, Google Drive, код из ветки `codex/deterministic-training-plan`, Cityscapes,
split и проверяют датасет, а раздел 10 загружает общие функции запуска. После этого
каждая модель имеет собственную сворачиваемую секцию с параметрами, обучением,
clean-оценкой и отдельными ручными corruption-проверками.

## SegFormer-B2

Конфигурация `configs/segformer_baseline.yaml` использует `smp.Segformer`
из SMP 0.5.0 и ImageNet-веса энкодера MiT-B2. Декодер и сегментационная
голова инициализируются с нуля. Весами обученной модели служит
`best.pt` из собственного Cityscapes run.

Baseline сохраняет протокол практики. Разбиение Cityscapes составляет
2378 train, 597 dev и 500 official validation. Используются 19 классов,
`ignore_index=255`, размер 384×192, нормализация ImageNet, 24 эпохи,
батч 8, AdamW с LR 0.0003 и weight decay 0.0001, seed 0, CUDA AMP и
детерминированный план без аугментаций. Checkpoint выбирается по максимальному
dev mIoU. В Colab раздел 15 проверяет состав train по сохранённым планам трёх
CNN baseline-запусков.

Для baseline в Colab выполните разделы 1–10 и 15.1–15.4. По умолчанию
`SEGFORMER_RUN_KIND = 'baseline'`. Для отдельного robust-run выберите
`'robust'` в 15.1. Ноутбук применит общий `ROBUST_AUGMENTATION` и выделит
отдельные каталоги для checkpoint и результатов. Resume использует
конфигурацию существующего запуска.

В 15.5 доступны отдельные оценки и предпросмотры шести искажений.
В 15.6–15.7 можно оценить и просмотреть все 18 комбинаций, а в 15.8
экспортировать чистые и искажённые примеры. Искажения и экспорт включаются
отдельными переключателями. Проверка CUDA и ImageNet-инициализации
доступна из командной строки.

```bash
python scripts/check_segformer.py
python scripts/train_model.py --config configs/segformer_baseline.yaml
python scripts/evaluate_model.py --config configs/segformer_baseline.yaml --condition clean --replace-existing
python scripts/export_qualitative.py --config configs/segformer_baseline.yaml --indices 29 336 377 --conditions clean
```

Для локальной проверки без CUDA используйте
`python scripts/check_segformer.py --device cpu`. Эта проверка использует
синтетический батч, проверяет logits, loss и шаг AdamW. В Colab она также
проверяет FP16 AMP и выводит имя GPU и пиковый объём выделенной памяти.
Clean-оценка сохраняет mIoU, macro Dice, Pixel Accuracy, IoU классов, матрицу
ошибок, среднее время forward на изображение и пик памяти в прежних форматах.
Графики обучения, нормированная матрица ошибок и примеры доступны в ноутбуке.

## Каталоги одного запуска

```text
runs/<run_name>/
├── run_config.yaml
├── training_plan.csv
├── metrics/
│   ├── training_history.csv
│   ├── training_environment.json
│   ├── evaluation_results.csv
│   ├── per_class_iou.csv
│   └── evaluations/<evaluation_id>/
│       ├── summary.csv
│       ├── per_class_iou.csv
│       └── confusion_matrix.csv
└── predictions/qualitative/              # создаётся только явным export
    ├── manifest.csv
    ├── class_schema.json
    └── index_<index>__<image_id>/
        ├── ground_truth_trainid.png
        ├── clean/
        │   ├── input.png
        │   ├── prediction_trainid.png
        │   ├── overlay.png
        │   └── metadata.json
        └── <condition>/severity_<severity>/
            ├── input.png
            ├── prediction_trainid.png
            ├── overlay.png
            └── metadata.json

models/<run_name>/
├── best.pt
└── last.pt
```

`runs/<run_name>/` — лёгкая папка результатов: её удобно скачивать с Google Drive
без весов модели. `models/<run_name>/` хранит только checkpoint-файлы того же run.
Конфигурация, история обучения, сведения об окружении и таблицы оценок остаются
непосредственно в каталоге запуска и не дублируются в отдельное хранилище.

Четырёхпанельные segmentation preview и три графика обучения создаются только в
памяти и показываются в Colab. Папка `figures/` для них не создаётся. Постоянные
изображения появляются только после явного qualitative export выбранных индексов.

Новое имя запуска создаёт новый эксперимент и детерминированный
`training_plan.csv` для всех его эпох. То же имя с `--resume` продолжает
его из `last.pt`, используя порядок нужной абсолютной эпохи.
Дообучение уже завершённой модели делается отдельным новым запуском:
`--continue-from-run <старый_run>`. В новом `run_config.yaml` сохраняются путь к
исходному запуску, папка исходной модели, исходный checkpoint, число добавленных
эпох и общий target epochs. План до эпохи выбранного checkpoint копируется,
а новые эпохи детерминированно добавляются.

`training_plan.csv` в каждой эпохе содержит все train-`image_id` ровно по одному разу.
Порядок каждой эпохи уникален и строится из пары `seed`/номер эпохи. План сверяется
напрямую с `image_id` из `split_manifest.csv`; хеши и fingerprint не используются.
При одинаковых split, `seed` и числе эпох модели получают одинаковый порядок изображений.
Для одинаковых robust-настроек также совпадают выбранные изображения, виды и параметры
искажений. Старые run-ы без плана остаются доступны в предыдущей ветке, но в этой ветке
не возобновляются и не используются как источник continue. Их по-прежнему можно оценивать
и экспортировать, потому что эти операции не используют план обучения.

## Локальный запуск

Полная пошаговая инструкция приведена в `docs/RUNBOOK.md`.

```powershell
python scripts/create_split.py --config configs/experiment.yaml
python scripts/train_model.py --config configs/experiment.yaml
python scripts/train_model.py --config configs/experiment.yaml --resume
python scripts/train_model.py --config configs/experiment.yaml --continue-from-run unet_example --init-checkpoint last
python scripts/visualize_checkpoint.py --config configs/experiment.yaml --index 0
python scripts/evaluate_model.py --config configs/experiment.yaml --replace-existing --condition clean
python scripts/evaluate_model.py --config configs/experiment.yaml --replace-existing --condition darkness --severity 1
python scripts/evaluate_model.py --config configs/experiment.yaml --replace-existing --condition brightness --severity 1
python scripts/evaluate_model.py --config configs/experiment.yaml --replace-existing --condition gaussian_blur --severity 1
python scripts/evaluate_model.py --config configs/experiment.yaml --replace-existing --condition gaussian_noise --severity 1
python scripts/evaluate_model.py --config configs/experiment.yaml --replace-existing --condition jpeg_compression --severity 1
python scripts/evaluate_model.py --config configs/experiment.yaml --replace-existing --condition fog --severity 1
python scripts/export_qualitative.py --config configs/experiment.yaml --indices 0 17 42 --conditions clean darkness brightness gaussian_blur gaussian_noise jpeg_compression fog --severities 1 2 3
```

## Baseline- и robust-обучение

Baseline-run не использует аугментации: train-transform состоит только из resize,
ImageNet normalize и tensor conversion. Блока `augmentation` в baseline-`run_config.yaml` нет.
Robust-run создаётся отдельным новым `RUN_NAME` и обучается с нуля от ImageNet-весов, без
`--continue-from-run` от baseline. Отличие robust-run от baseline-run — только блок
`augmentation`.

В настройках модели ноутбука для robust-run поставьте:

```python
'run': {
    'kind': 'robust',
    'source_baseline_run': 'deeplabv3plus_01_ep16_lr0003',
},
'augmentation': ROBUST_AUGMENTATION,
```

При `corrupted_fraction: 0.5` половина train-изображений каждой эпохи остаётся clean,
а оставшаяся половина заранее и максимально равномерно распределяется между пятью seen-искажениями:
`darkness`, `brightness`, `gaussian_blur`, `gaussian_noise`, `jpeg_compression`.
Точные виды, параметры и `noise_seed` хранятся в плане. `fog` остаётся unseen-искажением
для проверки обобщения на evaluation.

`visualize_checkpoint.py` и notebook-preview показывают изображение из official
Cityscapes validation, то есть из той же выборки, на которой считаются
clean/corruption метрики. Preview не создаёт файлы. `export_qualitative.py`
использует тот же `best.pt`, те же искажения и ту же выборку, но сохраняет
компоненты для внешнего генератора дипломных иллюстраций.

## Добавление новой модели

1. Создайте новый файл в `src/models/` с функцией построения модели.
2. Добавьте эту функцию в `MODEL_BUILDERS` в `src/models/__init__.py`.
3. Добавьте отдельный блок параметров модели в `MODEL_SETTINGS` ноутбука.
4. Добавьте отдельную секцию модели в ноутбуке по образцу U-Net, DeepLabV3+ или
   PSPNet.
5. Используйте для каждого обучения новое `RUN_NAME`.

Обучение и оценку изменять не требуется: они получают модель и её параметры из
конфигурации конкретного запуска.
