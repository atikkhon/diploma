# Пошаговый запуск

Код намеренно не перехватывает исключения. Если шаг выполнен неправильно,
выполнение остановится и Python покажет исходную ошибку.

## Google Colab

1. Откройте `notebooks/run_all_colab.ipynb` и включите GPU.
2. Выполните разделы 1–10 по порядку. Ветка `codex/deterministic-training-plan` загружается
   один раз в разделе 4.
3. Откройте секцию нужной модели. Для SegFormer-B2 выполните раздел 15.
4. В параметрах выбранной модели задайте `RUN_NAME` и гиперпараметры.
5. Для нового обучения задайте `RESUME_TRAINING = False` и
   `CONTINUE_FROM_RUN = None`.
6. Запустите train/resume/continue ячейку этой модели. Результаты сохранятся в
   `Google Drive/cityscapes_robustness/runs/<RUN_NAME>`, а checkpoint-модели — в
   `Google Drive/cityscapes_robustness/models/<RUN_NAME>`.
7. Выполните clean evaluation и задайте список индексов для clean-preview.
8. Выберите severity 1, 2 или 3 в нужном corruption-блоке и выполните evaluation.
9. Посмотрите preview выбранных индексов на искажённом изображении.
10. Откройте CSV и временные графики обучения в ячейке сохранённых результатов.
11. После отбора сцен при необходимости выполните отдельный qualitative export.

### Первый baseline SegFormer-B2

Включите Tesla T4, выполните разделы 1–10 и используйте раздел 15.
Для baseline с чистой оценкой достаточно 15.1–15.4.
`SEGFORMER_RUN_KIND` по умолчанию установлен в `'baseline'`. Параметры
обучения хранятся в `configs/segformer_baseline.yaml`.

При необходимости отдельно запустите `python scripts/check_segformer.py`
из каталога проекта. Скрипт проверяет загрузку ImageNet-весов, выход
`(8, 19, 192, 384)`, CrossEntropyLoss с `ignore_index=255`, FP16 backward
и шаг AdamW. Разделы 15.1–15.4 создают baseline, показывают динамику обучения
и показатели на 500 чистых кадрах и сохраняют стандартные CSV.

### Искажения и экспорт SegFormer-B2

После clean-оценки выполните первую ячейку 15.5 с
`RUN_SEGFORMER_CORRUPTIONS = True`. Выберите уровень 1, 2 или 3 и запустите
ячейку оценки нужного искажения. В отдельной ячейке предпросмотра можно
независимо выбрать уровень и индексы кадров. В 15.6 и 15.7 доступны пакетная
оценка и предпросмотр всех шести искажений на выбранных уровнях.

Для экспорта включите `RUN_SEGFORMER_QUALITATIVE_EXPORT` в 15.8. Задайте
индексы кадров, имена условий и уровни. Список
`['clean', *CORRUPTION_CONFIG]` экспортирует чистые и все искажённые
примеры при включённых искажениях в 15.5. Сохраняются компоненты изображений
и метаданные в `predictions/qualitative`.

Форматы для DiplomaTables и DiplomaPictures остаются общими. Когда появятся
результаты, внесите run в `run_registry.csv` DiplomaTables и в конфигурацию
выбранных серий и сцен DiplomaPictures. Идентификатор модели в CSV и
qualitative metadata — `segformer`.

## Новая тренировка той же модели

В секции нужной модели задайте другое уникальное `RUN_NAME`, оставьте
`RESUME_TRAINING = False` и снова запустите её train/evaluation ячейки. Старые
результаты не изменятся.

## Robust augmentation run

В разделе 15.1 для SegFormer-B2 выберите `SEGFORMER_RUN_KIND = 'robust'`.
При `SEGFORMER_RUN_NAME = None` ноутбук подставит отдельное имя robust-run.
Для нового обучения оставьте `SEGFORMER_RESUME = False` и
`SEGFORMER_CONTINUE_FROM = None`. По умолчанию в метаданных сохраняется
имя стандартного SegFormer baseline. Для другого базового запуска задайте
`SEGFORMER_SOURCE_BASELINE_RUN`. Для resume повторно выберите
`'robust'` и прежнее имя запуска.

Robust-run делайте как отдельную новую тренировку с нуля, а не как дообучение baseline.
Для CNN в секции нужной модели:

1. задайте новый `RUN_NAME`, например `deeplabv3plus_robust_01_ep16_lr0003`;
2. оставьте `RESUME_TRAINING = False`;
3. оставьте `CONTINUE_FROM_RUN = None`;
4. в settings-секции поставьте:

```python
'run': {
    'kind': 'robust',
    'source_baseline_run': 'deeplabv3plus_01_ep16_lr0003',
},
'augmentation': ROBUST_AUGMENTATION,
```

Baseline settings должны оставаться:

```python
'run': {
    'kind': 'baseline',
    'source_baseline_run': None,
},
```

В baseline-настройках блока `augmentation` нет.
Baseline-изображение проходит только resize, ImageNet normalize и tensor conversion.
Для robust-run между resize и normalize применяется ровно то искажение, которое записано
для изображения и эпохи в `training_plan.csv`. `HorizontalFlip` не используется ни в одном режиме.

При `corrupted_fraction: 0.5` план заранее оставляет половину каждой эпохи clean,
а вторую половину распределяет между darkness, brightness, gaussian blur, gaussian noise
и JPEG compression с разницей не более одного изображения. Вид, параметры и `noise_seed` хранятся
в `training_plan.csv`. Fog в train не используется и остаётся unseen corruption
для оценки.

## Детерминированный training plan

При новом обучении `training_plan.csv` создаётся автоматически в `runs/<RUN_NAME>/`.
Каждая эпоха содержит все train-`image_id` ровно по одному разу, а её полный порядок
не повторяет другие эпохи. Split проверяется прямым сравнением `image_id`, без fingerprint
и хешей.
При одинаковых split, `seed` и числе эпох baseline-модели получают одинаковый порядок.
Robust-модели с одинаковыми настройками дополнительно получают одинаковые изображения,
виды и параметры искажений.

Старые run-ы без `training_plan.csv` в этой ветке не возобновляются и не дообучаются.
Для них остаётся ветка `codex/no-baseline-augmentation`; обычная оценка и qualitative
export старых весов не требуют плана и продолжают работать.

## Resume после обрыва runtime

1. Снова выполните разделы 1–10.
2. Укажите прежний `RUN_NAME`. Для SegFormer-B2 укажите прежнее имя в
   `SEGFORMER_RUN_NAME` и выберите тот же `SEGFORMER_RUN_KIND`.
3. Задайте `RESUME_TRAINING = True` и `CONTINUE_FROM_RUN = None`.
   Для SegFormer-B2 используйте `SEGFORMER_RESUME = True` и
   `SEGFORMER_CONTINUE_FROM = None`.
4. Выполните ячейку параметров модели. Она обновит в `run_config.yaml` пути к
   Cityscapes, подготовленным маскам и manifest из текущего сеанса Colab.
5. Запустите train/resume/continue ячейку выбранной модели. Будут загружены
   `last.pt`, optimizer, scaler, история CSV и существующий `training_plan.csv`.
   Порядок будет взят из строк следующей абсолютной эпохи.

Новые `best.pt` и `last.pt` также сохраняют RNG-состояния Python, NumPy,
PyTorch CPU и CUDA. Resume и continue восстанавливают их с границы
выбранной эпохи. При загрузке старого checkpoint без `rng_state` действует
обычная инициализация из seed. Состояния RNG дополняют план выборки.
Побитовое совпадение между разными GPU и версиями библиотек не гарантируется.

Не меняйте модель, encoder или размер изображения внутри незавершённого запуска.
Для других параметров создайте новый `RUN_NAME`.

## Дообучение завершённой модели в новый run

1. В секции нужной модели задайте новый уникальный `RUN_NAME`.
2. Задайте `RESUME_TRAINING = False`.
3. Задайте `CONTINUE_FROM_RUN = 'имя_старого_run'` или абсолютный путь к старому
   каталогу результатов run.
4. Оставьте `INIT_CHECKPOINT = 'last'`, если хотите продолжать обучение честно с
   последней эпохи. Используйте `'best'`, если хотите стартовать с лучшего
   checkpoint старого run.
5. В settings-словаре выбранной модели укажите `training.epochs` — число новых
   эпох, которые надо добавить. Например, если старый run завершился на 8 эпохе
   и тут указать `8`, новый run будет обучаться до target epoch 16.

Новый `run_config.yaml` сохранит `init_from_run`, `init_from_model_dir`,
`init_checkpoint`, `initial_checkpoint_epoch`, `additional_epochs` и общий
`training.epochs`. Новый `training_plan.csv` скопирует эпохи до выбранного checkpoint
и добавит детерминированные порядки новых эпох.

## Где лежат результаты и модели

- `runs/<RUN_NAME>/` содержит `run_config.yaml`, `training_plan.csv`, CSV, сведения об окружении и
  таблицы оценок. После явного qualitative export там также появляется папка
  `predictions/qualitative/` с выбранными изображениями.
- `models/<RUN_NAME>/` содержит только веса модели: `best.pt` и `last.pt`.

Если нужно скачать с Google Drive только метрики конкретного эксперимента,
скачивайте `runs/<RUN_NAME>/` или `runs/<RUN_NAME>/metrics/`; checkpoint-файлы
останутся отдельно в `models/<RUN_NAME>/`.

## Правильный порядок оценки

1. Сначала выполните clean evaluation.
2. Затем запускайте нужные corruption evaluation с любыми нужными уровнями.
3. Evaluation-ячейки ноутбука запускаются с `--replace-existing`: повтор оценки
   удаляет старые строки CSV для той же пары `condition`/`severity` и записывает
   новую финальную оценку.

Для полного чистого набора одной модели заново выполните 19 оценок: clean и
шесть corruption-эффектов с severity 1, 2 и 3. После этого
`evaluation_results.csv` должен содержать 19 строк, а `per_class_iou.csv` —
361 строку.

В ноутбуке это можно сделать без ручного перебора: сначала выполните обычную
`clean evaluation` ячейку выбранной модели, затем optional-блок
`batch corruption evaluation for all severities`.

```python
BENCHMARK_SEVERITIES = [1, 2, 3]
```

Этот блок запускает только 18 corruption-оценок. Clean-оценка остаётся отдельной
ячейкой выше. Логи пишутся в те же файлы, что и при ручном запуске:
`logs/evaluate_<RUN_NAME>_<condition>_s<severity>.log`.

Если run был создан до добавления новых искажений, после обновления ветки
заново выполните `Model run helper` и ячейку параметров нужной модели с тем же
`RUN_NAME` и `RESUME_TRAINING = True`. Ноутбук допишет в старый
`run_config.yaml` недостающие corruption-настройки, но не будет менять
параметры обучения, модель, encoder, пути и веса.

Если вы изменили значения в `CORRUPTION_CONFIG` и хотите применить их к уже
существующему run, в вызове `prepare_model_run(...)` выбранной модели поставьте:

```python
update_corruption_settings=True
```

После запуска ячейки параметров модели ноутбук перезапишет только блок
`corruptions` в `runs/<RUN_NAME>/run_config.yaml`. Параметры обучения, модель,
encoder, пути и веса не меняются.

## Preview изображений

Для ручного просмотра одного или нескольких изображений в секции нужной модели
задайте список, например:

```python
CLEAN_PREVIEW_INDICES = [17, 42]
```

Затем запускайте нужные preview-ячейки: clean, darkness, brightness, blur,
noise, JPEG или fog. Четырёхпанельные изображения строятся в памяти и только
показываются в Colab. PNG и папка `figures/` не создаются.

Если нужны clean preview и все severity 1, 2, 3 для каждого выбранного индекса,
используйте optional-блок `batch preview selected image indices for all
severities`:

```python
BENCHMARK_PREVIEW_INDICES = [17, 42, 108]
BENCHMARK_PREVIEW_SEVERITIES = [1, 2, 3]
```

Для каждого индекса этот блок покажет clean preview и все corruption preview
для всех severity. Результаты остаются только в выводе Colab-ячейки.

Три графика обучения также не сохраняются как PNG. Ячейка сохранённых
результатов каждый раз строит их из `metrics/training_history.csv` и показывает
в Colab. Числовая история продолжает храниться в CSV.

## Экспорт исходников для дипломных иллюстраций

После отбора окончательных сцен откройте блок `экспорт исходников для дипломных
иллюстраций` выбранной модели:

```python
QUALITATIVE_EXPORT_INDICES = [17, 42, 108, 221, 305, 411]
QUALITATIVE_EXPORT_CONDITIONS = [
    'clean',
    'darkness',
    'brightness',
    'gaussian_blur',
    'gaussian_noise',
    'jpeg_compression',
    'fog',
]
QUALITATIVE_EXPORT_SEVERITIES = [1, 2, 3]
```

Это единственный механизм, сохраняющий изображения. Он создаёт:

```text
runs/<RUN_NAME>/predictions/qualitative/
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
```

`input.png` — фактический RGB-вход модели после resize и corruption, но до
ImageNet-нормализации. Маски сохраняются как raw trainId, поэтому внешний проект
может сам применить Cityscapes-палитру и собрать любые сравнения. Повторный
экспорт той же комбинации `image_id/condition/severity` заменяет строку manifest,
не создавая дубликатов.

## Внешняя оценка на ACDC

Для Colab выполните разделы 1–5 и переходите к разделу 16. В ячейке настроек
укажите пути к распакованным данным, четырём `best.pt` и каталогу результатов.
Базовые запуски берутся из Cityscapes, а весь инференс выполняется на открытых
частях `train` и `val` ACDC.

Для ACDC нужны обезличенные RGB-кадры и маски `labelTrainIds`. Парное
сравнение использует RGB-кадры и дневную разметку расширенного релиза
ACDC-Reference. Если оба набора распакованы в одну папку, укажите её в обоих
полях. [Загрузка ACDC](https://acdc.vision.ee.ethz.ch/download) ·
[Разбиение ACDC и дневной разметки](https://people.phys.ethz.ch/~csakarid/ACDC_v2/ACDC_The_Adverse_Conditions_Dataset_with_Correspondences_for_Robust_Semantic_Driving_Scene_Perception-Sakaridis%2BWang%2BLi%2BZurbruegg%2BJadon%2BAbbeloos%2BOlmeda_Reino%2BVan_Gool%2BDai-IEEE_TPAMI_2025.pdf#page=5)

```text
ACDC_ROOT/
  rgb_anon/<fog|night>/<train|val>/<sequence>/*_rgb_anon.png
  gt/<fog|night>/<train|val>/<sequence>/*_gt_labelTrainIds.png
ACDC_REFERENCE_ROOT/
  rgb_anon/<fog|night>/<train_ref|val_ref>/<sequence>/*_rgb_ref_anon.png
  gt/<fog|night>/<train_ref|val_ref>/<sequence>/*_labelTrainIds.png
```

Для дневной разметки также поддерживается отдельный каталог `gt_ref`.
Связь кадров определяется по записанному в именах файлов релиза
идентификатору записи и кадра. Для тумана проверяются 400 train и 100 val,
для ночи 400 train и 106 val. В дневной разметке по 200 пар train на условие,
а в val 50 для тумана и 53 для ночи. Оценка останавливается, если отсутствуют
кадры или маски либо соответствие неоднозначно.

Включите `RUN_ACDC_REAL` для реальных кадров или `RUN_ACDC_PAIRED`
для парного сравнения. Оценочные ячейки показывают таблицы. Каждый запуск
создаёт каталог `real_crop_top120_384x192_*` или `paired_crop_top120_384x192_*`.

У исходного кадра и маски ACDC размером 1920×1080 отрезаются верхние
120 строк. Используется весь диапазон по ширине и строки `120:1080`.
Оставшаяся область 1920×960 уменьшается до 384×192. Для RGB используется
линейная интерполяция, для маски применяется метод ближайшего соседа.
На уменьшенный дневной кадр накладывается туман с α 0.15, 0.30, 0.45
или затемнение с k 0.75, 0.55, 0.35. После этого выполняется нормализация
ImageNet. mIoU измеряется только на области кадра после обрезки верхних
120 строк, с 19 классами Cityscapes и `ignore_index=255`. mIoU группы
считается по общей матрице ошибок. Падение mIoU считается относительно
дневных кадров того же состава пар.

В результате сохраняются `metadata.json` с координатами обрезки, манифест,
`metrics.csv`, `per_class_iou.csv`, матрицы ошибок, `frame_metrics.csv`
и архивы предсказаний `predictions/`. Предсказания trainIds записываются
порциями в `uint8`. В `frame_metrics.csv` сохранены ссылки на исходные кадры
и маски и параметры синтетических искажений.

Для иллюстраций запустите соответствующую ячейку после 16.1 или 16.2.
После перезапуска выполните общую настройку Colab и ячейку настроек ACDC.
Укажите путь в `ACDC_REAL_RESULT_DIR` или `ACDC_PAIRED_RESULT_DIR`.
Ячейка читает исходные кадры и маски из распакованных данных или из ZIP
в `ACDC_ARCHIVES_DIR` и совмещает их с кэшем на CPU. В отдельной папке
`illustrations_*` сохраняются 24 PNG и `selection.csv` с покадровым
mIoU и медианой. Отбор ищет уникальные кадры с наименьшим суммарным
отклонением от максимума, медианы и минимума каждой группы. Для пар
используется mIoU реального кадра.

## Частые причины остановки

- `run.name` уже содержит результаты, но `--resume` не указан;
- для дообучения выбран старый `RUN_NAME` вместо нового пустого run;
- для resume отсутствует `last.pt` или CSV истории;
- corruption evaluation запускается раньше clean evaluation;
- путь Cityscapes не содержит ожидаемые `leftImg8bit` и `gtFine`;
- в Colab не выбран GPU.
