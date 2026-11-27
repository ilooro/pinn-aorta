# Воспроизведение PINN для потока в аорте, 4,10–4,20 с

Команды рассчитаны на PowerShell и локальные исходные данные в `D:\projects\edu\pinn\aorta`. Готовые результаты серии находятся в `multipinn/artifacts/aorta_20261119`. Для повторного обучения используйте новый каталог. Все команды ниже выполняются в одной сессии.

```powershell
Set-Location 'D:\projects\edu\pinn\aorta\multipinn'
$py = 'D:\venv\ao_env\Scripts\python.exe'
$module = 'examples.navier_stokes_aorta'
$run = 'artifacts/aorta_repeat'
$data = "$run/data"
$dense = "$run/dense"
$original = 'artifacts/aorta_20261119'
```

## Подготовка и проверка разбиения

Сначала фиксируются координаты на геометрии 4,10 с. Подготовка расширенного резерва исключает вершины нативных ячеек, по которым вычислены значения на контрольных координатах. Время для вычисления физических невязок задаёт отдельный генератор во время обучения. Поля в этих точках вычисляет модель.

```powershell
& $py -m "$module.three_frame_prepare" --output $data --mode geometry
& $py -m "$module.interval_stencil_prepare" --data $data
foreach ($mode in 'two','three','midpoint') {
    & $py -m "$module.three_frame_prepare" --output $data --mode $mode
    if ($LASTEXITCODE) { throw "Ошибка подготовки $mode" }
}
& $py -m "$module.dense_native_prepare" --prepared $data --output $dense
& $py -m "$module.three_frame_audit" --data $data --output "$run/source_audit.json"
& $py -m "$module.interval_support_audit" --data $data --dense $dense --output "$run/support_masks.npz"
```

Для воспроизведения исходного разбиения нужны существующие файлы `artifacts/efficient_warm/known_train_rows.npz` и `artifacts/efficient_geometry/sobol.npz`. Связи нативных VTU с исходным CFD задокументированы в соседнем каталоге `../plots/source_dense_4.10_4.20`. Потребуются также исходные проекции, геометрия и веса C из родительской папки.

`data/split.json` фиксирует единицы времени, файлы, число точек и хеши. В архивах каждого кадра хранятся `frame_id`, `point_id`, координаты и значения в физических единицах. Файлы для диагностики 4,15 с лежат отдельно в `data/midpoint`. Двухкадровый запуск открывает только файлы подгонки при 4,10 и 4,20 с. Плотный резерв фиксирует свой набор ID в `dense/spatial_ids.npz`. Загрузчик открывает отдельный файл для каждого разрешённого времени.

## Выбранное обучение и возобновление

Следующий блок воспроизводит конфигурацию зафиксированного чекпойнта. Он заново создаёт пространственные поля, начальные параметры коррекции и состояние Adam. Число шагов первого этапа равно 120. Второй запуск продолжает из сохранённого состояния до выбранного шага.

```powershell
$fixed = Get-Content "$original/selected/selection.json" -Raw | ConvertFrom-Json
$cfg = Get-Content "$original/selected/config.json" -Raw | ConvertFrom-Json
$out = "$run/runs/v2_repeated"
$trainArgs = @('--data',$data,'--frames','three','--variant',$cfg.variant,
               '--pressure',$cfg.pressure,'--steps',[string]$cfg.planned_steps,
               '--seed',[string]$cfg.seed,'--device','cuda','--output',$out)
if ($cfg.dense_directory) { $trainArgs += @('--dense',$dense) }
if ($cfg.anchor_preserving) { $trainArgs += '--anchor-preserving' }
if ($cfg.smooth_force) { $trainArgs += '--smooth-force' }
if (!$cfg.bridge) { $trainArgs += '--no-bridge' }
& $py -m "$module.interval_training" @trainArgs --until 120
if ($LASTEXITCODE) { throw 'Ошибка короткого прогона' }
if ($fixed.steps -gt 120) {
    & $py -m "$module.interval_training" @trainArgs --resume --until $fixed.steps
}
```

Для восстановления после перерыва в том же каталоге используйте те же `$trainArgs`, ключ `--resume` и очередной абсолютный `--until` в пределах `planned_steps`. Каждые 120 обновлений сохраняются веса коррекции, состояние Adam и журнал. Генератор выборки определяется парой из seed и абсолютного шага. Файлы `model_NNNNNN.pt` и `fit_NNNNNN.json` сохраняются в конце каждого вызова команды. В `reserves.npz` лежат индексы пространственных точек и шаги разностного шаблона. Архивы `batches_*.npz` связывают каждое обновление с индексами резервов, кадрами меток и фактическими временами PDE и граничных условий.

## Диагностика и фиксация

Следующий пример вычисляет балл модели повторного прогона только на разрешённых данных и фиксирует её для оценки. Такой повтор воспроизводит документированный выбранный вариант. В исходной серии команда отбора получала одновременно все допустимые варианты соответствующего этапа.

```powershell
$n = [int]$fixed.steps
$model = "$out/model_$('{0:D6}' -f $n).pt"
& $py -m "$module.interval_select" --device cpu --data $data --output "$run/development" --model "repeat_$n" $model
& $py -m "$module.interval_freeze" --rankings "$run/development/ranking.csv" --output "$run/selected"
& $py -m "$module.interval_journal_audit" --data $data --runs "$run/runs" --output "$run/journals.json"
```

Для отдельной проверки с двумя кадрами запустите `interval_training` с `--frames two` и собственным каталогом. `interval_select --midpoint` сравнивает полученный чекпойнт с независимым пакетом `midpoint`. Для серии проверены варианты `--pressure direct` и `--pressure prescribed`, а также `--bridge` и `--no-bridge`. В варианте `bulk` на один шаг приходятся 120 объёмных точек и 8 пристеночных. В варианте `wall` используются 64 точки из каждого резерва.

## Итоговая оценка и инференс

Оценщик проверяет SHA-256 модели до чтения полей и ожидает новый или пустой выходной каталог. Для готовой модели используйте опубликованный протокол фиксации. На тех же точках он заново вычислит предсказания C и выбранного кандидата. Для оценки повторно обученной модели замените путь на `"$run/selected/selection.json"`.

```powershell
& $py -m "$module.anchor_evaluate" --freeze "$original/selected/selection.json" --output "$run/final" --device cuda --batch-size 8192 --support-masks "$original/support_masks.npz"
& $py -m "$module.anchor_results" "$run/final"
$loader = $fixed.loader
& $py -m "$module.efficient_physics" --device cpu --output "$run/physics" --model $fixed.name $loader $fixed.checkpoint
```

Чекпойнт содержит пространственное представление опорных полей и обученную нейросетевую коррекцию. Вход — тензор `[x,y,z,t]` в метрах и секундах. Выход — три компоненты скорости в м/с и кинематическое давление в м²/с². Для производных решения используйте разностную схему в физических координатах, как в обучении и проверке. Пространственный поиск соседей и оценка расстояния до стенки выполняются на CPU.

```python
import json
from pathlib import Path
import torch
from examples.navier_stokes_aorta.interval_training import load_model

spec = json.loads(Path("artifacts/aorta_20261119/selected/selection.json").read_text())
model = load_model(spec["checkpoint"], device="cpu")
# xyzt задаёт внутренние точки и времена из [4.10, 4.20].
with torch.inference_mode():
    uvwp = model(xyzt)
```
