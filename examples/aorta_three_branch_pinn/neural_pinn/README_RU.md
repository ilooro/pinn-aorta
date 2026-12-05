# Воспроизведение нейросетевого поля аорты

Все команды рассчитаны на PowerShell и запускаются из репозитория `multipinn`. Выбранный чекпойнт, его точная конфигурация и таблицы сравнения с C находятся в [пакете результата](../../../artifacts/neural_field_20261123/). Описание эксперимента и ограничений дано в [отчёте](RESULTS_RU.md).

## Окружение

```powershell
Set-Location 'D:\projects\edu\pinn\aorta\multipinn'
$py = 'D:\venv\ao_env\Scripts\python.exe'
$pkg = 'examples.aorta_three_branch_pinn'
$net = "$pkg.neural_pinn"
$loader = "${net}.field:load_model"
$saved = 'artifacts/neural_field_20261123'
$work = Join-Path '../results' ('neural_field_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
function Run([string] $module) {
    & $py -u -m $module @args
    if ($LASTEXITCODE -ne 0) { throw "Ошибка запуска $module, код $LASTEXITCODE" }
}
git branch --show-current
& $py -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
Get-FileHash "$saved/model.pt" -Algorithm SHA256
```

В этой работе применялась GeForce RTX 2060 с 6 ГиБ. Чекпойнт хранится через Git LFS. Хеши весов и конфигурации записаны в `freeze.json`. Для обучения нужны локальные материалы проекта, включая исходную геометрию и сохранённый начальный чекпойнт. Для автономного инференса достаточно кода, Python с зависимостями, выбранного чекпойнта и координат.

## Подготовка данных

```powershell
Run "$net.data" --mode three --out "$work/data"
Run "$net.data" --mode two --out "$work/data"
Run "$net.boundaries" --mode three --out "$work/data"
Run "$net.provenance" --out "$work/data/verified_lineage.json"
Run "examples.navier_stokes_aorta.neural10_raw_source_audit" --out "$work/data/raw_source.json"
```

Первые команды собирают и сверяют манифесты готовых локальных архивов. Последняя повторно читает исходные `inner/*.vtk` в трёх разрешённых кадрах и сверяет координаты, скорость и давление каждой пары по исходному идентификатору вершины. Полная процедура получения архивов из исходных файлов описана в [руководстве по геометрии и исходным данным](../../navier_stokes_aorta/AUTONOMOUS_PINN_RUN_RU.md). Инициализация области струи, её холодный старт и 1600 физических шагов воспроизводятся по [руководству предыдущего этапа](../../navier_stokes_aorta/NEURAL_MLP_RUN_RU.md). Все рабочие каталоги нового опыта располагаются вне каталогов CFD.

## Обучение и возобновление

Для точного повтора используются сохранённые исходники тренера и гиперпараметры — ранг 20, 180 физических шагов, seed 20261123. Первый процесс останавливается после двух совместных шагов и сохраняет Adam. Второй возобновляет прогон. Для непрерывного обучения уберите `--stop-after 2` и выполните только первую команду.

```powershell
Run "$net.replay" $saved "$work/train" --stop-after 2
Run "$net.replay" $saved "$work/train" --resume
```

При завершении `reproducibility.json` сравнивает все тензоры с опубликованным чекпойнтом. Проверенный повтор с остановкой после 90-го шага дал побитовое совпадение всех 45 тензоров и SHA-256 файла. Для нового эксперимента с теми же параметрами текущей версии тренера используйте свободный каталог.

```powershell
Run "$net.train" "$work/variant" --main-rank 20 --slope-rank 10 --warm-steps 40 --steps 180 --wall-balanced --outlet-gate-width 0.0005 --seed 20261123 --device cuda
```

На каждом физическом шаге используются разрешённые наблюдения, предписанные границы и четыре невязки по полному выходу сети. В каждом батче присутствуют все 11 точных времён и независимо выбранные непрерывные времена. Начальная геометрическая выборка и длины пространственных шаблонов сохраняются в `collocation.npz`. Журнал сэмплирования воспроизводится по seed и номеру шага. Начальный чекпойнт `artifacts/neural_mlp_20261123/jet_cold/model.pt` идентифицируется по SHA-256, а допуск обучающих архивов задан в `data.py`.

## Автономный инференс

```powershell
Run "$pkg.neural10_infer" --checkpoint "$saved/model.pt" --loader $loader --verify-autonomy --device cpu --point -0.00470205 0.00426042 -0.00501584 4.1193 --out "$work/uvwp.npy"
```

Вместо `--point` можно передать `--input points.npy`, где в каждой строке заданы `x, y, z` в метрах и `t` в секундах. Выходные столбцы — `u, v, w` в м/с и кинематическое давление в м²/с². Ключ `--verify-autonomy` включает запрет чтения сторонних численных файлов, сетевых подключений и запуска внешних процессов. Проверку на нескольких временах характеризует `autonomy.json` в пакете результата.

## Оценка и физические проверки

```powershell
Run "$pkg.neural10_eval" --checkpoint "$saved/model.pt" --config "$saved/config.json" --loader $loader --name PINN --rerun-c --cache "$work/eval_cache" --out "$work/score" --device cuda
Run "examples.navier_stokes_aorta.neural10_eval_report" "$work/score" "$work/score/METRICS_RU.md" --figure "$work/score/errors.png"
Run "$net.verify_network" --checkpoint "$saved/model.pt" --stencil "$saved/collocation.npz" --out "$work/network_audit.json"
Run "$net.boundary_prediction" "$saved/model.pt" "$work/boundary_verification.json" --device cpu
Run "$net.collocation_audit" "$work/train" "$work/sampling_verification.json"
```

Оценщик фиксирует хеши чекпойнта и конфигурации до чтения полей оценки, проверяет контрольные выборки и отдаёт `per_frame.csv`, `summary.csv` и `decision.json`. В CSV есть все 11 времён, объём исходной сетки, проекция, объединённая пристеночная выборка и пять слоёв. Нормы считаются по физическим полям в float64. В основной выборке 23 410 точек. При изменении экспериментальной модели оценщик запускают заново с новым путём `--out`.

## Диагностика без центрального кадра

В этой цепочке поля, нормировки и начальные веса происходят только из 4,10 и 4,20 с. Двухкадровая инициализация имеет собственные журналы чтения в каталогах `matched_two_regular`, `matched_two_slopes` и `matched_two_jet`. Из последнего используются только схема области и геометрия коллокации. Локальные веса стартуют со случайных значений. В старом тренере поле `training_fields` содержит постоянную подпись «three-anchor». Фактические времена 410 и 420 подтверждают `model.frames`, отдельные журналы чтения и [проверка происхождения](../../../artifacts/neural_field_20261123/two_frame/provenance.json). Число шагов для локальной начальной ветви в этой диагностике меньше, чем в полном трёхкадровом опыте.

```powershell
$hist = 'artifacts/neural10_20261120'
Run "$pkg.neural_mlp_jet_train" "$work/two_init" --slopes "$hist/matched_two_slopes/model.pt" --layout "$hist/matched_two_jet/config.json" --collocation "$hist/matched_two_jet/collocation.npz" --cold --points 4096 --steps 96 --seed 20261123 --device cuda
$twoSha = (Get-FileHash "$work/two_init/model.pt" -Algorithm SHA256).Hash.ToLowerInvariant()
Run "$net.train" "$work/two_full" --mode two --source "$work/two_init/model.pt" --source-sha $twoSha --main-rank 12 --slope-rank 6 --warm-steps 40 --steps 18 --device cuda
Run "$pkg.neural10_eval" --checkpoint "$work/two_full/model.pt" --config "$work/two_full/config.json" --loader $loader --frames 415 --name TwoFrame --cache "$work/eval_cache" --out "$work/two_score" --device cpu
```

Запуск оценки открывает CFD кадра 415 после заморозки двухкадрового чекпойнта. Для этой диагностики 4,15 с — исключённый кадр, хотя основной трёхкадровый протокол присваивает ему метку `known` в общем формате CSV.
