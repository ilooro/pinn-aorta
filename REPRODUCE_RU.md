# Воспроизведение PINN для аорты по трём опорам без шума

На этой ветке можно обучить исходную трёхветвевую модель **Compact20Wall180** и её вариант **joint3_midpoint** с четырьмя внутренними временными узлами струи. Код создаёт промежуточные и итоговые веса на локальном диске. Для проверки одной обученной сети достаточно её нового `model.pt`, кода и координат запроса.

## Данные и окружение

Запускайте команды в PowerShell из корня клона с именем `multipinn`. Исторические манифесты фиксируют это имя и формат путей Windows. Рядом с клоном должны находиться следующие материалы исходного случая.

- `../data/Aorta_ryzhov_01_refined_raw/` содержит геометрию и исходные legacy VTK. Для подготовки обучения нужны снимки 4,10, 4,15 и 4,20 с. Для отдельного оценщика нужны и оставшиеся восемь времён.
- `../data/Aorta_ryzhov_01_refined/` содержит первоначальную проекцию, геометрию PDE, разбиения в `index`, предписанный закон в `inlet/cont_param`, точки граничных поверхностей и сохранённые идентификаторы выборок в `near_wall_c`. В частности, нужны `validation_geometry.npz` и `native_wall_interior_three_frames.npz`, из второго для пространственного разбиения берутся ID. Для оценки по всем выборкам нужен также `validation_fields.npz`.
- Для восстановления точно тех же пространственных ID с нуля нужны начальные координаты прежней выборки `../results/grey/FFNN_Constant_[4.1,4.2]_continuous_inlet_raw/train_error_points_initial.pth` и `../data/Aorta_ryzhov_01_refined/scalers/pts_scaler_train_[4.1, 4.2].pth`. Из этих двух файлов восстанавливаются только пары кадр–узел по координатам. Имеющийся локальный архив идентификаторов `artifacts/efficient_warm/known_train_rows.npz` с зарегистрированным SHA-256 также подходит. Точное старое пространственное разбиение задаётся этими данными эксперимента.
- Из исходных VTK подготовка создаёт недостающие разрешённые XML в `../plots/source_dense_4.10_4.20`. Можно использовать прежнюю локальную серию. В ходе обучения скрытые поля недоступны загрузчикам. При отдельной оценке ключ `--from-raw` позволяет подготовить недостающие XML скрытых кадров.
- Для независимой проверки уровня давления оценщик также использует исходное граничное условие OpenFOAM `../inlet_refine/0/p`. [Перечень материалов случая](reproduction/INPUTS_RU.md)
- В зарегистрированном прогоне использовались Python 3.13.5, PyTorch 2.7.1+cu128, NumPy 2.1.2, SciPy 1.16.0, VTK 9.5.0, PyVista 0.46.3 и GeForce RTX 2060. Остальные версии указаны в [файле окружения](reproduction/environment.txt).

```powershell
$py = 'D:\venv\ao_env\Scripts\python.exe'
$pkg = 'examples.navier_stokes_aorta'
$run = '../results/clean_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
function Run([string]$module) {
    & $py -u -m $module @args
    if ($LASTEXITCODE -ne 0) { throw "Ошибка запуска $module, код $LASTEXITCODE" }
}
Run reproduction.prepare_training_data
Run reproduction.rebuild_stencils --device cuda
```

Первая команда строит координаты контроля Sobol, фиксирует разбиение по геометрии и получает 400 000 базовых и 435 715 дополнительных наблюдений в каждом из трёх кадров. Проверяются SHA-256 двоичных массивов и совпадение пар `(frame_id, point_id)`. Для быстрого переноса уже подготовленных локальных данных в свежий клон вместо первой команды выполните `Run reproduction.prepare_training_data --prepared-artifacts 'D:\projects\edu\pinn\aorta\multipinn\artifacts'`. В режиме `--check-only` скрипт проверяет файлы текущего клона. Вторая команда заново формирует шаблоны пространственных разностей для наклонов и струи по геометрии сетки и сверяет оба хеша. Результаты подготовки пишутся в локальный игнорируемый `artifacts/`.

## Общая пространственная модель и наклоны

Три обучающие опоры соответствуют `frame_id=410,415,420`. Значения скорости заданы в м/с, кинематическое давление — в м²/с² при нуле на обоих выходах. H2 задаёт разметку решётки. На следующем этапе начальные коэффициенты основной ветви оцениваются по расширенному набору на решётке с шагом 0,57 мм. Для наклонов используются пространственные производные восстановленного поля и уравнение импульса.

```powershell
$obs = 'artifacts/neural10/data/three.json'
$extra = 'artifacts/neural10_20261120/extra_observations'
$stencil = 'artifacts/neural10_20261120/jet_verified/collocation.npz'
$layout = 'reproduction/jet_layout.json'
Run "$pkg.neural10_train" --data $obs --output "$run/H2" --hypothesis finer_spatial_078mm --seed 201126 --spacing .00078 --coarse-spacing .0028 --fit-steps 18 --velocity flow --pressure lagged --until 30 --device cuda
Run "$pkg.neural10_regular_fit" --layout "$run/H2/model_000030.pt" --data $obs --extra $extra --out "$run/regular4" --steps 56 --save-at 28 --spacing .00057 --neighbors 64 --u-penalty .002 --p-penalty .003 --ridge .0005 --wall-u-power .12 --wall-p
Run "$pkg.neural10_slopes" "$run/regular4/anchors_0028.pt" "$run/slopes" --device cuda --h .0006 --spacing .0016 --limit 40 --gain .72 --ridge .12 --seed 201145 --sites 24000 --iterations 35
$inputs = @('--cold','--slopes',"$run/slopes/model.pt",'--layout',$layout,'--collocation',$stencil,'--teacher',"$run/no_teacher.pt",'--rank','20','--width','80','--seed','20261123','--device','cuda','--steps','1600','--lr','.004')
$joint = @('--mode','three','--main-rank','20','--slope-rank','10','--width','64','--steps','180','--warm-steps','40','--batch','96','--data-batch','256','--sites','2048','--seed','20261123','--lr','.00002','--physics-weight','.025','--bc-weight','.04','--wall-balanced','--outlet-gate-width','.0005','--device','cuda')
```

## Исходная Compact20Wall180

В исходной архитектуре 22 внутренних временных узла струи, по 11 внутри каждого полупериода длительностью 0,05 с. Декодер струи обучается со случайных весов по невязкам полного поля. Затем основная ветвь и ветвь наклонов проходят по 40 шагов начальной подгонки. На следующих 180 шагах все три ветви обновляются совместно по данным, граничным условиям и физическим невязкам. Для исходного варианта сохранены версии исходного кода обоих тренеров.

```powershell
Run reproduction.original_stage jet "$run/jet_original" @inputs
$originalJet = "$run/jet_original/model.pt"
$jetSHA = (Get-FileHash -LiteralPath $originalJet -Algorithm SHA256).Hash.ToLowerInvariant()
if ($jetSHA -eq '66c234507fa6f3b00fb7ab0730ad096d53aa288a7152adbb85de080346b8fedb') {
    Run reproduction.original_stage joint "$run/compact20" @joint --source $originalJet
} else {
    Write-Host "Пересчитанная инициализация имеет SHA-256 $jetSHA"
    Run "$pkg.neural_pinn.train" "$run/compact20" @joint --source $originalJet --source-sha $jetSHA
}
```

Исходный контрольный SHA-256 конечного файла — `a6038b6a62d9d6dbbd67c131d1ea63b93fa599fe7c6ff0df9d5b24722406f3c0`. При отличиях библиотеки или численной среды контроль качества проводят по ошибкам нового чекпойнта.

## Строгий опыт joint3_midpoint

В этой модели четыре внутренних узла струи. На этапах обучения струи и совместного обновления центральные времена невязки выбираются из трёх известных опор и десяти середин между кадрами. Для двух общих ветвей восстанавливается состояние генератора случайных чисел плотной исходной сети. Для этого скрипт создаёт её архитектуру со случайными параметрами из seed и проверяет хеш состояния. Предварительно обучать плотную сеть для этого опыта не требуется. Источник — размеры собственной геометрии в только что обученном `jet_midpoint`.

```powershell
Run "$pkg.neural_mlp_jet_train" "$run/jet_midpoint" @inputs --points 54000 --subdivisions 3 --time-samples 12 --midpoint-times
Run reproduction.warm_rng "$run/jet_midpoint/model.pt" "$run/warm_cpu_rng.npy"
$jetMid = "$run/jet_midpoint/model.pt"
$midSHA = (Get-FileHash -LiteralPath $jetMid -Algorithm SHA256).Hash.ToLowerInvariant()
Run "$pkg.neural_pinn.train" "$run/joint3_midpoint" @joint --source $jetMid --source-sha $midSHA --midpoint-times --warm-cpu-rng "$run/warm_cpu_rng.npy"
```

Для контролируемой остановки добавьте `--stop-after 2` к первой команде обучения нейронной струи или совместного этапа. Чтобы продолжить, выполните ту же команду с `--resume` вместо `--stop-after 2`, с тем же каталогом, seed, числом шагов и входными файлами. Контрольный SHA-256 исходного строгого чекпойнта — `3e44bcb6cb2b5976ab777764183f756421ef45f79c20a58caf07286dd241e146`.

## Автономный инференс и отдельная оценка

```powershell
$model = "$run/joint3_midpoint"  # исходная модель находится в "$run/compact20"
Run "$pkg.neural10_infer" --checkpoint "$model/model.pt" --loader "${pkg}.neural_pinn.field:load_model" --verify-autonomy --point .00203528 .00166108 -.0751883 4.1193 --device cpu --out "$model/probe.npy"
Run "$pkg.neural10_eval" --candidate-only --from-raw --checkpoint "$model/model.pt" --config "$model/config.json" --loader "${pkg}.neural_pinn.eval_geometry:load_model" --name Clean --out "$model/score" --device cuda --batch-size 2048
```

Вход для множества координат можно передать как `--input points.npy` формы `N × 4` вместо `--point`. Только отдельный процесс оценки читает скрытые поля после фиксации чекпойнта. Проверяются восемь времён 4,11–4,14 и 4,16–4,19 с. Основная выборка содержит 23 410 фиксированных контрольных точек просвета. Для каждого кадра оцениваются две относительные нормы — по трём компонентам скорости вместе и по скалярному давлению. Строгий критерий требует, чтобы **обе** были меньше 10% в каждом из восьми кадров. Разбиение по стенке и ошибки в известные времена присутствуют в `per_frame.csv`. Для повторного расчёта модели C оценщику требуется локальный исторический чекпойнт C, доступен режим `--rerun-c`. Все восемь скрытых времён ранее влияли на разработку модели. [Результаты чистого сравнения](examples/navier_stokes_aorta/jet_time_ablation/RESULTS_RU.md)

Локальные входные данные перечислены в [описании набора данных](reproduction/INPUTS_RU.md), версии зависимостей — в [environment.txt](reproduction/environment.txt). Исходная ревизия локального эксперимента: `1ac95aa6ba21bc8d2ea394dc6fb765380eb721c9`.
