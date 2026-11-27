# Как воспроизвести нейросетевой расчёт потока в аорте

Основной эксперимент `jet_cold` обучает локальную поправку струи с начальных случайных весов. Опорные поля и глобальная поправка уже подготовлены по кадрам 4,10, 4,15 и 4,20 с. Для прогноза сохранённой моделью достаточно выполнить разделы «Среда» и «Прогноз». Для повторения обучения понадобятся ещё фон и геометрия коллокации.

## Среда

Откройте PowerShell в корне репозитория `multipinn` на ветке `experiment/aorta-hidden-layer-pinn-20261123`. Локальная конфигурация испытаний — Python 3.13.5, PyTorch 2.7.1, CUDA 12.8 и RTX 2060. Пути ниже отсчитываются от корня репозитория. Для другого компьютера измените путь к интерпретатору. В новой копии репозитория с Git LFS сначала выполните `git lfs pull`.

```powershell
$py = 'D:\venv\ao_env\Scripts\python.exe'
$pkg = 'examples.navier_stokes_aorta'
$src = 'examples/navier_stokes_aorta'
$old = 'artifacts/neural10_20261120'
$saved = 'artifacts/neural_mlp_20261123'
$work = 'artifacts/mlp_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
$jet = "$old/jet_verified"
$slopes = "$old/slopes_verified/model.pt"
$on = "$pkg.neural_mlp_jet:load_model"
$off = "$pkg.neural_mlp_jet:load_without_network"
$candidate = "$saved/jet_cold"
function RunMod([string]$module) {
    & $py -m "$pkg.$module" @args
    if ($LASTEXITCODE -ne 0) { throw "Ошибка в $module, код $LASTEXITCODE" }
}
```

## Прогноз

Вход одной строки — `x, y, z` в метрах и `t` в секундах в диапазоне 4,10–4,20. Выход — `u, v, w` в м/с и кинематическое давление `p` в м²/с². В примере выбрана внутренняя точка аорты. Для массива запросов передайте `--input xyzt.npy` формы `N × 4` вместо `--point`. Отдельный процесс с `--verify-autonomy` регистрирует доступ к чекпойнту и результату, блокирует чтение внешних полей и выводит SHA-256 прогноза.

```powershell
RunMod neural10_infer --checkpoint "$candidate/model.pt" --loader $on --point -0.004664219 0.000181398 -0.093978919 4.125 --out "$work/uvwp.npy" --device cpu --verify-autonomy
& $py -c "import numpy as np,sys; print(np.load(sys.argv[1]))" "$work/uvwp.npy"
```

## Три опорных кадра и геометрия

В готовом комплекте `$slopes` содержит фон, `$jet/config.json` — описание пространственной сетки и `$jet/collocation.npz` — 54 000 геометрических шаблонов и индексы 16 059 узлов поправки. Холодный тренер читает эти три файла. Проверить их по конфигурации сохранённого запуска можно до обучения.

```powershell
$cfg = Get-Content "$candidate/config.json" -Raw | ConvertFrom-Json
foreach ($entry in @(@($slopes,$cfg.slopes_sha256), @("$jet/config.json",$cfg.layout_sha256), @("$jet/collocation.npz",$cfg.collocation_sha256))) {
    if ((Get-FileHash -LiteralPath $entry[0]).Hash -ne $entry[1]) { throw "Изменён вход $($entry[0])" }
}
RunMod neural10_data --frames three --out "$work/data"
```

Если входные артефакты требуется пересчитать, используйте разделы «Исходные VTK, время и геометрия», «Обучающие пары» и «От H2 до итогового чекпойнта» прежнего руководства. Последовательность — подготовка трёх кадров и `extra`, разметка `H2`, оценка `regular4/anchors_0028.pt`, расчёт `slopes_verified` и запуск `neural10_slabs` для `jet_verified`. Задайте `$slopes` и `$jet` из каталога своего повтора. Исходные VTK, проекция, закон входа и зарезервированные тестовые точки описаны там же. [Подготовка трёх опор, фона и коллокации](AUTONOMOUS_PINN_RUN_RU.md)

## Холодный старт и возобновление

Вход сети в каждом узле состоит из трёх координат и 20 обучаемых чисел. Два скрытых слоя имеют ширину 80 и активацию SiLU. Обучение использует невязки импульса и неразрывности вместе с регуляризацией величины поправки. По указанному пути учителя файл отсутствует. Значение `teacher_sha256` после запуска — `null`.

```powershell
$inputs = @('--cold','--slopes',$slopes,'--layout',"$jet/config.json",'--collocation',"$jet/collocation.npz",'--teacher',"$work/no_teacher.pt",'--rank','20','--width','80','--seed','20261123')
$smoke = @('--device','cpu','--points','128','--steps','3','--lr','.0003')
RunMod neural_mlp_jet_train "$work/short_full" @inputs @smoke
RunMod neural_mlp_jet_train "$work/short_resume" @inputs @smoke --stop-after 1
RunMod neural_mlp_jet_train "$work/short_resume" @inputs @smoke --resume
if ((Get-FileHash "$work/short_full/model.pt").Hash -ne (Get-FileHash "$work/short_resume/model.pt").Hash) {
    throw 'Непрерывный и возобновлённый короткие расчёты дали разные файлы'
}
```

Эта проверка дала побитовое совпадение конечных файлов. Боевой расчёт использует все шаблоны и 1600 шагов Adam. Для продолжения прерванного расчёта повторите ту же команду с `--resume` и тем же выходным каталогом. `resume.pt` содержит состояние оптимизатора, расписания и генератора случайных чисел. [Проверка возобновления](../../artifacts/neural_mlp_20261123/jet_cold/resume_equivalence.json)

```powershell
RunMod neural_mlp_jet_train "$work/cold" @inputs --device cuda --steps 1600 --lr .004 --save-every 50
$candidate = "$work/cold"
```

## Физическая проверка, оценка и графики

Для сохранённого запуска оставьте `$candidate = "$saved/jet_cold"`. Первая команда проверяет нелинейность декодера, производные обеих невязок по каждой скрытой матрице и изменение весов относительно начального состояния. Для неё нужны только чекпойнт, начальные веса декодера и геометрия.

```powershell
RunMod neural_mlp_verify --checkpoint "$candidate/model.pt" --stencil "$jet/collocation.npz" --pre-physics-state "$candidate/before_physics.pt" --out "$work/verify_physics.json"
$score = @('--checkpoint',"$candidate/model.pt",'--config',"$candidate/config.json",'--device','cuda','--batch-size','2048','--dependency',"$src/neural10_model.py",'--dependency',"$src/neural10_time.py",'--dependency',"$src/neural10_slabs.py",'--dependency',"$src/neural_mlp_jet_decoder.py")
RunMod neural10_eval @score --loader $on --name NeuralJetCold --out "$work/on"
RunMod neural10_eval @score --loader $off --name NeuralJetOff --out "$work/off"
RunMod neural10_eval_report "$work/on" "$work/on/report_ru.md" --figure "$work/on/errors.png"
RunMod neural_mlp_compare --on "$work/on" --on-name NeuralJetCold --off "$work/off" --off-name NeuralJetOff --prior "$old/final_verified" --prior-name JetPINN --out "$work/paired"
```

Оценщик фиксирует входы в `freeze.json` до чтения эталонов. Основной контроль — 23 410 точек объёма. Дополнительно рассчитываются ошибки на 100 000 точек проекции и 2560 точках пяти пристеночных слоёв. По умолчанию используются сохранённые ошибки модели C с проверкой SHA; добавьте `--rerun-c` к первой команде оценки, чтобы пересчитать их. Итоги по каждому из восьми промежуточных кадров записаны в `decision.json`, все значения и нормы — в `per_frame.csv`. Графики `errors.png` и `paired/comparison.png` включают все 11 моментов времени, в том числе три опорных. Скрытые кадры в прежней серии уже участвовали в отборе вариантов. [Фиксированный протокол оценки](neural10_protocol.json)

## Отдельные эксперименты

**Тёплый старт `jet_primary`.** При инициализации используются предсказания прежней сплайновой поправки. Исторический тренер отличается от текущей версии. Команда выбирает три сохранённых исходных файла `jet_primary` через путь пакета Python. Остальные импорты разрешаются из рабочего репозитория.

```powershell
$warmArchive = "$saved/jet_primary"
$warmCfg = Get-Content "$warmArchive/config.json" -Raw | ConvertFrom-Json
if ((Get-FileHash "$warmArchive/neural_mlp_jet_train.py").Hash -ne $warmCfg.source_sha256) { throw 'Изменён архивный тренер' }
$warmEntry = "import sys,runpy; from pathlib import Path; import examples.navier_stokes_aorta as p; p.__path__=[str(Path(sys.argv.pop(1)).resolve()),*p.__path__]; runpy.run_module(p.__name__+'.neural_mlp_jet_train',run_name='__main__',alter_sys=True)"
& $py -c $warmEntry $warmArchive "$work/warm" --slopes $slopes --teacher "$jet/model.pt" --collocation "$jet/collocation.npz" --rank 20 --width 80 --seed 20261123 --device cuda --warm-steps 300 --steps 200 --lr .0003
if ($LASTEXITCODE -ne 0) { throw 'Ошибка архивного тренера' }
RunMod neural_mlp_verify_before --checkpoint "$work/warm/model.pt" --pre-physics-state "$work/warm/before_physics.pt" --out "$work/warm/before_full.pt"
RunMod neural10_eval --checkpoint "$work/warm/before_full.pt" --config "$work/warm/config.json" --loader $on --name WarmBeforePhysics --out "$work/warm_before_score" --primary-only --device cpu
```

**Временная сеть `clock1`.** Этот вариант учит временные веса пространственных мод прежней модели. Тренер работает на CPU. Загрузчик `load_linear` отключает нейронную часть часов, оставляя линейную интерполяцию.

```powershell
RunMod neural_mlp_clock_train --out "$work/clock" --start "$jet/model.pt" --global-sites "$old/slopes_verified/collocation.npz" --local-sites "$jet/collocation.npz" --seed 231123 --width 96 --frequencies 12 --warm-steps 2200 --steps 350 --sites 900 --batch 128 --lr .000004 --trust 7000
RunMod neural10_eval --checkpoint "$work/clock/model.pt" --config "$work/clock/config.json" --loader "$pkg.neural_mlp_clock_flow:load_model" --name NeuralClock --out "$work/clock_score" --device cpu --batch-size 1024 --dependency "$src/neural_mlp_clock.py" --dependency "$src/neural10_model.py" --dependency "$src/neural10_slabs.py" --dependency "$src/neural10_time.py"
```
