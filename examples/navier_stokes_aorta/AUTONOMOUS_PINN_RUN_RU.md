# Воспроизведение автономной PINN для аорты, 4,10–4,20 с

Готовая модель находится в `artifacts/neural10_20261120/jet_verified/model.pt` внутри репозитория `multipinn`. Её SHA-256 — `5e3a2a22977160376ba2a68d8705986795dba32ab5b7bc6e5da335921bb19223`. Для вычисления поля нужны этот файл, код загрузчика и координаты. Раздел «Автономный инференс» можно выполнить сразу после настройки PowerShell.

## Среда

В локальной ветке двоичные чекпойнты и архивы наблюдений хранятся через Git LFS. Условия основного запуска — Windows 11, Python 3.13.5, PyTorch 2.7.1 с CUDA 12.8 и GeForce RTX 2060 с 6 ГиБ памяти. [Версии библиотек](../../artifacts/neural10_20261120/environment.json)

Команды рассчитаны на одну сессию PowerShell на компьютере эксперимента. Ветка — `experiment/aorta-autonomous-pinn-20261120`. Переменная `$recorded` указывает на исходный эксперимент, а `$run` создаётся заново для каждого повтора. Все пути к артефактам в тексте ниже отсчитываются от корня `multipinn`.

```powershell
Set-Location 'D:\projects\edu\pinn\aorta\multipinn'
$repo = (Get-Location).Path
$py = 'D:\venv\ao_env\Scripts\python.exe'
$pkg = 'examples.navier_stokes_aorta'
$src = 'examples/navier_stokes_aorta'
$recorded = 'artifacts/neural10_20261120'
$run = 'artifacts/neural10_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Path $run -ErrorAction Stop | Out-Null
function RunMod([string]$name) {
    & $py -m "$pkg.$name" @args
    if ($LASTEXITCODE -ne 0) { throw "Ошибка модуля $name, код $LASTEXITCODE" }
}
git branch --show-current
& $py -c "import sys,torch,numpy,scipy,pyvista,vtk; print(sys.executable,torch.__version__,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
$loader = "${pkg}.neural10_slabs:load_model"
$published = "$recorded/jet_verified/model.pt"
$publishedConfig = "$recorded/jet_verified/config.json"
if ((Get-FileHash -LiteralPath $published).Hash -ne '5e3a2a22977160376ba2a68d8705986795dba32ab5b7bc6e5da335921bb19223') {
    throw 'Контрольная сумма итогового чекпойнта изменилась'
}
```

## Исходные VTK, время и геометрия

В `../data/Aorta_ryzhov_01_refined_raw/inner` находятся исходные файлы OpenFOAM в формате legacy VTK. Для трёх разрешённых времён это `Aorta_ryzhov_01_4.1.vtk`, `Aorta_ryzhov_01_4.15.vtk` и `Aorta_ryzhov_01_4.2.vtk`. В соседних папках хранятся поверхности стенки, входа и двух выходов. Проекция в `../data/Aorta_ryzhov_01_refined` содержит фиксированные точки, их разбиения и заданный профиль входа.

На этой машине уже подготовлена XML-серия `../plots/source_dense_4.10_4.20`. Файл `inner.pvd` связывает физические времена с `inner/source_4.10.vtu` … `inner/source_4.20.vtu`. Поверхности лежат в одноимённых папках в формате VTP. Экспорт описан в `../plots/source_dense_4.10_4.20/README.txt`, конвертер — `../analysis/source_dense_export_20261106/export_dense.py`. Запуск старого экспортера для обучения из готовой серии не требуется. Геометрические чтения отключают массивы полей. Для меток используются исходные `PointData/U` и `PointData/p` трёх разрешённых времён. Дописанные старым экспортером предсказания и невязки не участвуют в подготовке.

```powershell
$series = '../plots/source_dense_4.10_4.20'
$pvd = [xml](Get-Content -Raw -LiteralPath "$series/inner.pvd")
foreach ($frame in $pvd.VTKFile.Collection.DataSet) {
    $target = Join-Path $series $frame.file
    if (!(Test-Path -LiteralPath $target -PathType Leaf)) { throw "Отсутствует $target" }
    "$($frame.timestep)  $($frame.file)"
}
RunMod neural10_data --frames three --out "$run/data"
```

Последняя команда сверяет все 11 времён по метаданным PVD, проверяет контрольные суммы геометрии, граничной таблицы, трёх полевых архивов и соответствие пар `(frame_id, point_id)`. Идентификатор равен времени в секундах, умноженному на 100. Кадры 410, 415 и 420 разрешены для обучения. Кадры 411–414 и 416–419 оценивает отдельный процесс.

В готовом комплекте базовых входов `artifacts/aorta_20261119/data` содержит `geometry.npz`, `spatial_ids.npz`, `split.json`, `stencil_mask.npz` и его манифест. В `artifacts/aorta_20261119/dense` лежат 400 000 нативных ID, манифест и три файла `native_*.npz`. Загрузчик закрепляет именно эти пути. Следующий блок воспроизводит базовые архивы с исходной геометрии в отдельной папке.

```powershell
RunMod three_frame_prepare --mode geometry --output "$run/base_geometry"
RunMod interval_stencil_prepare --data "$run/base_geometry"
RunMod dense_native_prepare --prepared "$run/base_geometry" --output "$run/base_dense"
```

Эти три команды создают контрольную копию базового пакета и не нужны при каждом повторе обучения. Им также требуются сохранённые `artifacts/efficient_warm/known_train_rows.npz`, `artifacts/efficient_geometry/sobol.npz`, индексы проекции и пристеночные резервы из `../data/Aorta_ryzhov_01_refined`. Исходная процедура и состав резервов описаны в [THREE_FRAME_DATA_RU.md](THREE_FRAME_DATA_RU.md).

## Обучающие пары

Дополнительные точки отбираются из той же нативной сетки. Отбор исключает исходные 400 000 ID, контрольные вершины и опорные вершины ячеек, используемые для интерполяции на контрольных координатах. Для всех трёх кадров сохраняются явные `frame_id` и `point_id`. Всего получается 835 715 пар на кадр, из них 435 715 дополнительных.

```powershell
RunMod neural10_extra --out "$run/extra" --seed 201127 --candidates 1100000 --per-layer 32000 --bulk 280000
RunMod neural10_raw_source_audit --out "$run/raw_source_audit_recorded.json"
```

Первая команда подготавливает дополнительный пакет для нового прогона. Вторая проверяет **опубликованные** базовый и дополнительный пакеты по исходным legacy VTK. Параметр `--out` указывает место записи результата. В опубликованном аудите координаты, три компоненты скорости и давление совпали побитово для всех 2 507 145 пар. Следующая проверка сверяет файлы своего дополнительного пакета с эталонными хэшами.

```powershell
$originalExtra = Get-Content "$recorded/extra_observations/manifest.json" -Raw | ConvertFrom-Json
foreach ($file in $originalExtra.files.PSObject.Properties) {
    $hash = (Get-FileHash -LiteralPath (Join-Path "$run/extra" $file.Name)).Hash
    if ($hash -ne $file.Value) { throw "Отличается пакет наблюдений $($file.Name)" }
}
```

## От H2 до итогового чекпойнта

**H2.** На первом этапе фитируется пространственная сеть с шагом 0,78 мм по 400 000 точкам, затем выполняются 30 обновлений на наблюдениях, невязках Навье–Стокса, неразрывности и граничных условиях. Для последующего этапа H2 передаёт разметку сетки, стенку и таблицу заданной скорости входа. Пространственные веса затем заново оцениваются по расширенному набору.

```powershell
RunMod neural10_train --data "$run/data/three.json" --output "$run/H2" --hypothesis finer_spatial_078mm --device cuda --seed 201126 --spacing .00078 --coarse-spacing .0028 --fit-steps 18 --velocity flow --pressure lagged --lr .0002 --bubble-lr .003 --physics .04 --div-weight .3 --bc-weight 1 --observation-weight 1 --batch 192 --layer-fraction .25 --layer-physics .25 --observations 512 --boundary 64 --obs-sites 16384 --bulk-sites 4096 --layer-sites 1536 --until 30
```

**regular4.** На сетке 0,57 мм локальное квадратичное приближение и пространственная регуляризация задают начальные коэффициенты кубических B-сплайнов. Решение уточняется предобусловленными сопряжёнными градиентами на всех разрешённых парах. В области стенки скорость умножается на `tanh(d / 0.00045)`, где `d` — расстояние в метрах. Сохраните промежуточную 28-ю итерацию. Именно она стала основой итоговой PINN.

```powershell
RunMod neural10_regular_fit --layout "$run/H2/model_000030.pt" --data "$run/data/three.json" --extra "$run/extra" --out "$run/regular4" --steps 56 --save-at 28 --spacing .00057 --neighbors 64 --u-penalty .002 --p-penalty .003 --ridge .0005 --wall-u-power .12 --wall-p
```

**slopes_verified.** Пространственные производные опорной сети задают начальные наклоны скорости по уравнению импульса. Проверка семиточечных шаблонов использует только ячейки геометрии 4,10 с. Для левой границы окна берётся правая производная по времени, для последующих опор — левая. Временные признаки давления вычисляются по заданной входной волне. По опубликованному `stencil_audit.json` подходящие шаблоны получены для 56 766 из 56 768 центров.

```powershell
RunMod neural10_slopes "$run/regular4/anchors_0028.pt" "$run/slopes_verified" --device cuda --h .0006 --spacing .0016 --limit 40 --gain .72 --ridge .12 --seed 201145 --sites 24000 --iterations 35
```

**jet_verified.** На каждом интервале между соседними наблюдениями 12 временных подынтервалов. Параметры пространственных B-сплайнов для внутренних временных узлов обновляются через невязки, вычисленные по **полному предсказанному полю**. Дополнительная ветвь действует в расширении аорты между `z = −0,100` и `−0,047` м с плавным спадом к краям. На обоих концах каждого интервала её вклад равен нулю. В опубликованном прогоне сохранены 54 000 центров коллокации и их фактические шаги. У 58 центров потребовалось уменьшить пространственный шаг.

```powershell
$jet = @("$run/slopes_verified/model.pt", "$run/jet_verified", '--jet',
    '--zlo','-.100','--zhi','-.047','--device','cuda','--pressure','lagged_diameter',
    '--bulk','14000','--native','38000','--layer','2000','--slabs','12','--steps','400',
    '--seed','201135','--spacing','.00135','--h','.00055','--mom-scale','10',
    '--div-scale','15','--div-weight','.8','--reg','.01','--u-scale','.15',
    '--p-scale','.04','--bc','.12','--lr','.003','--save-every','100')
RunMod neural10_slabs @jet
```

`--steps 400` задаёт 400 обновлений **на интервал**, всего 800. `config.json` содержит настройки и хэш начальных весов. `collocation.npz` хранит координаты, шаги, входные и выходные точки, индексы активных коэффициентов. Времена воспроизводятся из `seed` и номера шага. `history.json` содержит потери и время. Для итогового предиктора нужен лишь `model.pt`.

На локальной RTX 2060 измерения H2 составили 22,0 с на подготовку и 2,27 с на обучение. Для regular4 все 56 итераций вместе с подготовкой заняли 311,1 с, slopes_verified — 69,4 с. Последняя запись jet_verified показывает 99,8 с от начала этого запуска до шага 400 второго интервала, включая подготовку. Источники измерений — `stage.json` для H2 и regular4 и `history.json` для последующих этапов.

## Возобновление и короткая проверка

После остановки полного запуска повторите `RunMod neural10_slabs @jet --resume` в той же сессии. При новом открытии PowerShell восстановите значения `$run` и `$jet` исходного запуска. Состояние Adam, текущий интервал и шаг, текущие и завершённые веса, состояние генератора случайных чисел записаны в `resume.pt`. Программа сверяет хэш начального файла, конфигурацию и восстановленные координаты с сохранёнными.

Короткую проверку можно запустить от готового пространственного состояния.

```powershell
$tiny = @("$recorded/slopes_verified/model.pt", "$run/smoke_resume",
    '--device','cpu','--jet','--slabs','4','--steps','25','--bulk','48',
    '--native','96','--layer','24','--spacing','.0035','--reg','.01','--save-every','7')
RunMod neural10_slabs @tiny --stop-after 10
RunMod neural10_slabs @tiny --resume --stop-after 36
RunMod neural10_slabs @tiny --resume
```

`--stop-after` считает обновления суммарно по двум интервалам. Задокументированный тест с теми же малыми размерами и начальным `slopes1/model.pt` сравнил непрерывный запуск с двумя остановками. Он дал побитовое совпадение чекпойнта, равенство состояний Adam и генератора, а также нулевое различие на 1 320 предсказаниях. Полные команды и результаты находятся в `artifacts/neural10_20261120/smoke_jet_resume_equivalence.json`.

## Диагностика с исключением 4,15 с

Для двухкадрового эксперимента пространственная сеть создаётся с нуля. От трёхкадрового отбора берутся только те же геометрические ID. Для них извлекаются исходные поля в 4,10 и 4,20 с. Этапы наклонов и локального обучения запускаются с контролем фактически открытых файлов. Один целый интервал содержит 24 временных подынтервала, весь бюджет равен 800 обновлениям. Отдельный оценщик затем единственный раз получает поля среднего кадра для оценки этого чекпойнта.

```powershell
RunMod neural10_data --frames two --out "$run/data"
RunMod neural10_extra_endpoints "$recorded/extra_observations/spatial_ids.npz" "$run/extra_two"
RunMod neural10_regular_fit --from-geometry --data "$run/data/two.json" --extra "$run/extra_two" --out "$run/regular_two" --steps 28 --spacing .00057 --neighbors 64 --u-penalty .002 --p-penalty .003 --ridge .0005 --wall-u-power .12 --wall-p
RunMod neural10_endpoint_stage slopes "$run/regular_two/anchors_0028.pt" "$run/slopes_two"
RunMod neural10_endpoint_stage jet "$run/slopes_two/model.pt" "$run/jet_two" --matched-clock
RunMod neural10_eval --checkpoint "$run/jet_two/model.pt" --config "$run/jet_two/config.json" --loader $loader --name TwoFramePINN --frames 415 --out "$run/midpoint" --device cuda --dependency "$src/neural10_model.py" --dependency "$src/neural10_time.py"
```

На 23 410 контрольных точках двухкадрового эксперимента получено 25,93% для скорости и 33,80% для давления при 4,15 с. Метка `known` в общей таблице оценщика относится к базовому трёхкадровому протоколу. Для этой двухкадровой сети время 4,15 с было исключено из всех наблюдений.

## Автономный инференс в отдельном процессе

Вход — массив `N × 4` из `x, y, z, t` в метрах и секундах. Выход — такой же по форме массив `u, v, w, p` в м/с и м²/с². Давление кинематическое. Нулевой уровень принят на обоих выходах, сдвиг по отдельным кадрам не применяется.

Команда создаёт отдельную рабочую папку с исходным кодом инференса, одним чекпойнтом и координатами. Для инференса своей модели замените `$published` на `"$run/jet_verified/model.pt"`.

```powershell
$iso = Join-Path (Resolve-Path $run) 'standalone'
$isolatedModules = Join-Path $iso 'examples/navier_stokes_aorta'
New-Item -ItemType Directory -Path $isolatedModules -Force | Out-Null
foreach ($moduleFile in 'neural10_infer.py','neural10_slabs.py','neural10_model.py','neural10_time.py','neural10_data.py') {
    Copy-Item -LiteralPath "$src/$moduleFile" -Destination $isolatedModules
}
Copy-Item -LiteralPath $published -Destination "$iso/model.pt"
Push-Location $iso
try {
    & $py -c "import numpy as np; np.save('xyzt.npy', np.array([[0,0,-0.001,4.10],[0,0,-0.001,4.13],[0,0,-0.001,4.20]], dtype='float32'))"
    if ($LASTEXITCODE) { throw 'Ошибка подготовки координат' }
    RunMod neural10_infer --checkpoint model.pt --loader $loader --input xyzt.npy --out uvwp.npy --device cpu --verify-autonomy
    & $py -c "import numpy as np; print(np.load('uvwp.npy'))"
    RunMod neural10_infer --checkpoint model.pt --loader $loader --point -0.004664219 0.000181398 -0.093978919 4.125 --out interior.npy --device cpu --verify-autonomy
} finally {
    Pop-Location
}
```

Загрузчик восстанавливает подготовленные нейросетевые веса, разметку базиса, треугольники стенки и закон входа из одного файла. `--verify-autonomy` блокирует чтение незаявленных численных файлов, запуск внешних процессов и сетевые соединения, выводит хэш предсказания и перечень фактически открытых объявленных файлов.

## Фиксация перед чтением эталонов

В `neural10_protocol.json` до начала серии закреплены список времён, шкала давления, формула ошибки, координаты и SHA-256 резервов и модели C. Основная выборка — 23 410 объёмных точек Sobol. Отдельно оцениваются 100 000 проекционных тестовых точек и 2 560 нативных пристеночных вершин. Все восемь промежуточных кадров уже применялись для отбора в прежних работах и в этой серии могли влиять на выбор кандидата.

После обучения зафиксируйте вариант до запуска оценщика. Для проверки опубликованного результата используются готовые пути ниже. Для проверки нового прогона присвойте `$candidate` и `$candidateConfig` пути в `$run/jet_verified`.

```powershell
$candidate = $published
$candidateConfig = $publishedConfig
$protocol = "$src/neural10_protocol.json"
$lock = [ordered]@{
    checkpoint = (Get-FileHash -LiteralPath $candidate).Hash
    config = (Get-FileHash -LiteralPath $candidateConfig).Hash
    protocol = (Get-FileHash -LiteralPath $protocol).Hash
    loader = $loader
}
$lock | ConvertTo-Json | Set-Content -Encoding utf8 "$run/pre_evaluation.json"
```

Теперь в отдельном процессе запустите оценку. Сам оценщик запишет `freeze.json` с путями, контрольными суммами, исходниками, наборами точек и размером батча до загрузки эталонных полей. Ключ `--rerun-c` заново вычисляет поля модели C на тех же контролях.

```powershell
RunMod neural10_eval --checkpoint $candidate --config $candidateConfig --loader $loader --name JetPINN --out "$run/score" --device cuda --batch-size 2048 --rerun-c --dependency "$src/neural10_model.py" --dependency "$src/neural10_time.py"
$frozen = Get-Content "$run/score/freeze.json" -Raw | ConvertFrom-Json
if (($frozen.checkpoint.sha256 -ne $lock.checkpoint) -or ($frozen.config.sha256 -ne $lock.config) -or ($frozen.protocol.sha256 -ne $lock.protocol)) {
    throw 'Оценённый кандидат отличается от зафиксированного'
}
RunMod neural10_eval_report "$run/score" "$run/score/tables_ru.md"
RunMod neural10_audit --freeze "$run/score/freeze.json" --output "$run/physics" --device cpu --n 384
RunMod neural10_coverage "$recorded/jet_verified" "$recorded/slopes_verified" "$run/coverage_recorded.json"
```

`per_frame.csv` содержит SSE, знаменатель, число точек и относительную ошибку отдельно на каждом кадре и в каждом слое. Основной критерий в `decision.json` требует `100 × ‖U_PINN − U_CFD‖₂ / ‖U_CFD‖₂ < 10` и такого же строгого неравенства для скалярного `p` одновременно на каждом из восьми кадров до округления. Для скорости норма охватывает сразу три компоненты. `summary.csv` содержит агрегаты для отчёта. Эталонный кэш оценщика хранится в `artifacts/autonomous_pinn_20261120/evaluation_only`. Его использует только процесс оценки.

Физический аудит использует 384 независимых геометрических шаблона на зону из `artifacts/target10/final/physics/sites.npz`, геометрию границ кадра 4,10 с и заданную вязкость `3.365e-6` м²/с. В `metrics.json` приведены RMS невязок и отдельных слагаемых, в `boundary_by_frame.csv` — невязки прилипания, профиля входа и нулевого давления по каждому выходу. `neural10_coverage` независимо восстанавливает наборы центров и времена коллокации по seed, сверяет конечное состояние генератора и измеряет покрытие слоёв по расстоянию до стенки. Для своего прогона замените оба входных каталога этой команды путями из `$run`. Для опубликованной модели результаты оценки и физической проверки находятся в `artifacts/neural10_20261120/final_verified` и `artifacts/neural10_20261120/final_verified_physics`.

## Происхождение поля и метрик

```text
Legacy VTK, PointData/U,p кадров 410, 415, 420
  → исходные массивы узлов в XML-серии
  → 400 000 базовых + 435 715 дополнительных ID на каждый кадр
  → fit пространственных коэффициентов regular4, итерация 28
Геометрия 410 + заданная скорость входа + H2
  → разметка сети и стенка для regular4
regular4 + односторонние временные производные + геометрия 410
  → slopes_verified
slopes_verified + коллокации по времени и объёму + граничные условия
  → jet_verified/model.pt

jet_verified/model.pt + координаты (x,y,z,t) → скорость и давление
фиксированный чекпойнт + независимые контрольные координаты
  → предсказания → сравнение с полями оценщика → per_frame.csv, decision.json
фиксированный чекпойнт + независимые геометрические шаблоны и границы
  → невязки уравнений и граничных условий → metrics.json, boundary_by_frame.csv
```
