# Воспроизведение эксперимента с порогом 10%

Задача — предсказывать трёхкомпонентную скорость и кинематическое давление в аорте на 4.10–4.20 с. По проверке на пропущенном кадре выбрана одна скоростная PINN на сетке 0,28 мм. Она использует собственную конечно-объёмную траекторию. Давление задаёт общая физическая головка с нулевой калибровкой на выходах. На входной крышке применяется заданный закон скорости. Состав фактически выбранного ансамбля, файлы весов, конфигурации и хеши находятся в цепочке `selected/checkpoint.json` → JSON ансамбля → `networks`, `pressure`, `dependencies`.

## Рабочие пути и опубликованный состав

Все команды выполняются в одной сессии PowerShell. Для повторного эксперимента создаётся новый каталог в репозитории. Подкаталоги опубликованного эксперимента используются как входные данные.

```powershell
Set-Location 'D:\projects\edu\pinn\aorta\multipinn'
$py = 'D:\venv\ao_env\Scripts\python.exe'
$module = 'examples.navier_stokes_aorta'
$orig = 'artifacts/target10'
$meshDir = "$orig/native"
$sel = "$orig/selected"
$rep = 'artifacts/target10_repeat_' + [Guid]::NewGuid().ToString('N')
New-Item -ItemType Directory -Path $rep -ErrorAction Stop | Out-Null
function Run-Aorta([string]$name, [string[]]$argv) {
    & $py -m "$module.$name" @argv
    if ($LASTEXITCODE -ne 0) { throw "Сбой $name, код $LASTEXITCODE" }
}
function Read-Json([string]$path) { Get-Content -Raw -LiteralPath $path | ConvertFrom-Json }
function Write-NewJson([string]$path, $obj) {
    if (Test-Path -LiteralPath $path) { throw "Выход уже существует: $path" }
    $utf8 = [Text.UTF8Encoding]::new($false)
    [IO.File]::WriteAllText([IO.Path]::GetFullPath($path), ($obj | ConvertTo-Json -Depth 20), $utf8)
}
$outer = Read-Json "$sel/checkpoint.json"
$ensemble = Read-Json $outer.checkpoint
$published = Read-Json "$sel/config.json"
$outer | Select-Object loader,checkpoint,inlet_width_m
$ensemble | Select-Object frames,networks,pressure
```

Точный загрузчик верхнего уровня хранится в `selected/freeze.json`. Сейчас это `target_inlet:load_model`. Поле `loader` внутри `checkpoint.json` указывает на вложенный загрузчик ансамбля. На вход подаётся тензор `[x,y,z,t]` в метрах и секундах. Результат содержит `[Ux,Uy,Uz,p]` в м/с и м²/с².

## Данные и две постановки

Команды первичной подготовки приведены в [INTERVAL_RUN_RU.md](INTERVAL_RUN_RU.md). Эта серия читает готовые `artifacts/aorta_20261119/data` и `dense`. Пространственный набор включает 400 000 разрешённых вершин на кадр. Их идентификаторы и происхождение заданы в `dense/spatial_ids.npz` и `dense/manifest.json`. Временные опоры для диагностики — 4.10 и 4.20 с. Для финальной постановки добавляется 4.15 с. Результат двухопорного прогона оценивают на отдельной выборке `data/midpoint` в 4.15 с.

Официальные контрольные выборки содержат 100 000 проекционных точек, 23 410 объёмных точек Sobol и по 512 native-точек в каждом из пяти интервалов 10–500 мкм от стенки. Разбиение и независимый пересчёт масок описаны в [SOLVER_PRESSURE_RU.md](SOLVER_PRESSURE_RU.md). Те же инструкции воспроизводят общий 1.70-мм решатель давления, подготовку разрешённых полноразмерных рестартов и внешний контрольный запуск OpenFOAM.

## Численные траектории скоростей

Для быстрого воспроизведения обучения можно сразу использовать сохранённые `segments[*].run` из `config.json` рядом с каждым весовым файлом ансамбля. Ниже приведён полный повтор конечно-объёмной части в свежих каталогах. Каждая сетка развивается от 4.10 до 4.20 с за 251 шаг, сохранения идут через пять шагов и в конце интервала. Отдельный рестарт с 4.15 до 4.20 с занимает 127 шагов, сохранения идут через три шага и в конце. Трёхопорная модель использует первые 50 мс длинной траектории и вторую траекторию с собственной начальной опорой.

| Агломерация | Сетка | Central | Mobility | Вычисление | Начальное поле |
|---|---|---:|---:|---|---|
| 0.72 мм | `grid_720.npz` | 0.65 | 0.3 | CUDA для проекции | восстановление на центрах групп |
| 0.39 мм | `grid_390_deep.npz` | 0.55 | 1.0 | CUDA для всего шага | восстановление на центрах групп |
| 0.28 мм | `grid_280_deep.npz` | 0.45 | 1.0 | CUDA для всего шага | объёмное усреднение разрешённого рестарта по `restrict280.npy` |

Перед запуском 0.28 мм нужны `artifacts/target10/native/original/vol.npy` и `artifacts/target10/solver/foam_init/{U_410,p_410,U_415,p_415}.npy` с двумя `anchors_*.json`. Матрица соответствия `restrict280.npy` должна относиться к той же геометрии и нумерации ячеек. Архивы сеток в таблице входят в исходные артефакты этой серии.

```powershell
$settings = [ordered]@{
    '720' = @{mesh='grid_720.npz'; central='0.65'; mobility='0.3'; extra=@()}
    '390' = @{mesh='grid_390_deep.npz'; central='0.55'; mobility='1.0'; extra=@('--resident')}
    '280' = @{mesh='grid_280_deep.npz'; central='0.45'; mobility='1.0';
              extra=@('--resident','--restriction',"$meshDir/restrict280.npy")}
}
foreach ($id in $settings.Keys) {
    $c = $settings[$id]
    foreach ($a in 410,415) {
        $steps = if ($a -eq 410) { '251' } else { '127' }
        $stride = if ($a -eq 410) { '5' } else { '3' }
        $argsFV = @('--mesh',"$meshDir/$($c.mesh)",'--output',"$rep/fv_${id}_$a",
                    '--first',"$a",'--end','420','--steps',$steps,'--stride',$stride,
                    '--central',$c.central,'--mobility',$c.mobility,'--adjoint','--gpu',
                    '--incremental','0','--nonorth','0') + $c.extra
        Run-Aorta 'target_native_flow' $argsFV
    }
}
```

Для дополнительного опыта `native390r` к параметрам 0.39 мм добавляется `--restriction artifacts/target10/native/restrict390.npy`. Различия вариантов фиксируются в `config.json` каждого расчёта. Если нужен повтор самой агломерации, исходная геометрия имеется в `$meshDir/original`. Для 0.39 и 0.28 мм указывается `--refined-layers`, для 0.28 мм дополнительно сохраняется карта групп. Пример создаёт независимые файлы.

```powershell
Run-Aorta 'target_native_mesh' @('--source',"$meshDir/original",'--spacing','0.00028',
    '--refined-layers','--map-out',"$rep/restrict280.npy",'--out',"$rep/grid_280_deep.npz")
```

## Обучение выбранных членов и возобновление

Блок берёт параметры пристеночной поправки и порядок членов из опубликованных конфигураций. Для каждого члена он строит двухопорный и трёхопорный варианты на повторённых выше траекториях. Если траектории уже рассчитаны в опубликованном эксперименте, установите `$usePublishedFV = $true` и пропустите вычислительный блок выше. Сети в обоих случаях обучаются в новом каталоге.

```powershell
$usePublishedFV = $false
$repeated = @{ two=@(); three=@() }
$counter = 0
foreach ($network in $ensemble.networks) {
    $counter++
    $netCfg = Read-Json (Join-Path (Split-Path $network -Parent) 'config.json')
    $segments = @($netCfg.segments)
    $src = Read-Json (Join-Path $segments[0].run 'config.json')
    $meshName = Split-Path $src.mesh -Leaf
    $id = switch ($meshName) {
        'grid_720.npz' { '720' }; 'grid_390_deep.npz' { '390' }; 'grid_280_deep.npz' { '280' }
        default { throw "Нет параметров повтора для $meshName" }
    }
    if (!$usePublishedFV -and $id -eq '390' -and $src.restriction) {
        throw 'Для члена 390r повторите FV с restrict390.npy или используйте опубликованные траектории'
    }
    foreach ($mode in 'two','three') {
        $bg = $segments[0].background | ConvertTo-Json -Depth 20 | ConvertFrom-Json
        $bg.frames = if ($mode -eq 'two') { @(410,420) } else { @(410,415,420) }
        $starts = if ($mode -eq 'two') { @(410) } else { @(410,415) }
        $bg.runs = @(
            foreach ($a in $starts) {
                if ($usePublishedFV) {
                    $part = if ($a -eq 410) { 0 } else { 1 }
                    $segments[$part].run
                } else { "$rep/fv_${id}_$a" }
            }
        )
        $bgFile = "$rep/bg_${counter}_$mode.json"
        Write-NewJson $bgFile $bg
        $pressure = if ($mode -eq 'three') { $ensemble.pressure }
                    else { "$orig/solver/convective_pressure/coarse_two_v3.json" }
        $out = "$rep/suite_${counter}_$mode"
        Run-Aorta 'target_neural_viscous_suite' @($bgFile,$pressure,$out)
        $repeated[$mode] += "$out/training/model_001500.pt"
    }
}
```

Серия вычисляет направления коррекции по 32 000 точек на интервал. Затем она обучает коэффициент коррекции с seed 301119 за 1500 шагов Adam. На интервал берутся 1024 пространственные позиции и пять выборок времени. В `training/collocation.npz` лежат реальные точки и времена, в `split.npz` — обучение и валидация, в `history.jsonl` — физические невязки. Обновления малой сети выполняются в PyTorch на CPU. CUDA используется в численной эволюции, указанной в таблице.

При прерывании обучения выполните снова ровно `Run-Aorta 'target_neural_viscous_suite' @($bgFile,$pressure,$out)` с путями того же члена. Серия использует архивы направлений и продолжает по `training/resume.pt`, где сохранены шаг, веса и Adam. Готовый `model_001500.pt` принимается как завершённый этап. При прерывании построения сеточного поля повторите соответствующий интервал в свежем выходном каталоге. Готовый комплект траектории содержит `fields.npy`, `times.npy`, `sites.npz` и `summary.json`.

## Смесь, диагностика и фиксация

Каждая смесь получает свои обученные ветви и общую головку давления для соответствующего набора кадров. Команда `check` двухопорного варианта проверяет известные концы и оставленные координаты 4.15 с. Для трёхопорного варианта она проверяет три опоры.

```powershell
foreach ($mode in 'two','three') {
    $pressure = if ($mode -eq 'three') { $ensemble.pressure }
                else { "$orig/solver/convective_pressure/coarse_two_v3.json" }
    $mixArgs = @('make','--networks') + $repeated[$mode] +
               @('--pressure',$pressure,'--out',"$rep/mixture_$mode.json")
    Run-Aorta 'target_neural_mixture' $mixArgs
    Run-Aorta 'target_neural_mixture' @('check',"$rep/mixture_$mode.json","$rep/check_$mode.json")
}
$comparison = $published.midpoint_model_comparison.path
Run-Aorta 'target_freeze_family' @('--ensemble',"$rep/mixture_three.json",
    '--comparison',$comparison,'--proxy',"$rep/check_two.json",'--output',"$rep/selected")
```

В этом блоке состав воспроизводится по уже известному решению отбора. За исходную таблицу сравнения на пропущенном 4.15 с отвечает `$comparison`. В новом каталоге сохраняется фактическая двухопорная проверка повторённых весов. `target_freeze_family` сверяет SHA-256 зависимостей, задаёт входной слой толщиной 0.00015 м и вызывает `target_evaluate.freeze`. Результат содержит три файла — `checkpoint.json`, `config.json` и `freeze.json`. Для независимого воспроизведения самого низкоуровневого шага на уже опубликованном составе можно скопировать полный список зависимостей из его манифеста.

```powershell
$fixed = Read-Json "$sel/freeze.json"
$deps = @(foreach ($entry in $fixed.dependencies) { '--dependency'; $entry.path })
$freezeArgs = @('freeze','--name',$fixed.name,'--loader',$fixed.loader,
    '--checkpoint',$fixed.checkpoint.path,'--config',$fixed.config.path,
    '--protocol',$fixed.protocol.path,'--output',"$rep/published_freeze_copy.json") + $deps
Run-Aorta 'target_evaluate' $freezeArgs
```

## Независимая физическая проверка и итоговая оценка

Для опубликованной модели используйте `$sel/freeze.json`. Для повторно обученной модели укажите `$rep/selected/freeze.json`. Физическая проверка рисует новые пространственно-временные точки, считает остатки Навье–Стокса и отклонения на стенке, входе и выходах. Результаты записываются в `metrics.json`, точки — в `sites.npz`.

```powershell
$frozen = "$sel/freeze.json"
Run-Aorta 'target_physics' @('--freeze',$frozen,'--output',"$rep/physics",'--device','cpu','--n','384')
Run-Aorta 'target_evaluate' @('score','--freeze',$frozen,'--output',"$rep/known",
    '--device','cuda','--batch-size','8192','--anchors','410','415','420')
```

Следующий отдельный этап открывает контрольные поля всех 11 кадров для сравнения зафиксированной модели с C. Первым запуском создаётся новый каталог. Если оценка была прервана, продолжайте с той же фиксацией, размером пакета и устройством. Оценщик сверит манифест и прочитает завершённые покадровые записи. Вызов с `--resume` нужен при восстановлении.

```powershell
$scoreArgs = @('score','--freeze',$frozen,'--output',"$rep/final",'--device','cuda','--batch-size','8192')
Run-Aorta 'target_evaluate' $scoreArgs
# После прерывания вместо предыдущей строки:
# Run-Aorta 'target_evaluate' ($scoreArgs + '--resume')
Run-Aorta 'target_figure' @("$rep/final")
```

Файл `field_metrics_by_frame.csv` содержит ошибки по кадрам и расстояниям, `frame_summary.csv` — объединённую ошибку, среднее по кадрам и худший кадр. Скрипт рассчитывает относительную L₂ для всего вектора скорости и для кинематического давления в фиксированной физической калибровке. `target10_checks.csv` и `decision.json` отвечают отдельно за шесть объединённых ошибок, за максимумы по кадрам и за сохранение результата C на известных кадрах. График находится в `threshold_by_frame.png`.
