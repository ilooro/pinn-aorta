# Обучение PINN на опорах с шумом 25%

Исходные условия — три разрешённых снимка аорты в 4,10, 4,15 и 4,20 с, геометрия стенки, входа и выходов, заданная таблица входной скорости и фиксированное разбиение по пространственным узлам. Исходные объёмные и поверхностные VTK находятся в `../data/Aorta_ryzhov_01_refined_raw/`. В `../data/Aorta_ryzhov_01_refined/` нужны проекция, индексы пространственного разбиения, пристеночные резервы и граничная таблица. Если каноническая серия VTU/VTP уже подготовлена, процесс использует `../plots/source_dense_4.10_4.20/`. Проверенный запуск использовал Python 3.13.5, PyTorch 2.7.1+cu128 и RTX 2060. Одинаковая численная среда особенно важна для побайтовой сверки трафаретов и результата оптимизации.

### Подготовка

Запустите PowerShell в корне клона `multipinn`. Каталоги `data`, `plots`, `results` расположены рядом с ним. `$run` должен указывать на новый каталог для результатов. Имя папки клона должно быть `multipinn` для проверки исторических путей в манифестах Windows.

```powershell
$py = 'D:\venv\ao_env\Scripts\python.exe'
$pkg = 'examples.navier_stokes_aorta'
$run = '../results/noisy_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$stencil = 'artifacts/neural10_20261120/slopes_verified/collocation.npz'
& $py -m reproduction.prepare_training_data
if ($LASTEXITCODE) { throw 'Ошибка подготовки опор' }
& $py -m reproduction.rebuild_stencils --device cuda
if ($LASTEXITCODE) { throw 'Ошибка подготовки геометрии' }
& $py -m "$pkg.noisy_anchors.prepare" --out "$run/data25"
if ($LASTEXITCODE) { throw 'Ошибка генерации шума' }
```

Первый модуль подготавливает разрешённые наблюдения. Для переноса из подготовленного локального каталога артефактов ему можно передать `--prepared-artifacts ПУТЬ`, для проверки доступности — `--check-only`. Второй использует только координаты, треугольники стенки, размеры решётки и геометрию ячеек в 4,10 с. Для временных наклонов он воспроизводит выборку с seed 201145 и радиусы пространственных разностей. Для струи используется seed 201135, отдельные выборки из объёма и у стенки, геометрические ограничения по оси z, координаты входа и выходов и индексы решётки в носителе сплайна. Хеши обоих архивов проверяются перед обучением. Расстояние до стенки и ширина трафарета определяются по геометрии. Третий модуль добавляет независимые нормальные возмущения, масштабированные в каждом опорном кадре отдельно для вектора скорости и для кинематического давления. Исходный ноль давления задан на обоих выходах.

### Выигравший эксперимент jointCurlF

```powershell
& $py -m "$pkg.noisy_anchors.extend" --data "$run/data25" --out "$run/data25plus" --jet 650000 --other 400000
& $py -m "$pkg.noisy_anchors.fit" --data "$run/data25plus" --out "$run/fitF" --spacing .00057 --neighbours 120 --u-penalty .06 --p-penalty 50 --ridge .006 --wall-weight .18 --steps 26 --temporal-exponent .6 --wall-profile --full-inlet --divergence 4 --divergence-points 120000 --seed 20261127
& $py -m "$pkg.noisy_anchors.smooth_pressure" --data "$run/data25plus" --start "$run/fitF/anchors.pt" --out "$run/fitFcoarse" --penalty 8 --ridge .25 --iterations 260 --seed 20261127
& $py -m "$pkg.neural10_slopes" "$run/fitFcoarse/anchors.pt" "$run/slopesF" --device cuda --stencil $stencil
& $py -m "$pkg.noisy_anchors.solenoidal" "$run/slopesF/model.pt" "$run/slopesFsol" --steps 95
```

После расширения 1 885 715 пространственных узлов каждого кадра получают метки с шумом. Шум на первых 835 715 узлах сохраняется. Пространственная регуляризация формирует начальные параметры на шумных опорах. Давление оценивается на более крупной решётке. Наклоны времени вычисляются из уравнения импульса на текущем восстановленном поле. Следующая стадия накладывает ограничения на дивергенцию временных мод.

```powershell
$jetCurlArgs = @(
    'jet', '--noisy-data', "$run/data25plus", '--source', "$run/slopesFsol/model.pt",
    '--out', "$run/jetCurlF", '--device', 'cuda', '--subdivisions', '12',
    '--no-midpoints', '--weak-radius-mm', '1.35', '--weak-centres', '8192',
    '--curl-weight', '.3', '--steps', '1600', '--seed', '20261123'
)
& $py -m "$pkg.noisy_anchors.train" @jetCurlArgs --stop-after 2
& $py -m "$pkg.noisy_anchors.train" @jetCurlArgs --resume
& $py -m "$pkg.noisy_anchors.train" joint --noisy-data "$run/data25plus" --source "$run/jetCurlF/model.pt" --out "$run/jointCurlF" --device cuda --no-midpoints --steps 180 --seed 20261123
```

Декодер струи получает случайные начальные веса и обновляется по физической невязке. Последняя команда обучает совместно все три нейросетевые ветви по разрешённым шумным опорам, стенке, входу, выходам и физическим уравнениям. Итоговые веса сохраняются локально в `$run/jointCurlF/model.pt`. Для возобновления повторите команду той же стадии и добавьте `--resume`, сохранив исходный каталог, seed и полное число шагов.

### Автономный инференс и оценка

```powershell
$model = "$run/jointCurlF"
& $py -m "$pkg.neural10_infer" --checkpoint "$model/model.pt" --loader "${pkg}.neural_pinn.field:load_model" --verify-autonomy --point .00203528 .00166108 -.0751883 4.1193 --out "$run/probe.npy" --device cpu
& $py -m "$pkg.neural10_eval" --candidate-only --checkpoint "$model/model.pt" --config "$model/config.json" --name Noisy --loader "${pkg}.neural_pinn.eval_geometry:load_model" --out "$run/score" --batch-size 2048 --device cuda --dependency examples/navier_stokes_aorta/neural_pinn/field.py --dependency examples/navier_stokes_aorta/neural_mlp_jet.py --dependency examples/navier_stokes_aorta/neural10_time.py
```

При инференсе используются координаты в метрах и время в секундах, выход содержит три компоненты скорости в м/с и кинематическое давление в м²/с². При наличии только исходной серии legacy VTK добавьте к команде оценки `--from-raw`. Отдельный процесс оценки конвертирует проверочные поля после фиксации кандидата. Только этот процесс открывает скрытые поля. Кадры 411–414 и 416–419 уже использовались при отборе, что ограничивает вывод данным шумом и данной аортой. В исходном эксперименте максимум по восьми скрытым кадрам на 23 410 объёмных контролях составил 9,868% по скорости в 4,18 с и 5,337% по давлению в 4,13 с. По каждому кадру проверяются сразу оба строгих порога. Новый прогон оценивается по его собственному сохранённому чекпойнту.

Локальные входные данные перечислены в [описании набора данных](reproduction/INPUTS_RU.md), версии зависимостей — в [environment.txt](reproduction/environment.txt). Исходная ревизия локального эксперимента: `073d883e59d8d1b3ba4f01a96ccbb8574cbf7ee4`.
