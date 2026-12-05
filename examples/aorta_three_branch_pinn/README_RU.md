# Трёхветвевая PINN для аорты

[PINN с пятью этапами обучения и покадровым сравнением с версией `cba56f4`](single_physics/README_RU.md)

[Упрощённая PINN с проверкой при шуме 0–50%](simplified/README_RU.md)

В этом примере одна сеть предсказывает три компоненты скорости и кинематическое давление по координатам и времени. Опорная ветвь **A** задаёт поле по трём кадрам, временная ветвь **H** меняет его между кадрами, а ветвь **J** уточняет течение в области струи. Чистый вариант называется **Compact20Wall180**, вариант с шумом 25% в опорах — **jointCurlF**.

## Карта кода

| Задача | Файл |
|---|---|
| Собрать поле A + H + J, применить граничные множители, загрузить чекпойнт | [neural_pinn/field.py](neural_pinn/field.py) |
| Расшифровать коды узлов A и H, выполнить PCA-инициализацию | [neural_pinn/decoder.py](neural_pinn/decoder.py) |
| Вычислить вклад струи J и обучить её декодер | [neural_mlp_jet.py](neural_mlp_jet.py), [neural_mlp_jet_decoder.py](neural_mlp_jet_decoder.py), [neural_mlp_jet_train.py](neural_mlp_jet_train.py) |
| Вычислить кубический сплайн и веса опор по времени | [neural10_model.py](neural10_model.py), [neural10_time.py](neural10_time.py) |
| Получить таблицы A и H по чистым опорам | [neural10_regular_fit.py](neural10_regular_fit.py), [neural10_slopes.py](neural10_slopes.py) |
| Совместно обучить три ветви | [neural_pinn/train.py](neural_pinn/train.py) |
| Восстановить поле по шумным опорам и запустить стадии J и A + H + J | [noisy_anchors/fit.py](noisy_anchors/fit.py), [noisy_anchors/smooth_pressure.py](noisy_anchors/smooth_pressure.py), [noisy_anchors/solenoidal.py](noisy_anchors/solenoidal.py), [noisy_anchors/train.py](noisy_anchors/train.py) |

Модель C сохраняет свой запуск через [run_train.py](../navier_stokes_aorta/run_train.py). Оба подхода используют геометрию одной аорты, заданный профиль входного потока и фиксированные контрольные выборки. Для сравнения используется [протокол](../navier_stokes_aorta/neural10_protocol.json) исходного эксперимента.

## Прогноз из готового чекпойнта

В PowerShell перейдите в корень репозитория. Пути ниже соответствуют рабочему компьютеру. Команды пишут результаты в новый каталог рядом с прежними прогонами.

~~~powershell
Set-Location 'D:\projects\edu\pinn\aorta\multipinn'
$py = 'D:\venv\ao_env\Scripts\python.exe'
$pkg = 'examples.aorta_three_branch_pinn'
$clean = '../results/neural_pinn_20261123/compact20_wall180'
$noise = '../results/noisy_anchors_20261127'
$work = '../results/three_branch_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$loader = "$pkg.neural_pinn.field" + ':load_model'

& $py -m "$pkg.neural10_infer" --checkpoint "$clean/model.pt" --loader $loader --verify-autonomy --device cpu --point .00203528 .00166108 -.0751883 4.165 --out "$work/clean.npy"
& $py -m "$pkg.neural10_infer" --checkpoint "$noise/jointCurlF/model.pt" --loader $loader --verify-autonomy --device cpu --point .00203528 .00166108 -.0751883 4.165 --out "$work/noisy.npy"
~~~

Каждая строка входа содержит $(x,y,z,t)$ в метрах и секундах. Поддерживается интервал от 4,10 до 4,20 с. Для пакета точек замените параметр `--point` на `--input points.npy` с массивом `N × 4`. В выходной строке записаны $(u_x,u_y,u_z,\pi)$, скорость в м/с и $\pi=p/\rho$ в м²/с². Параметр `--verify-autonomy` проверяет, что предсказание работает по чекпойнту и переданным координатам.

## Обучение и возобновление

Для обеих моделей сначала строят таблицы сплайнов A и H. На фиксированных таблицах обучают сеть J. Затем декодеры A и H учатся восстанавливать собственные таблицы и все три нейросети проходят совместное обучение.

Следующие команды начинают с **сохранённых локальных стадий**. В чистом опыте `replay` читает исходники и настройки конкретного прогона из `$clean`, включая путь к исходному чекпойнту струи. Здесь первая команда останавливается после двух совместных шагов, вторая продолжает в том же каталоге прогона. Для нового чистого эксперимента с текущим тренером параметры доступны через `& $py -m "$pkg.neural_pinn.train" --help`.

~~~powershell
& $py -m "$pkg.neural_pinn.replay" $clean "$work/clean_replay" --stop-after 2
& $py -m "$pkg.neural_pinn.replay" $clean "$work/clean_replay" --resume
~~~

В шумном опыте далее используются подготовленные шумные наблюдения и таблица сглаженных наклонов. Сначала запускают физическое обучение струи, затем совместное обучение. Для продолжения прерванной стадии повторите её команду с `--resume`, тем же каталогом, seed и полным числом шагов.

~~~powershell
$jetArgs = @('jet', '--noisy-data', "$noise/data25plus", '--source', "$noise/slopesFsol/model.pt", '--out', "$work/jetCurlF", '--device', 'cuda', '--subdivisions', '12', '--no-midpoints', '--weak-radius-mm', '1.35', '--weak-centres', '8192', '--curl-weight', '.3', '--steps', '1600', '--seed', '20261123')
& $py -m "$pkg.noisy_anchors.train" @jetArgs
& $py -m "$pkg.noisy_anchors.train" joint --noisy-data "$noise/data25plus" --source "$work/jetCurlF/model.pt" --out "$work/jointCurlF" --device cuda --no-midpoints --steps 180 --seed 20261123
~~~

Полные рецепты опубликованных версий включают подготовку наборов разрешённых наблюдений, расчёт таблиц, обучение с нуля и отдельную оценку. В них сохранены имена модулей, использованные в соответствующих версиях репозитория. [Чистые опоры и исходный Compact20Wall180](https://github.com/ilooro/pinn-aorta/blob/222165ee7baaaac0b2905e1432b2d8ace35f7b16/REPRODUCE_RU.md) · [Опоры с шумом 25% и jointCurlF](https://github.com/ilooro/pinn-aorta/blob/6564db328a106bd577454098a62603836fc7c690/REPRODUCE_RU.md)

## Оценка по скрытым кадрам

Оценщик получает сохранённые конфигурацию и чекпойнт. Поля CFD для скрытых времён открываются на этом этапе. В примере ниже проверяются два готовых локальных чекпойнта.

~~~powershell
$evalLoader = "$pkg.neural_pinn.eval_geometry" + ':load_model'
$models = @{ Compact20Wall180 = $clean; jointCurlF = "$noise/jointCurlF" }
foreach ($name in $models.Keys) {
    $run = $models[$name]
    & $py -m "$pkg.neural10_eval" --name $name --checkpoint "$run/model.pt" --config "$run/config.json" --loader $evalLoader --device cuda --batch-size 2048 --out "$work/score_$name" --dependency examples/aorta_three_branch_pinn/neural_pinn/field.py --dependency examples/aorta_three_branch_pinn/neural_mlp_jet.py --dependency examples/aorta_three_branch_pinn/neural10_time.py
    if ($LASTEXITCODE -ne 0) { throw "Ошибка оценки $name" }
}
~~~

В `per_frame.csv` ошибки скорости и давления записываются отдельно для каждого кадра и каждой выборки. Опорные времена — 4,10, 4,15 и 4,20 с. Основной критерий проверяется на восьми промежуточных кадрах по фиксированным точкам. Пристеночные слои оцениваются отдельно.
