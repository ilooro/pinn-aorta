# Временные узлы струи и времена оценки CFD

Эксперимент сравнивает трёхветвевые PINN на 4,10–4,20 с. Для целей обучения доступны скорость и давление только в 4,10, 4,15 и 4,20 с. Внутренний узел струи — момент, для которого декодер выдаёт четыре амплитуды поправки в каждом активном пространственном узле. Между соседними временными узлами вклад струи интерполируется линейно. На концах двух интервалов поправка обращается в ноль. Время запроса поля для вычисления физической невязки можно выбирать независимо от положения этих узлов.

В основном опыте сравниваются две величины `--subdivisions`. Для 12 подынтервалов в каждой половине получаем 22 внутренних временных узла и 88 выходов декодера, для 3 подынтервалов — 4 узла и 16 выходов. Ранг кода пространственного узла остаётся равным 20. Геометрия, предписанный входной сигнал, отсчёт давления, пространственные контрольные точки и кадры оценки общие. [Исходный план](prereg.json) · [План дополнительной проверки с зазором до оценочных кадров](midpoint_prereg.json)

## Команды PowerShell

```powershell
Set-Location 'D:\projects\edu\pinn\aorta\multipinn'
$py = 'D:\venv\ao_env\Scripts\python.exe'
$pkg = 'examples.aorta_three_branch_pinn'
$jet = "$pkg.jet_time_ablation"
$work = Join-Path '../results' ('jet_time_replay_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
New-Item -ItemType Directory -Path $work -ErrorAction Stop | Out-Null
& $py -m "$jet.audit" "$work/audit.json"
```

Для диагностики одного только прореживания скрипт сохраняет выбранные строки конечного слоя обученного декодера. Вариант с 6 подынтервалами оставляет 10 внутренних узлов, вариант с 3 — четыре. Остальные тензоры исходной PINN общие для всех трёх сеток.

```powershell
& $py -m "$jet.thin" --subdivisions 6 --out "$work/thin_k6"
& $py -m "$jet.thin" --subdivisions 3 --out "$work/thin_k3"
```

Для обучения струйной ветви с новой сеткой используются исходные обученные поля опорной ветви и наклонов. У струйной ветви случайная инициализация. Первый вариант предусматривает по 12 оценок физики в каждой из 1600 итераций для каждого из 54 000 пространственных центров. Значения времени совпадают с историческим обучением 22-узловой струи. В дополнительном варианте бюджет тот же, но времена повторяются и берутся из трёх якорей и десяти середин.

```powershell
$cold = @('--cold', '--points','54000','--steps','1600','--lr','.004','--seed','20261123','--device','cuda','--subdivisions','3','--time-samples','12')
& $py -m "$pkg.neural_mlp_jet_train" "$work/jet3_cold" @cold
& $py -m "$pkg.neural_mlp_jet_train" "$work/jet3_midpoint_cold" @cold --midpoint-times
& $py -m "$jet.audit_cold_times" "$work/jet3_cold" "$work/cold_times.json"
& $py -m "$pkg.neural_mlp_jet_train" "$work/jet12_replay" --cold --points 54000 --steps 1600 --lr .004 --subdivisions 12 --time-samples 12 --seed 20261123 --device cuda
```

На совместном этапе у всех трёх ветвей параметры обновляются по разрешённым CFD-кадрам, граничным условиям, уравнениям Навье–Стокса и неразрывности. Базовый 22-узловой контроль использует исторический начальный чекпойнт струи. Из этого прогона переносится состояние генератора случайных чисел для инициализации двух общих ветвей. Формат и SHA-256 исходных весов проверяются перед каждым запуском.

```powershell
$joint = @('--mode','three','--main-rank','20','--slope-rank','10','--width','64','--steps','180','--warm-steps','40','--batch','96','--data-batch','256','--sites','2048','--seed','20261123','--lr','.00002','--physics-weight','.025','--bc-weight','.04','--wall-balanced','--outlet-gate-width','.0005','--device','cuda')
& $py -m "$pkg.neural_pinn.train" "$work/joint12_legacy_offgrid" @joint --offgrid-times
$hash12 = (Get-FileHash "$work/jet12_replay/model.pt").Hash.ToLowerInvariant()
& $py -m "$pkg.neural_pinn.train" "$work/joint12_replay_offgrid" @joint --offgrid-times --source "$work/jet12_replay/model.pt" --source-sha $hash12 --warm-cpu-rng "$work/joint12_legacy_offgrid/warm_cpu_rng.npy"
$hash3 = (Get-FileHash "$work/jet3_cold/model.pt").Hash.ToLowerInvariant()
& $py -m "$pkg.neural_pinn.train" "$work/joint3_offgrid" @joint --offgrid-times --source "$work/jet3_cold/model.pt" --source-sha $hash3 --warm-cpu-rng "$work/joint12_legacy_offgrid/warm_cpu_rng.npy"
$hashMid = (Get-FileHash "$work/jet3_midpoint_cold/model.pt").Hash.ToLowerInvariant()
& $py -m "$pkg.neural_pinn.train" "$work/joint3_midpoint" @joint --midpoint-times --source "$work/jet3_midpoint_cold/model.pt" --source-sha $hashMid --warm-cpu-rng "$work/joint12_legacy_offgrid/warm_cpu_rng.npy"
```

Для остановки и возобновления обучения сохраните ту же команду, исходники и параметры. К первому запуску добавьте `--stop-after 2`; затем повторите его с `--resume` вместо `--stop-after 2`. Итоговую полную сеть можно вычислять в произвольное время между кадрами.

```powershell
$run = "$work/joint3_midpoint"
& $py -m "$pkg.neural10_infer" --checkpoint "$run/model.pt" --loader "${pkg}.neural_pinn.field:load_model" --verify-autonomy --point .00203528 .00166108 -.0751883 4.1193 --device cpu --out "$run/probe.npy"
foreach ($name in 'thin_k6','thin_k3','joint12_legacy_offgrid','joint12_replay_offgrid','joint3_offgrid','joint3_midpoint') {
    & $py -m "$pkg.neural10_eval" --checkpoint "$work/$name/model.pt" --config "$work/$name/config.json" --loader "${pkg}.neural_pinn.eval_geometry:load_model" --name $name --device cpu --batch-size 2048 --out "$work/${name}_score"
}
$base = '../results/neural_pinn_20261123/compact20_wall180_score'
& $py -m "$jet.compare" --score original $base --score thin6 "$work/thin_k6_score" --score thin3 "$work/thin_k3_score" --score clock12 "$work/joint12_legacy_offgrid_score" --score trained12 "$work/joint12_replay_offgrid_score" --score trained3 "$work/joint3_offgrid_score" --score midpoint "$work/joint3_midpoint_score" --out "$work/comparison.csv" --audit "$work/audit.json" --figure "$work/comparison.png"
```

Оценщик работает отдельным процессом после заморозки чекпойнта. Основной критерий — обе относительные ошибки строго ниже 10% на каждом из восьми кадров в 23 410 точках просвета. Оценки в 100 000 точках проекции и 2560 зарезервированных вершинах у стенки, в том числе по пяти слоям, сохраняются в CSV. Все восемь скрытых кадров уже использовались при разработке. В исходном каталоге CFD между этими временами дополнительных полей нет.
