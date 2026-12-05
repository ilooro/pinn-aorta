# PINN аорты по трём кадрам

**Один и тот же рецепт работает на чистых и шумных наблюдениях.** На чистом CFD максимальные ошибки в просвете составили 8,955% для скорости и 7,072% для давления. При синтетическом шуме 25% обе реализации прошли восемь кадров, при 50% скорость превысила порог. В пристеночном слое 10–500 мкм максимальная ошибка скорости чистой модели составила 16,707%.

Веса передаются отдельно в каталогах `artifacts/simplified_20261201/clean/` и `artifacts/simplified_20261201/noise25_seed20261201/`.

[Конфигурация обучения](recipe.json) · [Результаты по каждому кадру](results/RESULTS_RU.md) · [Этапы и абляции](EXPERIMENT_RU.md)

![Ошибки по кадрам и уровням шума](results/accuracy.png)

## Инференс

Команды выполняются в PowerShell на этом компьютере. Запрос задаётся в метрах и секундах. Модель возвращает `u,v,w` в м/с и кинематическое давление `p/ρ` в м²/с². Область применимости — исходная геометрия и интервал [4,10, 4,20] с.

```powershell
Set-Location D:\projects\edu\pinn\aorta\multipinn
$py = 'D:\venv\ao_env\Scripts\python.exe'
$m = 'examples.aorta_three_branch_pinn'
$art = 'artifacts/simplified_20261201'
$work = '../results/repeat_simplified'
& $py -m "$m.neural10_infer" --checkpoint "$art/clean/model.pt" --loader "${m}.simplified.field:load_model" --point .00203528 .00166108 -.0751883 4.165 --out "$work/probe.npy" --verify-autonomy
```

Для массива формы `N × 4` замените `--point ...` на `--input xyzt.npy`. В проверенном примере модель вернула приблизительно `[-0.017918, 0.009822, -0.0000473, 1.604664]`. Инференс берёт геометрию, входную волну и обученные коэффициенты из одного файла. [Проверка доступа к файлам](../../../artifacts/simplified_20261201/clean/inference.json)

## Подготовка и обучение

`prepare` читает `inner/source_4.10.vtu`, `source_4.15.vtu` и `source_4.20.vtu` из локального каталога `../plots/source_dense_4.10_4.20`. Порядок точек, идентификаторы, контрольные суммы полей и геометрии проверяются. Для обучения нужен независимый входной закон в `../data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties`. Геометрия точек наблюдения поставляется в `artifacts/simplified_20261201/geometry`. Зарегистрированные пространственные трафареты находятся в локальном каталоге `artifacts/neural10_20261120`.

```powershell
& $py -m "$m.simplified.prepare" "$work/clean/data" --level 0
& $py -m "$m.simplified.fit" "$work/clean/data" "$work/clean/train"
& $py -m "$m.simplified.evaluate" "$work/clean/train/final/model.pt" "$work/clean/final_score"

& $py -m "$m.simplified.prepare" "$work/p25s01/data" --level .25 --seed 20261201
& $py -m "$m.simplified.fit" "$work/p25s01/data" "$work/p25s01/train"
& $py -m "$m.simplified.evaluate" "$work/p25s01/train/final/model.pt" "$work/p25s01/final_score"
```

Процент шума и его seed нужны только генератору синтетических наблюдений. При наличии собственных измерений в той же геометрии передайте в `fit` каталог в формате [загрузчика](../noisy_anchors/data.py) с тремя массивами `uvwp`, совпадающими `point_id`, геометрией и SHA-256 в `manifest.json`. `fit` использует только этот пакет, физические условия и одну [конфигурацию](recipe.json). Выход — `train/final/model.pt`. Промежуточные модели позволяют проследить происхождение весов. CUDA используется на физических этапах, CPU — для финальных 18 обновлений, как в проверенной конфигурации.

Для импорта готовых измерений достаточно трёх файлов `frame_410.npz`, `frame_415.npz` и `frame_420.npz`. В каждом нужны `point_id` и `uvwp` размера N × 4, на одной из двух зарегистрированных геометрий. Порядок строк может различаться. На seed 20261201 при 25% такой импорт побитово воспроизвёл все семь файлов пакета, включая манифест. В этой команде чистые поля не читаются.

```powershell
& $py -m "$m.simplified.observations" ./my_measurements "$work/measured/data"
& $py -m "$m.simplified.fit" "$work/measured/data" "$work/measured/train"
```

## Повтор сравнения

```powershell
& $py -m "$m.simplified.evaluate" "$art/clean/model.pt" "$work/score_packaged"
& $py -m "$m.simplified.evaluate" ../results/neural_pinn_20261123/compact20_wall180/model.pt "$work/score_original" --original
& $py -m "$m.simplified.study" ../results/repeat_simplified_study
```

Последняя команда воспроизводит восемь наборов, обе модели и сводит таблицы в `report`. Для одной пары можно добавить `--cases p25s01`. Используйте новый выходной каталог для новой оценки. Референсы скрытых кадров открывает отдельный скрипт после фиксации весов. Подробные данные текущего опыта находятся в `../results/simpler_20261201`. [Все выборки, кадры и полосы у стенки](results/paired_metrics.csv) · [Цепочки хешей восьми опытов](results/lineage.json)
