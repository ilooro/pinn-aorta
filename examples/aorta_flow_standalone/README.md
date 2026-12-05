# Aorta Flow

Модель восстанавливает `(u, v, w, p/ρ)` по `(x, y, z, t)` внутри заданной геометрии аорты. Координаты задаются в метрах, время в секундах от 4,10 до 4,20. Скорость измеряется в м/с, кинематическое давление в м²/с².

Распакуйте архив с данными и весами в каталог `examples/aorta_flow_standalone/`. Должны появиться каталоги `data/train`, `data/evaluation` и `weights`. Откройте терминал в этом каталоге для выполнения команд. Проверенное окружение — Python 3.13 и PyTorch 2.7.1. Для обучения на NVIDIA установите сборку PyTorch с поддержкой CUDA.

```sh
python -m pip install -r requirements.txt
python -m aorta_flow.predict --point 0.00203528 0.00166108 -0.0751883 4.165
python -m aorta_flow.predict --input xyzt.npy --out uvwp.npy
```

Оба массива имеют форму `N × 4`. Для полного обучения по наблюдениям 4,10, 4,15 и 4,20 с и оценки сохранённых весов:

```sh
python -m aorta_flow.train --out runs/full
python -m aorta_flow.evaluate --model runs/full/model.pt --out metrics.csv
```

Для обучения последней стадии с готовым пространственным полем:

```sh
python -m aorta_flow.train --background weights/background.pt --out runs/decoder
```

Команда оценки без `--model` использует `weights/model.pt`. В CSV записывается относительная ошибка L2 в процентах по области и времени.
