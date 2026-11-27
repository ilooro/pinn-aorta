"""Summarize inspected complete development runs, preserving per-frame decisions."""
import argparse
import csv
from pathlib import Path

from ..neural10_data import read_json


METHODS={
    "jointA":"4 временных узла струи, физика на опорах и между временами оценки",
    "jointA12":"Те же шумные опоры, 22 внутренних узла и распределённые по времени физические проверки",
    "jointBs":"Совместное сглаживание трёх опор, пространственное усреднение ускорения и уменьшение амплитуды наклонов",
    "jointCsol":"Давление на 2,28 мм, штраф за дивергенцию временных поправок, локальная струя",
    "jointWeakCsol":"Те же опоры и наклоны, пространственно усреднённая невязка струи",
    "jointE0sol":"Как Csol с дополнительным штрафом за дивергенцию на опорных полях скорости",
    "jointWeakE0sol":"Те же опоры E0sol, локальная струя с пространственным усреднением невязок",
    "jointWeakWholeE":"Те же опоры E0sol, 83 568 центров по всему сосуду, 2400 шагов ветви струи",
    "jointPoissonC":"Дообучение WeakCsol с невязкой уравнения Пуассона для давления",
    "jointPoissonControlC":"Парный контроль дообучения с нулевым весом невязки Пуассона",
    "jointWeakFsol":"Локальная струя, усреднённая невязка, увеличенное число шумных наблюдений на тех же опорах",
    "jointWeakWholeF":"Усреднённая невязка по всему сосуду, увеличенное число шумных наблюдений",
    "jointRegionalE":"Один декодер струи с отдельной инициализацией центральной области и периферии, затем совместное физическое обучение",
    "jointFluxE":"Дополнительное условие на интеграл скорости по сечениям согласно заданному расходу",
    "jointFluxF":"Условие на расход в четырёх сечениях после обучения локальной поправки на расширенной выборке F",
    "jointWeakFineG":"Мелкая решётка струи 1,05 мм и радиус усреднения 1,15 мм при 2400 шагах, давление с решётки 1,14 мм",
    "jointFluxWholeF":"Условие на расход в четырёх сечениях после обучения поправки во всём объёме на выборке F",
    "jointFluxDenseF":"Условие на расход по плотной серии поперечных сечений после обучения локальной поправки F",
    "jointWeakWideF":"Радиус усреднения невязки 2,1 мм и 192 соседа при том же бюджете 1600 + 180 шагов, данные F",
    "jointWeakIntegralF":"Данные F. Глобальные временные моды оценены по интегралам уравнения импульса между опорами. Локальная нейросеть обучена по пространственно усреднённым невязкам",
    "jointFluxDenseWholeE":"Калибровка PINN для всего просвета на данных E по заданному расходу в 16 сечениях, построенных по геометрии стенки, с последующим совместным физическим обучением",
    "jointCurlF":"На данных F к слабой невязке импульса добавлен тест на её вихревую составляющую с весом 0,3 в 5470 внутренних окрестностях радиуса 1,35 мм",
}


def make(run,selected,out):
    lines=["# Журнал замороженных кандидатов","",
           "Здесь приведены завершённые оценки на 23 410 зарегистрированных объёмных точках. Решение по кадру использует обе исходные покадровые ошибки до округления. Все восемь скрытых времён использовались при разработке. Чистые значения скрытых полей открывал только вычислитель метрик.",
           "","| Вариант | Изменения | Макс. U, % | Макс. p, % | Прошли из 8 | Кадры вне порога, с |",
           "|:---|:---|---:|---:|---:|:---|"]
    for name in dict.fromkeys([*METHODS,selected]):
        score=run/(name+"_score")
        if not (score/"decision.json").is_file():
            continue
        with (score/"per_frame.csv").open(newline="",encoding="utf-8-sig") as f:
            rows=[r for r in csv.DictReader(f) if r["model"]!="C" and r["subset"]=="hidden" and r["dataset"]=="native_lumen" and r["band"]=="all"]
        if len(rows)!=8:
            raise ValueError(f"Incomplete results for {name}")
        record=read_json(score/"freeze.json")
        failed=[r["time_s"].replace(".",",") for r in rows if max(float(r[k]) for k in ("U_pct","p_pct"))>=10]
        nums=[f"{max(float(r[c]) for r in rows):.3f}".replace(".",",") for c in ("U_pct","p_pct")]
        lines.append("| "+" | ".join([name, METHODS.get(name,"Выбранный вариант, конфигурация в каталоге модели"),
                     *nums,str(8-len(failed)),", ".join(failed) if failed else "—"])+" |")
        if record["checkpoint"]["sha256"]!=read_json(run/name/"freeze.json")["model_sha256"]:
            raise ValueError("The scored checkpoint differs from the training freeze")
    lines.extend(["",f"Выбран один чекпойнт `{selected}`. Результаты моделей C и трёхветвевой PINN на чистых опорах приведены в `metrics_ru.md`.",""])
    if selected=="jointCurlF" and (run/"jointFluxDenseF_score"/"decision.json").is_file():
        lines.extend(["Вариант jointFluxDenseF оценили после выбора jointCurlF, и его результат не влиял на выбор чекпойнта.",""])
    with out.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("selected")
    p.add_argument("out",type=Path)
    a=p.parse_args()
    make(a.run,a.selected,a.out)
