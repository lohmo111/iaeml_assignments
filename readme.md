# Робо-такси на JAX

**Ivan Lokhmotov · AAI-03 · i.lokhmotov@innopolis.university**

Сдача двух заданий IAEML. В [учебной версии](course/) такси, препятствия и цель имеют радиус 1 м. Эксперимент в корне проекта использует увеличенное такси радиуса 2 м. На нём PPO училась доезжать до цели, удерживать занос и проходить повороты под большим углом.

| Отчёт | Запись поездок | Реализация и веса |
|---|---|---|
| [1. Колёсная база и управление](reports/environment.md) | [Программный контроллер на трёх учебных картах](course/artifacts/videos/environment.mp4) | [Среда на JAX](course/src/env/robotaxi.py) |
| [2. Как научить PPO доезжать в заносе](reports/learning.md) | [Обычная PPO](course/artifacts/videos/ppo.mp4) · [Сравнение дрифт-моделей на трёх картах](artifacts/drift_angle/videos/all-maps.mp4) | [Учебные веса](course/artifacts/ppo_checkpoint.npz) · [Финальные дрифт-веса](artifacts/drift_angle/ppo_drift.npz) |

В учебной среде программный контроллер и PPO прошли по 96 из 96 поездок. В дрифт-эксперименте обе политики дошли до цели на 192 из 192 одинаковых стартов. После добавления награды за угол средний угол кузова в заносе вырос с 23,37° до 34,17°, а среднее время до финиша — с 10,81 до 12,07 с. [Учебные результаты](course/artifacts/evaluation/summary.csv) · [Дрифт по каждой карте](artifacts/drift_angle/evaluation/summary.csv)

## Запуск

Проверено на Python 3.11 и JAX на CPU. Из корня свежего клона в PowerShell выполните

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\main.py --ppo-drift-time --all-maps --seed 88300
~~~

Последняя команда открывает финальную дрифт-модель и по очереди показывает карты 0, 1 и 2. Добавьте `--duration-only`, чтобы на тех же стартах посмотреть модель с наградой только за длительность заноса. Для ручного вождения выполните `python src/main.py --drift --map 0 --seed 88300`. W/S управляют педалью, A/D — рулём, пробел включает рабочий тормоз, Shift — задний ручник.

На Linux и macOS окружение создаётся командой `python3.11 -m venv .venv`. Интерпретатор находится в `.venv/bin/python`. В примерах ниже и в отчётах `python` означает интерпретатор созданного окружения.

## Повтор результатов

~~~sh
python src/evaluate_drift_angle.py --output-dir runs/check-drift/evaluation
python -m pytest -q
cd course
python src/evaluate.py --out-dir ../runs/check-course/evaluation
~~~

Первая команда сравнивает приложенные дрифт-веса и предыдущую модель на 64 стартах каждой карты. Последняя проверяет обычную PPO, программный контроллер и случайное управление. Для записи видео и повторного обучения приведены отдельные команды. [Учебная среда](course/README.md) · [Обучение дрифт-модели](artifacts/drift_angle/TRAINING.md) · [Измерение угла и запись сравнения](reports/drift-angle.md)

В основу среды легли планировки, интерфейс `BaseEnv` и навигатор учебного репозитория InnoRL. Опыты с увеличенной колёсной базой, предшествовавшие дрифту, собраны в технических заметках. [Исходный проект InnoRL](https://github.com/InnoRL/IAEML-assignment/tree/1056d711e166747cc485725e31f2535967b030dd) · [Геометрия увеличенного такси](reports/kinematics-notes.md) · [PPO на увеличенном такси без бокового скольжения](reports/kinematic-ppo-notes.md)
