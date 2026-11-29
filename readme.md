# Робо-такси на JAX

**Ivan Lokhmotov · AAI-03 · i.lokhmotov@innopolis.university**

Я хотел, чтобы такси быстро доезжало до цели и по дороге проходило повороты боком. Для увеличенной машины я с нуля обучил отдельную PPO на полигоне, а затем перенёс её веса на городские карты. В ролике слева едет моя основная модель «Длительность», справа — «Длительность и угол». Они стартуют одновременно при одинаковом трафике. [Смотреть обе модели на трёх картах (43 с)](artifacts/drift_angle/videos/all-maps.mp4)

**«Длительность»** получает 18 баллов за секунду управляемого заноса, пока машина продвигается по повороту. За финиш она получает ещё 55 баллов. На трёх картах она доехала **192 раза из 192**. В среднем поездка заняла **10,81 с**, из них **4,80 с** машина провела в заносе. [Как засчитывался занос](reports/sustained-drift.md) · [Результаты заездов](artifacts/drift_angle/evaluation/summary.csv)

Потом мне захотелось, чтобы машину сильнее закладывало боком. Я взял веса «Длительности» и добавил награду за угол между носом машины и направлением её движения. У модели **«Длительность и угол»** средний угол кузова в заносе вырос с **23,37° до 34,17°**. Все 192 поездки снова закончились у цели. Среднее время до финиша выросло до **12,07 с** — на **1,26 с**. [Как измерялся угол](reports/drift-angle.md)

| Отчёт | Реализация и веса |
|---|---|
| [1. Колёсная база и управление](reports/environment.md) | [Среда на JAX](course/src/env/robotaxi.py) |
| [2. Как научить PPO доезжать в заносе](reports/learning.md) | [Модель «Длительность»](artifacts/sustained_drift/ppo_drift.npz) · [Модель «Длительность и угол»](artifacts/drift_angle/ppo_drift.npz) |

## Запуск

**Посмотреть основную PPO «Длительность» на трёх картах**

~~~powershell
.\.venv\Scripts\python.exe src\main.py --ppo-model duration --seed 88300
~~~

**Управлять машиной с клавиатуры** (W/S — педаль, A/D — руль, пробел — тормоз, Shift — ручник)

~~~powershell
.\.venv\Scripts\python.exe src\main.py --drift --map 0 --seed 88300
~~~

## Повтор результатов

Для нового клона в PowerShell создайте окружение командой `py -3.11 -m venv .venv` и установите зависимости командой `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Команды ниже выполняются в этом окружении.

~~~sh
python src/evaluate_drift_duration.py --output-dir runs/check-duration/evaluation
python src/evaluate_drift_angle.py --output-dir runs/check-drift/evaluation
python src/watch_drift_duration.py --angle --all-maps --seed 88300 --verify-episodes runs/check-drift/evaluation/episodes.csv --output runs/check-drift/all-maps.mp4
python -m pytest -q
cd course
python src/evaluate.py --out-dir ../runs/check-course/evaluation
~~~

Первые две команды воспроизводят проверки длительности и угла. Третья записывает синхронный ролик и сверяет заезды с результатами второй проверки. Последняя команда оценивает обычную учебную PPO и контроллеры. [Учебная среда и веса](course/README.md) · [Обучение на длительность](artifacts/sustained_drift/TRAINING.md) · [Дообучение на угол](artifacts/drift_angle/TRAINING.md)

В основу среды легли планировки, интерфейс `BaseEnv` и навигатор учебного репозитория InnoRL. Опыты с увеличенной колёсной базой, предшествовавшие дрифту, собраны в технических заметках. [Исходный проект InnoRL](https://github.com/InnoRL/IAEML-assignment/tree/1056d711e166747cc485725e31f2535967b030dd) · [Геометрия увеличенного такси](reports/kinematics-notes.md) · [PPO на увеличенном такси без бокового скольжения](reports/kinematic-ppo-notes.md)
