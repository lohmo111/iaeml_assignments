# Робо-такси на JAX

**Ivan Lokhmotov · AAI-03 · i.lokhmotov@innopolis.university**

Сначала я обучил обычную PPO доезжать до цели. Для увеличенной машины я обучил отдельную PPO с нуля проходить повороты в заносе на полигоне. Её веса я перенёс в город, где машина училась доезжать до цели в трафике. При дальнейшем обучении я добавил награду сначала за длительность заноса, а затем и за его угол.

| Отчёт | Реализация и веса |
|---|---|
| [1. Колёсная база и управление](reports/environment.md) | [Среда на JAX](course/src/env/robotaxi.py) |
| [2. Как научить PPO доезжать в заносе](reports/learning.md) | [Учебные веса](course/artifacts/ppo_checkpoint.npz) · [Финальные дрифт-веса](artifacts/drift_angle/ppo_drift.npz) |

На видео слева едет Pure Pursuit, справа — финальная дрифт-PPO. У них одна и та же машина с боковым скольжением шин, одинаковые старты и трафик. На трёх картах PPO доехала 192 раза из 192, Pure Pursuit — 190. На 190 общих финишах поездка заняла в среднем **12,05 с у PPO и 17,98 с у Pure Pursuit**. PPO потребовалось на 5,93 с (33%) меньше времени. У этого Pure Pursuit целевая скорость на прямой ограничена 4 м/с. [Синхронное видео на трёх картах](artifacts/drift_angle/pure_pursuit/all-maps.mp4) · [Время и скорость по картам](artifacts/drift_angle/pure_pursuit/paired.csv)

В учебных записях обычная PPO и программный контроллер ездят на одной кинематической модели без бокового скольжения. Оба доехали 96 раз из 96. В отдельном дрифт-эксперименте после добавления награды за угол средний угол кузова в заносе вырос с 23,37° до 34,17°, а среднее время до финиша — с 10,81 до 12,07 с. [Учебные результаты](course/artifacts/evaluation/summary.csv) · [Дрифт по каждой карте](artifacts/drift_angle/evaluation/summary.csv)

## Запуск

**Посмотреть готовую дрифт-PPO на трёх картах**

~~~powershell
.\.venv\Scripts\python.exe src\main.py --ppo-drift-time --all-maps --seed 88300
~~~

**Управлять машиной с клавиатуры** (W/S — педаль, A/D — руль, пробел — тормоз, Shift — ручник)

~~~powershell
.\.venv\Scripts\python.exe src\main.py --drift --map 0 --seed 88300
~~~

## Повтор результатов

Для нового клона в PowerShell создайте окружение командой `py -3.11 -m venv .venv` и установите зависимости командой `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. Команды ниже выполняются в этом окружении.

~~~sh
python src/compare_city_drivers.py --output-dir runs/compare-drivers
python src/evaluate_drift_angle.py --output-dir runs/check-drift/evaluation
python -m pytest -q
cd course
python src/evaluate.py --out-dir ../runs/check-course/evaluation
~~~

Первая команда записывает синхронное видео и сохраняет результаты 192 парных заездов. Вторая сравнивает финальную дрифт-PPO с предыдущей моделью. Последняя проверяет обычную PPO, программный контроллер и случайное управление. [Учебная среда](course/README.md) · [Обучение дрифт-модели](artifacts/drift_angle/TRAINING.md) · [Измерение угла и запись сравнения](reports/drift-angle.md)

В основу среды легли планировки, интерфейс `BaseEnv` и навигатор учебного репозитория InnoRL. Опыты с увеличенной колёсной базой, предшествовавшие дрифту, собраны в технических заметках. [Исходный проект InnoRL](https://github.com/InnoRL/IAEML-assignment/tree/1056d711e166747cc485725e31f2535967b030dd) · [Геометрия увеличенного такси](reports/kinematics-notes.md) · [PPO на увеличенном такси без бокового скольжения](reports/kinematic-ppo-notes.md)
