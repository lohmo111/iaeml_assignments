# IAEML · Робо-такси на JAX

Два задания в одном репозитории на трёх городских картах. Первое проверяет движение двухосного такси вперёд и назад, поворот передних колёс и торможение. Во втором водитель обучается с подкреплением по данным навигатора и 16 лучам лидара и сам выбирает тягу и руль.

Эта версия моделирует увеличенную машину с колёсной базой 3,20 м и колеёй 1,48 м. В учебном условии все объекты имеют радиус 1 м. В этом варианте радиус такси равен 2 м, у остальных объектов он равен 1 м.

В ветке `experiment/sustained-drift` PPO учится доезжать, удерживать занос и проходить повороты под большим углом. Команда `python src/main.py --ppo-drift-time --all-maps --seed 88300` показывает карты 0, 1 и 2 подряд. На экране видны текущий угол кузова и время в заносе. Чтобы посмотреть прежнюю модель с наградой за длительность, добавьте `--duration-only`. Для одной карты укажите, например, `--map 1`. [Видео сравнения на трёх картах](artifacts/drift_angle/videos/all-maps.mp4) · [Как измеряется угол и что дало обучение](reports/drift-angle.md) · [Предыдущий эксперимент с длительностью](reports/sustained-drift.md)

В экспериментальной ветке `experiment/tire-slip` можно посмотреть, как обученная PPO входит в поворот с ручником и выравнивает машину. Команда `python src/main.py --ppo-drift --map 0 --seed 54000` открывает первую городскую карту. Для ручного управления используйте `--drift`. Длительность нажатия W/A/S/D регулирует тягу и руль, пробел тормозит обеими осями, Shift включает задний ручник. [Три городских заезда PPO](artifacts/drift_policy/streets/trained/city.mp4) · [Один поворот с ручником и без](artifacts/drift_policy/videos/tight-right-91000.mp4) · [Обучение и результаты](reports/drift-ppo.md) · [Физика машины](reports/tire-slip.md)

Материалы двух учебных заданий используют исходный режим `--robotaxi`.

| Задание | Отчёт | Результат |
|---|---|---|
| 1. Среда и модель автомобиля | [Уравнения, наблюдения и награда](reports/environment.md) | [Три поездки контроллера, MP4](artifacts/videos/environment.mp4) |
| 2. Обучение с подкреплением | [Методика, проверка и результаты PPO](reports/learning.md) | [Веса модели](artifacts/ppo_checkpoint.npz) · [Три поездки PPO, MP4](artifacts/videos/ppo.mp4) · [Результаты по поездкам](artifacts/evaluation/episodes.csv) |

На 96 одинаковых стартах основная модель PPO достигла цели 91 раз и пять раз столкнулась. Программный контроллер прошёл все 96 поездок. На 91 старте, где доехали оба, среднее время и длина пути составили 10,95 с и 60,60 м у PPO, 18,48 с и 62,43 м у контроллера. Случайное управление дало 38 столкновений и 58 тайм-аутов. Если подать той же модели PPO максимальную дальность на всех лучах лидара, она достигает цели 71 раз и сталкивается 25 раз. [Основное сравнение](artifacts/evaluation/summary.csv) · [Опыт с лидаром](artifacts/ablation/summary.csv)

## Быстрый запуск

Проверенная конфигурация — Python 3.11 и JAX на CPU. Команды выполняются из корня репозитория.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe src/evaluate.py --out-dir runs/check/evaluation
~~~

Четвёртая команда загружает поставляемые веса и сравнивает три политики на 96 одинаковых стартах для каждой. На Linux или macOS в командах выше путь к интерпретатору виртуального окружения имеет вид `.venv/bin/python`. Далее `python` обозначает интерпретатор этого окружения.

Для ручного управления на карте 2 выполните

~~~bash
python src/main.py --robotaxi --map 2 --seed 10000
~~~

W/↑ задают передний ход. S/↓ при движении вперёд тормозят, а после остановки включают задний ход. Пробел останавливает машину в обоих направлениях и удерживает её на месте. A/D или ←/→ поворачивают передние колёса. R переходит к следующему старту, Esc закрывает окно. Вызов без флага `--robotaxi` открывает исходный пример курса.

Пунктир показывает рассчитанный навигатором маршрут, бирюзовый след — движение центра такси. На панели справа видны фактические углы колёс и направление движения. Чтобы увидеть, как работает рулевой привод, удерживайте A на стоящей машине. Колёса доходят до левого упора за два шага (0,30 с), а кузов остаётся на месте.

## Воспроизведение материалов

~~~bash
python src/train.py --seed 11 --output runs/reproduction
python src/evaluate.py --checkpoint runs/reproduction/ppo_checkpoint.npz --out-dir runs/reproduction/evaluation
python src/evaluate.py --policies ppo_no_lidar --checkpoint runs/reproduction/ppo_checkpoint.npz --out-dir runs/reproduction/ablation
python src/record.py --policy reference --seed 10000 --output runs/reproduction/environment.mp4
python src/record.py --policy ppo --seed 10000 --checkpoint runs/reproduction/ppo_checkpoint.npz --output runs/reproduction/ppo.mp4
python src/figures.py --artifacts runs/reproduction
python src/benchmark.py --output runs/reproduction/benchmark.json
~~~

Переобучение с теми же параметрами и начальными числами воспроизводит протокол. Численные различия между версиями XLA и устройствами могут накопиться в ходе обучения. Для проверки именно приложенной политики используйте команду быстрого запуска и контрольную сумму весов из протокола. [Конфигурация обучения](artifacts/training_run.json) · [Протокол оценки](artifacts/evaluation/protocol.json)

Основа проекта — учебный репозиторий InnoRL, коммит `1056d71`. Исходные планировки, базовые структуры и пример преподавателя сохранены в репозитории. [Исходный проект](https://github.com/InnoRL/IAEML-assignment/tree/1056d711e166747cc485725e31f2535967b030dd)

<details>
<summary>Исходное описание учебного репозитория на английском</summary>

# IAEML - Assignment

This repository was specifically designed to practice and implement the concepts covered in IAEML course at Innopolis University. [Vehicular automation](https://en.wikipedia.org/wiki/Vehicular_automation) is a notable challenging domain where these concepts can be applied.

Specifically, in this repository we have a simple 2D environment with an agent, destination and obstacles to avoid. The obstacles can be either static or moving. For simplicity, all objects are modeled as circles with radius $r=1$.

`tasks.py` comes in handy when we want to train something like meta-learning.

`base.py` defines an environment which models core elements required in self-driving cars:

- Perception is modeled as $M$ evenly fanned rays casted from the center of the agent.
- Navigation is solved using a dynamic programming algorithm fully executed on a device.

The environment has the following interface

- `init_params()` prepares `env_params` and `init_state`.
- `reset()` can be used to set `env_state` back to `env_state`.
- `step()` executes one step of the simulation.
- `get_observation()` returns the "point-of-view" of the agent.

Notably, `BaseEnv` is just a struct with functions that operates on `BaseEnvState` and takes `BaseEnvParams` as static arguments. Static arguments are "baked" into a function using `jax.jit()` decorator.

One limitation at the moment is that sampling a new task will always result in recompiling the environment functions since it changes the content of `env_params` and shapes in `env_state`. The latter can be solved by forcing all maps to be of the same shape.

`base.py` does not implement a model of vehicle dynamics.

You can play it

```bash
python src/main.py
```

There are some issues with JAX on OSX. This solves it

```bash
JAX_PLATFORM_NAME=cpu python src/main.py
```

...

---

Tested with python 3.11, Ubuntu 24.04 adm64 on Oct 20, 2025.

</details>
