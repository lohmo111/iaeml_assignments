# IAEML · Робо-такси на JAX

Два эксперимента на трёх городских картах. Первый проверяет, как машина разгоняется, тормозит и поворачивает. Во втором водитель учится управлять ускорением и рулём по данным навигатора и 16 лучам лидара.

| Задание | Отчёт | Результат |
|---|---|---|
| 1. Среда и модель автомобиля | [Уравнения, наблюдения и награда](reports/environment.md) | [Три поездки контроллера, MP4](artifacts/videos/environment.mp4) |
| 2. Обучение с подкреплением | [Методика, проверка и результаты PPO](reports/learning.md) | [Веса модели](artifacts/ppo_checkpoint.npz) · [Три поездки PPO, MP4](artifacts/videos/ppo.mp4) · [Результаты по поездкам](artifacts/evaluation/episodes.csv) |

**Результат.** На 96 отложенных стартах основной PPO и программный контроллер достигли цели в 96 случаях каждый. Их среднее время до цели составило 10,88 и 18,57 секунды симуляции соответственно. Случайное управление дало 49 столкновений и 47 тайм-аутов. Оба независимых повтора обучения также набрали 96/96. У основной модели подмена показаний лидара максимальной дальностью привела к двум столкновениям на карте 1. [Основное сравнение](artifacts/evaluation/summary.csv) · [Опыт с лидаром](artifacts/ablation/summary.csv)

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

W или ↑ дают газ, S или ↓ тормозят, A/D или стрелки ←/→ управляют рулём. R переходит к следующему старту. Esc закрывает окно. Вызов без флага `--robotaxi` открывает исходный пример курса.

## Запуск на Kaggle с двумя T4

Импортируйте ноутбук, выберите **Settings → Accelerator → GPU T4 ×2** и подключите архив проекта как приватный входной датасет. Для первой установки CUDA-зависимостей включите Internet. Одна карта обучает модели с начальными числами 11 и 47, вторая параллельно обучает модель 29. Ноутбук сохраняет реальные времена и результат каждой модели на 96 контрольных стартах в `/kaggle/working`. [Ноутбук для Kaggle](notebooks/kaggle_t4x2.ipynb)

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
