# Учебное такси с радиусом 1 м

В этой версии такси, цель и препятствия представлены кругами радиуса 1 м. Движение задаёт кинематическая велосипедная модель с базой 1,60 м. Две команды водителя задают тягу или торможение и угол передних колёс. Код, веса и записи поездок взяты из коммита `b907ebb0f363e1ce5e66024d6810bb84af44d71b`, предшествующего экспериментам с увеличенным автомобилем и заносом.

На 96 стартах (32 на каждой из трёх карт) и программный контроллер, и PPO достигли цели 96 раз. Средняя поездка заняла 18,57 с у контроллера и 10,88 с у PPO. На записи среды такси ведёт программный контроллер. [Видео среды](artifacts/videos/environment.mp4) · [Видео PPO](artifacts/videos/ppo.mp4) · [Веса PPO](artifacts/ppo_checkpoint.npz) · [Результаты по картам](artifacts/evaluation/summary.csv)

## Запуск

Из корня проекта в окружении Python 3.11 выполните

```sh
cd course
python -m pip install -r requirements.txt
python src/main.py --robotaxi --map 0 --seed 10000
```

В окне W/S управляют разгоном и торможением, A/D — рулём. После закрытия окна следующие команды повторяют оценку и записывают оба видеоролика в `runs/check`. Все команды выполняются из каталога `course`.

```sh
python src/evaluate.py --out-dir runs/check/evaluation
python src/record.py --policy reference --seed 10000 --output runs/check/environment.mp4
python src/record.py --policy ppo --seed 10000 --output runs/check/ppo.mp4
```

Чтобы повторить обучение сохранённой модели, выполните `python src/train.py --seed 11 --output runs/check/training`. [Параметры обучения](artifacts/training_run.json) · [Протокол оценки](artifacts/evaluation/protocol.json)
