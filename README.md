# PandaPickCube — лабораторные работы № 1 и № 2

**Студент:** Наумов Александр Олегович  
**Группа:** ИДБ-23-12  
**Вуз:** МГТУ «СТАНКИН»  
**Дисциплина:** «Применение методов машинного обучения в информационно-обоснованных решениях»

Репозиторий содержит материалы собственного запуска: обучение PPO-политики в Google Colab, инференс в CPU Docker-окружении, чекпоинты, журналы, видео и измерения Success Rate (SR).

## Состав репозитория

- `reports/ЛР1_PandaPickCube_Наумов.docx` — отчёт по лабораторной работе № 1;
- `reports/ЛР2_PandaPickCube.docx` — отчёт по лабораторной работе № 2;
- `logs/my_first_run/` — 21 чекпоинт, конфигурация, TensorBoard-журнал, видео и журналы экспериментов;
- `screenshots/vnc_desktop.png` — собственный скриншот рабочей среды noVNC;
- `screenshots/training_curve.png` — график награды по фактическому журналу обучения;
- `train_naumov.ipynb`, `resume_naumov.ipynb` — использованные Colab-блокноты;
- `environment/Dockerfile.cpu` — CPU-окружение с закреплёнными совместимыми версиями зависимостей.

## Лабораторная работа № 1

### 1. Подготовка среды

Исходный проект курса:

```bash
git clone https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git ap-physicalai-1
cd ap-physicalai-1
```

На компьютере без локальной GPU применён смешанный вариант: обучение в Google Colab, инференс и визуализация в CPU Docker. Интерфейс noVNC открыт по адресу `http://localhost:6080/vnc.html`.

Проверка сцены внутри контейнера:

```bash
python3 panda_teleop.py
```

![Рабочая среда noVNC](screenshots/vnc_desktop.png)

### 2. Обучение и чекпоинты

Использованы алгоритм **PPO**, `max_iterations = 1000`, `save_interval = 50`. В `logs/my_first_run/` находятся:

- `config.json`;
- `events.out.tfevents.1797609329.025f698a9c13.6096.2`;
- `model_0.pt`, `model_50.pt` … `model_950.pt`;
- фактический финальный чекпоинт `model_999.pt` — 4 798 938 байт.

Всего сохранён **21 чекпоинт**. Имя `model_999.pt` соответствует индексу последней итерации runner при 1000 итерациях обучения.

По тегу `Training/mean_reward` собственного TensorBoard-журнала:

- финальное значение на шаге 999: **1290,98**;
- максимум: **1378,52** на шаге 925;
- порог курса 1100 превышен.

![График средней награды](screenshots/training_curve.png)

### 3. Инференс финального чекпоинта

Интерактивный просмотр через VNC:

```bash
python3 inference.py --checkpoint logs/my_first_run/model_999.pt
```

Запись видео:

```bash
python3 inference.py --checkpoint logs/my_first_run/model_999.pt \
  --record logs/my_first_run/video.mp4 --episodes 10
```

[Видео инференса model_999.pt](https://github.com/shuriknaum2005-lgtm/ap-physicalai-1/blob/main/logs/my_first_run/video.mp4)

Первые пять эпизодов базового прогона:

| Эпизод | Reward | Результат | Финальная ошибка |
|---:|---:|---|---:|
| 1 | 1454,50 | успех | 0,013 м |
| 2 | 1463,82 | успех | 0,028 м |
| 3 | 1482,91 | успех | 0,012 м |
| 4 | 1262,88 | успех | 0,033 м |
| 5 | 1538,56 | успех | 0,004 м |

### 4. Мини-эксперименты

Во всех сериях использованы один и тот же `model_999.pt`, `seed = 42` и 10 эпизодов. **SR — доля эпизодов с финальным расстоянием куба до цели менее 0,05 м.** Число захватов журналируется отдельно и не заменяет SR.

#### Эксперимент 1 — in-domain

```bash
python3 inference.py --checkpoint logs/my_first_run/model_999.pt \
  --record logs/my_first_run/exp1_indomain.mp4 --episodes 10
```

Результат: `base_SR = 10/10`, средняя награда **1449,67**. Целевой SR для следующих серий — примерно 5/10.

#### Эксперимент 2 — изменение начального положения куба

`--cube_x` и `--cube_y` задают абсолютные координаты, а не приращение. В базовых сбросах среды координата `x` находилась примерно в диапазоне 0,50–0,79 м.

Итоговая команда:

```bash
python3 inference.py --checkpoint logs/my_first_run/model_999.pt \
  --cube_x 0.45 --cube_y 0.2 \
  --record logs/my_first_run/exp2_far.mp4 --episodes 10
```

#### Эксперимент 3 — шум наблюдений

Смещение куба в этой серии не задавалось. Проверены `obs_noise = 0,02` и `0,03`.

```bash
python3 inference.py --checkpoint logs/my_first_run/model_999.pt \
  --obs_noise 0.03 \
  --record logs/my_first_run/exp3_noise.mp4 --episodes 10
```

### 5. Результаты всех прогонов

| Эксперимент | Параметры | SR, успехов из 10 | Средняя награда | Видео |
|---|---|---:|---:|---|
| Эксп. 1 (in-domain) | — | 10/10 | 1449,67 | [exp1_indomain.mp4](https://github.com/shuriknaum2005-lgtm/ap-physicalai-1/blob/main/logs/my_first_run/exp1_indomain.mp4) |
| Эксп. 2, попытка 1 | `cube_x=0.15`, `cube_y=0.1` | 0/10 | 313,33 | — |
| Эксп. 2, попытка 2 | `cube_x=0.1`, `cube_y=0.05` | 0/10 | 203,50 | — |
| Эксп. 2, попытка 3 | `cube_x=0.05`, `cube_y=0.025` | 0/10 | 154,69 | — |
| Эксп. 2, попытка 4 | `cube_x=0.4`, `cube_y=0.2` | 1/10 | 467,68 | — |
| Эксп. 2, итог | `cube_x=0.45`, `cube_y=0.2` | 6/10 | 773,58 | [exp2_far.mp4](https://github.com/shuriknaum2005-lgtm/ap-physicalai-1/blob/main/logs/my_first_run/exp2_far.mp4) |
| Эксп. 3, попытка 1 | `obs_noise=0.02` | 7/10 | 1166,46 | — |
| Эксп. 3, итог | `obs_noise=0.03` | 5/10 | 834,34 | [exp3_noise.mp4](https://github.com/shuriknaum2005-lgtm/ap-physicalai-1/blob/main/logs/my_first_run/exp3_noise.mp4) |

Полные выводы терминала сохранены в `logs/my_first_run/experiment_logs/`.

### 6. Вывод

В стандартных условиях политика стабильно доставила куб в целевую область во всех 10 эпизодах. При изменении положения куба качество снижалось нелинейно: далёкие координаты приводили к почти полному отказу, а итоговая серия `cube_x=0.45`, `cube_y=0.2` дала SR = 6/10. Шум наблюдений снизил SR постепенно: 10/10 без шума, 7/10 при 0,02 и 5/10 при 0,03; средняя награда уменьшилась с 1449,67 до 834,34.

Смещение куба меняет среду, а шум меняет вход политики. Оба фактора выводят систему за пределы обучающего распределения и показывают generalization gap. Третий эксперимент моделирует ошибки сенсоров реального робота: без калибровки, фильтрации, domain randomization и аппаратных испытаний успешную симуляцию нельзя считать гарантией переноса — это часть Sim-to-Real gap.

## Лабораторная работа № 2

Отчёт `reports/ЛР2_PandaPickCube.docx` содержит:

1. Три группы параметров обучения и примеры.
2. Объяснение data-centric архитектуры.
3. Обоснование использования PPO по признакам в проекте.
4. Связь конфигурации и повторного запуска `train.py` с data pipeline.
5. Таблицу `num_envs`, `learning_rate`, `max_iters`, `gripper_box`.
6. Соответствие параметров компонентам RL-цикла.
7. Передачу `num_envs` и `max_iters` через аргументы командной строки.
8. Переопределение `env_cfg.reward_config.scales.gripper_box` до `registry.load(...)`.

Пример запуска:

```bash
python3 train.py --num_envs 2048 --max_iters 1001 --exp_name my_run
```

Перед созданием среды в `train.py` вес компоненты награды задаётся так:

```python
env_cfg = registry.get_default_config(ENV_NAME)
env_cfg.reward_config.scales.gripper_box = 8.0
apply_mjx_overrides_to_playground_cfg(env_cfg)
raw_env = registry.load(ENV_NAME, config=env_cfg)
```

В использованной версии `train.py` аргумента `--reward_scale` нет.

## Контроль материалов

- [x] Указаны ФИО и группа.
- [x] Скриншоты, чекпоинты, видео и SR получены в собственных запусках.
- [x] `model_999.pt` присутствует в `logs/my_first_run/`.
- [x] `mean_reward = 1290,98` подтверждён журналом и превышает 1100.
- [x] В таблицу включены все промежуточные попытки.
- [x] Три ссылки на видео проверены без авторизации после публикации: HTTP 200.
