from pathlib import Path
import pickle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
LABELS = {
    'distance_from_home': 'Расстояние от дома',
    'distance_from_last_transaction': 'Расстояние от предыдущей операции',
    'ratio_to_median_purchase_price': 'Сумма покупки / медианная сумма',
    'repeat_retailer': 'Знакомая торговая точка',
    'used_chip': 'Использован чип',
    'used_pin_number': 'Введён PIN',
    'online_order': 'Онлайн-заказ'
}
FEATURES = list(LABELS)
NAMES = {
    'ML1': 'Дерево решений', 'ML2': 'Понижение размерности',
    'ML3': 'Градиентный бустинг', 'ML4': 'Бэггинг',
    'ML5': 'Стэкинг', 'ML6': 'Полносвязная сеть MyMLP'
}


def validate(frame):
    missing = [key for key in FEATURES if key not in frame]
    if missing:
        raise ValueError('Отсутствуют столбцы: ' + ', '.join(missing))
    if frame.empty:
        raise ValueError('Таблица не содержит операций.')
    values = frame[FEATURES].apply(pd.to_numeric, errors='coerce')
    for i, key in enumerate(FEATURES):
        valid = np.isfinite(values[key]) & values[key].between(0, np.finfo('float32').max)
        if i >= 3:
            valid &= values[key].isin([0, 1])
        if not valid.all():
            row = np.flatnonzero(~valid)[0] + 1
            raise ValueError(f'Запись {row}, поле {key}: недопустимое значение.')
    return values


def neural_input(values):
    array = values.to_numpy(dtype=float, copy=True)
    array[:, :3] = np.log1p(array[:, :3])
    return array


def load_model(key):
    with (ROOT / 'models' / f'{key}.pkl').open('rb') as stream:
        return pickle.load(stream)


def predict(model, key, values):
    if key == 'ML6':
        scaler, network = model
        scaled = scaler.transform(neural_input(values))
        scores = network.predict(scaled).ravel()
        return (scores >= 0.5).astype(int), scores
    scores = model.predict_proba(values)[:, 1]
    return model.predict(values).astype(int), scores
