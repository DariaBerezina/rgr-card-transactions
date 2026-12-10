import io
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from core import FEATURES, LABELS, NAMES, ROOT, load_model, predict, validate

st.set_page_config(page_title='Анализ карточных операций', layout='wide')
stats = json.loads((ROOT / 'models/metrics.json').read_text(encoding='utf-8'))


@st.cache_data
def dataset():
    return pd.read_csv(ROOT / 'data/transactions.csv.gz')


@st.cache_resource
def fitted(key):
    return load_model(key)


def author():
    profile = json.loads((ROOT / 'author.json').read_text(encoding='utf-8'))
    st.title('Разработчик моделей')
    st.caption('Расчётно-графическая работа · Машинное обучение и большие данные')
    text, image = st.columns([2, 1])
    with text:
        st.subheader('Разработка Web-приложения для инференса моделей ML и анализа данных')
        st.write('ФИО:', profile['name'] or 'Не заполнено')
        st.write('Учебная группа:', profile['group'] or 'Не заполнена')
    if profile['photo'] and (ROOT / profile['photo']).is_file():
        image.image(str(ROOT / profile['photo']), width=220)
    else:
        image.caption('Цветная фотография разработчика пока не добавлена.')


def describe():
    data = dataset()
    st.title('Карточные транзакции')
    st.write('Каждая строка описывает покупку по карте. Целевая переменная fraud равна 1 для мошеннической операции и 0 для обычной.')
    a, b, c = st.columns(3)
    a.metric('Операции', f'{len(data):,}'.replace(',', ' '))
    b.metric('Признаки', len(FEATURES))
    c.metric('Доля мошенничества', f'{data.fraud.mean():.1%}')
    bounds = ['Неотрицательное число'] * 3 + ['0 — нет, 1 — да'] * 4
    st.dataframe(pd.DataFrame({'Столбец': FEATURES, 'Содержание': LABELS.values(),
                               'Значения': bounds}), hide_index=True)
    st.subheader('Подготовка данных')
    st.write('Из исходного card_transdata.csv удалены пропуски и полные дубликаты. В проект включена стратифицированная выборка из 30 000 операций. Разбиение с сохранением доли классов: 18 000 для обучения, 6 000 для валидации и 6 000 для теста.')
    st.write('Деревья используют исходные признаки. В ML2 перед проекцией применяется стандартизация, а для MyMLP первые три признака преобразуются с помощью log1p, затем стандартизируются все семь. Параметры преобразований рассчитаны на обучающих данных.')
    st.subheader('Качество на тестовой выборке')
    metrics = pd.DataFrame(stats['test'])
    metrics['Алгоритм'] = metrics['Модель'].map(NAMES)
    st.dataframe(metrics.round(4), hide_index=True)
    st.caption(f"ML2: {stats['reducer']} выделяет две координаты без меток. Класс по координатам предсказывает случайный лес. На валидации: " +
               ', '.join(f'{name} F1 = {score:.3f}' for name, score in stats['validation'].items()))


def charts():
    data = dataset().copy()
    data['Тип операции'] = data.fraud.map({0: 'Обычная', 1: 'Мошенническая'})
    st.title('Зависимости в данных')
    col1, col2 = st.columns(2)
    fig, ax = plt.subplots(figsize=(6, 4))
    rates = data.groupby('online_order').fraud.mean().mul(100)
    ax.bar(['В точке продаж', 'Онлайн'], rates, color=['#336a80', '#cf713c'])
    ax.set_ylabel('Доля мошеннических операций, %')
    col1.subheader('Риск по каналу покупки')
    col1.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(data=data, x='ratio_to_median_purchase_price', hue='Тип операции',
                 log_scale=True, stat='density', common_norm=False, bins=40,
                 element='step', fill=False, ax=ax)
    ax.set(xlabel='Сумма / медианная сумма (лог. шкала)', ylabel='Плотность')
    col2.subheader('Размер покупки по классам')
    col2.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    sample = data.sample(1500, random_state=42)
    sns.scatterplot(data=sample, x='distance_from_home', y='ratio_to_median_purchase_price',
                    hue='Тип операции', alpha=0.6, s=12, ax=ax)
    ax.set(xscale='log', yscale='log', xlabel='Расстояние от дома',
           ylabel='Сумма / медианная сумма')
    col1.subheader('Расстояние и сумма покупки')
    col1.pyplot(fig)
    col1.caption('1 500 операций, обе оси логарифмические.')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    matrix = data[FEATURES + ['fraud']].corr(method='spearman')
    labels = ['Дом', 'Пред. оп.', 'Сумма', 'Магазин', 'Чип', 'PIN', 'Онлайн', 'Класс']
    sns.heatmap(matrix, ax=ax, annot=True, fmt='.1f', cmap='vlag', center=0,
                vmin=-1, vmax=1, xticklabels=labels, yticklabels=labels, cbar=False)
    ax.tick_params(axis='x', labelrotation=45)
    col2.subheader('Корреляции Спирмена')
    col2.pyplot(fig)
    plt.close(fig)


def infer(frame, key):
    values = validate(frame)
    outputs = []
    for start in range(0, len(values), 128):
        part = values.iloc[start:start + 128]
        labels, scores = predict(fitted(key), key, part)
        result = part.copy()
        if key == 'ML2':
            projection = fitted(key)[:-1].transform(part)
            result['coordinate_1'] = projection[:, 0]
            result['coordinate_2'] = projection[:, 1]
        result['prediction'] = labels
        result['score_fraud'] = scores
        outputs.append(result)
    return pd.concat(outputs)


def inference():
    st.title('Прогноз по операции')
    key = st.selectbox('Модель', list(NAMES), format_func=lambda k: f'{k} · {NAMES[k]}')
    if key == 'ML2':
        st.caption(f"Проекция {stats['reducer']} и классификация случайным лесом.")
    mode = st.radio('Источник данных', ['Ручной ввод', 'CSV-файл'], horizontal=True)
    if mode == 'Ручной ввод':
        with st.form('operation'):
            columns = st.columns(2)
            fields = {}
            for i, name in enumerate(FEATURES):
                if i < 3:
                    fields[name] = columns[0].number_input(LABELS[name], min_value=0.0, value=1.0)
                else:
                    fields[name] = int(columns[1].checkbox(LABELS[name]))
            submit = st.form_submit_button('Получить прогноз')
        if submit:
            try:
                result = infer(pd.DataFrame([fields]), key).iloc[0]
                if key == 'ML2':
                    st.write(f'Координаты проекции: ({result.coordinate_1:.3f}, {result.coordinate_2:.3f})')
                st.metric('Результат', 'Мошенническая' if result.prediction else 'Обычная')
                st.metric('Оценка класса fraud', f'{result.score_fraud:.2%}')
            except ValueError as error:
                st.error(str(error))
    else:
        st.download_button('Скачать пример CSV', (ROOT / 'data/example.csv').read_bytes(),
                           'example.csv', 'text/csv')
        uploaded = st.file_uploader('CSV с заголовками, разделитель — запятая', type='csv')
        if uploaded is not None:
            try:
                frame = pd.read_csv(io.BytesIO(uploaded.getvalue()), encoding='utf-8-sig')
                result = infer(frame, key)
            except (ValueError, UnicodeError, pd.errors.ParserError) as error:
                st.error(str(error))
                return
            st.write('Обработано операций:', len(result))
            st.dataframe(result.head(100), hide_index=True)
            st.download_button('Скачать все прогнозы', result.to_csv(index=False).encode('utf-8-sig'),
                               'predictions.csv', 'text/csv')


pages = [
    st.Page(author, title='О разработчике', default=True),
    st.Page(describe, title='Набор данных', url_path='data'),
    st.Page(charts, title='Визуализации', url_path='charts'),
    st.Page(inference, title='Прогноз', url_path='predict')
]
st.navigation(pages).run()
