import io
import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings('ignore')
st.set_page_config(page_title='Прогноз продаж', page_icon='📈', layout='wide')


def prepare(raw, date_col, value_col):
    df = raw[[date_col, value_col]].copy()
    df.columns = ['date', 'sales']
    df['date'] = pd.to_datetime(df['date'], errors='coerce').dt.normalize()
    df['sales'] = pd.to_numeric(df['sales'], errors='coerce')
    df = df.dropna().sort_values('date').groupby('date', as_index=True)['sales'].sum().to_frame()
    if df.empty:
        raise ValueError('Не найдено ни одной строки с корректными датой и числом.')
    if (df['sales'] < 0).any():
        raise ValueError('Продажи должны быть неотрицательными.')
    # Missing dates are unknown, not zero sales: interpolate within observed range.
    df = df.asfreq('D')
    missing = int(df.sales.isna().sum())
    df['sales'] = df.sales.interpolate(method='time')
    return df, missing


def arima(train, steps):
    model = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 0, 1, 7),
                    enforce_stationarity=False, enforce_invertibility=False)
    return np.maximum(0, np.asarray(model.fit(disp=False, maxiter=100).forecast(steps)))


def prophet_forecast(train, steps):
    from prophet import Prophet
    frame = pd.DataFrame({'ds': train.index, 'y': train.values})
    model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality='auto')
    model.fit(frame)
    future = model.make_future_dataframe(periods=steps, freq='D')
    return np.maximum(0, model.predict(future).yhat.iloc[-steps:].to_numpy())


def lstm_forecast(train, steps):
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    values = train.to_numpy(dtype=float).reshape(-1, 1)
    scaler = MinMaxScaler().fit(values)
    scaled = scaler.transform(values).ravel()
    window = 28
    x = np.array([scaled[i-window:i] for i in range(window, len(scaled))])[..., None]
    y = scaled[window:]
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(window, 1)),
        tf.keras.layers.LSTM(32), tf.keras.layers.Dense(1)])
    model.compile(optimizer='adam', loss='mse')
    model.fit(x, y, epochs=25, batch_size=16, verbose=0, shuffle=False)
    sequence = list(scaled[-window:])
    predictions = []
    for _ in range(steps):
        prediction = float(model(np.array(sequence[-window:]).reshape(1, window, 1), training=False).numpy()[0, 0])
        predictions.append(prediction)
        sequence.append(prediction)
    return np.maximum(0, scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).ravel())


MODELS = {'ARIMA / SARIMA': arima, 'LSTM': lstm_forecast, 'Prophet': prophet_forecast}


@st.cache_data(show_spinner=False)
def run_models(series, test_days, horizon, selected):
    train, test = series.iloc[:-test_days], series.iloc[-test_days:]
    results, future, errors = {}, {}, {}
    for name in selected:
        try:
            # The holdout is never used to fit the model or the LSTM scaler.
            predicted = MODELS[name](train, test_days)
            future_predicted = MODELS[name](series, horizon)
            results[name], future[name] = predicted, future_predicted
        except Exception as exc:
            errors[name] = f'{type(exc).__name__}: {exc}'
    return results, future, errors


st.title('📈 Прогнозирование продаж')
st.caption('Исследуйте временной ряд и сравните ARIMA, LSTM и Prophet на одном отложенном периоде.')
with st.sidebar:
    st.header('Данные и настройки')
    uploaded = st.file_uploader('CSV-файл', type=['csv'], help='Файл с датой и числовым показателем продаж.')
    st.caption('Если файл не выбран, используются искусственные демонстрационные данные.')
    try:
        raw = pd.read_csv(uploaded, sep=None, engine='python') if uploaded else pd.read_csv(__import__('pathlib').Path(__file__).parent / 'demo_sales.csv')
    except Exception as e:
        st.error(f'Не удалось прочитать CSV: {e}')
        st.stop()
    if len(raw.columns) < 2:
        st.error('В CSV нужны как минимум два столбца.')
        st.stop()
    cols = list(raw.columns)
    date_col = st.selectbox('Столбец даты', cols, index=cols.index('date') if 'date' in cols else 0)
    value_col = st.selectbox('Столбец продаж', cols, index=cols.index('sales') if 'sales' in cols else 1)
    if date_col == value_col:
        st.error('Выберите разные столбцы даты и продаж.')
        st.stop()
    try:
        df, missing = prepare(raw, date_col, value_col)
    except Exception as e:
        st.error(str(e))
        st.stop()
    if len(df) < 100:
        st.error('Для сравнения моделей нужно не менее 100 календарных дней данных.')
        st.stop()
    max_test = min(90, len(df) - 70)
    test_days = st.slider('Дней для проверки', 7, max_test, min(30, max_test))
    horizon = st.slider('Горизонт прогноза, дней', 7, 90, 30)
    selected = st.multiselect('Модели', list(MODELS), default=list(MODELS))
    run = st.button('Построить прогноз', type='primary', use_container_width=True)

series = df.sales
if missing:
    st.info(f'Пропущенных календарных дней: {missing}. Значения между соседними наблюдениями восстановлены линейной интерполяцией.')
a, b, c, d = st.columns(4)
a.metric('Дней в ряду', len(df))
b.metric('Средние продажи', f'{series.mean():,.1f}')
c.metric('Медиана', f'{series.median():,.1f}')
d.metric('Последняя дата', series.index[-1].strftime('%d.%m.%Y'))

explore, compare, forecast, about = st.tabs(['Исследование', 'Сравнение моделей', 'Прогноз', 'О проекте'])
with explore:
    st.subheader('Продажи, тренд и потенциальные аномалии')
    st.caption('Аномалии — наблюдения за пределами ±3 стандартных отклонений остатка STL с недельным периодом. Это подсказка для проверки, а не доказательство ошибки.')
    decomposition = STL(series, period=7, robust=True).fit()
    residual = decomposition.resid
    anomalies = residual.abs() > 3 * residual.std()
    fig = go.Figure()
    fig.add_scatter(x=series.index, y=series, name='Продажи', line=dict(color='#6686b8', width=1))
    fig.add_scatter(x=series.index, y=decomposition.trend, name='Тренд', line=dict(color='#ff8c42', width=3))
    fig.add_scatter(x=series.index[anomalies], y=series[anomalies], name='Возможные аномалии', mode='markers', marker=dict(color='#eb5757', size=8))
    fig.update_layout(height=400, hovermode='x unified', xaxis_title='Дата', yaxis_title='Продажи')
    st.plotly_chart(fig, use_container_width=True)
    weekday = series.groupby(series.index.dayofweek).mean().reindex(range(7))
    fig2 = go.Figure(go.Bar(x=['Пн','Вт','Ср','Чт','Пт','Сб','Вс'], y=weekday, marker_color='#6d8cdb'))
    fig2.update_layout(title='Средние продажи по дням недели', yaxis_title='Средние продажи', height=330)
    st.plotly_chart(fig2, use_container_width=True)
    with st.expander('Посмотреть подготовленные данные'):
        st.dataframe(df, use_container_width=True)

if run:
    if not selected:
        st.warning('Выберите хотя бы одну модель.')
    else:
        with st.spinner('Обучаем модели и строим прогнозы. При первом запуске это может занять несколько минут…'):
            results, future, errors = run_models(series, test_days, horizon, selected)
        st.session_state['results'] = (results, future, errors, series.copy(), test_days, horizon)

if 'results' in st.session_state:
    results, future, errors, evaluated, n_test, n_future = st.session_state['results']
    if not evaluated.equals(series) or n_test != test_days or n_future != horizon or set(results) | set(errors) != set(selected):
        st.warning('Настройки или данные изменились. Нажмите «Построить прогноз», чтобы обновить результаты.')
    for name, error in errors.items():
        st.error(f'{name}: {error}')
    if results:
        actual = evaluated.iloc[-n_test:]
        metrics = pd.DataFrame([{'Модель': name, 'MAE': np.mean(np.abs(actual.values-pred)),
                                 'RMSE': np.sqrt(np.mean((actual.values-pred)**2))}
                                for name, pred in results.items()]).sort_values('MAE')
        with compare:
            st.subheader('Проверка на последних днях ряда')
            st.caption(f'Последние {n_test} дней исключены из обучения. Чем меньше MAE и RMSE, тем лучше.')
            st.dataframe(metrics.style.format({'MAE': '{:.2f}', 'RMSE': '{:.2f}'}), hide_index=True, use_container_width=True)
            st.success(f"Лучшая модель по MAE на этом периоде: {metrics.iloc[0]['Модель']}")
            fig = go.Figure()
            fig.add_scatter(x=actual.index, y=actual, name='Факт', line=dict(color='#111827', width=3))
            for name, pred in results.items():
                fig.add_scatter(x=actual.index, y=pred, name=name)
            fig.update_layout(height=430, hovermode='x unified', xaxis_title='Дата', yaxis_title='Продажи')
            st.plotly_chart(fig, use_container_width=True)
            st.caption('MAE — средняя абсолютная ошибка; RMSE сильнее учитывает крупные ошибки. Это оценка на одном периоде, а не гарантия будущей точности.')
        with forecast:
            st.subheader('Прогноз после последней даты')
            st.caption('Для прогноза каждая модель заново обучается на всём доступном ряде.')
            dates = pd.date_range(evaluated.index[-1] + pd.Timedelta(days=1), periods=n_future, freq='D')
            output = pd.DataFrame({'date': dates, **future})
            fig = go.Figure()
            recent = evaluated.iloc[-min(90, len(evaluated)):]
            fig.add_scatter(x=recent.index, y=recent, name='История', line=dict(color='#111827'))
            for name, pred in future.items():
                fig.add_scatter(x=dates, y=pred, name=name)
            fig.update_layout(height=430, hovermode='x unified', xaxis_title='Дата', yaxis_title='Продажи')
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(output, hide_index=True, use_container_width=True)
            st.download_button('Скачать прогноз CSV', output.to_csv(index=False).encode('utf-8-sig'), 'forecast.csv', 'text/csv')
else:
    with compare:
        st.info('Выберите модели и нажмите «Построить прогноз» в боковой панели.')
    with forecast:
        st.info('После обучения здесь появится прогноз.')

with about:
    st.markdown('''**Задача:** прогнозировать ежедневные продажи и сравнить модели на общих данных.

**Данные:** встроенный ряд искусственно создан для демонстрации; это не реальные продажи. Можно загрузить свой CSV с датами и неотрицательными числовыми значениями. Повторяющиеся даты суммируются, пропущенные дни внутри диапазона интерполируются. Данные должны содержать минимум 100 дней.

**Модели:** сезонная ARIMA (SARIMA с недельным периодом), LSTM с окном 28 дней и рекурсивным прогнозом, Prophet с недельной сезонностью. Для честного сравнения последние дни откладываются до обучения; масштабирование LSTM подгоняется только по обучающей части.

**Ограничения:** один тестовый период не отражает все рыночные условия. Модели не учитывают цены, акции, праздники и другие внешние факторы; перед применением к реальным решениям стоит проверить прогноз на нескольких последовательных периодах.''')
