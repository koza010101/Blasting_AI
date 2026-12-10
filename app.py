import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from scipy.optimize import minimize

# Настройка страницы
st.set_page_config(page_title="AI БВР", page_icon="⛏️", layout="centered")
st.title("⛏️ Нейросеть для адаптации параметров БВР")
st.write("Введите геологические условия, и модель подберет оптимальные параметры взрыва.")

# --- ФУНКЦИЯ ОБУЧЕНИЯ (кэшируем, чтобы не обучать каждый раз при нажатии кнопки) ---
@st.cache_resource
def train_model():
    df = pd.read_csv('../data/dataset.csv', sep=None, engine='python')
    X = df[['f', 'XB', 'Burden', 'Spacing', 'Charge']].values
    y = df['P80'].values
    
    if len(X) < 5:
        return None, None, None, "Мало данных в CSV"

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    def build_model():
        model = models.Sequential([
            layers.Dense(32, activation='relu', input_shape=(5,)),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        return model

    model = build_model()
    model.fit(X_scaled, y_scaled, epochs=100, batch_size=16, verbose=0)
    return model, scaler_X, scaler_y, "OK"

# Загружаем модель
model, scaler_X, scaler_y, status = train_model()

if status != "OK":
    st.error("Ошибка: В файле dataset.csv слишком мало данных (нужно хотя бы 5 строк).")
else:
    # --- ИНТЕРФЕЙС ПОЛЬЗОВАТЕЛЯ (Сайт) ---
    st.sidebar.header("Геологические условия")
    f = st.sidebar.slider("Крепость породы (f)", 5.0, 20.0, 15.0, 0.5)
    xb = st.sidebar.slider("Трещиноватость (XB)", 0.1, 1.0, 0.4, 0.05)
    
    st.sidebar.header("Цель взрыва")
    target_p80 = st.sidebar.number_input("Желаемый размер куска P80 (см)", value=25.0)

    if st.button("Рассчитать параметры БВР", type="primary"):
        with st.spinner('Нейросеть подбирает параметры...'):
            
            def objective_function(params):
                full_features = np.concatenate([[f, xb], params]).reshape(1, -1)
                features_scaled = scaler_X.transform(full_features)
                pred_scaled = model.predict(features_scaled, verbose=0)
                pred_p80 = scaler_y.inverse_transform(pred_scaled)[0, 0]
                
                error = (pred_p80 - target_p80) ** 2
                cost_penalty = params[2] * 10 # Штраф за перерасход ВВ
                return error + cost_penalty

            x0 = np.array([3.5, 3.5, 0.8])
            bounds = [(2.0, 5.0), (2.0, 6.0), (0.3, 1.5)]
            result = minimize(objective_function, x0, method='L-BFGS-B', bounds=bounds)
            
            if result.success:
                st.success("✅ Оптимальные параметры найдены!")
                col1, col2, col3 = st.columns(3)
                col1.metric("ЛНС (Burden)", f"{result.x[0]:.2f} м")
                col2.metric("Расстояние (Spacing)", f"{result.x[1]:.2f} м")
                col3.metric("Уд. расход ВВ", f"{result.x[2]:.2f} кг/м³")
                st.info(f"Для блока с крепостью **{f}** и трещиноватостью **{xb}** рекомендованные параметры обеспечат средний размер куска около **{target_p80} см**.")
            else:
                st.error("Не удалось подобрать параметры в заданных ограничениях.")