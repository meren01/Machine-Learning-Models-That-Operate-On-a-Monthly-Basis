import pandas as pd
import numpy as np
import joblib
import os
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Conv1D, Flatten, Input

# --- 1. AYARLAR ---
TRAIN_FILE = r"C:\Users\erenf\bitirme-2\01_KisSezonlari\Egitim_Seti_2021_2024_Birlesik.csv"
BASE_MODEL_DIR = "./models_expert"
MONTHS = [12, 1, 2] # Aralık, Ocak, Şubat

def to_3d(X, y, steps=12):
    Xs, ys = [], []
    for i in range(len(X) - steps):
        Xs.append(X[i:(i+steps)])
        ys.append(y[i+steps])
    return np.array(Xs), np.array(ys)

def train_month_expert(month_num):
    print(f"\n{'='*50}")
    print(f">>> {month_num}. AY UZMAN MODEL EĞİTİMİ BAŞLIYOR...")
    print(f"{'='*50}")
    
    # Klasör Oluştur
    month_dir = os.path.join(BASE_MODEL_DIR, f"month_{month_num}")
    if not os.path.exists(month_dir): os.makedirs(month_dir)

    # 1. Veriyi O Aya Özel Filtrele
    df_full = pd.read_csv(TRAIN_FILE)
    df = df_full[df_full['MO'] == month_num].copy()
    df['DateTime_LST'] = pd.to_datetime(df['DateTime_LST'])
    
    # 2. O Aya Özel İklim Haritası (Sadece o ayın geçmiş ortalamaları)
    print(f"[{month_num}] İklim haritası oluşturuluyor...")
    clim_map_ws = df.groupby(['DY', 'HR'])['WS50M'].agg(['mean', 'std']).reset_index()
    clim_map_wd = df.groupby(['DY', 'HR'])['WD50M'].mean().reset_index()
    
    full_clim_map = clim_map_ws.merge(clim_map_wd, on=['DY', 'HR'])
    full_clim_map.rename(columns={'mean': 'Clim_WS', 'std': 'Clim_STD', 'WD50M': 'Clim_WD'}, inplace=True)
    full_clim_map.to_csv(f'climatology_map_{month_num}.csv', index=False)
    
    # Veri Hazırlama
    df = df.merge(full_clim_map, on=['DY', 'HR'])
    df['hour_sin'] = np.sin(2 * np.pi * df['HR'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['HR'] / 24)
    df['Residual'] = df['WS50M'] - df['Clim_WS']
    
    features = ['hour_sin', 'hour_cos', 'Clim_WS', 'Clim_STD', 'Clim_WD']
    df_clean = df.dropna()
    
    # 3. Normalizasyon
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(df_clean[features])
    joblib.dump(scaler, os.path.join(month_dir, 'scaler.pkl'))

    # 4. Klasik Modeller
    models = {
        'DT': DecisionTreeRegressor(max_depth=10),
        'RF': RandomForestRegressor(n_estimators=100, n_jobs=-1),
        'XGB': XGBRegressor(n_estimators=100, learning_rate=0.05),
        'ANN': MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=1000)
    }

    for name, m in models.items():
        print(f"[{month_num}] {name} eğitiliyor...")
        m.fit(X_scaled, df_clean['Residual'])
        joblib.dump(m, os.path.join(month_dir, f"{name}.pkl"))

    # 5. Derin Öğrenme (20 Epoch)
    X_3d, y_3d = to_3d(X_scaled, df_clean['Residual'].values)
    
    print(f"[{month_num}] LSTM eğitiliyor (20 Epoch)...")
    lstm = Sequential([Input(shape=(12, len(features))), LSTM(64, return_sequences=True), LSTM(32), Dense(1)])
    lstm.compile(optimizer='adam', loss='mse')
    lstm.fit(X_3d, y_3d, epochs=20, batch_size=64, verbose=0) # Sessiz mod
    lstm.save(os.path.join(month_dir, 'LSTM.keras'))

    print(f"[{month_num}] CNN eğitiliyor (20 Epoch)...")
    cnn = Sequential([Input(shape=(12, len(features))), Conv1D(32, 3, activation='relu'), Flatten(), Dense(64, activation='relu'), Dense(1)])
    cnn.compile(optimizer='adam', loss='mse')
    cnn.fit(X_3d, y_3d, epochs=20, batch_size=64, verbose=0)
    cnn.save(os.path.join(month_dir, 'CNN.keras'))

    print(f">>> {month_num}. AY İÇİN TÜM MODELLER TAMAMLANDI.")

# ANA DÖNGÜ
if __name__ == "__main__":
    for m in MONTHS:
        train_month_expert(m)
    print("\n!!! TÜM AYLARIN UZMAN MODELLERİ BAŞARIYLA OLUŞTURULDU !!!")