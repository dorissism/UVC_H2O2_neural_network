import io
import json
import zipfile
import h5py
import numpy as np
import pandas as pd
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error
)

# 1. Regenerar dados e obter conjuntos e scalers auditados
# A importação executa regenerate_data.py, gerando monte_carlo_regenerated.csv
from regenerate_data import (
    x_test_scaled,
    y_k_test,
    y_gwp_test,
    scaler_x,
    scaler_y_k,
    scaler_y_gwp,
    k_exp,
    GWP_esperado,
    H2O2_exp,
    EUVC_exp
)

# 2. Carregar pesos do modelo Keras arquivado usando h5py (sem depender de TensorFlow)
with zipfile.ZipFile('modelo_rede_final_128_64_lr1e-4.keras') as z:
    with z.open('model.weights.h5') as f:
        with h5py.File(io.BytesIO(f.read()), 'r') as h5:
            w1 = h5['layers/dense/vars/0'][:]
            b1 = h5['layers/dense/vars/1'][:]
            w2 = h5['layers/dense_1/vars/0'][:]
            b2 = h5['layers/dense_1/vars/1'][:]
            wk = h5['layers/dense_2/vars/0'][:]
            bk = h5['layers/dense_2/vars/1'][:]
            wg = h5['layers/dense_3/vars/0'][:]
            bg = h5['layers/dense_3/vars/1'][:]

# 3. Função de inferência vetorial em NumPy puro
def predict_numpy(x_scaled):
    # Camada oculta 1: ReLU(X @ W1 + b1)
    h1 = np.maximum(0, x_scaled @ w1 + b1)
    # Camada oculta 2: ReLU(h1 @ W2 + b2)
    h2 = np.maximum(0, h1 @ w2 + b2)
    # Cabeças lineares de saída
    pred_k_scaled = h2 @ wk + bk
    pred_gwp_scaled = h2 @ wg + bg
    # Reversão da escala (despadronização)
    pred_k = scaler_y_k.inverse_transform(pred_k_scaled).flatten()
    pred_gwp = scaler_y_gwp.inverse_transform(pred_gwp_scaled).flatten()
    return pred_k, pred_gwp

# 4. Avaliação no conjunto de teste independente (Hold-out: 19.588 cenários)
k_pred_test, gwp_pred_test = predict_numpy(x_test_scaled)

# 5. Avaliação nas 8 configurações fatoriais de bancada (Figura 5)
EE2_exp = np.array([2.0, 8.0, 2.0, 8.0, 2.0, 8.0, 2.0, 8.0])
x_bancada_df = pd.DataFrame({
    'Concentração inicial EE2 (mg/L)': EE2_exp,
    'Concentração inicial H2O2 (mg/L)': H2O2_exp,
    'EUVC (W/m²)': EUVC_exp
})
x_bancada_scaled = scaler_x.transform(x_bancada_df)
k_pred_fact, gwp_pred_fact = predict_numpy(x_bancada_scaled)

# 6. Cálculo das métricas de desempenho
metrics_list = [
    {
        'comparison': 'holdout_k',
        'R2': float(r2_score(y_k_test, k_pred_test)),
        'MAE': float(mean_absolute_error(y_k_test, k_pred_test)),
        'MSE': float(mean_squared_error(y_k_test, k_pred_test)),
        'MAPE_percent': float(mean_absolute_percentage_error(y_k_test, k_pred_test) * 100)
    },
    {
        'comparison': 'holdout_gwp',
        'R2': float(r2_score(y_gwp_test, gwp_pred_test)),
        'MAE': float(mean_absolute_error(y_gwp_test, gwp_pred_test)),
        'MSE': float(mean_squared_error(y_gwp_test, gwp_pred_test)),
        'MAPE_percent': float(mean_absolute_percentage_error(y_gwp_test, gwp_pred_test) * 100)
    },
    {
        'comparison': 'factorial_k',
        'R2': float(r2_score(k_exp, k_pred_fact)),
        'MAE': float(mean_absolute_error(k_exp, k_pred_fact)),
        'MSE': float(mean_squared_error(k_exp, k_pred_fact)),
        'MAPE_percent': float(mean_absolute_percentage_error(k_exp, k_pred_fact) * 100)
    },
    {
        'comparison': 'factorial_gwp',
        'R2': float(r2_score(GWP_esperado, gwp_pred_fact)),
        'MAE': float(mean_absolute_error(GWP_esperado, gwp_pred_fact)),
        'MSE': float(mean_squared_error(GWP_esperado, gwp_pred_fact)),
        'MAPE_percent': float(mean_absolute_percentage_error(GWP_esperado, gwp_pred_fact) * 100)
    }
]

df_metrics = pd.DataFrame(metrics_list)
df_metrics.to_csv('metrics_reproduced.csv', index=False)

print("\n" + "=" * 65)
print("VERIFICAÇÃO CONCLUÍDA - MÉTRICAS REPRODUZIDAS (metrics_reproduced.csv)")
print("=" * 65)
for m in metrics_list:
    print(f"[{m['comparison']}] R²: {m['R2']:.4f} | MAE: {m['MAE']:.6f} | MSE: {m['MSE']:.6f} | MAPE: {m['MAPE_percent']:.2f}%")
print("=" * 65)
