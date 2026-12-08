import math
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

planejamento_fatorial = pd.DataFrame(
    {
        'Experimento': range(1,12),
        'Concentração Inicial EE2 (mg/L)': [2.0, 8.0, 2.0, 8.0, 2.0, 8.0, 2.0, 8.0, 5.0, 5.0, 5.0],
        'Concentração Inicial H2O2 (mg/L)': [45.88, 45.88, 68.82, 68.82, 45.88, 45.88, 68.82, 68.82, 57.35, 57.35, 57.35],
        'Irradiância (W/m2)': [8.0, 8.0, 8.0, 8.0, 17.9, 17.9, 17.9, 17.9, 14.6, 14.6, 14.6],
        'k (min-1)': [0.0282, 0.0090, 0.0276, 0.0128, 0.0672, 0.0279, 0.0664, 0.0332, 0.0269, 0.0348, 0.0353]
    }
)

planejamento_fatorial

matriz_codificada = pd.DataFrame()

matriz_codificada['Experimento'] = planejamento_fatorial['Experimento']
matriz_codificada['EE2'] = planejamento_fatorial['Concentração Inicial EE2 (mg/L)'].apply(lambda x: -1 if x == 2.0 else (1 if x == 8.0 else 0))
matriz_codificada['H2O2'] = planejamento_fatorial['Concentração Inicial H2O2 (mg/L)'].apply(lambda x: -1 if x == 45.88 else (1 if x == 68.82 else 0))
matriz_codificada['EUVC'] = planejamento_fatorial['Irradiância (W/m2)'].apply(lambda x: -1 if x == 8.0 else (1 if x == 17.9 else 0))
matriz_codificada['k'] = planejamento_fatorial['k (min-1)']

matriz_codificada


formula_k = 'k ~ EE2 * H2O2 * EUVC'

modelo_k = ols(formula=formula_k, data=matriz_codificada).fit()

anova_resultados = sm.stats.anova_lm(modelo_k, typ=1)

print('=' * 50)
print('TABELA ANOVA - SIGNIFICÂNCIA ESTATÍSTICA')
print('=' * 50)
print(anova_resultados)
print('\n' + '=' * 50)
print('COEFICIENTES DO MODELO DE REGRESSÃO - k (min-1)')
print('=' * 50)
print(modelo_k.summary())

EE2_inferior = 2.0 #mg/L
EE2_superior = 8.0 #mg/L
H2O2_inferior = 45.88 #mg/L
H2O2_superior = 68.82 #mg/L
irradiancia_lampadas = [8.0, 14.6, 17.9] #W/m2

numero_simulacoes = 100000
random_seed = 42

np.random.seed(random_seed)
EE2_simulacoes = np.random.uniform(EE2_inferior, EE2_superior, numero_simulacoes)
H2O2_simulacoes = np.random.uniform(H2O2_inferior, H2O2_superior, numero_simulacoes)
EUVC_simulacoes = np.random.choice(irradiancia_lampadas, size=numero_simulacoes)

massa_removida_EE2 = EE2_simulacoes * 0.99 * 0.150

massa_removida_EE2

EE2_codificado = (EE2_simulacoes - 5.0) / 3.0
H2O2_codificado = (H2O2_simulacoes - 57.35) / 11.47
EUVC_codificado = np.where(EUVC_simulacoes == 8.0, -1, np.where(EUVC_simulacoes == 17.9, 1, 0))

k_predito = (
    0.0336
    - 0.0133 * EE2_codificado
    + 0.0010 * H2O2_codificado
    + 0.0146 * EUVC_codificado
    + 0.0013 * EE2_codificado * H2O2_codificado
    - 0.0048 * EE2_codificado * EUVC_codificado
    + 0.0002 * H2O2_codificado * EUVC_codificado
    + 0.0002 * EE2_codificado * H2O2_codificado * EUVC_codificado
)

k_predito

# Adição de Ruído Estocástico (Incerteza Experimental)
ruido = np.random.normal(0, math.sqrt(1.691436e-05), numero_simulacoes)
k_simulado = k_predito + ruido

# Filtrar eventuais k negativos ou muito próximos de zero gerados pelo ruído
# (Fisicamente impossível e quebra o logaritmo)
# Valores não positivos de k são realizações não físicas da perturbação normal.
# Aplicamos a mesma máscara às variáveis operacionais para preservar o alinhamento
# caso a filtragem ocorra antes da construção do DataFrame.
mascara_k_positivo = k_simulado > 0
k_simulado = k_simulado[mascara_k_positivo]
EE2_simulacoes = EE2_simulacoes[mascara_k_positivo]
H2O2_simulacoes = H2O2_simulacoes[mascara_k_positivo]
EUVC_simulacoes = EUVC_simulacoes[mascara_k_positivo]
massa_removida_EE2 = massa_removida_EE2[mascara_k_positivo]

k_simulado


#Cálculo do tempo de reação para atingir 99% de remoção do EE2 (em horas)

tempo_reacao = (-(np.log(0.01))/k_simulado) / 60

tempo_reacao

# Estimativa GWP H2O2 (kg CO2-eq) para cada simulação

volume_H2O2 = (H2O2_simulacoes * 0.150) / 321288.5
massa_H2O2 = (H2O2_simulacoes * 0.150) / 1e06  # massa de H2O2 ativo (kg)
gwp_H2O2 = massa_H2O2 * 1.28

gwp_H2O2

# Estimativa GWP das lâmpadas (kg CO2-eq) para cada simulação

lampadas_simulacoes = np.where(EUVC_simulacoes == 8.0, 2, np.where(EUVC_simulacoes == 17.9, 4, 3))
gwp_producao_lampadas = (tempo_reacao/6000) * lampadas_simulacoes * 1.12
gwp_uso_lampadas = 8 * tempo_reacao * lampadas_simulacoes * 0.000162
gwp_lampadas = gwp_producao_lampadas + gwp_uso_lampadas

gwp_lampadas

# Estimativa GWP do agitador (kg CO2-eq) para cada simulação

gwp_agitador = 25 * tempo_reacao * 0.000162  # somente agitação; aquecimento desligado

gwp_agitador

# Estimativa GWP do banho termostático (kg CO2-eq) para cada simulação

gwp_banho_termostatico = 790 * tempo_reacao * 0.000162  # RTE-211, potência equivalente; Tamb_ref = 20 °C

gwp_banho_termostatico

# Estimativa GWP total do processo (kg CO2-eq) para cada simulação

gwp_total = gwp_H2O2 + gwp_lampadas + gwp_agitador + gwp_banho_termostatico

gwp_total

# ============================================================
# VERIFICAÇÃO DO MODELO AMBIENTAL CORRIGIDO
# Oito configurações experimentais do planejamento fatorial
# Célula adicionada na auditoria; não altera o modelo original.
# ============================================================

k_exp = np.array([
    0.0282, 0.0090, 0.0276, 0.0128,
    0.0672, 0.0279, 0.0664, 0.0332
])

H2O2_exp = np.array([
    45.88, 45.88, 68.82, 68.82,
    45.88, 45.88, 68.82, 68.82
])

EUVC_exp = np.array([
    8.0, 8.0, 8.0, 8.0,
    17.9, 17.9, 17.9, 17.9
])

tempo_exp = (-np.log(0.01) / k_exp) / 60

lampadas_exp = np.where(
    EUVC_exp == 8.0, 2,
    np.where(EUVC_exp == 17.9, 4, 3)
)

massa_H2O2_exp = (H2O2_exp * 0.150) / 1e6
gwp_H2O2_exp = massa_H2O2_exp * 1.28

gwp_lamp_prod_exp = (tempo_exp / 6000) * lampadas_exp * 1.12
gwp_lamp_use_exp = 8 * tempo_exp * lampadas_exp * 0.000162
gwp_lamp_exp = gwp_lamp_prod_exp + gwp_lamp_use_exp

gwp_stirrer_exp = 25 * tempo_exp * 0.000162
gwp_RTE211_exp = 790 * tempo_exp * 0.000162

gwp_total_exp = (
    gwp_H2O2_exp
    + gwp_lamp_exp
    + gwp_stirrer_exp
    + gwp_RTE211_exp
)

verificacao_GWP = pd.DataFrame({
    'Run': np.arange(1, 9),
    'k (min-1)': k_exp,
    't99 (h)': tempo_exp,
    'GWP H2O2': gwp_H2O2_exp,
    'GWP lamps': gwp_lamp_exp,
    'GWP stirrer': gwp_stirrer_exp,
    'GWP RTE-211': gwp_RTE211_exp,
    'GWP total corrected': gwp_total_exp
})

GWP_esperado = np.array([
    0.367430, 1.151262, 0.375422, 0.809488,
    0.157581, 0.379538, 0.159484, 0.318955
])

assert np.allclose(
    gwp_total_exp,
    GWP_esperado,
    atol=1e-6
), "ERRO: o módulo ambiental não reproduz os GWP auditados."

print("Verificação concluída: os oito GWP auditados foram reproduzidos.")
verificacao_GWP


df_simulado = pd.DataFrame({
    'Concentração inicial EE2 (mg/L)': EE2_simulacoes,
    'Concentração inicial H2O2 (mg/L)': H2O2_simulacoes,
    'EUVC (W/m²)': EUVC_simulacoes,
    'k (min-1)': k_simulado,
    'Tempo de Reação (h)': tempo_reacao,
    'GWP Total (kg CO2-eq)': gwp_total,
    'Massa Removida EE2 (mg)': massa_removida_EE2
})

df_simulado

tamanho_original = len(df_simulado)
df_simulado = df_simulado[df_simulado['Tempo de Reação (h)'] <= 8.53]
tamanho_novo = len(df_simulado)

print(f'Foram removidas {tamanho_original - tamanho_novo} simulações além do domínio temporal experimental')

x = df_simulado[['Concentração inicial EE2 (mg/L)', 'Concentração inicial H2O2 (mg/L)', 'EUVC (W/m²)']]
y_k = df_simulado['k (min-1)']
y_gwp = df_simulado['GWP Total (kg CO2-eq)']

# 1) Reserva de 20% exclusivamente para teste final
x_dev, x_test, y_k_dev, y_k_test, y_gwp_dev, y_gwp_test = train_test_split(
    x, y_k, y_gwp,
    test_size=0.2,
    random_state=random_seed
)

# 2) Dos 80% restantes, reserva de 20% para validação:
#    64% treino, 16% validação e 20% teste em relação ao banco total.
x_train, x_val, y_k_train, y_k_val, y_gwp_train, y_gwp_val = train_test_split(
    x_dev, y_k_dev, y_gwp_dev,
    test_size=0.2,
    random_state=random_seed
)

print("Treino:", x_train.shape, y_k_train.shape, y_gwp_train.shape)
print("Validação:", x_val.shape, y_k_val.shape, y_gwp_val.shape)
print("Teste:", x_test.shape, y_k_test.shape, y_gwp_test.shape)


# Scaler de entrada ajustado EXCLUSIVAMENTE no conjunto de treino
scaler_x = StandardScaler()
x_train_scaled = scaler_x.fit_transform(x_train)
x_val_scaled = scaler_x.transform(x_val)
x_test_scaled = scaler_x.transform(x_test)

print(x_train_scaled)
print(x_val_scaled)
print(x_test_scaled)


# Scalers das duas saídas ajustados EXCLUSIVAMENTE no conjunto de treino
scaler_y_k = StandardScaler()
scaler_y_gwp = StandardScaler()

y_k_train_scaled = scaler_y_k.fit_transform(y_k_train.values.reshape(-1, 1))
y_k_val_scaled = scaler_y_k.transform(y_k_val.values.reshape(-1, 1))
y_k_test_scaled = scaler_y_k.transform(y_k_test.values.reshape(-1, 1))

y_gwp_train_scaled = scaler_y_gwp.fit_transform(y_gwp_train.values.reshape(-1, 1))
y_gwp_val_scaled = scaler_y_gwp.transform(y_gwp_val.values.reshape(-1, 1))
y_gwp_test_scaled = scaler_y_gwp.transform(y_gwp_test.values.reshape(-1, 1))

print(y_k_train_scaled)
print(y_k_val_scaled)
print(y_k_test_scaled)
print(y_gwp_train_scaled)
print(y_gwp_val_scaled)
print(y_gwp_test_scaled)

assert len(df_simulado)==97940
df_simulado.to_csv("monte_carlo_regenerated.csv",index=False)
