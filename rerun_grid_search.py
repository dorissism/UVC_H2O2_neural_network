from regenerate_data import *
import tensorflow as tf
import keras_tuner as kt
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping
tf.keras.utils.set_random_seed(random_seed)
tf.config.experimental.enable_op_determinism()
def build_model(hp):
    tf.keras.utils.set_random_seed(random_seed)

    inputs = layers.Input(shape=(3,), name = "variaveis_entrada")

    # Grid Search para o número de neurônios na primeira camada oculta
    hp_units_1 = hp.Choice('units_1', values=[32, 64, 128])
    x = layers.Dense(units=hp_units_1, activation='relu', name = "camada_oculta_1")(inputs)

    # Grid Search para o número de neurônios na segunda camada oculta
    hp_units_2 = hp.Choice('units_2', values=[16, 32, 64])
    x = layers.Dense(units=hp_units_2, activation='relu', name = "camada_oculta_2")(x)

    saida_k = layers.Dense(1, name = "saida_k")(x)
    saida_gwp = layers.Dense(1, name = "saida_gwp")(x)

    model = models.Model(inputs=inputs, outputs=[saida_k, saida_gwp])

    # Grid Search para a taxa de aprendizado
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=hp_learning_rate),
        loss={'saida_k': 'mean_squared_error', 'saida_gwp': 'mean_squared_error'},
        loss_weights={'saida_k': 1.0, 'saida_gwp': 1.0},
    )

    return model
tuner = kt.GridSearch(
    build_model,
    objective = 'val_loss',
    max_trials = 27,
    directory="tcc_tuner",
    project_name="UVC_H2O2_tuning",
    seed = random_seed,
    overwrite = True
)

tuner.search_space_summary()
early_stop_tuner = EarlyStopping(monitor='val_loss', patience=10)

# Tuning com treino e validação explícitos.
# As duas saídas são padronizadas tanto no treino quanto na validação.
tuner.search(
    x_train_scaled,
    {'saida_k': y_k_train_scaled, 'saida_gwp': y_gwp_train_scaled},
    epochs=50,
    validation_data=(
        x_val_scaled,
        {'saida_k': y_k_val_scaled, 'saida_gwp': y_gwp_val_scaled}
    ),
    callbacks=[early_stop_tuner],
    verbose=1
)

melhores_hp = tuner.get_best_hyperparameters(num_trials=1)[0]

print("\n" + "="*50)
print("MELHORES HIPERPARÂMETROS ENCONTRADOS PELA OTIMIZAÇÃO:")
print("="*50)
print(f"Neurônios Camada 1: {melhores_hp.get('units_1')}")
print(f"Neurônios Camada 2: {melhores_hp.get('units_2')}")
print(f"Taxa de Aprendizado (LR): {melhores_hp.get('learning_rate')}")
print("="*50)