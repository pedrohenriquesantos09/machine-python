# Passo 1: Importar bibliotecas e carregar dados
# ===============================
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import numpy as np

# Conjunto de dados Iris
iris = load_iris()
X = iris.data        # características (4 colunas)
y = iris.target      # classes (0,1,2)

# ===============================
# Passo 2: Pré-processamento
# ===============================
# Dividir em treino (80%) e teste (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normalizar (padronizar) os dados
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ===============================
# Passo 3: Construir o modelo
# ===============================
model = keras.Sequential([
    layers.Dense(8, activation='relu', input_shape=(4,)),  # camada oculta
    layers.Dense(8, activation='relu'),
    layers.Dense(3, activation='softmax')                  # saída para 3 classes
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# ===============================
# Passo 4: Treinar o modelo
# ===============================
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=8,
    verbose=0
)

# ===============================
# Passo 5: Avaliar o modelo
# ===============================
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Acurácia no conjunto de teste: {acc:.2%}")

# ===============================
# Passo 6: Fazer previsões
# ===============================
# Exemplo: prever as 5 primeiras amostras do teste
pred_prob = model.predict(X_test[:5])
pred_classes = np.argmax(pred_prob, axis=1)

print("\nClasses verdadeiras:", y_test[:5])
print("Previsões do modelo :", pred_classes)