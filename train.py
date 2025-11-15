# main.py - Script para Treinamento e Avaliação do Modelo

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout

# --- 1. CONFIGURAÇÃO INICIAL ---

IMG_WIDTH = 32
IMG_HEIGHT = 32
IMAGE_DIR = 'dataset/'
CSV_PATH = 'docs/labels.csv' # Caminho atualizado conforme sua estrutura
MODEL_SAVE_PATH = 'classificador_cenas.keras'

# Mapeamento de classes para o problema binário
class_mapping = {
    'airplane': 0, 'automobile': 0, 'ship': 0, 'truck': 0,  # Classe 0: Urbana
    'bird': 1, 'cat': 1, 'deer': 1, 'dog': 1, 'frog': 1, 'horse': 1  # Classe 1: Natural
}
class_names = {0: 'Urbana', 1: 'Natural'}

# --- 2. FUNÇÕES DE PRÉ-PROCESSAMENTO ---

def load_and_preprocess_data(image_dir, csv_path, mapping):
    """Carrega as imagens, redimensiona, normaliza e atribui os rótulos binários."""
    if not os.path.exists(image_dir):
        raise FileNotFoundError(f"O diretório de imagens '{image_dir}' não foi encontrado. Certifique-se de que as imagens estão na pasta correta.")
    
    labels_df = pd.read_csv(csv_path)
    label_dict = {row['id']: row['label'] for _, row in labels_df.iterrows()}
    
    images = []
    labels = []
    
    image_files = os.listdir(image_dir)
    total_files = len(image_files)
    print(f"Iniciando o carregamento e pré-processamento de {total_files} imagens...")

    for i, file_name in enumerate(image_files):
        if file_name.endswith('.png'):
            image_id = int(file_name.split('.')[0])
            original_label = label_dict.get(image_id)
            
            if original_label in mapping:
                image_path = os.path.join(image_dir, file_name)
                image = cv2.imread(image_path)
                image = cv2.resize(image, (IMG_WIDTH, IMG_HEIGHT))
                image = image.astype('float32') / 255.0
                
                images.append(image)
                labels.append(mapping[original_label])

            if (i + 1) % 5000 == 0:
                print(f"Processado {i + 1}/{total_files} imagens.")

    print("Carregamento finalizado.")
    return np.array(images), np.array(labels)

# --- 3. FUNÇÃO DE CONSTRUÇÃO DO MODELO ---

def build_cnn_model(input_shape):
    """Constrói uma arquitetura de CNN simples."""
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, padding='same'),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation='relu', padding='same'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

# --- EXECUÇÃO PRINCIPAL DO TREINAMENTO ---

if __name__ == "__main__":
    # Carregar e preparar os dados
    X, y = load_and_preprocess_data(IMAGE_DIR, CSV_PATH, class_mapping)
    print(f"\nFormato do dataset de imagens (shape): {X.shape}")
    print(f"Formato do dataset de rótulos (shape): {y.shape}")

    # Divisão em Treino, Validação e Teste (70% treino, 15% validação, 15% teste)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=(0.15/0.85), random_state=42, stratify=y_train_val)

    print("\nDivisão do dataset:")
    print(f"Treino: {len(X_train)} | Validação: {len(X_val)} | Teste: {len(X_test)}")

    # Construir o modelo
    model = build_cnn_model((IMG_HEIGHT, IMG_WIDTH, 3))
    model.summary()

    # Treinar o modelo
    print("\nIniciando o treinamento...")
    history = model.fit(
        X_train, y_train,
        epochs=25,
        validation_data=(X_val, y_val),
        batch_size=64
    )
    print("Treinamento concluído.")

    # Salvar o modelo treinado
    model.save(MODEL_SAVE_PATH)
    print(f"\nModelo salvo com sucesso em '{MODEL_SAVE_PATH}'")

    # Avaliar o modelo
    print("\n--- AVALIAÇÃO DO MODELO ---")
    
    # Gráficos de Acurácia e Perda
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Acurácia Treino')
    plt.plot(history.history['val_accuracy'], label='Acurácia Validação')
    plt.title('Acurácia por Época')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Perda Treino')
    plt.plot(history.history['val_loss'], label='Perda Validação')
    plt.title('Perda por Época')
    plt.legend()
    plt.show()

    # Métricas no conjunto de teste
    loss, accuracy = model.evaluate(X_test, y_test)
    print(f"\nAcurácia no Conjunto de Teste: {accuracy:.4f}")

    # Matriz de Confusão e Relatório
    y_pred_prob = model.predict(X_test).ravel()
    y_pred = (y_pred_prob > 0.5).astype(int)
    
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names.values(), yticklabels=class_names.values())
    plt.title('Matriz de Confusão')
    plt.xlabel('Previsto')
    plt.ylabel('Verdadeiro')
    plt.show()

    print("\nRelatório de Classificação:")
    print(classification_report(y_test, y_pred, target_names=class_names.values()))

    # Curva ROC
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('Taxa de Falsos Positivos')
    plt.ylabel('Taxa de Verdadeiros Positivos')
    plt.title('Curva ROC')
    plt.legend(loc="lower right")
    plt.show()
