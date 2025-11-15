# testar_imagem.py - Script para classificar uma nova imagem usando o modelo treinado

import os
import sys
import cv2  # Importante: Usamos OpenCV para consistência com o treinamento
import numpy as np
import tensorflow as tf

# --- CONFIGURAÇÕES ---
IMG_WIDTH = 32
IMG_HEIGHT = 32
MODEL_PATH = 'classificador_cenas.keras' # Caminho para o modelo salvo
class_names = {0: 'Urbana', 1: 'Natural'}

# --- FUNÇÃO DE PREDIÇÃO (VERSÃO CORRIGIDA) ---

def predict_single_image(model, image_path):
    """
    Carrega, pré-processa e classifica uma única imagem usando o mesmo método do treinamento (OpenCV).
    """
    try:
        # 1. Carrega a imagem usando OpenCV.
        #    Isso garante que a imagem seja lida no formato BGR, o mesmo formato
        #    utilizado durante o treinamento no script main.py.
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError("Não foi possível carregar a imagem. Verifique o caminho.")
        
        # 2. Redimensiona a imagem para o tamanho que o modelo espera (32x32).
        image_resized = cv2.resize(image, (IMG_HEIGHT, IMG_WIDTH))
        
        # 3. Normaliza os valores dos pixels para o intervalo [0, 1].
        image_normalized = image_resized.astype('float32') / 255.0
        
        # 4. Adiciona uma dimensão extra para representar o "batch" (lote).
        #    O modelo espera um lote de imagens, mesmo que seja apenas uma.
        #    Shape muda de (32, 32, 3) para (1, 32, 32, 3).
        img_array = np.expand_dims(image_normalized, axis=0)
        
        # 5. Realiza a predição.
        prediction_prob = model.predict(img_array)[0][0]
        
        # 6. Apresenta os resultados de forma clara.
        prob_natural = prediction_prob
        prob_urbana = 1 - prediction_prob
        
        print(f"\n--- Análise da Imagem: {os.path.basename(image_path)} ---")
        print(f"Probabilidade de ser 'Cena Urbana': {prob_urbana:.2%}")
        print(f"Probabilidade de ser 'Cena Natural': {prob_natural:.2%}")
        
        if prob_natural > 0.5:
            print(f"\nResultado: A imagem foi classificada como CENA NATURAL.")
        else:
            print(f"\nResultado: A imagem foi classificada como CENA URBANA.")
            
    except FileNotFoundError as e:
        print(f"Erro: O arquivo de imagem '{image_path}' não foi encontrado. {e}")
    except Exception as e:
        print(f"Ocorreu um erro inesperado ao processar a imagem: {e}")

# --- EXECUÇÃO PRINCIPAL DO SCRIPT DE TESTE ---

if __name__ == "__main__":
    # Verifica se o arquivo do modelo treinado existe
    if not os.path.exists(MODEL_PATH):
        print(f"Erro: Arquivo do modelo '{MODEL_PATH}' não encontrado.")
        print("Por favor, execute o script 'main.py' primeiro para treinar e salvar o modelo.")
        sys.exit(1) # Encerra o script se o modelo não existir

    # Carrega o modelo treinado a partir do arquivo
    print(f"Carregando modelo de '{MODEL_PATH}'...")
    try:
        loaded_model = tf.keras.models.load_model(MODEL_PATH)
        print("Modelo carregado com sucesso.")
    except Exception as e:
        print(f"Falha ao carregar o modelo. O arquivo pode estar corrompido ou incompatível. Erro: {e}")
        sys.exit(1)

    # Verifica se um caminho de imagem foi passado como argumento na linha de comando
    if len(sys.argv) > 1:
        image_to_test = sys.argv[1]
    else:
        # Se nenhum argumento for passado, pede ao usuário para inserir o caminho da imagem
        image_to_test = input("\nArraste uma imagem para o terminal ou cole o caminho completo e pressione Enter: ").strip()

    # Remove aspas que alguns terminais adicionam ao arrastar e soltar arquivos
    image_to_test = image_to_test.strip("'\"")
        
    # Chama a função para fazer a predição na imagem fornecida
    predict_single_image(loaded_model, image_to_test)
