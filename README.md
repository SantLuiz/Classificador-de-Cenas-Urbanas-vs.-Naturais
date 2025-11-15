# Classificador de Cenas: Urbana vs. Natural (Análise Crítica de IA)

Este projeto foi desenvolvido como parte de um trabalho acadêmico com um duplo objetivo:
1.  **Técnico-Científico:** Implementar um pipeline completo de classificação de imagens usando Redes Neurais Convolucionais (CNNs) para distinguir entre cenas urbanas e naturais.
2.  **Crítico-Analítico:** Realizar uma análise crítica sobre o uso, as limitações e os riscos de ferramentas de IA generativa (como Gemini e Copilot) no auxílio ao desenvolvimento de software complexo.

O modelo foi treinado para classificar imagens em duas categorias:
*   **Classe 0: Cena Urbana** (imagens contendo aviões, carros, navios e caminhões).
*   **Classe 1: Cena Natural** (imagens contendo pássaros, gatos, cervos, cachorros, sapos e cavalos).

O relatório completo, incluindo a análise crítica das IAs, pode ser encontrado no arquivo `Relatorio_Tecnico.pdf`.

## 📂 Estrutura do Projeto

```
.
├── docs/
│   └── labels.csv      # Rótulos originais do dataset
├── dataset/            # Pasta contendo as imagens de treinamento (CIFAR-10)
├── main.py             # Script principal para treinar, avaliar e salvar o modelo
├── testar_imagem.py    # Script para carregar o modelo salvo e classificar uma nova imagem
├── classificador_cenas.keras # Arquivo do modelo treinado (gerado após a execução de main.py)
├── pyproject.toml      # Definições do projeto Python e suas dependências
├── uv.lock             # Arquivo de lock para garantir a reprodutibilidade das dependências
└── README.md           # Este arquivo
```

## ⚙️ Configuração do Ambiente

Este projeto utiliza `uv` como gerenciador de pacotes e ambientes virtuais para garantir total reprodutibilidade. É necessário ter uma versão do **Python 3.9.25** instalada no sistema.

### Passo a Passo para Instalação

1.  **Instale o `uv` (se ainda não tiver):**
    `uv` é um resolvedor de pacotes Python extremamente rápido. Siga as instruções de instalação oficiais em seu site: [https://github.com/astral-sh/uv](https://github.com/astral-sh/uv).

2.  **Clone o Repositório:**
    ```bash
    git clone https://github.com/SantLuiz/Classificador-de-Cenas-Urbanas-vs.-Naturais.git trabalho-modelo-ia
    cd trabalho-modelo-ia
    ```

3.  **Crie e Ative o Ambiente Virtual:**
    O projeto está configurado para usar o Python 3.12, pois o TensorFlow (até a data de criação deste projeto) não era compatível com versões mais recentes.

    ```bash
    # Cria um ambiente virtual
    uv venv
    ```

    Ative o ambiente criado:
    *   **Linux/macOS:**
        ```bash
        source .venv/bin/activate
        ```
    *   **Windows (PowerShell):**
        ```bash
        .venv\Scripts\Activate.ps1
        ```

4.  **Instale as Dependências:**
    Com o ambiente ativado, o `uv` instalará todas as bibliotecas necessárias listadas no `pyproject.toml` e `uv.lock`.

    ```bash
    uv sync
    ```
    Isso instalará TensorFlow, Pandas, Scikit-learn, Matplotlib, Pillow e OpenCV.

## 🚀 Como Executar o Projeto

O projeto é dividido em duas fases principais: **treinamento** e **inferência (teste)**.

### Fase 1: Treinamento e Avaliação do Modelo

Nesta fase, o modelo de CNN será treinado do zero usando o dataset CIFAR-10, avaliado e salvo em disco.

1.  **Execute o Script `main.py`:**
    Certifique-se de que o ambiente virtual está ativado e execute o comando:
    ```bash
    python main.py
    ```

2.  **O que Esperar da Execução:**
    *   O script começará carregando e pré-processando as 50.000 imagens da pasta `train/`, o que pode levar alguns minutos.
    *   Em seguida, a arquitetura do modelo será exibida no terminal.
    *   O treinamento será iniciado e o progresso será exibido por 25 épocas. Cada época mostrará a perda (loss) e a acurácia (accuracy) para os dados de treino e validação.
    *   Ao final do treinamento, o script salvará o modelo treinado no arquivo `classificador_cenas.keras`.
    *   Por fim, serão exibidos automaticamente os gráficos de avaliação:
        1.  **Acurácia vs. Época:** Mostra a evolução da acurácia.
        2.  **Perda vs. Época:** Mostra a evolução do erro.
        3.  **Matriz de Confusão:** Detalha os acertos e erros por classe no conjunto de teste.
        4.  **Curva ROC:** Mede a performance do classificador.
    *   No terminal, também será impresso um **Relatório de Classificação** com as métricas de Precisão, Recall e F1-Score para cada classe.

### Fase 2: Testando o Modelo com uma Nova Imagem

Após o treinamento, você pode usar o modelo salvo para classificar qualquer imagem de sua escolha, sem precisar treinar tudo novamente.

1.  **Execute o Script `test.py`:**
    Existem duas formas de usar este script:

    *   **Método 1 (Interativo):**
        Execute o script sem argumentos. Ele pedirá que você forneça o caminho para a imagem.
        ```bash
        python test.py
        ```
        Você pode então **arrastar e soltar** um arquivo de imagem diretamente na janela do terminal e pressionar Enter.

    *   **Método 2 (Via Argumento):**
        Passe o caminho completo para a imagem como um argumento de linha de comando. É recomendado usar aspas.
        ```bash
        python test.py "./docs/urbanas/1.png"
        ```

2.  **O que Esperar da Execução:**
    *   O script carregará instantaneamente o modelo `classificador_cenas.keras`.
    *   Ele processará a imagem fornecida (redimensionando para 32x32 e normalizando).
    *   A saída no terminal será a probabilidade de a imagem pertencer a cada uma das duas classes e a classificação final.

    Exemplo de saída:
    ```
    --- Análise da Imagem: foto_da_praia.jpg ---
    Probabilidade de ser 'Cena Urbana': 1.25%
    Probabilidade de ser 'Cena Natural': 98.75%

    Resultado: A imagem foi classificada como CENA NATURAL.
    ```

## 🧠 Análise do Comportamento do Modelo

### Overfitting
Durante a análise dos gráficos de treinamento (`main.py`), é notável que o modelo começa a sofrer de **overfitting** (sobreajuste) por volta da 8ª época. A acurácia de treinamento continua a subir, mas a de validação estagna. Da mesma forma, a perda de validação começa a aumentar, indicando que o modelo está memorizando os dados de treino em vez de generalizar.

### Critério de Classificação
Uma descoberta crítica deste projeto é que o modelo **não aprendeu a diferenciar "cenas", mas sim "objetos"**. Devido à natureza do dataset CIFAR-10, o modelo aprendeu a associar:
*   **"Natural"** com texturas e formas de animais (pelo, penas, etc.).
*   **"Urbana"** com texturas e formas de veículos (metal, rodas, linhas retas).

Isso leva a classificações contraintuitivas:
*   Um **gato em uma rua de asfalto** é classificado como "Natural", pois as características do gato são dominantes.
*   Um **carro em uma floresta** pode ser classificado como "Natural", pois as texturas de folhas e árvores podem dominar a imagem e superar as características do veículo.

Esta análise está detalhada no relatório técnico e serve como um estudo de caso sobre a importância da escolha do dataset e da validação do comportamento do modelo para além das métricas de acurácia.
