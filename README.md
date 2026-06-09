# Kicker IQ - Anomaly Detection API (v3)

Esta é uma API REST funcional construída com **FastAPI** para detecção de anomalias no desempenho de jogadores de futebol, utilizando o algoritmo **Isolation Forest** exportado para formato **ONNX**. 

O projeto é baseado no pipeline definido no Jupyter Notebook `Kicker_IsolationForest_v3.ipynb`, garantindo consistência total no pré-processamento, engenharia de features e inferência.

## 📌 Visão Geral do Pipeline

1. **Modelos por Jogador (Athlete ID)**: Cada jogador com mais de 6 sessões de histórico tem seu próprio pipeline contendo `RobustScaler` e `IsolationForest` ajustados às suas métricas.
2. **Engenharia de Features Dinâmica**: A API recebe os dados brutos de uma sessão, busca o histórico do jogador na base (`metadata.json`), calcula os Z-scores expandidos e as médias móveis de 5 sessões sem vazamento de dados, e formata o vetor de 23 features (`MODEL_FEATURES`) exigido pelo modelo.
3. **Singleton Pattern & Lazy-Loading**: Para garantir inicialização instantânea e evitar consumo desnecessário de memória, os modelos ONNX são carregados sob demanda em uma sessão `onnxruntime` em cache na classe singleton `Predictor`.
4. **Respostas Estruturadas**: Retorna a pontuação de anomalia, rótulo descritivo e direção de desvio (Acima ou Abaixo do padrão).

---

## 📁 Estrutura do Projeto

```
isolation-forest-v3/
├── app/
│   ├── main.py                # Inicialização do FastAPI e endpoints
│   ├── config.py              # Configurações do diretório e metadados
│   ├── model/
│   │   ├── predictor.py        # Gerenciador de modelos ONNX (Singleton + Cache)
│   │   └── models/             # Pasta onde os modelos .onnx e metadata.json são guardados
│   ├── schemas/
│   │   └── predict.py          # Schemas Pydantic para requisições e respostas
│   └── utils/
│       └── helpers.py          # Cálculo de z-score e roll5 em pandas (consistência de treino)
├── scripts/
│   └── train_export.py         # Script para treinar e compilar os modelos em ONNX
├── Dockerfile                  # Containerização da API
├── requirements.txt            # Dependências Python
└── README.md                   # Este arquivo de documentação
```

---

## 🚀 Como Executar

### Pré-requisitos
Certifique-se de ter o Python 3.10 ou 3.11 instalado.

### 1. Instalar as Dependências
```bash
pip install -r requirements.txt
```

### 2. Treinar e Exportar os Modelos para ONNX
Execute o script de treino para preencher a pasta `app/model/models/` com os arquivos `.onnx` correspondentes a cada jogador e o arquivo `metadata.json` contendo o histórico de desempenho:
```bash
python scripts/train_export.py
```

### 3. Iniciar o Servidor FastAPI
Inicie a aplicação utilizando o Uvicorn:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Acesse a documentação Swagger interativa em: `http://localhost:8000/docs`.

---

## 🐳 Containerização (Docker)

Para construir a imagem Docker e rodar o contêiner (o processo de build do Docker executa automaticamente o script de treinamento, gerando os modelos ONNX integrados):

```bash
# Construir a imagem
docker build -t kicker-anomaly-api .

# Iniciar o contêiner exposto na porta 8000
docker run -p 8000:8000 kicker-anomaly-api
```

---

## 📡 Endpoints da API

### `POST /predict`
Recebe as métricas de performance da sessão de um atleta e retorna o score de anomalia.

* **Exemplo de Requisição (JSON)**:
  ```json
  {
    "athlete_id": 2432114111,
    "Start Date": "2026-06-09T15:12:46",
    "features": {
      "Distance (m)": 8500.0,
      "High Intensity Running (m)": 450.0,
      "No. of High Intensity Events": 25.0,
      "Sprint Distance (m)": 150.0,
      "No. of Sprints": 10.0,
      "Top Speed (kph)": 28.5,
      "Avg Speed (kph)": 6.8,
      "Accelerations": 45.0,
      "Decelerations": 40.0
    }
  }
  ```

* **Exemplo de Resposta (JSON)**:
  ```json
  {
    "athlete_id": 2432114111,
    "is_anomaly": true,
    "anomaly_score": -0.031136751174926758,
    "atypical_direction": "Abaixo do padrão",
    "anomaly_label": "⚠️ Sessão Atípica — 📉 Abaixo do padrão"
  }
  ```

### `GET /health`
Verifica se o servidor FastAPI e a classe `Predictor` estão inicializados e prontos.

### `GET /model-info`
Retorna metadados gerais sobre os modelos treinados, incluindo a lista de variáveis (`MODEL_FEATURES`), IDs dos atletas disponíveis e taxas de contaminação adaptativas.
