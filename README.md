# 🤖 Multimodal AI Agent

> Agente de Inteligência Artificial multimodal capaz de analisar imagens combinando **Visão Computacional local** (OpenCV + PyTorch) com **LLM de última geração** (Google Gemini), servido via API REST com FastAPI e containerizado com Docker.

---

## 📋 Índice

- [Visão Geral](#-visão-geral)
- [Arquitetura](#-arquitetura)
- [Tecnologias](#-tecnologias)
- [Pré-requisitos](#-pré-requisitos)
- [Configuração](#-configuração)
- [Como Rodar](#-como-rodar)
- [Endpoints da API](#-endpoints-da-api)
- [Exemplo de Uso](#-exemplo-de-uso)
- [Estrutura do Projeto](#-estrutura-do-projeto)
- [Limites do Free Tier](#-limites-do-free-tier)

---

## 🧠 Visão Geral

Este projeto implementa um **Agente de IA Multimodal** que processa imagens em três etapas integradas:

1. **Validação e pré-processamento** da imagem via **OpenCV**
2. **Extração de tags/features** localmente com **PyTorch (ResNet18 + ImageNet)**
3. **Análise semântica profunda** com **Google Gemini Vision** (LLM na nuvem)

O resultado é uma resposta enriquecida que combina o poder da visão computacional clássica com a linguagem natural de um modelo de linguagem de ponta.

---

## 🏗️ Arquitetura

```
┌─────────────────────────────────────────────────────────────┐
│                     Cliente (HTTP)                          │
│              POST /analyze  { prompt + imagem }             │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                   FastAPI (uvicorn)                         │
│                                                             │
│   ┌──────────────┐   ┌──────────────┐   ┌───────────────┐  │
│   │   OpenCV     │──▶│   PyTorch    │──▶│ Google Gemini │  │
│   │  Validação   │   │  ResNet18    │   │    Vision     │  │
│   │  & Decode    │   │  Top-3 Tags  │   │  (via SDK)    │  │
│   └──────────────┘   └──────────────┘   └───────────────┘  │
│                                                             │
│              JSON Response enriquecido                      │
└─────────────────────────────────────────────────────────────┘
                           │
              ┌────────────┴────────────┐
              │     Docker Container    │
              │   (python:3.10-slim)    │
              └─────────────────────────┘
```

---

## 🛠️ Tecnologias

| Camada | Tecnologia | Versão | Função |
|---|---|---|---|
| **API** | FastAPI | 0.109.2 | Servidor REST |
| **Server** | Uvicorn | 0.27.1 | ASGI Server |
| **Visão CV** | OpenCV | 4.9.0 | Validação e decode de imagens |
| **Deep Learning** | PyTorch | 2.2.0 (CPU) | Extração de features locais |
| **Modelos** | TorchVision ResNet18 | 0.17.0 | Classificação ImageNet |
| **LLM** | Google Gemini 2.0 Flash | - | Análise semântica e linguagem natural |
| **SDK IA** | google-generativeai | 0.7.2 | Integração com Gemini API |
| **Resiliência** | Tenacity | 8.2.3 | Retry automático em falhas |
| **Container** | Docker + Compose | - | Isolamento e deploy |

---

## ✅ Pré-requisitos

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) instalado e rodando
- Conta Google para obter a chave de API gratuita do Gemini
- Chave de API do Google AI Studio: [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)

---

## ⚙️ Configuração

### 1. Clone o repositório

```bash
git clone <url-do-repositório>
cd IA
```

### 2. Configure a chave de API

Edite o arquivo `.env` na raiz do projeto:

```env
GOOGLE_API_KEY=AIzaSy...sua_chave_aqui...
```

> 💡 **Como obter a chave gratuita:**
> 1. Acesse [aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey)
> 2. Clique em **"Create API Key"** → **"Create API key in new project"**
> 3. Copie a chave gerada e cole no `.env`

---

## 🚀 Como Rodar

### Subir o projeto (primeira vez — faz o build)

```bash
docker-compose up --build -d
```

> ⏳ O primeiro build pode demorar 10-15 minutos por baixar PyTorch (~186 MB).

### Subir sem rebuild (após o primeiro build)

```bash
docker-compose up -d
docker start multimodal_agent
```

### Verificar se está rodando

```bash
docker ps
docker logs multimodal_agent --tail 20
```

### Parar o projeto

```bash
docker-compose down
```

---

## 📡 Endpoints da API

### `POST /analyze` — Analisar Imagem

Analisa uma imagem com um prompt personalizado.

**Request (multipart/form-data):**

| Campo | Tipo | Descrição |
|---|---|---|
| `prompt` | `string` | Pergunta ou instrução sobre a imagem |
| `image` | `file` | Imagem (JPG, PNG, WebP, GIF, BMP) |

**Response (200 OK):**

```json
{
  "status": "sucesso",
  "modelo": "gemini-2.0-flash",
  "pytorch_analysis": {
    "detected_tags": [
      "golden retriever (0.82)",
      "Labrador retriever (0.07)",
      "kuvasz (0.02)"
    ]
  },
  "llm_decision": "A imagem mostra um golden retriever adulto em um parque...",
  "retry_info": {
    "tentativas": 1,
    "mensagem": "OK"
  }
}
```

---

### `GET /health` — Status da API

Verifica se o servidor está operacional.

**Response (200 OK):**

```json
{
  "status": "Agente Multimodal Operacional",
  "modelo_llm": "gemini-2.0-flash"
}
```

---

## 🧪 Exemplo de Uso

### Via Swagger UI (recomendado)

Acesse **[http://localhost:8000/docs](http://localhost:8000/docs)** no navegador.

### Via cURL

```bash
curl -X POST "http://localhost:8000/analyze" \
  -F "prompt=O que tem nessa imagem? Descreva detalhadamente." \
  -F "image=@/caminho/para/sua/imagem.jpg"
```

### Via Python

```python
import requests

with open("minha_imagem.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/analyze",
        data={"prompt": "O que tem nessa imagem?"},
        files={"image": ("imagem.jpg", f, "image/jpeg")}
    )

print(response.json())
```

---

## 📁 Estrutura do Projeto

```
IA/
├── app/
│   ├── __init__.py
│   └── main.py          # Lógica principal da API
├── .env                 # Chave de API (não versionar!)
├── .gitignore
├── docker-compose.yml   # Orquestração dos containers
├── Dockerfile           # Imagem Docker da aplicação
├── requirements.txt     # Dependências Python
└── README.md
```

---

## ⚠️ Limites do Free Tier (Google Gemini)

| Limite | Valor |
|---|---|
| Requisições por minuto (RPM) | 15 |
| Requisições por dia (RPD) | 1.500 |
| Tokens por minuto (TPM) | 1.000.000 |

> Se atingir o limite de quota, aguarde alguns minutos ou até a meia-noite (quando o limite diário reseta). Para maior capacidade, considere adicionar créditos na conta Google Cloud.

---

## 🔒 Segurança

- **Nunca commite o arquivo `.env`** com sua chave de API no Git
- O `.gitignore` já está configurado para ignorar o `.env`
- A chave é injetada no container via variável de ambiente em tempo de execução

---

## 📄 Licença

Este projeto foi desenvolvido para fins educacionais e de demonstração de agentes de IA multimodais.
