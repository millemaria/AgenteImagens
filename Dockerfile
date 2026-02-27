# Usa uma imagem oficial do Python minimalista
FROM python:3.10-slim

# Metadados
LABEL maintainer="Senior AI Engineer"
LABEL implementation="Multimodal AI Agent"

# Define o diretório de trabalho interno
WORKDIR /app

# Instalação de dependências do sistema para o OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copia e instala as dependências Python
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copia o código da aplicação
COPY ./app ./app

# Expõe a porta que o FastAPI vai rodar
EXPOSE 8000

# Comando para rodar a aplicação usando uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
