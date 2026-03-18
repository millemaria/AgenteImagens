import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import cv2
import base64
import numpy as np
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.responses import JSONResponse
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
    before_sleep_log,
    RetryError,
)

# SDK oficial do Google Gemini (usa API v1 estável, sem v1beta)
import google.generativeai as genai
import google.api_core.exceptions as google_exceptions

app = FastAPI(
    title="Multimodal AI Agent API",
    description="Agente autônomo baseado em OpenCV, PyTorch e Gemini Vision.",
    version="2.0.0"
)

# --- INICIALIZAÇÃO DO PYTORCH (Cérebro Local Rápido) ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = models.ResNet18_Weights.DEFAULT
resnet = models.resnet18(weights=weights).to(device)
resnet.eval()

preprocess_tensor = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

categories = weights.meta["categories"]

def extract_image_tags(pil_image: Image.Image) -> list:
    """Extrai top 3 tags da imagem usando PyTorch localmente."""
    try:
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        input_tensor = preprocess_tensor(pil_image)
        input_batch = input_tensor.unsqueeze(0).to(device)
        with torch.no_grad():
            output = resnet(input_batch)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top3_prob, top3_catid = torch.topk(probabilities, 3)
        tags = [f"{categories[catid]} ({prob.item():.2f})" for prob, catid in zip(top3_prob, top3_catid)]
        return tags
    except Exception as e:
        logger.error(f"Erro no PyTorch: {e}")
        return ["Nenhuma tag extraída"]

def validate_and_preprocess_image(file_bytes: bytes):
    """Valida e converte imagem usando OpenCV."""
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img_cv2 = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_cv2 is None:
        raise ValueError("O arquivo enviado não é uma imagem válida ou está corrompido.")
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    return pil_img, img_rgb


# --- RETRY AUTOMÁTICO PARA O GEMINI ---
@retry(
    retry=retry_if_exception_type((
        google_exceptions.ResourceExhausted,
        google_exceptions.ServiceUnavailable,
        google_exceptions.DeadlineExceeded,
    )),
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=2, min=2, max=10),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def invocar_gemini(model: genai.GenerativeModel, prompt: str, image_bytes: bytes, mime_type: str) -> str:
    """Chama o Gemini Vision com retry automático."""
    logger.info("Enviando imagem para Gemini Vision...")
    image_part = {"mime_type": mime_type, "data": image_bytes}
    response = model.generate_content([prompt, image_part])
    logger.info("Resposta recebida do Gemini com sucesso.")
    return response.text


@app.post("/analyze")
async def analyze_multimodal(
    prompt: str = Form(...),
    image: UploadFile = File(...),
):
    try:
        # 1. Leitura e Validação Básica
        file_bytes = await image.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Arquivo vazio enviado.")

        allowed_types = ["image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"]
        mime_type = image.content_type or "image/jpeg"
        if mime_type not in allowed_types:
            raise HTTPException(
                status_code=400,
                detail=f"Tipo de arquivo não suportado: '{mime_type}'. Envie JPG, PNG ou WebP."
            )

        logger.info(f"Recebida imagem: {image.filename} ({mime_type}), tamanho: {len(file_bytes)} bytes")

        # 2. Visão Computacional: Validação via OpenCV
        try:
            pil_img, _ = validate_and_preprocess_image(file_bytes)
        except ValueError as e:
            logger.error(f"Erro no OpenCV: {e}")
            raise HTTPException(status_code=400, detail=str(e))

        # 3. Extração de Features Locais via PyTorch
        image_tags = extract_image_tags(pil_img)
        logger.info(f"Tags PyTorch detectadas: {image_tags}")

        # 4. Configurar SDK do Gemini
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key or api_key == "sua-chave-gemini-aqui":
            raise HTTPException(status_code=500, detail="GOOGLE_API_KEY não configurada. Edite o arquivo .env")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            generation_config=genai.GenerationConfig(
                max_output_tokens=500,
                temperature=0.2,
            )
        )

        # 5. Construir prompt enriquecido
        enriched_prompt = (
            f"O usuário enviou a seguinte instrução/pergunta: '{prompt}'.\n"
            f"Nosso sistema local de visão computacional (PyTorch) identificou estas tags preliminares: {', '.join(image_tags)}.\n"
            f"Baseado na sua própria análise da imagem e nas tags fornecidas, responda ao usuário em português."
        )

        # 6. Chamada ao Gemini com retry
        try:
            llm_response = invocar_gemini(model, enriched_prompt, file_bytes, mime_type)
            retry_count = invocar_gemini.statistics.get("attempt_number", 1)
        except RetryError as re:
            logger.error(f"Falha após todas as tentativas: {re}")
            raise HTTPException(
                status_code=429,
                detail="⏳ Quota do Gemini atingida. Aguarde 1 minuto e tente novamente."
            )

        return JSONResponse(content={
            "status": "sucesso",
            "modelo": "gemini-2.5-pro",
            "pytorch_analysis": {
                "detected_tags": image_tags
            },
            "llm_decision": llm_response,
            "retry_info": {
                "tentativas": retry_count,
                "mensagem": "OK" if retry_count == 1 else f"Sucesso após {retry_count} tentativas"
            }
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"ERRO INESPERADO em /analyze: {type(e).__name__}: {e}", exc_info=True)
        error_msg = str(e)
        if "API_KEY_INVALID" in error_msg or "api key" in error_msg.lower():
            raise HTTPException(status_code=401, detail="❌ GOOGLE_API_KEY inválida. Verifique o arquivo .env")
        elif "quota" in error_msg.lower() or "ResourceExhausted" in type(e).__name__:
            raise HTTPException(status_code=429, detail="⏳ Quota do Gemini atingida. Aguarde alguns minutos.")
        elif "404" in error_msg:
            raise HTTPException(status_code=404, detail=f"❌ Modelo não encontrado: {error_msg}")
        else:
            raise HTTPException(status_code=500, detail=f"Erro interno: {error_msg}")


@app.get("/health")
def health_check():
    return {"status": "Agente Multimodal Operacional", "modelo_llm": "gemini-2.5-pro"}
