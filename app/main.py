import os
import io
import cv2
import base64
import numpy as np
from fastapi import FastAPI, UploadFile, Form, File, HTTPException
from fastapi.responses import JSONResponse
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# Importações do LangChain atualizadas
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

app = FastAPI(
    title="Multimodal AI Agent API",
    description="Agente autônomo baseado em OpenCV, PyTorch e GPT-4o Vision.",
    version="1.0.0"
)

# --- INICIALIZAÇÃO DO PYTORCH (Cérebro Local Rápido) ---
# Usamos ResNet18 para extração de features/tags leves
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = models.ResNet18_Weights.DEFAULT
resnet = models.resnet18(weights=weights).to(device)
resnet.eval()

# Transformações padrão do ImageNet para o ResNet
preprocess_tensor = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Obtendo as categorias do ImageNet para as tags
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
        print(f"Erro no PyTorch: {e}")
        return ["Nenhuma tag extraída"]

def validate_and_preprocess_image(file_bytes: bytes):
    """Valida e converte imagem usando OpenCV."""
    # Transforma os bytes recebidos num array numpy
    np_arr = np.frombuffer(file_bytes, np.uint8)
    
    # Decodifica usando OpenCV
    img_cv2 = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    
    if img_cv2 is None:
        raise ValueError("O arquivo enviado não é uma imagem válida ou está corrompido.")
    
    # Converte de BGR (OpenCV) para RGB
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    
    # Criamos a imagem PIL para usar no PyTorch
    pil_img = Image.fromarray(img_rgb)
    
    return pil_img, img_rgb

def get_base64_image(file_bytes: bytes) -> str:
    """Converte bytes para string Base64 para envio ao LLM."""
    return base64.b64encode(file_bytes).decode('utf-8')

@app.post("/analyze")
async def analyze_multimodal(
    prompt: str = Form(...),
    image: UploadFile = File(...)
):
    try:
        # 1. Leitura e Validação Básica
        file_bytes = await image.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Arquivo vazio enviado.")
            
        # 2. Visão Computacional: Validação e Pré-processamento (OpenCV)
        try:
            pil_img, img_rgb = validate_and_preprocess_image(file_bytes)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
            
        # 3. Visão Computacional: Extração de Features Locais (PyTorch)
        image_tags = extract_image_tags(pil_img)
        
        # 4. Preparação para o Agente LLM (LangChain)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "sua-chave-openai-aqui":
            raise HTTPException(status_code=500, detail="OPENAI_API_KEY não configurada. Edite o arquivo .env")
            
        # Inicializa o 'Cérebro' do Agente
        chat_agent = ChatOpenAI(
            model="gpt-4o", 
            max_tokens=500,
            temperature=0.2,
            api_key=api_key
        )
        
        # Prepara a imagem em Base64
        base64_img = get_base64_image(file_bytes)
        
        # Constrói o raciocínio multimodal
        enriched_prompt = (
            f"O usuário enviou a seguinte instrução/pergunta: '{prompt}'.\n"
            f"Nosso sistema local de visão computacional (PyTorch) identificou estas tags preliminares: {', '.join(image_tags)}.\n"
            f"Baseado na sua própria análise da imagem e nas tags fornecidas, responda ao usuário."
        )
        
        # Estrutura do LangChain para Modelos de Visão
        message = HumanMessage(
            content=[
                {"type": "text", "text": enriched_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_img}",
                        "detail": "auto"
                    },
                },
            ]
        )
        
        # 5. Tomada de Decisão (Inferência LLM)
        response = chat_agent.invoke([message])
        
        return JSONResponse(content={
            "status": "sucesso",
            "pytorch_analysis": {
                "detected_tags": image_tags
            },
            "llm_decision": response.content
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro interno no processamento: {str(e)}")

@app.get("/health")
def health_check():
    return {"status": "Agente Multimodal Operacional"}
