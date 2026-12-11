"""Configurações do Smart Lock. Ajuste os valores aqui durante os testes."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

# Modelos ONNX
MODELO_YUNET = RAIZ / "models" / "face_detection_yunet_2023mar.onnx"
MODELO_ARCFACE = RAIZ / "models" / "arcface_w600k_mbf.onnx"

# Dados de cadastro
PASTA_FOTOS = RAIZ / "dados" / "fotos"          # uma subpasta por pessoa
ARQUIVO_EMBEDDINGS = RAIZ / "dados" / "embeddings.npz"

# Câmera
INDICE_CAMERA = 0

# Detecção (YuNet)
CONFIANCA_MINIMA_DETECCAO = 0.9   # score mínimo para aceitar um rosto
TAMANHO_MINIMO_ROSTO = 80         # px; rostos menores (longe) são ignorados

# Reconhecimento (ArcFace + similaridade de cossenos)
LIMIAR_SIMILARIDADE = 0.45        # critério de aceitação: ajustar nos testes
QUADROS_CONSECUTIVOS = 5          # quadros seguidos reconhecidos antes de abrir
INTERVALO_ENTRE_ABERTURAS = 8.0   # s; evita mandar "abrir" repetidamente

# Arduino (serial USB)
PORTA_SERIAL = "COM3"             # None = modo simulação (sem Arduino)
BAUD_RATE = 9600
COMANDO_ABRIR = b"A"
COMANDO_FECHAR = b"F"
