"""Funções auxiliares de câmera e de leitura/gravação de imagens."""
import sys

import cv2
import numpy as np


def abrir_camera(indice):
    # No Windows o backend DirectShow abre a webcam bem mais rápido.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(indice, backend)
    if not camera.isOpened():
        raise RuntimeError(f"Não foi possível abrir a câmera {indice}.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return camera


# cv2.imread/imwrite falham com acentos no caminho no Windows (ex.: "João"),
# por isso a leitura e a gravação passam pelo NumPy.
def ler_imagem(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR)


def salvar_imagem(caminho, imagem):
    ok, dados = cv2.imencode(caminho.suffix, imagem)
    if ok:
        dados.tofile(str(caminho))
    return ok
