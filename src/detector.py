"""Detecção de rostos com YuNet (ONNX) e alinhamento para o ArcFace."""
import cv2
import numpy as np

# Posição padrão dos 5 pontos faciais numa imagem 112x112, usada no treino
# do ArcFace (olho esq., olho dir., nariz, canto esq. e dir. da boca,
# na ordem em que aparecem da esquerda para a direita na imagem).
PONTOS_REFERENCIA_ARCFACE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class DetectorYuNet:
    def __init__(self, caminho_modelo, confianca_minima=0.9, limiar_nms=0.3):
        self.detector = cv2.FaceDetectorYN.create(
            str(caminho_modelo), "", (320, 320), confianca_minima, limiar_nms, 5000
        )

    def detectar(self, quadro):
        """Retorna um array (N, 15) com um rosto por linha:
        [x, y, w, h, 5 pares de pontos (x, y), score]."""
        altura, largura = quadro.shape[:2]
        self.detector.setInputSize((largura, altura))
        _, rostos = self.detector.detect(quadro)
        if rostos is None:
            return np.empty((0, 15), dtype=np.float32)
        return rostos

    @staticmethod
    def maior_rosto(rostos):
        """Escolhe o rosto de maior área (a pessoa mais perto da câmera)."""
        if len(rostos) == 0:
            return None
        areas = rostos[:, 2] * rostos[:, 3]
        return rostos[int(np.argmax(areas))]


def alinhar_rosto(quadro, rosto, tamanho=112):
    """Usa os 5 pontos do YuNet para girar/escalar o rosto até a posição
    padrão do ArcFace e recorta uma imagem 112x112."""
    pontos = rosto[4:14].reshape(5, 2).astype(np.float32)
    matriz, _ = cv2.estimateAffinePartial2D(
        pontos, PONTOS_REFERENCIA_ARCFACE, method=cv2.LMEDS
    )
    return cv2.warpAffine(quadro, matriz, (tamanho, tamanho), borderValue=0)
