"""Extração de características com ArcFace (ONNX) e comparação por
similaridade de cossenos entre o vetor do rosto e a matriz de cadastrados."""
import cv2
import numpy as np
import onnxruntime as ort


def normalizar(vetor):
    """Divide o vetor pela sua norma, deixando ||v|| = 1."""
    return vetor / np.linalg.norm(vetor)


class ArcFace:
    def __init__(self, caminho_modelo):
        self.sessao = ort.InferenceSession(
            str(caminho_modelo), providers=["CPUExecutionProvider"]
        )
        self.nome_entrada = self.sessao.get_inputs()[0].name

    def extrair(self, rosto_alinhado_bgr):
        """Recebe o rosto 112x112 (BGR) e devolve o embedding de 512
        posições já normalizado."""
        # BGR -> RGB, pixels de [0, 255] para [-1, 1], formato (1, 3, 112, 112)
        blob = cv2.dnn.blobFromImage(
            rosto_alinhado_bgr,
            scalefactor=1.0 / 127.5,
            size=(112, 112),
            mean=(127.5, 127.5, 127.5),
            swapRB=True,
        )
        embedding = self.sessao.run(None, {self.nome_entrada: blob})[0][0]
        return normalizar(embedding.astype(np.float32))


class BaseDeRostos:
    """Guarda a matriz E (N pessoas x 512) e a lista de nomes.

    Cada linha de E é o embedding médio (normalizado) de uma pessoa."""

    def __init__(self, nomes, matriz):
        self.nomes = list(nomes)
        self.matriz = matriz.astype(np.float32)

    @classmethod
    def carregar(cls, caminho):
        dados = np.load(caminho)
        return cls(dados["nomes"], dados["matriz"])

    def salvar(self, caminho):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        np.savez(caminho, nomes=np.array(self.nomes), matriz=self.matriz)

    def similaridades(self, vetor):
        """Similaridade de cossenos do vetor com todas as pessoas de uma vez.

        cos(a, b) = a . b / (||a|| ||b||). Como as linhas de E e o vetor já
        têm norma 1, isso vira um único produto matriz x vetor: E @ q."""
        return self.matriz @ vetor

    def identificar(self, vetor, limiar):
        """Retorna (nome, similaridade, autorizado)."""
        if len(self.nomes) == 0:
            return None, 0.0, False
        sims = self.similaridades(vetor)
        indice = int(np.argmax(sims))
        melhor = float(sims[indice])
        return self.nomes[indice], melhor, melhor >= limiar
