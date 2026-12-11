"""Cadastro de pessoas autorizadas (RF03).

Uso:
    python src/cadastro.py capturar <nome>   # tira fotos pela webcam
    python src/cadastro.py gerar             # gera a matriz de embeddings
"""
import sys

import cv2
import numpy as np

import config
from detector import DetectorYuNet, alinhar_rosto
from reconhecedor import ArcFace, BaseDeRostos, normalizar
from util import abrir_camera, ler_imagem, salvar_imagem

EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp"}


def capturar(nome):
    pasta = config.PASTA_FOTOS / nome
    pasta.mkdir(parents=True, exist_ok=True)
    detector = DetectorYuNet(config.MODELO_YUNET, config.CONFIANCA_MINIMA_DETECCAO)
    camera = abrir_camera(config.INDICE_CAMERA)
    total = len([f for f in pasta.iterdir() if f.suffix.lower() in EXTENSOES])

    print("ESPAÇO = tirar foto | Q = sair")
    print("Dica: tire de 5 a 10 fotos variando um pouco o ângulo e a luz.")
    try:
        while True:
            ok, quadro = camera.read()
            if not ok:
                break
            rostos = detector.detectar(quadro)
            tela = quadro.copy()
            for r in rostos:
                x, y, w, h = r[:4].astype(int)
                cv2.rectangle(tela, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(tela, f"{nome}: {total} fotos", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("Cadastro", tela)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):
                break
            if tecla == ord(" "):
                if len(rostos) != 1:
                    print(f"Foto ignorada: {len(rostos)} rostos na imagem (precisa ser 1).")
                    continue
                total += 1
                salvar_imagem(pasta / f"{total:03d}.jpg", quadro)
                print(f"Foto {total} salva.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def gerar():
    detector = DetectorYuNet(config.MODELO_YUNET, config.CONFIANCA_MINIMA_DETECCAO)
    arcface = ArcFace(config.MODELO_ARCFACE)
    nomes, linhas = [], []

    if not config.PASTA_FOTOS.exists():
        print(f"Nenhuma foto encontrada em {config.PASTA_FOTOS}")
        return

    for pasta in sorted(p for p in config.PASTA_FOTOS.iterdir() if p.is_dir()):
        embeddings = []
        for arquivo in sorted(pasta.iterdir()):
            if arquivo.suffix.lower() not in EXTENSOES:
                continue
            imagem = ler_imagem(arquivo)
            if imagem is None:
                print(f"  [aviso] não foi possível ler {arquivo.name}")
                continue
            rosto = DetectorYuNet.maior_rosto(detector.detectar(imagem))
            if rosto is None:
                print(f"  [aviso] nenhum rosto em {pasta.name}/{arquivo.name}")
                continue
            embeddings.append(arcface.extrair(alinhar_rosto(imagem, rosto)))

        if not embeddings:
            print(f"{pasta.name}: nenhuma foto válida, pessoa ignorada.")
            continue

        # Matriz das fotos da pessoa (fotos x 512) -> média -> normaliza.
        fotos = np.stack(embeddings)
        media = normalizar(fotos.mean(axis=0))
        # Quão parecida cada foto é com a média: ajuda a escolher o limiar.
        sims = fotos @ media
        print(f"{pasta.name}: {len(fotos)} fotos | similaridade com a média "
              f"min={sims.min():.2f} média={sims.mean():.2f}")
        nomes.append(pasta.name)
        linhas.append(media)

    if not linhas:
        print("Nenhuma pessoa cadastrada.")
        return

    base = BaseDeRostos(nomes, np.stack(linhas))
    base.salvar(config.ARQUIVO_EMBEDDINGS)
    print(f"\nMatriz E {base.matriz.shape} salva em {config.ARQUIVO_EMBEDDINGS}")

    # Similaridade entre pessoas diferentes: deve ficar bem abaixo do limiar.
    if len(nomes) > 1:
        cruzada = base.matriz @ base.matriz.T
        np.fill_diagonal(cruzada, -1)
        i, j = np.unravel_index(np.argmax(cruzada), cruzada.shape)
        print(f"Par de pessoas mais parecido: {nomes[i]} x {nomes[j]} = {cruzada[i, j]:.2f} "
              f"(limiar atual: {config.LIMIAR_SIMILARIDADE})")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "capturar":
        capturar(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "gerar":
        gerar()
    else:
        print(__doc__)
