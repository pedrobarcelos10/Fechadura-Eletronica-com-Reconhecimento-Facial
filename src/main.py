"""Smart Lock: reconhecimento facial em tempo real que abre a trava.

Uso:  python src/main.py      (Q ou ESC para sair)
"""
import sys
import time

import cv2

import config
from detector import DetectorYuNet, alinhar_rosto
from fechadura import Fechadura
from reconhecedor import ArcFace, BaseDeRostos
from util import abrir_camera

VERDE, VERMELHO, AMARELO, CINZA = (0, 200, 0), (0, 0, 220), (0, 200, 220), (120, 120, 120)
TEMPO_MENSAGEM_ABERTURA = 3.0  # s que o aviso "AUTORIZADO" fica na tela


def desenhar_barra(tela, texto, cor):
    cv2.rectangle(tela, (0, tela.shape[0] - 50), (tela.shape[1], tela.shape[0]), cor, -1)
    cv2.putText(tela, texto, (15, tela.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)


def main():
    if not config.ARQUIVO_EMBEDDINGS.exists():
        print("Nenhum cadastro encontrado. Rode antes:")
        print("  python src/cadastro.py capturar <nome>")
        print("  python src/cadastro.py gerar")
        sys.exit(1)

    base = BaseDeRostos.carregar(config.ARQUIVO_EMBEDDINGS)
    print(f"{len(base.nomes)} pessoa(s) cadastrada(s): {', '.join(base.nomes)}")
    detector = DetectorYuNet(config.MODELO_YUNET, config.CONFIANCA_MINIMA_DETECCAO)
    arcface = ArcFace(config.MODELO_ARCFACE)
    fechadura = Fechadura()
    camera = abrir_camera(config.INDICE_CAMERA)

    contador, ultimo_nome = 0, None
    ultima_abertura, nome_aberto = 0.0, ""
    t_anterior = time.perf_counter()

    try:
        while True:
            ok, quadro = camera.read()
            if not ok:
                print("Falha ao ler a câmera.")
                break
            agora = time.time()
            tela = quadro.copy()

            rosto = DetectorYuNet.maior_rosto(detector.detectar(quadro))
            estado = "sem_rosto"

            if rosto is not None and min(rosto[2], rosto[3]) >= config.TAMANHO_MINIMO_ROSTO:
                vetor = arcface.extrair(alinhar_rosto(quadro, rosto))
                nome, similaridade, reconhecido = base.identificar(
                    vetor, config.LIMIAR_SIMILARIDADE
                )

                if reconhecido:
                    contador = contador + 1 if nome == ultimo_nome else 1
                    ultimo_nome = nome
                    estado = "verificando"
                    if (contador >= config.QUADROS_CONSECUTIVOS
                            and agora - ultima_abertura >= config.INTERVALO_ENTRE_ABERTURAS):
                        fechadura.abrir()
                        ultima_abertura, nome_aberto = agora, nome
                else:
                    contador, ultimo_nome = 0, None
                    estado = "negado"

                x, y, w, h = rosto[:4].astype(int)
                cor = VERDE if reconhecido else VERMELHO
                rotulo = f"{nome if reconhecido else 'Desconhecido'} ({similaridade:.2f})"
                cv2.rectangle(tela, (x, y), (x + w, y + h), cor, 2)
                cv2.putText(tela, rotulo, (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, cor, 2)
            else:
                contador, ultimo_nome = 0, None
                if rosto is not None:
                    estado = "longe"

            # RF08: resultado na tela
            if agora - ultima_abertura < TEMPO_MENSAGEM_ABERTURA:
                desenhar_barra(tela, f"ACESSO AUTORIZADO: {nome_aberto}", VERDE)
            elif estado == "negado":
                desenhar_barra(tela, "ACESSO NEGADO", VERMELHO)
            elif estado == "verificando":
                desenhar_barra(tela, f"Verificando... {contador}/{config.QUADROS_CONSECUTIVOS}", AMARELO)
            elif estado == "longe":
                desenhar_barra(tela, "Aproxime-se da camera", CINZA)
            else:
                desenhar_barra(tela, "Posicione o rosto na camera", CINZA)

            t_atual = time.perf_counter()
            fps = 1.0 / max(t_atual - t_anterior, 1e-6)
            t_anterior = t_atual
            info = f"{fps:.0f} FPS" + ("  [SIMULACAO]" if fechadura.simulacao else "")
            cv2.putText(tela, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("Smart Lock", tela)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        fechadura.encerrar()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
