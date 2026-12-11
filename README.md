# Smart Lock: fechadura com reconhecimento facial

Pipeline: **YuNet** (detecção + 5 pontos) → alinhamento 112×112 → **ArcFace** (vetor de 512)
→ **similaridade de cossenos** `E @ q` contra a matriz de cadastrados → serial → Arduino/servo.

## Estrutura
```
models/   face_detection_yunet_2023mar.onnx  (OpenCV Zoo)
          arcface_w600k_mbf.onnx             (InsightFace buffalo_s, ArcFace MobileFaceNet)
src/      config.py       ajustes (limiar, porta serial, câmera...)
          detector.py     YuNet + alinhamento
          reconhecedor.py ArcFace + similaridade de cossenos (BaseDeRostos)
          cadastro.py     captura de fotos e geração da matriz E
          fechadura.py    comunicação serial
          main.py         reconhecimento em tempo real
arduino/smart_lock/smart_lock.ino
dados/    fotos/<pessoa>/*.jpg e embeddings.npz (criados no cadastro)
```

## Como rodar
```powershell
pip install -r requirements.txt
python src/cadastro.py capturar Pedro     # ESPAÇO tira foto, Q sai (5 a 10 fotos)
python src/cadastro.py gerar              # cria dados/embeddings.npz
python src/main.py                        # Q ou ESC para sair
```

Para descobrir a porta do Arduino: `python -m serial.tools.list_ports` e ajuste
`PORTA_SERIAL` em `src/config.py` (use `None` para testar sem o Arduino).

## Ajustes principais (`src/config.py`)
- `LIMIAR_SIMILARIDADE`: similaridade mínima para autorizar. Aumentar = mais rígido.
- `QUADROS_CONSECUTIVOS`: quantos quadros seguidos a mesma pessoa precisa ser reconhecida.
- `TEMPO_ABERTO` (no `.ino`): quanto tempo a trava fica aberta.
