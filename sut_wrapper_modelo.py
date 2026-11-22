"""Modelo de wrapper para os SUTs (I3D e ST-GCN do ASL Citizen). Copie para ~/ferramentas/sut_wrapper.py e
preencha as duas funções marcadas com o código que você já usa para rodar os modelos.

Contrato com o ambiente de validação:
  python sut_wrapper.py --modelo i3d --video caminho.mp4 --saida resultado.json --topk 3
  -> grava {"topk": [["GLOSA", score], ...]} com as glosas escritas como nos CSVs do ASL Citizen.

O wrapper roda no ambiente conda dos modelos (asl_citizen no config.yaml), separado do ambiente do notebook.
Para o ST-GCN, faça aqui a mesma extração de pontos que o seu pipeline usa no treino, para que o teste veja
exatamente a entrada que o modelo vê.
"""
import argparse
import json


def carregar_modelo(nome: str):
    """Devolve (modelo, lista_de_glosas). PREENCHA com o carregamento do checkpoint do I3D ou do ST-GCN."""
    raise NotImplementedError('Implemente o carregamento do modelo do ASL Citizen aqui.')


def prever(modelo, glosas, video: str, k: int):
    """Devolve [(glosa, score), ...] ordenado do mais provável ao menos provável. PREENCHA com a sua inferência:
    leitura do vídeo, pré-processamento igual ao do teste do ASL Citizen, forward e softmax."""
    raise NotImplementedError('Implemente a inferência aqui.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modelo', required=True, choices=['i3d', 'stgcn'])
    p.add_argument('--video', required=True)
    p.add_argument('--saida', required=True)
    p.add_argument('--topk', type=int, default=3)
    a = p.parse_args()
    modelo, glosas = carregar_modelo(a.modelo)
    topk = prever(modelo, glosas, a.video, a.topk)
    with open(a.saida, 'w', encoding='utf-8') as f:
        json.dump({'topk': [[g, float(s)] for g, s in topk[:a.topk]]}, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
