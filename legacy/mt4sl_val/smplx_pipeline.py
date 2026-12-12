"""Estratégia SMPL-X: ajuste com o DexAvatar -> recuperação dos parâmetros -> novo corpo (betas) e ritmo -> Blender.

Etapas e onde rodam:
1. preparar(): extrai os quadros da semente e registra trecho ativo e classe (uma/duas mãos) nos arquivos do DexAvatar;
2. rodar_dexavatar(): Sapiens, SMPLer-X, HaMeR e otimização com SignBPoser/SignHPoser (ambientes do próprio DexAvatar;
   os scripts dele usam a GPU 0);
3. recuperar(): lê parâmetros (.pkl) e malhas (.obj) por quadro e reajusta todas as poses para reproduzir as malhas
   finais (o .pkl não guarda a pose das mãos decodificada pelo SignHPoser);
4. malhas_identidade(): aplica os novos betas e o ritmo e salva a sequência de vértices no referencial da câmera;
5. renderizar(): Blender sem interface (blender_render.py) e composição sobre o fundo.
"""
from __future__ import annotations

import json
import pickle
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from . import pontos as P
from .perturbacao import mapa_temporal, reamostrar
from .util import extrair_quadros, gravar_video, rodar_no_ambiente, salvar_json, sha256

# uma etapa pesada (Sapiens, SMPLer-X, HaMeR) por GPU; a otimização, leve na GPU, roda em paralelo
_TRAVAS = {}

PARAMS_POSE = ['global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose', 'jaw_pose', 'leye_pose', 'reye_pose', 'transl']


def _modelo_arquivo(cfg):
    d = Path(cfg['smplx']['modelo_dir']) / 'smplx'
    for ext in ('npz', 'pkl'):
        if (d / f'SMPLX_NEUTRAL.{ext}').exists():
            return d / f'SMPLX_NEUTRAL.{ext}', ext
    return None, None


def checar(cfg):
    r = Path(cfg['smplx']['dexavatar_repo'])
    arq, _ = _modelo_arquivo(cfg)
    itens = {
        'repositório DexAvatar': (r / 'Full_running_command.sh').exists(),
        'SMPL-X (SMPLX_NEUTRAL)': arq is not None,
        'MANO (hamer/_DATA/data/mano/MANO_RIGHT.pkl)': (r / 'hamer/_DATA/data/mano/MANO_RIGHT.pkl').exists(),
        'HaMeR (hamer/_DATA/hamer_ckpts)': (r / 'hamer/_DATA/hamer_ckpts').exists(),
        'SMPLer-X (checkpoints/smpler_x_h32.pth.tar)': (r / 'checkpoints/smpler_x_h32.pth.tar').exists(),
        'mmdet (checkpoints/mmdet)': (r / 'checkpoints/mmdet').exists(),
        'Sapiens (repositório em DexAvatar/sapiens)': (r / 'sapiens/lite/demo/vis_pose.py').exists(),
        'Sapiens (checkpoint torchscript)': Path(cfg['smplx']['sapiens_checkpoint']).exists(),
        'SignBPoser': (r / 'dexavatar_fitting/smplifyx/signbposer').exists(),
        'SignHPoser': (r / 'dexavatar_fitting/smplifyx/signhposer').exists(),
        'malha UV (smplx_uv_new.obj)': Path(cfg['smplx']['uv_obj']).exists(),
        'Blender': Path(cfg['blender']['executavel']).exists(),
    }
    return itens


# ------------------------------------------------------------------ 1. preparo
def preparar(cfg, semente_id, video, pts):
    r = Path(cfg['smplx']['dexavatar_repo'])
    raiz = Path(cfg['pastas']['trabalho']) / 'geracao/smplx/dex_entrada' / semente_id
    if not (raiz / 'images').exists() or not any((raiz / 'images').iterdir()):
        extrair_quadros(video, raiz / 'images', padrao='frame_%05d.png')
    ini, fim = P.segmento_ativo(pts)
    classe = P.classe_maos(pts)
    dados = r / 'data'
    for nome in ('signs.txt', 'segment.json'):  # cópia de segurança dos arquivos originais do repositório
        if (dados / nome).exists() and not (dados / (nome + '.orig')).exists():
            shutil.copy(dados / nome, dados / (nome + '.orig'))
    seg = json.loads((dados / 'segment.json').read_text()) if (dados / 'segment.json').exists() else {}
    seg[semente_id] = [int(ini), int(fim)]
    (dados / 'segment.json').write_text(json.dumps(seg, indent=4))
    linhas = (dados / 'signs.txt').read_text().splitlines() if (dados / 'signs.txt').exists() else []
    linhas = [l for l in linhas if l.split(' ')[0] != semente_id] + [f'{semente_id} {classe}']
    (dados / 'signs.txt').write_text('\n'.join(linhas) + '\n')
    return {'raiz': str(raiz), 'segmento': [int(ini), int(fim)], 'classe': classe}


# ------------------------------------------------------------------ 2. DexAvatar
def gpus_ajuste(cfg):
    g = cfg['smplx'].get('gpu_ajuste', 0)
    return [int(x) for x in g] if isinstance(g, list) else [int(g)]


def pasta_ajuste(cfg, semente_id):
    return Path(cfg['pastas']['trabalho']) / 'geracao/smplx/dex_saida' / semente_id


def _sapiens_para_pkl(pasta_json, pasta_imgs, destino):
    """Converte os JSONs do Sapiens (vis_pose.py) no sapiens.pkl que o DexAvatar lê.

    Chave: 'images/<arquivo>'; valor: (pontos [1, 133, 2], confiança [1, 133]) da pessoa com maior confiança média.
    O DexAvatar publicado não traz esta conversão, por isso ela é feita aqui.
    """
    d = {}
    for img in sorted(Path(pasta_imgs).glob('*.png')):
        j = Path(pasta_json) / (img.stem + '.json')
        if not j.exists():
            continue
        inst = json.loads(j.read_text())['instance_info']
        if not inst:
            continue
        melhor = max(inst, key=lambda x: float(np.mean(x['keypoint_scores'])))
        d[f'images/{img.name}'] = (np.asarray(melhor['keypoints'], np.float32)[None],
                                   np.asarray(melhor['keypoint_scores'], np.float32)[None])
    with open(destino, 'wb') as f:
        pickle.dump(d, f)
    return len(d)


def rodar_dexavatar(cfg, semente_id, refazer=False, gpu=None):
    """Roda as quatro etapas do DexAvatar separadamente (com tempo de cada uma) e devolve o tempo total.

    Equivale ao Full_running_command.sh, com duas correções: o Sapiens roda sem detector (há uma pessoa por quadro)
    e gera o sapiens.pkl esperado pela otimização; e a GPU é escolhida pelo config (smplx.gpu_ajuste).
    """
    sm = cfg['smplx']
    r = Path(sm['dexavatar_repo'])
    raiz = Path(cfg['pastas']['trabalho']) / 'geracao/smplx/dex_entrada' / semente_id
    saida = pasta_ajuste(cfg, semente_id)
    if not refazer and list((saida / 'smplifyx').rglob('*.obj')):  # já ajustado: devolve o tempo medido antes
        return sum(json.loads((saida / 'tempos.json').read_text()).values()) if (saida / 'tempos.json').exists() else None
    saida.mkdir(parents=True, exist_ok=True)
    g = int(gpu if gpu is not None else gpus_ajuste(cfg)[0])
    # retoma: etapas cuja saída já existe são puladas e mantêm o tempo medido antes
    tempos = json.loads((saida / 'tempos.json').read_text()) if (saida / 'tempos.json').exists() else {}
    with _TRAVAS.setdefault(g, threading.Lock()):
        # 1. Sapiens (133 pontos de corpo inteiro), imagem inteira como caixa
        lista = saida / 'lista_imagens.txt'
        lista.write_text('\n'.join(str(p) for p in sorted((raiz / 'images').glob('*.png'))) + '\n')
        cmd = (f"python demo/vis_pose.py {sm['sapiens_checkpoint']} --num_keypoints 133 --batch-size {sm.get('sapiens_lote', 4)} "
               f"--input {lista} --output-root {saida / 'sapiens'} --radius 4 --kpt-thr 0.3")
        if not (saida / 'sapiens.pkl').exists():
            tempos['sapiens_s'] = rodar_no_ambiente('sapiens_lite', cmd, cwd=r / 'sapiens/lite', log=saida / 'log_1_sapiens.txt', gpu=g)
        if _sapiens_para_pkl(saida / 'sapiens', raiz / 'images', saida / 'sapiens.pkl') == 0:
            raise RuntimeError(f'O Sapiens não produziu pontos; veja {saida / "log_1_sapiens.txt"}.')
        # 2. SMPLer-X (estimativa inicial do corpo)
        cmd = f"python script_smplerx.py --path {raiz} --split_num 1 --gpu_id {g} --output_path {saida}"
        if not any((saida / 'smplerx/smplx').glob('*')):
            tempos['smplerx_s'] = rodar_no_ambiente('smpler_x', cmd, cwd=r / 'SMPLer-X/main', log=saida / 'log_2_smplerx.txt')
        if not any((saida / 'smplerx/smplx').glob('*')):  # script_smplerx.py ignora o código de saída do inference.py
            raise RuntimeError(f'O SMPLer-X não produziu parâmetros; veja {saida / "log_2_smplerx.txt"}.')
        # 3. forma média e HaMeR (mãos)
        cmd = (f"python M3_mean_shape_smplerx.py --input_path {raiz} --output_path {saida} && echo neutral > {saida}/gender.txt && "
               f"cd hamer && python demo.py --img_folder {raiz}/images --out_folder {saida}/hamer --batch_size=48 "
               f"--side_view --save_mesh --full_frame")
        if not (saida / 'hamer/hamer.pkl').exists():
            tempos['hamer_s'] = rodar_no_ambiente('dexavatar', cmd, cwd=r, log=saida / 'log_3_hamer.txt', gpu=g)
        classe = next((l.split(' ')[1] for l in (r / 'data/signs.txt').read_text().splitlines()
                       if l.split(' ')[0] == semente_id), '~0')
        cmd = f"python {Path(__file__).with_name('hamer_completar.py')} {saida}/hamer/hamer.pkl {raiz}/images '{classe}'"
        rodar_no_ambiente('dexavatar', cmd, log=saida / 'log_3b_hamer_completar.txt')
    # 4. otimização com SignBPoser e SignHPoser
    cmd = (f"export PYTHONPATH=$PYTHONPATH:$(pwd)/smplifyx:$(pwd) && "
           f"python script.py --path {raiz} --out_path {saida} --gpu_id 0 --split_num 1")
    salvar_json(tempos, saida / 'tempos.json')
    # só a GPU g fica visível: o hamer.pkl guarda tensores em "cuda:0" e, com as duas visíveis, todas as otimizações
    # o carregavam na GPU 0 física, às vezes junto com o Sapiens de outra semente (CUDA out of memory)
    for tentativa in range(3):
        try:
            tempos['otimizacao_s'] = rodar_no_ambiente('dexavatar', cmd, cwd=r / 'dexavatar_fitting',
                                                       log=saida / 'log_4_otimizacao.txt', gpu=g)
            break
        except RuntimeError as e:
            if 'out of memory' not in str(e) or tentativa == 2:
                raise
            with _TRAVAS.setdefault(g, threading.Lock()):  # espera a etapa pesada de outra semente liberar a GPU
                time.sleep(30)
    salvar_json(tempos, saida / 'tempos.json')
    if not list((saida / 'smplifyx').rglob('*.obj')):
        raise RuntimeError(f'A otimização não gerou malhas; veja {saida / "log_4_otimizacao.txt"}.')
    return sum(tempos.values())


def _num(p):
    m = re.findall(r'(\d+)', Path(p).stem)
    return int(m[-1]) if m else -1


def _ler_obj(caminho):
    v = []
    with open(caminho) as f:
        for l in f:
            if l.startswith('v '):
                v.append([float(x) for x in l.split()[1:4]])
    return np.asarray(v, np.float32)


def carregar_ajuste(cfg, semente_id):
    base = pasta_ajuste(cfg, semente_id) / 'smplifyx'
    pkls = sorted(base.rglob('*.pkl'), key=_num)
    objs = {_num(o): o for o in base.rglob('*.obj')}
    pkls = [p for p in pkls if _num(p) in objs]
    if not pkls:
        raise FileNotFoundError(f'Nenhum par .pkl/.obj em {base}. Veja {pasta_ajuste(cfg, semente_id) / "dexavatar.log"}.')
    params = [pickle.load(open(p, 'rb'), encoding='latin1') for p in pkls]
    malhas = np.stack([_ler_obj(objs[_num(p)]) for p in pkls]) * np.array([1, -1, -1], np.float32)  # desfaz a rotação de 180° em x
    return {'quadros': [_num(p) for p in pkls], 'params': params, 'malhas': malhas}


# ------------------------------------------------------------------ 3. recuperação dos parâmetros
def _modelo(cfg, T, nb, ne, disp):
    import smplx
    arq, ext = _modelo_arquivo(cfg)
    return smplx.create(str(Path(cfg['smplx']['modelo_dir'])), model_type='smplx', gender='neutral', ext=ext,
                        use_pca=False, flat_hand_mean=True, num_betas=nb, num_expression_coeffs=ne,
                        batch_size=T).to(disp)


def recuperar(cfg, ajuste, iteracoes=400):
    """Reajusta as poses (corpo, mãos, mandíbula, olhos, translação) para reproduzir as malhas do DexAvatar."""
    import torch
    disp = f"cuda:{cfg['smplx'].get('gpu_recuperacao', 0)}" if torch.cuda.is_available() else 'cpu'
    ps = ajuste['params']
    T = len(ps)

    def pega(k, n):
        arr = [np.asarray(p.get(k, np.zeros((1, n))), np.float32).reshape(-1) for p in ps]
        arr = [a if a.size == n else np.zeros(n, np.float32) for a in arr]
        return torch.tensor(np.stack(arr), device=disp)

    nb = int(np.asarray(ps[0].get('betas', np.zeros((1, 10)))).size)
    ne = int(np.asarray(ps[0].get('expression', np.zeros((1, 10)))).size)
    modelo = _modelo(cfg, T, nb, ne, disp)
    betas = pega('betas', nb).mean(0, keepdim=True).repeat(T, 1)
    expr = pega('expression', ne)
    var = {'global_orient': pega('global_orient', 3), 'body_pose': pega('body_pose', 63),
           'left_hand_pose': torch.zeros(T, 45, device=disp), 'right_hand_pose': torch.zeros(T, 45, device=disp),
           'jaw_pose': pega('jaw_pose', 3), 'leye_pose': pega('leye_pose', 3), 'reye_pose': pega('reye_pose', 3),
           'transl': pega('transl', 3)}
    for v in var.values():
        v.requires_grad_(True)
    alvo = torch.tensor(ajuste['malhas'], device=disp)
    opt = torch.optim.Adam(var.values(), lr=0.02)
    for it in range(iteracoes):
        opt.zero_grad()
        out = modelo(betas=betas, expression=expr, return_verts=True, **var)
        perda = ((out.vertices - alvo) ** 2).sum(-1).mean()
        perda.backward()
        opt.step()
    with torch.no_grad():
        out = modelo(betas=betas, expression=expr, return_verts=True, **var)
        erro_mm = float(((out.vertices - alvo) ** 2).sum(-1).sqrt().mean() * 1000)
    rec = {k: v.detach().cpu().numpy() for k, v in var.items()}
    rec.update(betas=betas[:1].cpu().numpy(), expression=expr.cpu().numpy(),
               K=np.asarray(ps[0].get('K', np.eye(3)), np.float32).reshape(3, 3), erro_mm=erro_mm,
               quadros=np.array(ajuste['quadros']))
    return rec


# ------------------------------------------------------------------ 4. nova identidade
def malhas_identidade(cfg, rec, ident):
    """Vértices (T, V, 3) no referencial OpenGL da câmera, com os betas e o ritmo da identidade."""
    import torch
    disp = f"cuda:{cfg['smplx'].get('gpu_recuperacao', 0)}" if torch.cuda.is_available() else 'cpu'
    T = rec['global_orient'].shape[0]
    tau = mapa_temporal(T, None if ident.get('controle') else ident.get('ritmo'))
    pose = {k: torch.tensor(reamostrar(rec[k], tau), device=disp) for k in PARAMS_POSE}
    expr = torch.tensor(reamostrar(rec['expression'], tau), device=disp)
    nb, ne = rec['betas'].shape[1], rec['expression'].shape[1]
    modelo = _modelo(cfg, T, nb, ne, disp)
    b0 = torch.tensor(rec['betas'], device=disp).repeat(T, 1)
    if ident.get('controle') or ident.get('beta') is None:
        b1 = b0
    else:
        bn = np.zeros(nb, np.float32)
        bn[:min(nb, len(ident['beta']))] = ident['beta'][:nb]
        b1 = torch.tensor(bn, device=disp)[None].repeat(T, 1)
    with torch.no_grad():
        o0 = modelo(betas=b0, expression=expr, return_verts=True, **pose)
        o1 = modelo(betas=b1, expression=expr, return_verts=True, **pose)
        desloc = (o0.joints[:, 12] - o1.joints[:, 12]).mean(0)  # mantém o pescoço no mesmo lugar da imagem
        v = (o1.vertices + desloc).cpu().numpy()
    return v * np.array([1, -1, -1], np.float32), modelo.faces.astype(np.int32)


# ------------------------------------------------------------------ 5. renderização
def renderizar(cfg, verts, K, largura, altura, fps, ident, pasta, fundo_img=None):
    """Chama o Blender sem interface e compõe os quadros RGBA sobre o fundo; devolve o caminho do MP4 e os tempos."""
    import cv2
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    seq = pasta / '_malhas.npz'
    np.savez(seq, verts=verts.astype(np.float32), K=K, largura=largura, altura=altura)
    ap = ident.get('aparencia') or {'pele': (0.78, 0.56, 0.42), 'roupa': (0.12, 0.14, 0.20), 'fundo': (0.82, 0.82, 0.80), 'indice': 0}
    b = cfg['blender']
    sm = cfg['smplx']
    textura = ''
    tdir = Path(sm.get('texturas') or '')
    if sm.get('texturas') and tdir.exists():
        tex = sorted([p for p in tdir.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg')])
        if tex:
            textura = str(tex[ap['indice'] % len(tex)])
    script = Path(__file__).with_name('blender_render.py')
    args = [f'--malhas {seq}', f'--saida {pasta / "_rgba"}', f'--uv_obj {sm["uv_obj"]}',
            f'--pele {",".join(map(str, ap["pele"]))}', f'--roupa {",".join(map(str, ap["roupa"]))}',
            f'--motor {b["motor"]}', f'--amostras {b["amostras"]}']
    if sm.get('segmentacao_json') and Path(sm['segmentacao_json']).exists():
        args.append(f'--segmentacao {sm["segmentacao_json"]}')
    if textura:
        args.append(f'--textura {textura}')
    cmd = f'"{b["executavel"]}" -b --factory-startup -P "{script}" -- ' + ' '.join(args)
    tempos = {'blender_s': rodar_no_ambiente(None, cmd, log=pasta / 'blender.log', gpu=b.get('gpu'))}

    t0 = time.time()
    fundo = None
    if fundo_img is not None:
        fundo = cv2.resize(fundo_img, (largura, altura)).astype(np.float32)
    quadros = []
    for a in sorted((pasta / '_rgba').glob('frame_*.png')):
        rgba = cv2.cvtColor(cv2.imread(str(a), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA).astype(np.float32)
        alfa = rgba[..., 3:4] / 255.0
        bg = fundo if fundo is not None else np.ones_like(rgba[..., :3]) * (np.array(ap['fundo']) * 255)
        quadros.append((rgba[..., :3] * alfa + bg * (1 - alfa)).clip(0, 255).astype(np.uint8))
    destino = gravar_video(quadros, pasta / 'video.mp4', fps)
    tempos['composicao_s'] = time.time() - t0
    shutil.rmtree(pasta / '_rgba', ignore_errors=True)
    seq.unlink(missing_ok=True)
    return destino, tempos


def gerar(cfg, semente_id, rec, ident, largura, altura, fps, pasta, fundo_img=None):
    t0 = time.time()
    verts, _ = malhas_identidade(cfg, rec, ident)
    t_malhas = time.time() - t0
    destino, tempos = renderizar(cfg, verts, rec['K'], largura, altura, fps, ident, pasta, fundo_img)
    tempos['malhas_s'] = t_malhas
    meta = {'estrategia': 'smplx', 'semente': semente_id, 'identidade': ident, 'quadros': int(verts.shape[0]),
            'fps': fps, 'erro_recuperacao_mm': rec['erro_mm'], 'video': str(destino), 'sha256': sha256(destino),
            'tempos': tempos, 'tempo_total_s': sum(tempos.values())}
    salvar_json(meta, Path(pasta) / 'meta.json')
    return meta
