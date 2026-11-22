"""Renderização de uma sequência de malhas SMPL-X no Blender (sem interface).

Uso:
  blender -b --factory-startup -P blender_render.py -- --malhas seq.npz --saida pasta --uv_obj smplx_uv_new.obj \
      [--segmentacao smplx_vert_segmentation.json] [--textura pele.png] [--pele r,g,b] [--roupa r,g,b] \
      [--motor CYCLES|BLENDER_EEVEE_NEXT] [--amostras 32]

seq.npz: verts (T, 10475, 3) no referencial OpenGL da câmera (câmera na origem olhando para -Z, Y para cima),
K (3x3, em pixels), largura, altura. A saída são PNGs RGBA com fundo transparente (frame_00000.png ...).
"""
import argparse
import json
import sys

import bpy
import numpy as np


def args():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument('--malhas', required=True)
    p.add_argument('--saida', required=True)
    p.add_argument('--uv_obj', required=True)
    p.add_argument('--segmentacao', default='')
    p.add_argument('--textura', default='')
    p.add_argument('--pele', default='0.78,0.56,0.42')
    p.add_argument('--roupa', default='0.12,0.14,0.20')
    p.add_argument('--motor', default='CYCLES')
    p.add_argument('--amostras', type=int, default=32)
    return p.parse_args(argv)


def ler_uv_obj(caminho):
    vt, faces, faces_uv = [], [], []
    with open(caminho) as f:
        for l in f:
            if l.startswith('vt '):
                vt.append([float(x) for x in l.split()[1:3]])
            elif l.startswith('f '):
                vs, ts = [], []
                for tok in l.split()[1:]:
                    partes = tok.split('/')
                    vs.append(int(partes[0]) - 1)
                    ts.append(int(partes[1]) - 1 if len(partes) > 1 and partes[1] else 0)
                faces.append(vs)
                faces_uv.append(ts)
    return np.asarray(vt, np.float32), faces, faces_uv


def cor(txt):
    r, g, b = [float(x) for x in txt.split(',')]
    return (r, g, b, 1.0)


def main():
    a = args()
    d = np.load(a.malhas)
    verts, K = d['verts'], d['K']
    W, H = int(d['largura']), int(d['altura'])
    T, V = verts.shape[:2]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    cena = bpy.context.scene

    # ---------------- malha com UV
    vt, faces, faces_uv = ler_uv_obj(a.uv_obj)
    malha = bpy.data.meshes.new('smplx')
    malha.from_pydata(verts[0].tolist(), [], faces)
    malha.update()
    uv = malha.uv_layers.new(name='UVMap')
    loops_uv = np.array([vt[i] for fu in faces_uv for i in fu], np.float32)
    uv.data.foreach_set('uv', loops_uv.ravel())
    for pol in malha.polygons:
        pol.use_smooth = True
    obj = bpy.data.objects.new('smplx', malha)
    cena.collection.objects.link(obj)

    # ---------------- material
    mat = bpy.data.materials.new('pele_roupa')
    mat.use_nodes = True
    nos, lig = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nos.get('Principled BSDF')
    bsdf.inputs['Roughness'].default_value = 0.6
    if a.textura:
        img = nos.new('ShaderNodeTexImage')
        img.image = bpy.data.images.load(a.textura)
        lig.new(img.outputs['Color'], bsdf.inputs['Base Color'])
    else:
        # cor por vértice: roupa no tronco e braços, pele em cabeça, pescoço e mãos
        cores = np.tile(np.array(cor(a.pele), np.float32), (V, 1))
        if a.segmentacao:
            seg = json.load(open(a.segmentacao))
            roupa = ['spine', 'spine1', 'spine2', 'hips', 'leftShoulder', 'rightShoulder', 'leftArm', 'rightArm',
                     'leftForeArm', 'rightForeArm', 'leftUpLeg', 'rightUpLeg', 'leftLeg', 'rightLeg']
            for parte in roupa:
                idx = np.array(seg.get(parte, []), int)
                idx = idx[idx < V]
                cores[idx] = cor(a.roupa)
            for parte in ('eyeballs', 'leftEye', 'rightEye'):
                idx = np.array(seg.get(parte, []), int)
                idx = idx[idx < V]
                cores[idx] = (0.05, 0.04, 0.04, 1.0)
        atr = malha.color_attributes.new(name='cor', type='FLOAT_COLOR', domain='POINT')
        atr.data.foreach_set('color', cores.ravel())
        ca = nos.new('ShaderNodeVertexColor')
        ca.layer_name = 'cor'
        lig.new(ca.outputs['Color'], bsdf.inputs['Base Color'])
    obj.data.materials.append(mat)

    # ---------------- câmera a partir das intrínsecas
    fx = float(K[0, 0])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 1.0001:  # sem intrínsecas: convenção do SMPLify-X
        fx, cx, cy = 5000.0, W / 2, H / 2
    cam = bpy.data.cameras.new('cam')
    cam.sensor_fit = 'HORIZONTAL'
    cam.sensor_width = 36.0
    cam.lens = fx * cam.sensor_width / W
    cam.shift_x = -(cx - W / 2) / max(W, H)
    cam.shift_y = (cy - H / 2) / max(W, H)
    cam.clip_start, cam.clip_end = 0.01, 1000.0
    cam_obj = bpy.data.objects.new('cam', cam)
    cena.collection.objects.link(cam_obj)
    cena.camera = cam_obj

    # ---------------- luz: sóis (independem da distância), chave do alto à direita e preenchimento à esquerda
    from mathutils import Vector
    centro = verts[0].mean(0)
    for nome, desloc, forca in (('chave', (1.0, 1.0, 1.0), 3.0), ('preench', (-1.0, 0.3, 1.0), 1.2)):
        luz = bpy.data.lights.new(nome, 'SUN')
        luz.energy = forca
        lo = bpy.data.objects.new(nome, luz)
        lo.location = (centro + np.array(desloc)).tolist()
        cena.collection.objects.link(lo)
        lo.rotation_mode = 'QUATERNION'
        lo.rotation_quaternion = Vector((-np.array(desloc)).tolist()).to_track_quat('-Z', 'Y')
    mundo = bpy.data.worlds.new('mundo')
    mundo.use_nodes = True
    mundo.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.6
    cena.world = mundo

    # ---------------- renderização
    r = cena.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = W, H, 100
    r.film_transparent = True
    r.image_settings.file_format = 'PNG'
    r.image_settings.color_mode = 'RGBA'
    if a.motor.upper() == 'CYCLES':
        r.engine = 'CYCLES'
        cena.cycles.samples = a.amostras
        cena.cycles.use_denoising = True
        try:
            prefs = bpy.context.preferences.addons['cycles'].preferences
            for tipo in ('OPTIX', 'CUDA'):
                try:
                    prefs.compute_device_type = tipo
                    prefs.get_devices()
                    if any(d.type == tipo for d in prefs.devices):
                        for d in prefs.devices:
                            d.use = d.type == tipo
                        cena.cycles.device = 'GPU'
                        print('Cycles usando', tipo)
                        break
                except Exception:
                    continue
        except Exception as e:  # sem GPU: segue na CPU
            print('GPU indisponível para o Cycles:', e)
    else:
        r.engine = a.motor

    co = malha.vertices
    for t in range(T):
        co.foreach_set('co', verts[t].ravel())
        malha.update()
        r.filepath = f'{a.saida}/frame_{t:05d}.png'
        bpy.ops.render.render(write_still=True)
    print('ok', T, 'quadros')


if __name__ == '__main__':
    main()
