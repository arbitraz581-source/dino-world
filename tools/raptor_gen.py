#!/usr/bin/env python3
"""Velociraptor model generator: geometry -> UV pack -> textures (4 variants) -> Java model layer code -> previews.
Animation code in pose() mirrors VelociraptorModel.setupAnim (keep both in sync)."""
import math, os, sys
import numpy as np
from PIL import Image

S = 4                      # texture pixels per UV unit (HD x4)
TW, TH = 128, 128          # UV space size
ROOT = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(ROOT)

# ------------------------------------------------------------------ geometry
FEATHER_T = 0.25           # feather planes get a real thickness: zero-thickness cubes z-fight (flicker)

class Box:
    def __init__(s, o, d, mat, g=0.0, mirror=False, share=None, feather=None, tag=None):
        s.thin = None
        if mat == 'feather' and 0 in d:
            s.thin = list(d).index(0)
            o, d = list(o), list(d)
            o[s.thin] -= FEATHER_T / 2; d[s.thin] = FEATHER_T
            o, d = tuple(o), tuple(d)
        s.o, s.d, s.mat, s.g, s.mirror, s.share, s.feather, s.tag = o, d, mat, g, mirror, share, feather, tag
        s.uv = None

class Part:
    def __init__(s, name, parent, pivot, rot=(0, 0, 0)):
        s.name, s.parent, s.pivot, s.rot = name, parent, list(pivot), list(rot)
        s.boxes, s.children = [], []
        if parent: parent.children.append(s)
    def box(s, *a, **k):
        b = Box(*a, **k); s.boxes.append(b); return b

PARTS = {}
def P(name, parent, pivot, rot=(0, 0, 0)):
    p = Part(name, PARTS.get(parent), pivot, rot); PARTS[name] = p; return p

# Leg rest NET angles (relative to world, body pitch 0): thigh, shin, meta, foot
LEG_REST = (-0.45, 0.50, -0.40, 0.0)
THIGH_L, SHIN_L, META_L, FOOT_DROP = 5.0, 5.5, 4.0, 0.5
THIGH_PIVOT = (2.5, 0.5, 1.0)   # |x|, y, z relative to body

def leg_height(n):
    return THIGH_L * math.cos(n[0]) + SHIN_L * math.cos(n[1]) + META_L * math.cos(n[2]) + FOOT_DROP

BODY_Y = round(24 - leg_height(LEG_REST) - THIGH_PIVOT[1], 2)

def build():
    PARTS.clear()
    root = P('root', None, (0, 0, 0))
    body = P('body', 'root', (0, BODY_Y, 2))
    body.box((-3, -3, -3), (6, 6, 7), 'skin')
    torso = P('torso', 'body', (0, -0.5, -3), (0.05, 0, 0))
    torso.box((-3.5, -3.5, -8), (7, 7, 8), 'skin')
    torso.box((-3, 1, -7.5), (6, 3, 7), 'skin', g=0.1)                         # rounded belly
    torso.box((0, -6.2, -8.5), (0, 3.2, 11), 'feather', feather=('y', +1))      # dorsal feather crest
    for sd, sgm in (('R', -1), ('L', 1)):                                         # feathered shoulder mantle
        mt = P('mantle' + sd, 'torso', (sgm * 3.75, -3.4, -4.2), (0.04, 0, -sgm * 0.32))
        mt.box((0, 0, -4.4), (0, 3.6, 8.8), 'feather', feather=('y', -1), mirror=sgm > 0,
               share=('mantleR', 0) if sgm > 0 else None)
    chest = P('chest', 'torso', (0, 0.3, -8), (0.1, 0, 0))
    chest.box((-3, -3.3, -5), (6, 7, 5), 'skin')
    neck1 = P('neck1', 'chest', (0, -1.5, -4.5), (-0.75, 0, 0))
    neck1.box((-2, -2, -5.5), (4, 4, 6), 'skin')
    neck1.box((-1.5, 0.8, -5.2), (3, 2, 5), 'skin', g=0.05)                    # throat
    neck1.box((0, -5.0, -6), (0, 3.5, 7), 'feather', feather=('y', +1))      # neck mane
    neck2 = P('neck2', 'neck1', (0, 0.2, -5), (0.35, 0, 0))
    neck2.box((-1.5, -1.6, -4.5), (3, 3, 5), 'skin', g=0.15)
    neck2.box((0, -3.5, -4.0), (0, 2.4, 4.6), 'feather', feather=('y', +1))   # upper neck ruff
    head = P('head', 'neck2', (0, -0.3, -4), (0.4, 0, 0))
    head.box((-2.5, -3, -4), (5, 4, 5), 'skull')
    head.box((-2.75, -3.35, -3.9), (1, 1, 3), 'brow', g=-0.15)
    head.box((1.75, -3.35, -3.9), (1, 1, 3), 'brow', g=-0.15, mirror=True, share=('head', 1))
    head.box((-2.7, -1.2, -2.2), (1, 2, 3), 'skin', g=-0.1)                     # jaw muscles
    head.box((1.7, -1.2, -2.2), (1, 2, 3), 'skin', g=-0.1, mirror=True, share=('head', 3))
    snout = P('snout', 'head', (0, -1, -4), (0.06, 0, 0))
    snout.box((-1.5, -1.3, -5), (3, 3, 5), 'snout')
    snout.box((-1.25, -1.05, -5.9), (2.5, 2.5, 1), 'snout', tag='tip')
    snout.box((-1.5, 1.6, -4.9), (3, 1, 5), 'teeth', g=-0.12, tag='upper')
    jaw = P('jaw', 'head', (0, 1.0, -3.5), (0, 0, 0))
    jaw.box((-1.5, -0.3, -5.6), (3, 1, 6), 'jaw', g=-0.05)
    jaw.box((-1.5, -1.15, -5.4), (3, 1, 5), 'teeth', g=-0.18, tag='lower')
    lidR = P('eyelidR', 'head', (0, 0, 0))
    lidR.box((-2.85, -2.45, -3.2), (1, 1, 2), 'lid', g=0.02)
    lidL = P('eyelidL', 'head', (0, 0, 0))
    lidL.box((1.85, -2.45, -3.2), (1, 1, 2), 'lid', g=0.02, mirror=True, share=('eyelidR', 0))
    crest = P('crest', 'head', (0, -2.6, -2.5), (-0.25, 0, 0))
    crest.box((0, -2.2, 0), (0, 3, 6), 'feather', feather=('z', -1), tag='accent')

    for side, sg in (('R', -1), ('L', 1)):
        mir = sg > 0
        def sx(o, w): return -(o + w) if mir else o
        def sh(pn, i): return (pn + 'R' + pn_suffix.get(pn, ''), i) if mir else None
        pn_suffix = {}
        arm = P('arm' + side, 'chest', (sg * 3.0, 1.0, -2.5), (0.5, 0, -sg * 0.15))
        arm.box((sx(-1, 2), -1, -1), (2, 5, 2), 'skin', mirror=mir, share=sh('arm', 0))
        arm.box((0, 0, 0.6), (0, 4, 3), 'feather', feather=('z', -1), mirror=mir, share=sh('arm', 1))
        fore = P('forearm' + side, 'arm' + side, (0, 4.5, 0), (-1.6, 0, 0))
        fore.box((sx(-1, 2), -0.5, -1), (2, 4, 2), 'skin', g=-0.15, mirror=mir, share=sh('forearm', 0))
        fore.box((0, -0.3, 0.6), (0, 5, 6), 'feather', feather=('z', -1), mirror=mir, share=sh('forearm', 1))
        fore.box((sg * 0.45, 0, 0.7), (0, 4.4, 3.4), 'feather', feather=('z', -1), mirror=mir,
                 share=sh('forearm', 2), tag='covert')                                     # covert layer
        hand = P('hand' + side, 'forearm' + side, (0, 3.3, 0), (0.9, 0, 0))
        hand.box((sx(-0.5, 1), 0, -1), (1, 2, 2), 'skin', g=-0.05, mirror=mir, share=sh('hand', 0))
        hand.box((0, 0, 0.5), (0, 4.5, 5.5), 'feather', feather=('z', -1), mirror=mir, share=sh('hand', 1))
        for fi, fz in enumerate((-0.75, -0.1, 0.55)):
            fn = 'finger%s%d' % (side, fi)
            f = P(fn, 'hand' + side, (0, 1.7, fz), (0.15 * (fi - 1), 0, 0))
            f.box((sx(-0.5, 1), 0, -0.5), (1, 2, 1), 'skin', g=-0.2, mirror=mir,
                  share=('fingerR%d' % fi, 0) if mir else None)
            c = P('fclaw%s%d' % (side, fi), fn, (0, 1.6, 0), (-0.75, 0, 0))
            c.box((sx(-0.5, 1), 0, -0.5), (1, 2, 1), 'claw', g=-0.27, mirror=mir,
                  share=('fclawR%d' % fi, 0) if mir else None)

        tx, ty, tz = THIGH_PIVOT
        n = LEG_REST
        thigh = P('thigh' + side, 'body', (sg * tx, ty, tz), (n[0], 0, 0))
        thigh.box((sx(-2, 3.5), -2.5, -2.5), (3, 6, 5), 'skin', g=0.25, mirror=mir, share=sh('thigh', 0))
        thigh.box((sx(-1.5, 2), 2.8, -1.6), (2, 3, 3), 'skin', g=0.1, mirror=mir, share=sh('thigh', 1))
        thigh.box((sx(-1.8, 3.2), -1.5, 2.95), (3.2, 4.8, 0), 'feather', feather=('y', -1), mirror=mir,
                  share=sh('thigh', 2))                                                    # rear "trouser" tuft
        shin = P('shin' + side, 'thigh' + side, (sg * -0.4, THIGH_L, -0.2), (n[1] - n[0], 0, 0))
        shin.box((sx(-1, 2), -0.5, -1), (2, 6, 2), 'skin', mirror=mir, share=sh('shin', 0))
        shin.box((sx(-1, 2), -0.3, 0.3), (2, 3, 2), 'skin', g=-0.1, mirror=mir, share=sh('shin', 1))
        meta = P('meta' + side, 'shin' + side, (0, SHIN_L, 0), (n[2] - n[1], 0, 0))
        meta.box((sx(-1, 2), -0.3, -1), (2, 5, 2), 'leg', g=-0.25, mirror=mir, share=sh('meta', 0))
        foot = P('foot' + side, 'meta' + side, (0, META_L, 0), (n[3] - n[2], 0, 0))
        foot.box((sx(-1.25, 2.5), -0.5, -1.3), (2.5, 1, 2.3), 'foot', mirror=mir, share=sh('foot', 0))
        for tn, tx_, tz_, ln, ry in (('toeIn', -sg * 0.5, -1.0, 3.2, 0.0), ('toeOut', sg * 0.55, -0.9, 2.8, -sg * 0.18)):
            t = P(tn + side, 'foot' + side, (tx_, 0, tz_), (0, ry, 0))
            t.box((sx(-0.5, 1), -0.5, -ln), (1, 1, ln), 'toe', g=0.05, mirror=mir,
                  share=(tn + 'R', 0) if mir else None)
            t.box((sx(-0.5, 1), -0.55, -ln - 0.9), (1, 1, 1), 'claw', g=-0.17, mirror=mir,
                  share=(tn + 'R', 1) if mir else None)
        sick = P('sickle' + side, 'foot' + side, (-sg * 0.9, -0.3, -0.6), (-0.6, 0, 0))
        sick.box((sx(-0.5, 1), -2.6, -0.5), (1, 3, 1), 'claw', g=-0.1, mirror=mir, share=sh('sickle', 0))

    prev = 'body'
    specs = [((0, -1, 3.5), -0.05, (-2.5, -2.5, -0.5), (5, 5, 6), 0.0, None, ((0, -4.4, -0.5), (0, 2.4, 6.5))),
             ((0, 0, 5.8), 0.02, (-2, -2, -0.3), (4, 4, 6), 0.0, ((-2.5, 0, 2), (5, 0, 4), None), ((0, -3.6, -0.3), (0, 2, 6))),
             ((0, 0, 5.8), 0.02, (-1.5, -1.5, -0.3), (3, 3, 6), 0.0, ((-3.5, 0, 0.5), (7, 0, 5.5), None), None),
             ((0, 0, 5.8), 0.02, (-1, -1, -0.3), (2, 2, 6), 0.15, ((-4.25, 0, 0), (8.5, 0, 6.5), None), None),
             ((0, 0, 5.8), 0.02, (-1, -1, -0.3), (2, 2, 6), -0.25, ((-5.25, 0, 0), (10.5, 0, 9), 'accent'), None)]
    for i, (pv, rx, o, d, g, fan, dors) in enumerate(specs):
        t = P('tail%d' % (i + 1), prev, pv, (rx, 0, 0))
        t.box(o, d, 'skin', g=g)
        if fan: t.box(fan[0], fan[1], 'feather', feather=('x', 0), tag=fan[2])
        if dors: t.box(dors[0], dors[1], 'feather', feather=('y', +1))                # dorsal tail feathers
        prev = t.name
    return root

# ------------------------------------------------------------------ math
def rot_zyx(rx, ry, rz):
    cx, sx_ = math.cos(rx), math.sin(rx); cy, sy = math.cos(ry), math.sin(ry); cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx_], [0, sx_, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx

def mat4(p, r, sc=(1, 1, 1)):
    M = np.eye(4); M[:3, :3] = rot_zyx(*r) @ np.diag(sc); M[:3, 3] = p; return M

def box_verts(b):
    (ox, oy, oz), (w, h, d), g = b.o, b.d, b.g
    x0, y0, z0, x1, y1, z1 = ox - g, oy - g, oz - g, ox + w + g, oy + h + g, oz + d + g
    if b.mirror: x0, x1 = x1, x0
    return x0, y0, z0, x1, y1, z1

def faces(b):
    """yield (face, verts4, uv4) following ModelPart.Cube exactly"""
    x0, y0, z0, x1, y1, z1 = box_verts(b)
    u, v = b.uv; w, h, d = b.d
    V7 = (x0, y0, z0); V = (x1, y0, z0); V1 = (x1, y1, z0); V2 = (x0, y1, z0)
    V3 = (x0, y0, z1); V4 = (x1, y0, z1); V5 = (x1, y1, z1); V6 = (x0, y1, z1)
    f4, f5, f6, f7, f8, f9 = u, u + d, u + d + w, u + d + w + w, u + d + w + d, u + d + w + d + w
    f10, f11, f12 = v, v + d, v + d + h
    spec = {'east': ([V4, V, V1, V5], f6, f11, f8, f12), 'west': ([V7, V3, V6, V2], f4, f11, f5, f12),
            'down': ([V4, V3, V7, V], f5, f10, f6, f11), 'up': ([V1, V2, V6, V5], f6, f11, f7, f10),
            'north': ([V, V7, V2, V1], f5, f11, f6, f12), 'south': ([V3, V4, V5, V6], f8, f11, f9, f12)}
    for name, (vs, u1, v1, u2, v2) in spec.items():
        if b.mirror and name in ('east', 'west'):
            pass
        uvs = [(u2, v1), (u1, v1), (u1, v2), (u2, v2)]
        yield name, vs, uvs

# ------------------------------------------------------------------ UV packing
def all_boxes(root):
    out = []
    def walk(p):
        for i, b in enumerate(p.boxes): out.append((p, i, b))
        for c in p.children: walk(c)
    walk(root); return out

def pack(root):
    bs = [(p, i, b) for p, i, b in all_boxes(root) if b.share is None]
    def size(b):
        w, h, d = (math.ceil(x) for x in b.d); return 2 * (d + w), d + h
    bs.sort(key=lambda t: (-size(t[2])[1], -size(t[2])[0]))
    x = y = rowh = 0; pad = 1
    for p, i, b in bs:
        W, H = size(b)
        if x + W > TW: x, y, rowh = 0, y + rowh + pad, 0
        b.uv = (x, y); x += W + pad; rowh = max(rowh, H)
    if y + rowh > TH: sys.exit('UV overflow %d' % (y + rowh))
    for p, i, b in all_boxes(root):
        if b.share: b.uv = PARTS[b.share[0]].boxes[b.share[1]].uv
    return y + rowh

# ------------------------------------------------------------------ transforms
def world_mats(root, pose=None):
    pose = pose or {}
    out = {}
    def walk(p, M):
        pv = list(p.pivot); r = list(p.rot); sc = [1, 1, 1]; vis = True
        if p.name in pose:
            q = pose[p.name]
            pv = [pv[0] + q.get('x', 0), pv[1] + q.get('y', 0), pv[2] + q.get('z', 0)]
            r = [r[0] + q.get('rx', 0), r[1] + q.get('ry', 0), r[2] + q.get('rz', 0)]
            sc = q.get('s', sc); vis = q.get('vis', True)
        Mp = M @ mat4(pv, r, sc)
        out[p.name] = (Mp, vis)
        for c in p.children: walk(c, Mp)
    walk(root, np.eye(4)); return out

# ------------------------------------------------------------------ texture painting
VARIANTS = {
    'desert': dict(dorsal=(156, 110, 62), stripe=(92, 58, 32), belly=(230, 206, 166), feather=(128, 86, 48),
                   ftip=(58, 36, 22), accent=(176, 66, 40), eye=(232, 170, 30), leg=(110, 88, 70)),
    'forest': dict(dorsal=(86, 104, 58), stripe=(44, 58, 32), belly=(196, 196, 152), feather=(66, 86, 48),
                   ftip=(30, 40, 24), accent=(214, 176, 60), eye=(240, 200, 40), leg=(84, 82, 64)),
    'night':  dict(dorsal=(64, 68, 84), stripe=(28, 30, 40), belly=(156, 154, 166), feather=(44, 48, 64),
                   ftip=(70, 112, 176), accent=(70, 140, 210), eye=(120, 220, 120), leg=(60, 60, 70)),
    'albino': dict(dorsal=(236, 230, 220), stripe=(214, 204, 196), belly=(250, 246, 240), feather=(240, 236, 228),
                   ftip=(220, 210, 205), accent=(230, 150, 160), eye=(220, 40, 50), leg=(225, 200, 195)),
}

def mix(a, b, t):
    t = max(0.0, min(1.0, t)); return tuple(a[i] * (1 - t) + b[i] * t for i in range(3))

def hsh(*a):
    x = 0
    for v in a: x = (x * 73856093) ^ int(v * 1000 + 7919)
    x = (x ^ (x >> 13)) * 1274126177
    return ((x ^ (x >> 16)) & 0xffff) / 65535.0

def paint(root, var, rest_mats):
    C = VARIANTS[var]
    img = np.zeros((TH * S, TW * S, 4), dtype=np.float32)
    done = set()
    for p, bi, b in all_boxes(root):
        if b.share: continue
        M, _ = rest_mats[p.name]
        x0, y0, z0, x1, y1, z1 = box_verts(b)
        if b.mirror: x0, x1 = x1, x0
        w, h, d = b.d
        u, v = b.uv
        f4, f5, f6, f7, f8 = u, u + d, u + d + w, u + d + w + w, u + d + w + d
        f10, f11, f12 = v, v + d, v + d + h
        # region: (face, umin, vmin, umax, vmax, mapper(fu,fv)->local xyz, local normal)
        regs = [
            ('down', f5, f10, f6, f11, lambda a, c: (x0 + a * (x1 - x0), y0, z1 - c * (z1 - z0)), (0, -1, 0)),
            ('up', f6, f10, f7, f11, lambda a, c: (x0 + a * (x1 - x0), y1, z1 - c * (z1 - z0)), (0, 1, 0)),
            ('west', f4, f11, f5, f12, lambda a, c: (x0, y0 + c * (y1 - y0), z1 - a * (z1 - z0)), (-1, 0, 0)),
            ('north', f5, f11, f6, f12, lambda a, c: (x0 + a * (x1 - x0), y0 + c * (y1 - y0), z0), (0, 0, -1)),
            ('east', f6, f11, f8, f12, lambda a, c: (x1, y0 + c * (y1 - y0), z0 + a * (z1 - z0)), (1, 0, 0)),
            ('south', f8, f11, f8 + w, f12, lambda a, c: (x1 - a * (x1 - x0), y0 + c * (y1 - y0), z1), (0, 0, 1)),
        ]
        for face, ua, va, ub, vb, mp, nl in regs:
            pw, ph = int(round((ub - ua) * S)), int(round((vb - va) * S))
            if pw <= 0 or ph <= 0: continue
            px0, py0 = int(round(ua * S)), int(round(va * S))
            nW = M[:3, :3] @ np.array(nl, float)
            for j in range(ph):
                for i in range(pw):
                    fu, fv = (i + 0.5) / pw, (j + 0.5) / ph
                    lp = mp(fu, fv)
                    gp = (M @ np.array([*lp, 1.0]))[:3]
                    col = shade(b, face, fu, fv, lp, gp, nW, C, var, (x0, y0, z0, x1, y1, z1), i, j, pw, ph)
                    if col is None: continue
                    X, Y = px0 + i, py0 + j
                    if 0 <= X < TW * S and 0 <= Y < TH * S: img[Y, X] = col
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGBA')

def _sm(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a))); return t * t * (3 - 2 * t)

def vnoise(x, y, z):
    xi, yi, zi = math.floor(x), math.floor(y), math.floor(z)
    xf, yf, zf = x - xi, y - yi, z - zi
    u, v, w = xf * xf * (3 - 2 * xf), yf * yf * (3 - 2 * yf), zf * zf * (3 - 2 * zf)
    def h(a, b, c): return hsh(a, b, c * 3 + 1)
    c00 = h(xi, yi, zi) * (1 - u) + h(xi + 1, yi, zi) * u
    c10 = h(xi, yi + 1, zi) * (1 - u) + h(xi + 1, yi + 1, zi) * u
    c01 = h(xi, yi, zi + 1) * (1 - u) + h(xi + 1, yi, zi + 1) * u
    c11 = h(xi, yi + 1, zi + 1) * (1 - u) + h(xi + 1, yi + 1, zi + 1) * u
    return (c00 * (1 - v) + c10 * v) * (1 - w) + (c01 * (1 - v) + c11 * v) * w

def scale_cell(fx, fy, cw, ch):
    """rounded scale pattern: returns (edge 0..1, highlight 0..1)"""
    row = math.floor(fy / ch)
    sxv = fx / cw + (0.5 if row % 2 else 0.0)
    cu, cv = sxv % 1.0, (fy / ch) % 1.0
    d = math.hypot((cu - 0.5) * 2, (cv - 0.45) * 2.1)
    return _sm(0.6, 1.0, d), max(0.0, 1 - math.hypot((cu - 0.38) * 3, (cv - 0.3) * 3))

def skin_color(gp, nW, rel_y, C, fx, fy, face, ti, tj):
    up = -nW[1]
    if abs(nW[1]) > 0.6: dors = 1.0 if up > 0 else 0.0
    else: dors = 1.0 - max(0.0, (rel_y - 0.35) / 0.6)
    dors = max(0.0, min(1.0, dors))
    base = mix(C['belly'], C['dorsal'], dors ** 0.8)
    # irregular transverse stripes on the dorsal side + spots on the flanks
    warp = vnoise(gp[0] * 0.5, gp[1] * 0.5, gp[2] * 0.5) * 2.4
    band = math.sin(gp[2] * 1.1 + warp + math.sin(gp[0] * 0.9) * 0.6)
    sw = _sm(0.25, 0.6, band) * _sm(0.3, 0.75, dors)
    base = mix(base, C['stripe'], sw * 0.78)
    spot = vnoise(gp[0] * 1.7 + 11, gp[1] * 1.7, gp[2] * 1.7)
    if spot > 0.7 and 0.25 < dors < 0.9: base = mix(base, C['stripe'], 0.45)
    # scales (belly: wide transverse scutes)
    if dors < 0.3: e, hl = scale_cell(fx, fy, 1.2, 0.5)
    else: e, hl = scale_cell(fx, fy, 0.55, 0.5)
    k = 1.04 - 0.13 * e + 0.05 * hl
    # baked ambient occlusion
    if face in ('up',): k *= 0.78
    elif face == 'down': k *= 1.06
    else: k *= 1 - 0.22 * _sm(0.55, 1.0, rel_y) + 0.05 * (1 - _sm(0.0, 0.12, rel_y))
    jit = (hsh(ti, tj, gp[2]) - 0.5) * 8
    return tuple(c * k + jit for c in base) + (255,)

def shade(b, face, fu, fv, lp, gp, nW, C, var, bb, i, j, pw, ph):
    x0, y0, z0, x1, y1, z1 = bb
    rel_y = (lp[1] - y0) / max(1e-6, (y1 - y0))      # 0 top .. 1 bottom
    zf = (lp[2] - z0) / max(1e-6, (z1 - z0))           # 0 front .. 1 back
    fx, fy = fu * pw / S, fv * ph / S
    m = b.mat
    dark = (34, 26, 24)
    if m == 'skin':
        return skin_color(gp, nW, rel_y, C, fx, fy, face, i, j)
    if m in ('leg', 'toe', 'foot'):
        c = mix(C['leg'], C['stripe'], 0.2 * vnoise(gp[0] * 2, gp[1] * 2, gp[2] * 2))
        # transverse scutes
        along = fy if m == 'leg' else (fx if face in ('west', 'east') else fy)
        if (along / 0.5) % 1.0 < 0.18: c = mix(c, (15, 12, 10), 0.35)
        if m == 'foot' and face == 'up': c = mix(c, (15, 12, 10), 0.3)
        k = 1 - 0.2 * _sm(0.6, 1, rel_y) if face not in ('up', 'down') else (0.8 if face == 'up' else 1.0)
        return tuple(x * k + (hsh(i, j) - 0.5) * 8 for x in c) + (255,)
    if m == 'claw':
        t = (1 - rel_y) if b.d[1] >= b.d[2] else (1 - zf)
        c = mix((40, 34, 32), (232, 220, 196), t ** 1.6)
        if face in ('west', 'east', 'north') and abs(fu - 0.5) < 0.18: c = mix(c, (255, 255, 255), 0.18)
        return tuple(c) + (255,)
    if m == 'teeth':
        if face in ('up', 'down'): return (0, 0, 0, 0)
        along = fx
        k = (along / 0.55) % 1.0
        tri = 1 - abs(k - 0.42) * 2.1
        yy = fv if b.tag == 'upper' else 1 - fv
        if yy > tri * 0.95 + 0.05: return (0, 0, 0, 0)
        c = mix((250, 244, 226), (196, 182, 150), yy)
        return tuple(c) + (255,)
    if m == 'jaw':
        if face == 'down':
            c = (176, 74, 84) if abs(lp[0]) > 0.15 else (140, 50, 60)
            return tuple(x + (hsh(i, j) - 0.5) * 10 for x in c) + (255,)
        c = list(skin_color(gp, nW, 0.3 + 0.7 * rel_y, C, fx, fy, face, i, j))
        if face in ('west', 'east', 'north') and rel_y < 0.3: c[:3] = mix(c[:3], dark, 0.7)
        return tuple(c)
    if m == 'snout':
        if face == 'up': return (150, 60, 70, 255)
        c = list(skin_color(gp, nW, rel_y * 0.8, C, fx, fy, face, i, j))
        if face in ('west', 'east'):
            if rel_y > 0.86: c[:3] = mix(c[:3], dark, 0.75)                               # lip line
            elif rel_y > 0.7 and (fx / 0.5) % 1 < 0.5: c[:3] = mix(c[:3], (255, 255, 255), 0.12)  # lip scales
            if b.tag == 'tip' or zf < 0.12:
                pass
        if b.tag == 'tip' and face in ('west', 'east') and 0.15 < rel_y < 0.5 and zf > 0.2:
            c[:3] = (24, 18, 18)                                                          # nostril
        if b.tag == 'tip' and face == 'north' and rel_y > 0.82: c[:3] = mix(c[:3], dark, 0.7)
        return tuple(c)
    if m == 'brow':
        c = list(skin_color(gp, nW, 0.05, C, fx, fy, face, i, j))
        c[:3] = mix(c[:3], C['stripe'], 0.45)
        if face in ('west', 'east') and rel_y > 0.6: c[:3] = mix(c[:3], dark, 0.5)
        return tuple(c)
    if m == 'skull':
        c = list(skin_color(gp, nW, rel_y * 0.8, C, fx, fy, face, i, j))
        if face in ('west', 'east'):
            ey, ez = -2.0, -2.3
            dy, dz = lp[1] - ey, lp[2] - ez
            r = math.hypot(dy * 1.1, dz)
            if r < 0.98:
                if r > 0.8: c[:3] = (22, 16, 14)
                else:
                    ang = math.atan2(dy, dz)
                    c[:3] = mix(mix(C['eye'], (0, 0, 0), 0.45), mix(C['eye'], (255, 255, 200), 0.25), 1 - r / 0.8)
                    c[:3] = tuple(x * (1 + 0.08 * math.sin(ang * 11)) for x in c[:3])
                    if (dz / 0.15) ** 2 + (dy / 0.68) ** 2 < 1: c[:3] = (10, 8, 8)       # slit pupil
                    if math.hypot(dy + 0.38, dz + 0.32) < 0.17: c[:3] = (255, 255, 250)    # glint
            elif r < 1.3: c[:3] = mix(c[:3], dark, 0.35 * (1.3 - r) / 0.32)
            if math.hypot((lp[1] + 1.0) * 1.3, lp[2] - 0.2) < 0.38: c[:3] = mix(c[:3], dark, 0.8)  # ear opening
            if rel_y > 0.9: c[:3] = mix(c[:3], dark, 0.55)
        return tuple(c)
    if m == 'lid':
        c = skin_color(gp, nW, 0.1, C, fx, fy, face, i, j)
        if face in ('west', 'east') and 0.48 < fv < 0.62: c = mix(c[:3], (20, 15, 15), 0.75) + (255,)
        return c
    if m == 'feather':
        ax, sgn = b.feather
        w, h, d = b.d
        main = {0: ('west', 'east'), 1: ('up', 'down'), 2: ('north', 'south')}.get(b.thin)
        if main and face not in main: return (0, 0, 0, 0)       # thin edges stay invisible
        cross_i = 3 - b.thin - {'y': 1, 'z': 2}.get(ax, 0) if b.thin is not None else 2
        if ax == 'y':
            t = 1 - rel_y if sgn >= 0 else rel_y; cross = lp[cross_i]; L = h
        elif ax == 'z':
            t = (lp[2] - z0) / (z1 - z0); cross = lp[cross_i]; L = d
        else:
            half = (x1 - x0) / 2
            t = abs(lp[0] - (x0 + x1) / 2) / half; cross = lp[2]; L = half
            lim = 0.35 + 0.65 * min(1.0, zf * 1.6)
            if t > lim: return (0, 0, 0, 0)
            t = t / lim
        fw = 1.1
        k = (cross / fw) % 1.0
        idx = math.floor(cross / fw)
        tipcut = 1.0 - 0.42 * ((k - 0.5) * 2) ** 2 - 0.1 * hsh(idx, w, h)
        if t > tipcut: return (0, 0, 0, 0)
        acc = b.tag == 'accent'
        base = C['accent'] if acc else C['feather']
        if b.tag == 'covert': base = mix(C['feather'], C['stripe'], 0.45)
        c = mix(base, C['ftip'], _sm(0.5, 1.0, t))
        barb = math.sin((t * L * 3.2 + abs(k - 0.5) * fw * 5) * math.pi)
        c = mix(c, (0, 0, 0), 0.1 * (barb > 0.4))
        if math.sin(t * L * 1.5 + idx) > 0.8: c = mix(c, (0, 0, 0), 0.18)              # barring
        if abs(k - 0.5) < 0.07: c = mix(c, (255, 255, 255), 0.28)                       # rachis
        if abs(k - 0.5) > 0.43: c = mix(c, (0, 0, 0), 0.3)
        if acc and t > 0.8: c = mix(c, (15, 15, 15), 0.45)
        c = tuple(x + (hsh(i, j, idx) - 0.5) * 10 for x in c)
        return c + (255,)
    return (255, 0, 255, 255)

# ------------------------------------------------------------------ animation (mirror of Java setupAnim)
def lerp(a, b, t): return a + (b - a) * t

# Pose net leg angles for special poses (computed once; also exported to Java)
LEG_STALK = (-0.8, 1.05, -0.7, 0.0)
LEG_SIT = (-0.95, 1.38, -1.52, 0.0)
LEG_SLEEP = (-1.15, 1.45, -1.56, 0.0)
def drop(n): return round(leg_height(LEG_REST) - leg_height(n), 2)

def pose(st):
    """st: dict(phase, walk, run, stalk, sit, sleep, eat, attack, pounce, age, yaw, pitch, blink, young)"""
    g = lambda k: st.get(k, 0.0)
    q = {}
    def add(part, **kw):
        d = q.setdefault(part, {})
        for k, v in kw.items(): d[k] = d.get(k, 0.0) + v
    p, age = g('phase'), g('age')
    sleep = g('sleep'); sit = g('sit') * (1 - sleep); rest = max(sit, sleep)
    walk = g('walk') * (1 - rest); run = g('run') * walk
    stalk = g('stalk') * (1 - rest); eat = g('eat') * (1 - sleep); atk = g('attack'); pounce = g('pounce')
    s, c = math.sin(p), math.cos(p)
    # ---- body
    bob = walk * lerp(0.45, 1.1, g('run'))
    by = -math.cos(2 * p) * bob + run * 1.0 + stalk * drop(LEG_STALK) + sit * drop(LEG_SIT) + sleep * drop(LEG_SLEEP)
    by += math.sin(age * 0.08) * 0.15 * (1 - sleep) + math.sin(age * 0.05) * 0.25 * sleep
    bp = 0.08 * run - 0.12 * sit + 0.12 * eat - 0.12 * pounce + 0.04 * stalk
    add('body', y=by, rx=bp, rz=s * 0.045 * walk + 0.05 * sleep, ry=s * 0.06 * walk * (1 - 0.5 * g('run')))
    # ---- legs (net angles)
    legAmp = walk * lerp(0.42, 0.85, g('run')) * (1 - 0.45 * stalk)
    kneeAmp = walk * lerp(0.55, 1.05, g('run'))
    for side, ss, cc in (('R', s, c), ('L', -s, -c)):
        n = list(LEG_REST)
        for pz, wgt in ((LEG_STALK, stalk), (LEG_SIT, sit), (LEG_SLEEP, sleep)):
            for k in range(4): n[k] += (pz[k] - LEG_REST[k]) * wgt
        swing = max(0.0, cc)
        n[0] += -ss * legAmp - pounce * 1.0
        n[1] += -ss * legAmp * 0.55 + swing * kneeAmp - pounce * 0.6
        n[2] += -ss * legAmp * 0.7 - swing * kneeAmp * 0.45 - pounce * 0.5
        n[3] += swing * 0.35 * walk - pounce * 0.4
        add('thigh' + side, rx=n[0] - LEG_REST[0] - bp)
        add('shin' + side, rx=(n[1] - n[0]) - (LEG_REST[1] - LEG_REST[0]))
        add('meta' + side, rx=(n[2] - n[1]) - (LEG_REST[2] - LEG_REST[1]))
        add('foot' + side, rx=(n[3] - n[2]) - (LEG_REST[3] - LEG_REST[2]))
        add('sickle' + side, rx=-0.6 * pounce - 0.3 * stalk)
        toe = swing * 0.5 * walk - 0.35 * pounce
        add('toeIn' + side, rx=toe)
        add('toeOut' + side, rx=toe)
    # ---- tail
    for i in range(5):
        t = 'tail%d' % (i + 1)
        add(t, ry=math.sin(p - (i + 1) * 0.7) * 0.09 * walk * (1 - 0.5 * g('run'))
                  + math.sin(age * 0.07 - i * 0.55) * 0.05 * (1 - sleep) - 0.34 * sleep,
               rx=math.cos(2 * p - i * 0.8) * 0.025 * walk)
    add('tail1', rx=-0.6 * sit - 0.45 * sleep - 0.1 * stalk + 0.12 * pounce + 0.03 * run)
    add('tail2', rx=0.42 * sit + 0.35 * sleep + 0.04 * stalk)
    add('tail3', rx=0.16 * sit + 0.05 * sleep)
    add('tail4', rx=0.04 * sit, ry=math.sin(age * 0.45) * 0.12 * stalk)
    add('tail5', ry=math.sin(age * 0.45 - 0.6) * 0.25 * stalk)
    # ---- neck & head
    lw = (1 - sleep) * (1 - 0.7 * eat)
    yaw, pit = math.radians(g('yaw')), math.radians(g('pitch'))
    k = math.sin((1 - atk) * math.pi) if atk > 0 else 0.0
    add('neck1', rx=0.3 * run + 0.55 * stalk - 0.12 * sit + 0.6 * sleep + 0.6 * eat + 0.25 * pounce + 0.35 * k + pit * 0.3 * lw,
        ry=0.4 * sleep + yaw * 0.3 * lw, z=-1.5 * k)
    add('neck2', rx=0.05 * stalk + 0.25 * sleep + 0.25 * eat + math.sin(age * 0.08) * 0.02,
        ry=0.35 * sleep + yaw * 0.3 * lw)
    add('head', rx=-0.25 * run + 0.04 * math.cos(2 * p) * walk - 0.5 * stalk + 0.1 * sit - 0.45 * sleep
                   + (0.25 + 0.12 * math.sin(age * 0.8)) * eat - 0.25 * pounce - 0.15 * k + pit * 0.45 * lw,
        ry=0.2 * sleep + yaw * 0.4 * lw, rz=-0.2 * sleep + math.sin(age * 0.4) * 0.1 * eat)
    jawOpen = 0.08 * stalk + (0.25 + 0.25 * math.sin(age * 0.8 + 1.0)) * eat + 0.5 * pounce + 0.8 * k
    add('jaw', rx=jawOpen)
    # ---- arms
    for side, sg, ss in (('R', -1, s), ('L', 1, -s)):
        add('arm' + side, rx=ss * 0.12 * walk - 0.35 * stalk - 0.1 * sit + 0.9 * sleep - 1.3 * pounce - 1.0 * k,
            rz=-sg * 0.35 * pounce)
        add('forearm' + side, rx=-0.25 * run - 0.4 * sleep + 0.2 * stalk + 0.9 * pounce + 0.6 * k)
        add('hand' + side, rx=-0.2 * pounce)
        grab = pounce + k
        for fi in range(3):
            add('finger%s%d' % (side, fi), rx=-0.45 * grab + 0.35 * rest, rz=-sg * (fi - 1) * 0.3 * grab)
            add('fclaw%s%d' % (side, fi), rx=0.3 * grab)
    vis = g('blink') > 0 or sleep > 0.5
    q.setdefault('eyelidR', {})['vis'] = vis
    q.setdefault('eyelidL', {})['vis'] = vis
    if g('young'): q.setdefault('head', {})['s'] = (1.35, 1.35, 1.35)
    return q

# ------------------------------------------------------------------ preview renderer
def render(root, tex, pose_q, yaw=-0.6, pitch=0.25, W=360, H=300, scale=6.5, center=(0, 14, 6)):
    tex = np.asarray(tex).astype(np.float32)
    mats = world_mats(root, pose_q)
    cy_, sy_, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy_, 0, sy_], [0, 1, 0], [-sy_, 0, cy_]]); Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    R = Rx @ Ry
    img = np.zeros((H, W, 3), np.float32); img[:] = (196, 214, 232)
    zb = np.full((H, W), -1e9)
    # ground line
    gy = None
    light = np.array([0.4, 0.8, -0.45]); light /= np.linalg.norm(light)
    def proj(pt):
        v = np.array([pt[0] - center[0], -(pt[1] - center[1]), pt[2] - center[2]])
        v = R @ v
        return np.array([W / 2 + v[0] * scale, H / 2 - v[1] * scale, -v[2]])
    # ground grid
    for gx in range(-30, 31, 4):
        for a, b in (((gx, 24, -30), (gx, 24, 30)), ((-30, 24, gx), (30, 24, gx))):
            pa, pb = proj(a), proj(b)
            n = 60
            for t in np.linspace(0, 1, n):
                pt = pa + (pb - pa) * t
                X, Y = int(pt[0]), int(pt[1])
                if 0 <= X < W and 0 <= Y < H: img[Y, X] = (170, 186, 200)
    for p, bi, b in all_boxes(root):
        M, vis = mats[p.name]
        if not vis: continue
        for name, vs, uvs in faces(b):
            P3 = [(M @ np.array([*v, 1.0]))[:3] for v in vs]
            e1, e2 = P3[1] - P3[0], P3[3] - P3[0]
            nrm = np.cross(e1, e2); ln = np.linalg.norm(nrm)
            if ln < 1e-9:
                nrm = np.cross(P3[2] - P3[1], P3[3] - P3[1]); ln = np.linalg.norm(nrm)
                if ln < 1e-9: continue
            nrm = nrm / ln
            nw = np.array([nrm[0], -nrm[1], nrm[2]])
            sh = 0.55 + 0.45 * abs(float(nw @ light))
            SP = [proj(v) for v in P3]
            for tri in ((0, 1, 2), (0, 2, 3)):
                a, bb_, cc = (SP[k] for k in tri)
                ua, ub, uc = (np.array(uvs[k]) * S for k in tri)
                xmin, xmax = int(max(0, math.floor(min(a[0], bb_[0], cc[0])))), int(min(W - 1, math.ceil(max(a[0], bb_[0], cc[0]))))
                ymin, ymax = int(max(0, math.floor(min(a[1], bb_[1], cc[1])))), int(min(H - 1, math.ceil(max(a[1], bb_[1], cc[1]))))
                if xmax < xmin or ymax < ymin: continue
                den = (bb_[1] - cc[1]) * (a[0] - cc[0]) + (cc[0] - bb_[0]) * (a[1] - cc[1])
                if abs(den) < 1e-9: continue
                xs, ys = np.meshgrid(np.arange(xmin, xmax + 1) + 0.5, np.arange(ymin, ymax + 1) + 0.5)
                l1 = ((bb_[1] - cc[1]) * (xs - cc[0]) + (cc[0] - bb_[0]) * (ys - cc[1])) / den
                l2 = ((cc[1] - a[1]) * (xs - cc[0]) + (a[0] - cc[0]) * (ys - cc[1])) / den
                l3 = 1 - l1 - l2
                m = (l1 >= -1e-4) & (l2 >= -1e-4) & (l3 >= -1e-4)
                if not m.any(): continue
                z = l1 * a[2] + l2 * bb_[2] + l3 * cc[2]
                tu = l1 * ua[0] + l2 * ub[0] + l3 * uc[0]; tv = l1 * ua[1] + l2 * ub[1] + l3 * uc[1]
                ti = np.clip(tu.astype(int), 0, tex.shape[1] - 1); tj = np.clip(tv.astype(int), 0, tex.shape[0] - 1)
                col = tex[tj, ti]
                sub = zb[ymin:ymax + 1, xmin:xmax + 1]
                m &= (col[..., 3] > 127) & (z > sub)
                sub[m] = z[m]
                img[ymin:ymax + 1, xmin:xmax + 1][m] = col[..., :3][m] * sh
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))

# ------------------------------------------------------------------ Java codegen
def jf(v):
    s = ('%.3f' % v).rstrip('0').rstrip('.')
    if s in ('-0', ''): s = '0'
    return s + 'F'

def java_layer(root):
    L = []
    def emit(p, parentVar):
        cubes = 'CubeListBuilder.create()'
        for b in p.boxes:
            cubes += '.texOffs(%d, %d)' % b.uv
            if b.mirror: cubes += '.mirror()'
            cubes += '.addBox(%s, %s, %s, %s, %s, %s, new CubeDeformation(%s))' % (
                *(jf(x) for x in b.o), *(jf(x) for x in b.d), jf(b.g))
            if b.mirror: cubes += '.mirror(false)'
        pv, r = p.pivot, p.rot
        if any(abs(x) > 1e-9 for x in r):
            pose = 'PartPose.offsetAndRotation(%s, %s, %s, %s, %s, %s)' % (*(jf(x) for x in pv), *(jf(x) for x in r))
        else:
            pose = 'PartPose.offset(%s, %s, %s)' % tuple(jf(x) for x in pv)
        var = p.name
        L.append('        PartDefinition %s = %s.addOrReplaceChild("%s", %s, %s);' % (var, parentVar, p.name, cubes, pose))
        for c in p.children: emit(c, var)
    for c in root.children: emit(c, 'root')
    return '\n'.join(L)

def java_fields(root):
    F, A = [], []
    def walk(p, parentExpr):
        for c in p.children:
            F.append('    private final ModelPart %s;' % c.name)
            A.append('        this.%s = %s.getChild("%s");' % (c.name, parentExpr, c.name))
            walk(c, 'this.' + c.name)
    walk(root, 'root')
    return '\n'.join(F), '\n'.join(A)

# ------------------------------------------------------------------ main
def main():
    root = build()
    used = pack(root)
    print('BODY_Y', BODY_Y, 'uv rows used', used)
    print('drops stalk/sit/sleep', drop(LEG_STALK), drop(LEG_SIT), drop(LEG_SLEEP))
    rest = world_mats(root)
    tex_dir = os.path.join(PROJ, 'src/main/resources/assets/dinoworld/textures/entity/velociraptor')
    os.makedirs(tex_dir, exist_ok=True)
    texs = {}
    for var in VARIANTS:
        im = paint(root, var, rest); im.save(os.path.join(tex_dir, var + '.png')); texs[var] = im
    flds, assigns = java_fields(root)
    gen = os.path.join(ROOT, 'out'); os.makedirs(gen, exist_ok=True)
    open(os.path.join(gen, 'layer.java.txt'), 'w').write(java_layer(root))
    open(os.path.join(gen, 'fields.java.txt'), 'w').write(flds + '\n\n' + assigns)
    open(os.path.join(gen, 'consts.txt'), 'w').write(
        'BODY_Y=%s\nLEG_REST=%s\nLEG_STALK=%s\nLEG_SIT=%s drop %s\nLEG_SLEEP=%s drop %s\n' % (
            BODY_Y, LEG_REST, LEG_STALK, LEG_SIT, drop(LEG_SIT), LEG_SLEEP, drop(LEG_SLEEP)))
    tmpl = open(os.path.join(ROOT, 'VelociraptorModel.java.tmpl')).read()
    fl = lambda t: ', '.join(jf(x) for x in t)
    rep = {'%%LEG_REST%%': fl(LEG_REST), '%%LEG_STALK%%': fl(LEG_STALK), '%%LEG_SIT%%': fl(LEG_SIT), '%%LEG_SLEEP%%': fl(LEG_SLEEP),
           '%%STALK_DROP%%': str(drop(LEG_STALK)), '%%SIT_DROP%%': str(drop(LEG_SIT)), '%%SLEEP_DROP%%': str(drop(LEG_SLEEP)),
           '%%FIELDS%%': flds, '%%ASSIGN%%': assigns, '%%LAYER%%': java_layer(root)}
    for k, v in rep.items(): tmpl = tmpl.replace(k, v)
    jdir = os.path.join(PROJ, 'src/main/java/com/dinoworld/client/model'); os.makedirs(jdir, exist_ok=True)
    open(os.path.join(jdir, 'VelociraptorModel.java'), 'w').write(tmpl)
    if '--big' in sys.argv:
        i = sys.argv.index('--big'); var = sys.argv[i+1]; names = sys.argv[i+2].split(',')
        P = dict(idle=dict(age=10), sleep=dict(sleep=1, sit=1), eat=dict(eat=1, age=2), sit=dict(sit=1), stalk=dict(stalk=1), run=dict(phase=0.9, walk=1, run=1))
        ims = [render(root, texs[var], pose(P[n]), yaw=float(sys.argv[i+3]) if len(sys.argv)>i+3 else -0.75, pitch=0.3, W=700, H=520, scale=11, center=(0, 14, 0)) for n in names]
        sh = Image.new('RGB', (700*len(ims), 520))
        for k, im in enumerate(ims): sh.paste(im, (700*k, 0))
        sh.save(os.path.join(gen, 'big.png'))
    if '--preview' in sys.argv:
        shots = [
            ('Idle', dict(age=10)), ('Walk', dict(phase=0.6, walk=1, age=10)), ('Walk 2', dict(phase=0.6 + math.pi / 2, walk=1)),
            ('Run', dict(phase=0.9, walk=1, run=1)), ('Run 2', dict(phase=0.9 + math.pi / 2, walk=1, run=1)),
            ('Stalk', dict(phase=0.5, walk=0.5, stalk=1, age=3)), ('Pounce', dict(pounce=1)),
            ('Bite', dict(attack=0.5)), ('Eat', dict(eat=1, age=2)), ('Sit', dict(sit=1, yaw=25)),
            ('Sleep', dict(sleep=1, sit=1)), ('Baby', dict(young=1, age=5)),
        ]
        var = sys.argv[sys.argv.index('--preview') + 1] if len(sys.argv) > sys.argv.index('--preview') + 1 else 'desert'
        tiles = []
        from PIL import ImageDraw
        for title, st in shots:
            q = pose(st)
            a = render(root, texs[var], q, yaw=-math.pi / 2 + 0.0001, pitch=0.0, scale=5.2, center=(0, 13, 2))
            b = render(root, texs[var], q, yaw=-0.75, pitch=0.35, scale=5.5, center=(0, 14, 2))
            t = Image.new('RGB', (720, 300)); t.paste(a, (0, 0)); t.paste(b, (360, 0))
            ImageDraw.Draw(t).text((8, 6), title, fill=(20, 20, 20))
            tiles.append(t)
        sheet = Image.new('RGB', (1440, 300 * ((len(tiles) + 1) // 2)), (255, 255, 255))
        for i, t in enumerate(tiles): sheet.paste(t, ((i % 2) * 720, (i // 2) * 300))
        sheet.save(os.path.join(gen, 'preview_%s.png' % var))
        print('preview saved')

if __name__ == '__main__':
    main()
