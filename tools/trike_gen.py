#!/usr/bin/env python3
"""Triceratops model generator (reuses the raptor_gen machinery: boxes, UV packing, painter, preview renderer,
Java codegen). geometry -> UV pack -> HD textures (3 variants) -> TriceratopsModel.java -> previews.
pose() mirrors TriceratopsModel.setupAnim - keep both in sync."""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw
import raptor_gen as rg
from raptor_gen import P, mix, hsh, vnoise, _sm

rg.S = 4
rg.TW, rg.TH = 256, 256
ROOT, PROJ = rg.ROOT, rg.PROJ

# ------------------------------------------------------------------ leg kinematics (net angles, rad)
HL = (13.0, 10.0, 3.0)          # hind: thigh, shin, foot height
FL_UP, FL_FOOT = 9.5, 3.0       # front: upper arm, foot height (forearm length solved to reach the ground)
HIND_REST = (-0.08, 0.16, 0.0)
FRONT_REST = (0.12, -0.12, 0.0)
HIND_LIE = (-1.32, 1.25, -0.25)
FRONT_LIE = (1.15, -1.9, 0.35)
HIP = (7.0, 0.0, 0.0)           # |x|, y, z of thigh pivot relative to body pivot


def hind_h(n): return HL[0] * math.cos(n[0]) + HL[1] * math.cos(n[1]) + HL[2]


BODY_Y = round(24 - hind_h(HIND_REST) - HIP[1], 2)
FORE_L = None                    # solved in build()


def front_h(n): return FL_UP * math.cos(n[0]) + FORE_L * math.cos(n[1]) + FL_FOOT


SCALLOPS = []


def build():
    global FORE_L
    rg.PARTS.clear(); SCALLOPS.clear()
    root = P('root', None, (0, 0, 0))
    body = P('body', 'root', (0, BODY_Y, 6))
    body.box((-9, -10, -7), (18, 18, 17), 'skin')                               # hips / rear barrel
    body.box((-7.5, 5, -6), (15, 4, 14), 'skin', g=0.1)                         # rear belly
    torso = P('torso', 'body', (0, 0.5, -7), (0.1, 0, 0))
    torso.box((-10.5, -10, -18), (21, 20, 18), 'skin')                          # main barrel
    torso.box((-9, 6, -16.5), (18, 5, 16), 'skin', g=0.15)                      # belly
    torso.box((-7, -11.2, -16), (14, 2, 15), 'skin', g=-0.1, tag='ridge')       # back ridge
    sad = P('saddle', 'torso', (0, -11.2, -8.5))
    sad.box((-5.5, -1.6, -5), (11, 2, 10), 'saddle', tag='seat')
    sad.box((-1.3, -3.4, -5.8), (2.6, 2.2, 2.2), 'saddle', tag='pommel')
    sad.box((-4.5, -3.0, 3.4), (9, 1.8, 1.8), 'saddle', tag='cantle')
    sad.box((-11.1, 0.0, -3.5), (0.6, 9.5, 7), 'saddle', tag='flap')
    sad.box((10.5, 0.0, -3.5), (0.6, 9.5, 7), 'saddle', tag='flap', mirror=True, share=('saddle', 3))
    sad.box((-11.15, 9.5, -1.2), (0.6, 11.5, 2.4), 'strap')
    sad.box((10.55, 9.5, -1.2), (0.6, 11.5, 2.4), 'strap', mirror=True, share=('saddle', 5))
    sad.box((-11.5, 7.5, -0.9), (1.2, 2.4, 1.8), 'metal')
    sad.box((10.3, 7.5, -0.9), (1.2, 2.4, 1.8), 'metal', mirror=True, share=('saddle', 7))
    chest = P('chest', 'torso', (0, 0.5, -18), (0.06, 0, 0))
    chest.box((-9, -8.5, -8), (18, 17, 9), 'skin')
    chest.box((-6.5, 6, -7), (13, 4, 7), 'skin', g=0.1)                         # brisket
    neck = P('neck', 'chest', (0, -1, -7.5), (0.22, 0, 0))
    neck.box((-6.5, -6.5, -8), (13, 13, 9), 'skin')
    neck.box((-5, 3, -7.5), (10, 4, 8), 'skin', g=0.1)                          # dewlap / throat folds
    head = P('head', 'neck', (0, 0, -7), (0.18, 0, 0))
    head.box((-7, -7.5, -14), (14, 13, 15), 'skull')
    head.box((-7.7, -6.4, -11.2), (2.2, 3.2, 4.5), 'skin', g=-0.2, tag='brow')         # brow bosses
    head.box((5.5, -6.4, -11.2), (2.2, 3.2, 4.5), 'skin', g=-0.2, mirror=True, share=('head', 1))
    head.box((-6.2, -8.2, -9), (12.4, 2, 9), 'skull', g=-0.1, tag='crest')             # skull roof into frill
    lidR = P('eyelidR', 'head', (0, 0, 0)); lidR.box((-7.25, -5.2, -9.9), (1, 2.2, 2.6), 'lid', g=0.03)
    lidL = P('eyelidL', 'head', (0, 0, 0)); lidL.box((6.25, -5.2, -9.9), (1, 2.2, 2.6), 'lid', g=0.03, mirror=True,
                                                      share=('eyelidR', 0))
    snout = P('snout', 'head', (0, -2.5, -14), (0.16, 0, 0))
    snout.box((-4.5, -3.5, -9), (9, 10.5, 9.2), 'snout')
    beak = P('beak', 'snout', (0, 0.6, -9), (0.12, 0, 0))
    beak.box((-3, -3, -4.6), (6, 8.4, 5), 'beak')
    beak.box((-2.1, 4.8, -4.8), (4.2, 2.2, 2.6), 'beak', tag='hook')
    nh = P('noseHorn', 'snout', (0, -3.5, -5.6), (-0.45, 0, 0))
    nh.box((-1.8, -4, -1.8), (3.6, 4.5, 3.6), 'horn', tag='b0')
    nht = P('noseHornTip', 'noseHorn', (0, -3.9, 0), (-0.3, 0, 0))
    nht.box((-1.1, -3.6, -1.1), (2.2, 3.8, 2.2), 'horn', g=-0.05, tag='b2')
    jaw = P('jaw', 'head', (0, 4.5, -7), (0, 0, 0))
    jaw.box((-5.2, 0, -15), (10.4, 4.5, 16), 'jawskin')
    lb = P('lowerBeak', 'jaw', (0, 0.3, -15), (0, 0, 0))
    lb.box((-2.7, -0.4, -4.6), (5.4, 4, 4.8), 'beak', tag='lower')
    for side, sg in (('R', -1), ('L', 1)):
        mir = sg > 0
        sh = (lambda n, i: (n + 'R', i)) if mir else (lambda n, i: None)
        # brow horns: three tapering, slightly up-curving segments pointing forward
        bh = P('browHorn' + side, 'head', (sg * 4.2, -7.0, -8.6), (-0.55, -sg * 0.22, 0.0))
        bh.box((-2, -2, -8.5), (4, 4, 9), 'horn', mirror=mir, share=sh('browHorn', 0), tag='b0')
        bm = P('browHornMid' + side, 'browHorn' + side, (0, 0, -8.2), (-0.14, 0, 0))
        bm.box((-1.4, -1.4, -8.2), (2.8, 2.8, 8.5), 'horn', mirror=mir, share=sh('browHornMid', 0), tag='b1')
        bt = P('browHornTip' + side, 'browHornMid' + side, (0, 0, -8.0), (-0.22, 0, 0))
        bt.box((-0.8, -0.8, -6.2), (1.6, 1.6, 6.4), 'horn', g=-0.05, mirror=mir, share=sh('browHornTip', 0), tag='b2')
        ch = P('cheekHorn' + side, 'head', (sg * 7.0, 3.8, -8.5), (0.25, 0, sg * -0.55))
        ch.box((-1.2, -0.6, -1.2), (2.4, 4.5, 2.4), 'horn', g=-0.05, mirror=mir, share=sh('cheekHorn', 0), tag='b1')

    # ---- frill: plate + rounded crown + scalloped rim (epoccipitals); sweeps back over the neck
    frill = P('frill', 'head', (0, -6.0, 0.5), (-1.45, 0, 0))
    frill.box((-15, -19, -1), (30, 19, 2), 'frill')
    frill.box((-12, -23.5, -0.9), (24, 4.5, 1.8), 'frill', tag='crown')
    frill.box((-16.4, -13.5, -0.8), (1.6, 11, 1.6), 'frill', tag='rimR')
    frill.box((14.8, -13.5, -0.8), (1.6, 11, 1.6), 'frill', tag='rimL', mirror=True, share=('frill', 2))
    pts = [(x, -24.1) for x in (-9.5, -5.7, -1.9, 1.9, 5.7, 9.5)]
    pts += [(-13.2, -21.5), (13.2, -21.5), (-15.8, -17.6), (15.8, -17.6)]
    pts += [(sgn * 17.0, y) for y in (-13.0, -8.8, -4.6) for sgn in (-1, 1)]
    for k, (x, y) in enumerate(pts):
        sp = P('scallop%d' % k, 'frill', (x, y, 0), (0, 0, 0.785))
        sp.box((-1.4, -1.4, -0.7), (2.8, 2.8, 1.4), 'scallop', share=('scallop0', 0) if k else None)
        SCALLOPS.append(sp.name)
    # ---- legs
    tx, ty, tz = HIP
    for side, sg in (('R', -1), ('L', 1)):
        mir = sg > 0
        sh = (lambda n, i: (n + 'R', i)) if mir else (lambda n, i: None)
        def sx(o, w): return -(o + w) if mir else o
        n = HIND_REST
        th = P('thigh' + side, 'body', (sg * tx, ty, tz), (n[0], 0, 0))
        th.box((sx(-4.5, 8), -4, -5), (8, 17, 10), 'skin', g=0.2, mirror=mir, share=sh('thigh', 0))
        sn = P('shin' + side, 'thigh' + side, (sg * -0.3, HL[0], 0.5), (n[1] - n[0], 0, 0))
        sn.box((sx(-3, 6), -1, -3.2), (6, 11.5, 6.4), 'leg', mirror=mir, share=sh('shin', 0))
        ft = P('foot' + side, 'shin' + side, (0, HL[1], 0), (n[2] - n[1], 0, 0))
        ft.box((sx(-3.6, 7.2), 0, -4.6), (7.2, 3, 8), 'leg', g=0.05, mirror=mir, share=sh('foot', 0), tag='foot')
        for k, nx in enumerate((-2.4, 0.0, 2.4)):
            nl = P('hnail%s%d' % (side, k), 'foot' + side, (sg * nx, 1.6, -4.6), (0, 0, 0))
            nl.box((-0.9, -1.3, -1.5), (1.8, 2.6, 1.8), 'nail', share=('hnailR%d' % k, 0) if mir else None)
    # front legs: hang from the chest; forearm length solved so the feet reach the ground
    rest = rg.world_mats(root)
    M_chest = rest['chest'][0]
    sh_local = np.array([7.6, 4.0, -3.5, 1.0])
    sh_y = (M_chest @ sh_local)[1]
    FORE_L = round((24 - sh_y - FL_UP * math.cos(FRONT_REST[0]) - FL_FOOT) / math.cos(FRONT_REST[1]), 2)
    chest_pitch = 0.1 + 0.06
    for side, sg in (('R', -1), ('L', 1)):
        mir = sg > 0
        sh = (lambda n, i: (n + 'R', i)) if mir else (lambda n, i: None)
        def sx(o, w): return -(o + w) if mir else o
        n = FRONT_REST
        ua = P('upperArm' + side, 'chest', (sg * 7.6, 4.0, -3.5), (n[0] - chest_pitch, 0, sg * 0.08))
        ua.box((sx(-3.5, 7), -3, -3.5), (7, 13, 7), 'skin', g=0.1, mirror=mir, share=sh('upperArm', 0))
        fa = P('forearm' + side, 'upperArm' + side, (0, FL_UP, 0), (n[1] - n[0], 0, -sg * 0.08))
        fa.box((sx(-2.6, 5.2), -1, -2.6), (5.2, FORE_L + 1, 5.2), 'leg', mirror=mir, share=sh('forearm', 0))
        mn = P('hand' + side, 'forearm' + side, (0, FORE_L, 0), (n[2] - n[1], 0, 0))
        mn.box((sx(-3.2, 6.4), 0, -3.6), (6.4, 3, 6.4), 'leg', g=0.05, mirror=mir, share=sh('hand', 0), tag='foot')
        for k, nx in enumerate((-2.2, 0.0, 2.2)):
            nl = P('fnail%s%d' % (side, k), 'hand' + side, (sg * nx, 1.6, -3.6), (0, 0, 0))
            nl.box((-0.8, -1.2, -1.3), (1.6, 2.4, 1.6), 'nail', share=('fnailR%d' % k, 0) if mir else None)

    # ---- tail
    specs = [((0, -4, 9.5), -0.14, (-6.5, -6, -0.5), (13, 12, 11)),
             ((0, 0, 10), 0.05, (-4.8, -4.6, -0.3), (9.6, 9, 10.5)),
             ((0, 0, 10), 0.05, (-3.3, -3.2, -0.3), (6.6, 6.2, 10.5)),
             ((0, 0, 10), 0.05, (-2, -2, -0.3), (4, 4, 9.5))]
    prev = 'body'
    for i, (pv, rx, o, d) in enumerate(specs):
        t = P('tail%d' % (i + 1), prev, pv, (rx, 0, 0))
        t.box(o, d, 'skin')
        if i < 3:
            t.box((-1.2, o[1] - 1.4, 1.0), (2.4, 2, d[2] - 2.5), 'skin', g=-0.1, tag='ridge')   # dorsal scute row
        prev = t.name
    return root


# ------------------------------------------------------------------ textures
VARIANTS = {
    'plains': dict(dorsal=(118, 102, 68), stripe=(72, 60, 40), belly=(204, 190, 156), leg=(96, 86, 66),
                   frill=(132, 112, 74), rim=(178, 64, 40), spot=(236, 196, 84), horn=(232, 220, 190),
                   hornbase=(120, 100, 76), beak=(70, 62, 54), eye=(214, 150, 40)),
    'savanna': dict(dorsal=(170, 132, 84), stripe=(116, 80, 48), belly=(234, 214, 176), leg=(140, 112, 80),
                    frill=(184, 146, 96), rim=(56, 74, 128), spot=(240, 232, 204), horn=(238, 228, 204),
                    hornbase=(128, 104, 80), beak=(78, 66, 56), eye=(226, 176, 54)),
    'forest': dict(dorsal=(78, 92, 72), stripe=(42, 52, 42), belly=(174, 180, 152), leg=(70, 76, 64),
                   frill=(92, 104, 76), rim=(222, 178, 48), spot=(196, 62, 42), horn=(226, 218, 194),
                   hornbase=(96, 90, 72), beak=(62, 58, 54), eye=(232, 196, 60)),
}


def cells(u, v, size, seed=0.0):
    """2D cellular noise -> (edge distance d2-d1, cell id hash, d1)"""
    x, y = u / size, v / size
    xi, yi = math.floor(x), math.floor(y)
    d1 = d2 = 9.0; cid = 0.0
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            cx, cy = xi + a, yi + b
            px = cx + 0.15 + 0.7 * hsh(cx, cy, seed)
            py = cy + 0.15 + 0.7 * hsh(cy, cx, seed + 3)
            d = math.hypot(px - x, py - y)
            if d < d1: d2, d1, cid = d1, d, hsh(cx, cy, seed + 7)
            elif d < d2: d2 = d
    return d2 - d1, cid, d1


def scaly(c, fx, fy, size, depth=0.22, seed=0.0):
    e, cid, d1 = cells(fx, fy, size, seed)
    edge = 1 - _sm(0.0, 0.16, e)
    hl = max(0.0, 1 - d1 * 1.6)
    k = 1.0 - depth * edge + 0.06 * hl + (cid - 0.5) * 0.08
    return tuple(x * k for x in c)


def skin_col(b, face, gp, nW, rel_y, C, fx, fy, i, j):
    if abs(nW[1]) > 0.6: dors = 1.0 if -nW[1] > 0 else 0.0
    else: dors = 1.0 - max(0.0, (rel_y - 0.3) / 0.65)
    dors = max(0.0, min(1.0, dors))
    base = mix(C['belly'], C['dorsal'], dors ** 0.7)
    # broken transverse banding + mottling on the back and flanks
    warp = vnoise(gp[0] * 0.18, gp[1] * 0.18, gp[2] * 0.18) * 2.6
    band = math.sin(gp[2] * 0.42 + warp + math.sin(gp[0] * 0.3) * 0.8)
    base = mix(base, C['stripe'], _sm(0.35, 0.75, band) * _sm(0.35, 0.8, dors) * 0.7)
    mot = vnoise(gp[0] * 0.6 + 5, gp[1] * 0.6, gp[2] * 0.6)
    base = mix(base, C['stripe'], 0.25 * _sm(0.6, 0.85, mot) * dors)
    # big rosette scales on the flanks, small scales elsewhere (triceratops skin impressions)
    if b.tag == 'ridge':
        c = scaly(mix(base, C['stripe'], 0.35), fx, fy, 0.9, 0.3, 4)
    elif dors > 0.25 and face not in ('up', 'down'):
        c = scaly(base, fx, fy, 1.15, 0.26, 1)
        if cells(fx, fy, 2.6, 9)[2] < 0.22: c = mix(c, C['stripe'], 0.18)          # occasional large boss
    else:
        c = scaly(base, fx, fy, 0.65, 0.18, 2)
    # baked occlusion
    if face == 'up': k = 1.0
    elif face == 'down': k = 0.78
    else: k = 1 - 0.28 * _sm(0.5, 1.0, rel_y) + 0.04 * (1 - _sm(0.0, 0.1, rel_y))
    jit = (hsh(i, j, gp[2]) - 0.5) * 7
    return tuple(x * k + jit for x in c) + (255,)


def shade(b, face, fu, fv, lp, gp, nW, C, var, bb, i, j, pw, ph):
    x0, y0, z0, x1, y1, z1 = bb
    rel_y = (lp[1] - y0) / max(1e-6, (y1 - y0))
    zf = (lp[2] - z0) / max(1e-6, (z1 - z0))
    fx, fy = fu * pw / rg.S, fv * ph / rg.S
    m = b.mat
    dark = (30, 24, 22)
    if m == 'skin':
        return skin_col(b, face, gp, nW, rel_y, C, fx, fy, i, j)
    if m == 'leg':
        c = mix(C['leg'], C['stripe'], 0.25 * vnoise(gp[0] * 0.8, gp[1] * 0.8, gp[2] * 0.8))
        c = scaly(c, fx, fy, 0.75, 0.25, 5)
        if b.tag == 'foot':
            if face == 'down': c = mix(c, dark, 0.5)
            elif face != 'up': c = mix(c, dark, 0.25 * _sm(0.5, 1.0, rel_y))
        k = 1 - 0.22 * _sm(0.6, 1, rel_y) if face not in ('up', 'down') else 0.85
        return tuple(x * k + (hsh(i, j) - 0.5) * 8 for x in c) + (255,)
    if m == 'nail':
        t = 1 - zf if face in ('west', 'east', 'up', 'down') else 0.5
        c = mix((70, 62, 54), (214, 204, 182), t ** 1.3)
        if face == 'down': c = mix(c, dark, 0.5)
        return tuple(x + (hsh(i, j) - 0.5) * 8 for x in c) + (255,)
    if m == 'horn':
        seg = {'b0': 0.0, 'b1': 0.38, 'b2': 0.72}.get(b.tag, 0.0)
        along = (1 - zf) if b.d[2] >= b.d[1] else (1 - rel_y)
        t = min(1.0, seg + along * 0.34)
        c = mix(C['hornbase'], C['horn'], _sm(0.05, 0.85, t))
        across = fx if face in ('north', 'south', 'up', 'down') else fy
        groove = math.sin(across * 9.0 + hsh(int(t * 10), 3) * 2)
        c = mix(c, (0, 0, 0), 0.12 * (groove > 0.55))                                # keratin grooves
        if t > 0.92: c = mix(c, (60, 52, 44), 0.35 * _sm(0.92, 1.0, t))             # worn dark tip
        if face in ('west', 'north') : c = tuple(x * 1.06 for x in c)
        return tuple(x + (hsh(i, j) - 0.5) * 7 for x in c) + (255,)
    if m == 'beak':
        c = C['beak']
        sheen = 0.18 * max(0.0, 1 - abs(fv - 0.3) * 3) if face in ('west', 'east') else 0.0
        c = mix(c, (200, 196, 190), sheen)
        if b.tag != 'lower' and face in ('west', 'east') and rel_y > 0.8: c = mix(c, (0, 0, 0), 0.4)
        c = mix(c, (0, 0, 0), 0.15 * (math.sin(fy * 12 + fx * 2) > 0.7))               # growth lines
        return tuple(x + (hsh(i, j) - 0.5) * 6 for x in c) + (255,)
    if m == 'snout':
        c = list(skin_col(b, face, gp, nW, rel_y * 0.7, C, fx, fy, i, j))
        if face in ('west', 'east'):
            if math.hypot((lp[1] + 0.8) * 1.0, (lp[2] + 7.4) * 0.7) < 1.25: c[:3] = (26, 20, 18)   # nostril
            if rel_y > 0.88: c[:3] = mix(c[:3], dark, 0.6)
        return tuple(c)
    if m == 'jawskin':
        if face == 'up':
            if 0.22 < fu < 0.78 and fv > 0.12: return (96, 46, 50, 255)                            # mouth interior
            return skin_col(b, face, gp, nW, 0.8, C, fx, fy, i, j)
        c = list(skin_col(b, face, gp, nW, 0.35 + 0.65 * rel_y, C, fx, fy, i, j))
        if face in ('west', 'east', 'north') and rel_y < 0.18: c[:3] = mix(c[:3], dark, 0.7)        # mouth line
        return tuple(c)
    if m == 'skull':
        c = list(skin_col(b, face, gp, nW, rel_y * 0.75, C, fx, fy, i, j))
        if face in ('west', 'east'):
            ey, ez = -4.1, -8.6
            dy, dz = lp[1] - ey, lp[2] - ez
            r = math.hypot(dy * 1.15, dz)
            if r < 1.0:
                if r > 0.82: c[:3] = (24, 18, 16)
                else:
                    c[:3] = mix(mix(C['eye'], (0, 0, 0), 0.4), mix(C['eye'], (255, 250, 210), 0.3), 1 - r / 0.82)
                    if r < 0.36: c[:3] = (10, 8, 8)                                                 # round pupil
                    if math.hypot(dy + 0.3, dz + 0.3) < 0.16: c[:3] = (255, 255, 248)               # glint
            elif r < 1.5: c[:3] = mix(c[:3], dark, 0.4 * (1.5 - r) / 0.5)                         # eye socket
            if rel_y > 0.86: c[:3] = mix(c[:3], dark, 0.55)                                         # mouth line
            if math.hypot((lp[1] + 1.2) * 0.9, lp[2] + 1.4) < 1.0: c[:3] = mix(c[:3], dark, 0.35)  # ear pit
        return tuple(c)
    if m == 'lid':
        c = skin_col(b, face, gp, nW, 0.1, C, fx, fy, i, j)
        if face in ('west', 'east') and 0.5 < fv < 0.62: c = mix(c[:3], (20, 15, 15), 0.75) + (255,)
        return c
    if m == 'frill':
        front = face == 'north'
        if not front:
            return skin_col(b, face, gp, nW, 0.05 if face != 'up' else 0.0, C, fx, fy, i, j)
        # decorated display face: base -> bright rim, a pair of eyespots, radial vascular grooves
        X, Y = lp[0], lp[1]
        r_edge = min(1.0, max(abs(X) / 16.0, (-Y) / 24.0))
        c = mix(C['frill'], C['rim'], _sm(0.62, 0.95, r_edge))
        for sxs in (-1, 1):
            d = math.hypot((X - sxs * 7.4) / 4.0, (Y + 13.0) / 5.2)
            if d < 1.0:
                c = mix(c, C['spot'], 0.65 * _sm(1.0, 0.6, d))
                if d < 0.4: c = mix(c, C['rim'], 0.45 * _sm(0.4, 0.15, d))
        ang = math.atan2(X, -Y + 2)
        if (math.sin(ang * 26) > 0.86) and r_edge > 0.25: c = mix(c, dark, 0.22)            # vascular grooves
        c = scaly(c, fx, fy, 0.9, 0.12, 6)
        c = mix(c, dark, 0.25 * _sm(0.0, 0.25, -Y / 21) * (1 - _sm(0.0, 0.25, -Y / 21)) * 0)
        return tuple(x + (hsh(i, j) - 0.5) * 6 for x in c) + (255,)
    if m in ('saddle', 'strap'):
        base = (112, 66, 36) if m == 'saddle' else (72, 44, 26)
        c = mix(base, (60, 34, 18), 0.35 * vnoise(fx * 3, fy * 3, 1.0))
        if m == 'saddle' and (min(fu, 1 - fu) * pw < 1.5 or min(fv, 1 - fv) * ph < 1.5): c = mix(c, (190, 160, 110), 0.55)  # stitching
        if face == 'up' and b.tag == 'seat': c = mix(c, (150, 96, 56), 0.25 * (1 - abs(fu - 0.5) * 2))
        if face == 'down': c = mix(c, (0, 0, 0), 0.3)
        return tuple(x + (hsh(i, j) - 0.5) * 6 for x in c) + (255,)
    if m == 'metal':
        c = mix((90, 90, 96), (210, 210, 218), 1 - fv)
        return tuple(x + (hsh(i, j) - 0.5) * 6 for x in c) + (255,)
    if m == 'scallop':
        r = math.hypot(fu - 0.5, fv - 0.5) * 2
        c = mix(C['horn'], C['hornbase'], r)
        return tuple(x + (hsh(i, j) - 0.5) * 6 for x in c) + (255,)
    return (255, 0, 255, 255)


# ------------------------------------------------------------------ animation (mirror of Java setupAnim)
def lerp(a, b, t): return a + (b - a) * t


def lie_drop():
    return round(hind_h(HIND_REST) - hind_h(HIND_LIE), 2)


def front_lie_drop():
    return round(front_h(FRONT_REST) - front_h(FRONT_LIE), 2)


def pose(st):
    """st: phase, walk, run, eat, sit, sleep, charge, attack, age, yaw, pitch, blink, young"""
    g = lambda k: st.get(k, 0.0)
    q = {}
    def add(part, **kw):
        d = q.setdefault(part, {})
        for k, v in kw.items(): d[k] = d.get(k, 0.0) + v
    p, age = g('phase'), g('age')
    sleep = g('sleep'); lie = max(g('sit'), sleep)
    walk = g('walk') * (1 - lie); runRaw = g('run'); run = runRaw * walk
    eat = g('eat') * (1 - sleep); charge = g('charge') * (1 - lie); atk = g('attack')
    s, c2 = math.sin(p), math.cos(2 * p)
    # ---- body: lying lowers both ends; front drop differs -> pitch correction
    hd, fd = lie_drop(), front_lie_drop()
    by = -c2 * walk * lerp(0.35, 0.9, runRaw) + hd * lie + math.sin(age * 0.06) * 0.12
    pitch_fix = math.atan2(fd - hd, 26.0) * lie
    bp = 0.05 * run + pitch_fix + 0.04 * eat + 0.04 * charge
    add('body', y=by, rx=bp, rz=s * 0.03 * walk * (1 - runRaw * 0.5), ry=s * 0.025 * walk)
    add('torso', rx=math.sin(age * 0.06 + 1) * 0.008)
    # ---- legs: lateral-sequence walk, trot when running
    amp = walk * lerp(0.3, 0.55, runRaw)
    off = lerp(math.pi / 2, math.pi, runRaw)
    legs = (('R', p + math.pi, p + math.pi + off), ('L', p, p + off))
    for side, ph_h, ph_f in legs:
        sh_, ch_ = math.sin(ph_h), math.cos(ph_h)
        sf, cf = math.sin(ph_f), math.cos(ph_f)
        nh = [HIND_REST[k] + (HIND_LIE[k] - HIND_REST[k]) * lie for k in range(3)]
        nf = [FRONT_REST[k] + (FRONT_LIE[k] - FRONT_REST[k]) * lie for k in range(3)]
        lift_h, lift_f = max(0.0, ch_), max(0.0, cf)
        nh[0] += -sh_ * amp
        nh[1] += -sh_ * amp * 0.4 + lift_h * amp * 1.3
        nh[2] += -lift_h * amp * 0.6
        nf[0] += -sf * amp * 0.9 - lift_f * amp * 0.2
        nf[1] += -sf * amp * 0.3 - lift_f * amp * 1.1
        nf[2] += lift_f * amp * 0.6
        add('thigh' + side, rx=nh[0] - HIND_REST[0] - bp)
        add('shin' + side, rx=(nh[1] - nh[0]) - (HIND_REST[1] - HIND_REST[0]))
        add('foot' + side, rx=(nh[2] - nh[1]) - (HIND_REST[2] - HIND_REST[1]))
        chest_net = bp + 0.1 + 0.06
        add('upperArm' + side, rx=nf[0] - FRONT_REST[0] - (chest_net - 0.16) - 0.0)
        add('forearm' + side, rx=(nf[1] - nf[0]) - (FRONT_REST[1] - FRONT_REST[0]))
        add('hand' + side, rx=(nf[2] - nf[1]) - (FRONT_REST[2] - FRONT_REST[1]))
    # ---- tail
    for i in range(4):
        t = 'tail%d' % (i + 1)
        add(t, ry=math.sin(p - (i + 1) * 0.6) * 0.06 * walk + math.sin(age * 0.05 - i * 0.5) * 0.04 * (1 - sleep)
                  + 0.22 * sleep * (i > 0),
               rx=math.cos(2 * p - i * 0.7) * 0.02 * walk)
    add('tail1', rx=0.32 * lie + 0.06 * run)
    add('tail2', rx=0.08 * lie)
    # ---- neck & head
    yaw, pit = math.radians(g('yaw')), math.radians(g('pitch'))
    lw = (1 - sleep) * (1 - 0.8 * eat) * (1 - 0.7 * charge)
    t_ = 1 - atk if atk > 0 else 1.0
    toss = math.sin(2 * math.pi * t_) * (1.2 - t_) if atk > 0 else 0.0
    add('neck', rx=0.55 * eat + 0.3 * charge + 0.0 * sleep - 0.14 * g('sit') * (1 - sleep) + 0.35 * toss
                   + pit * 0.4 * lw + math.sin(age * 0.06) * 0.015,
        ry=yaw * 0.45 * lw + 0.25 * sleep)
    add('head', rx=(0.3 + 0.06 * math.sin(age * 0.5)) * eat + 0.32 * charge + 0.05 * sleep + 0.45 * toss
                   + pit * 0.5 * lw + 0.03 * c2 * walk,
        ry=yaw * 0.45 * lw + 0.12 * sleep, rz=math.sin(age * 0.5) * 0.05 * eat - 0.1 * sleep)
    add('jaw', rx=(0.12 + 0.12 * math.sin(age * 1.0)) * eat + 0.05 * charge)
    q.setdefault('saddle', {})['vis'] = bool(g('saddled'))
    vis = g('blink') > 0 or sleep > 0.5
    q.setdefault('eyelidR', {})['vis'] = vis
    q.setdefault('eyelidL', {})['vis'] = vis
    if g('young'):
        q.setdefault('head', {})['s'] = (1.4, 1.4, 1.4)
        for n in ('frill', 'browHornR', 'browHornL', 'noseHorn'):
            q.setdefault(n, {})['s'] = (0.45, 0.45, 0.45)
    return q


# ------------------------------------------------------------------ main
def main():
    root = build()
    used = rg.pack(root)
    print('BODY_Y', BODY_Y, 'FORE_L', FORE_L, 'uv rows used', used, 'lie drops', lie_drop(), front_lie_drop())
    rest = rg.world_mats(root)
    rg.shade = shade
    rg.VARIANTS = VARIANTS
    tex_dir = os.path.join(PROJ, 'src/main/resources/assets/dinoworld/textures/entity/triceratops')
    os.makedirs(tex_dir, exist_ok=True)
    texs = {}
    only = sys.argv[sys.argv.index('--var') + 1].split(',') if '--var' in sys.argv else list(VARIANTS)
    for var in only:
        im = rg.paint(root, var, rest); im.save(os.path.join(tex_dir, var + '.png')); texs[var] = im
    flds, assigns = rg.java_fields(root)
    tp = os.path.join(ROOT, 'TriceratopsModel.java.tmpl')
    tmpl = open(tp).read() if os.path.exists(tp) else ''
    fl = lambda t: ', '.join(rg.jf(x) for x in t)
    rep = {'%%HIND_REST%%': fl(HIND_REST), '%%HIND_LIE%%': fl(HIND_LIE), '%%FRONT_REST%%': fl(FRONT_REST),
           '%%FRONT_LIE%%': fl(FRONT_LIE), '%%LIE_DROP%%': str(lie_drop()), '%%FRONT_LIE_DROP%%': str(front_lie_drop()),
           '%%FIELDS%%': flds, '%%ASSIGN%%': assigns, '%%LAYER%%': rg.java_layer(root),
           '%%SCALLOPS%%': ', '.join('this.' + n for n in SCALLOPS)}
    for k, v in rep.items(): tmpl = tmpl.replace(k, v)
    jdir = os.path.join(PROJ, 'src/main/java/com/dinoworld/client/model')
    if tmpl: open(os.path.join(jdir, 'TriceratopsModel.java'), 'w').write(tmpl)
    gen = os.path.join(ROOT, 'out'); os.makedirs(gen, exist_ok=True)
    var = only[0]
    if '--big' in sys.argv:
        i = sys.argv.index('--big'); names = sys.argv[i + 1].split(',')
        yaw = float(sys.argv[i + 2]) if len(sys.argv) > i + 2 else -0.75
        PZ = dict(idle=dict(age=10), saddled=dict(age=10, saddled=1), walk=dict(phase=0.7, walk=1), run=dict(phase=0.9, walk=1, run=1),
                  eat=dict(eat=1, age=2), sit=dict(sit=1), sleep=dict(sleep=1, sit=1), charge=dict(charge=1, walk=1, run=1, phase=0.4),
                  toss=dict(attack=0.3), baby=dict(young=1))
        ims = [rg.render(root, texs[var], pose(PZ[n]), yaw=yaw, pitch=0.28, W=760, H=560, scale=5.6, center=(0, 2, 0))
               for n in names]
        sh = Image.new('RGB', (760 * len(ims), 560))
        for k, im in enumerate(ims): sh.paste(im, (760 * k, 0))
        sh.save(os.path.join(gen, 'trike_big.png'))
    if '--preview' in sys.argv:
        shots = [('Idle', dict(age=10)), ('Walk', dict(phase=0.6, walk=1)), ('Walk 2', dict(phase=0.6 + math.pi / 2, walk=1)),
                 ('Run', dict(phase=0.9, walk=1, run=1)), ('Charge', dict(phase=0.3, walk=1, run=1, charge=1)),
                 ('Head toss', dict(attack=0.3)), ('Graze', dict(eat=1, age=3)), ('Lie down', dict(sit=1, yaw=20)),
                 ('Sleep', dict(sleep=1, sit=1)), ('Baby', dict(young=1, age=4))]
        tiles = []
        for title, st in shots:
            qq = pose(st)
            a = rg.render(root, texs[var], qq, yaw=-math.pi / 2 + 0.0001, pitch=0.0, scale=2.9, center=(0, 2, 2))
            b = rg.render(root, texs[var], qq, yaw=-0.75, pitch=0.3, scale=3.0, center=(0, 3, 2))
            t = Image.new('RGB', (720, 300)); t.paste(a, (0, 0)); t.paste(b, (360, 0))
            ImageDraw.Draw(t).text((8, 6), title, fill=(20, 20, 20))
            tiles.append(t)
        sheet = Image.new('RGB', (1440, 300 * ((len(tiles) + 1) // 2)), (255, 255, 255))
        for k, t in enumerate(tiles): sheet.paste(t, ((k % 2) * 720, (k // 2) * 300))
        sheet.save(os.path.join(gen, 'trike_preview_%s.png' % var))
        print('preview saved')


if __name__ == '__main__':
    main()
