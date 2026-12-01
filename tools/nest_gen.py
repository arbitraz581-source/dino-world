#!/usr/bin/env python3
"""Nest + egg asset generator.
  * block model  models/block/nest.json  (straw floor + bowl lining + a ring of crossed twigs, 22.5 deg steps)
  * nest texture textures/block/nest.png  64x64 (bark / straw / woven floor with down feathers / dirt underside)
  * egg textures textures/entity/egg/<species>_<0|1|2>.png  64x32 (shell pattern + cracks per hatch stage)
  * item sprites textures/item/<species>_egg.png 32x32
  * preview      tools/out/nest_preview.png (software render of the JSON model + eggs, as the game draws them)
Usage: python3 tools/nest_gen.py [--preview]"""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(os.path.dirname(ROOT), 'src/main/resources/assets/dinoworld')
rng = np.random.default_rng(77)


def vnoise(shape, scale, seed):
    r = np.random.default_rng(seed)
    gh, gw = int(shape[0] / scale) + 3, int(shape[1] / scale) + 3
    g = r.random((gh, gw))
    y = np.arange(shape[0]) / scale; x = np.arange(shape[1]) / scale
    yi, xi = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = (y - yi)[:, None], (x - xi)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a = g[yi][:, xi]; b = g[yi][:, xi + 1]; c = g[yi + 1][:, xi]; d = g[yi + 1][:, xi + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


def col(arr, c0, c1, t):
    t = np.clip(t, 0, 1)[..., None]
    return np.array(c0, float) * (1 - t) + np.array(c1, float) * t


# ================================================================== nest texture
def nest_texture():
    S = 64
    img = np.zeros((S, S, 3))
    # --- bark (rows 0-15): horizontal grain, knots, a lighter cut end at the right
    h, w = 16, 64
    yy, xx = np.mgrid[0:h, 0:w]
    grain = vnoise((h, w * 4), 3, 1)[:, ::4] * 0.5 + 0.5 * np.sin(yy * 1.9 + vnoise((h, w), 6, 2) * 6)
    bark = col(None, (64, 44, 28), (122, 90, 58), grain * 0.8 + 0.2 * vnoise((h, w), 2, 3))
    for _ in range(6):
        kx, ky = rng.integers(2, 58), rng.integers(1, 15)
        d = np.hypot(xx - kx, (yy - ky) * 1.6)
        bark = np.where((d < 1.6)[..., None], bark * 0.6, bark)
    stripe = (yy % 4 == 0)                                            # each 4-px row = one twig's side: darker seam
    bark[stripe] *= 0.78
    end = (xx >= 60)
    ring = np.hypot((xx - 62) % 4 - 1.5, (yy % 4) - 1.5)
    bark[end] = col(None, (150, 118, 80), (196, 164, 116), 1 - ring[end] / 2.2)
    img[0:16] = bark
    # --- straw lining (rows 16-31): dry grass strands
    h = 16
    yy, xx = np.mgrid[0:h, 0:w]
    strands = np.sin((xx * 0.9 + yy * 0.45) + vnoise((h, w), 4, 5) * 5) * 0.5 + 0.5
    straw = col(None, (150, 120, 62), (222, 196, 120), strands ** 1.5)
    straw *= (0.8 + 0.25 * vnoise((h, w), 2, 6))[..., None]
    dark = vnoise((h, w), 5, 7) > 0.72
    straw[dark] = straw[dark] * 0.62 + np.array([30, 40, 10]) * 0.38           # bits of old green grass
    img[16:32] = straw
    # --- woven floor (rows 32-63, x 0-31): concentric woven straw, darker hollow, down feathers
    n = 32
    yy, xx = np.mgrid[0:n, 0:n]
    cx = cy = 15.5
    r = np.hypot(xx - cx, yy - cy); a = np.arctan2(yy - cy, xx - cx)
    weave = 0.5 + 0.5 * np.sin(r * 2.4 + np.sin(a * 9) * 0.8 + vnoise((n, n), 3, 8) * 3)
    floor = col(None, (120, 92, 50), (214, 186, 112), weave)
    floor *= (0.55 + 0.45 * np.clip(r / 14, 0, 1))[..., None]                   # hollow is shaded
    for _ in range(5):                                                  # small fluffy down feathers
        fx, fy = rng.uniform(6, 26), rng.uniform(6, 26)
        ang = rng.uniform(0, math.pi)
        u = (xx - fx) * math.cos(ang) + (yy - fy) * math.sin(ang)
        v = -(xx - fx) * math.sin(ang) + (yy - fy) * math.cos(ang)
        m = (u / 3.2) ** 2 + (v / 1.4) ** 2 < 1
        fc = np.array([236, 230, 214]) if rng.random() < 0.6 else np.array([150, 120, 96])
        floor[m] = floor[m] * 0.25 + fc * 0.75
        floor[m & (np.abs(v) < 0.35)] *= 0.85                               # shaft
    for _ in range(2):                                                  # a dry leaf
        fx, fy = rng.uniform(8, 24), rng.uniform(8, 24)
        m = ((xx - fx) / 2.6) ** 2 + ((yy - fy) / 1.5) ** 2 < 1
        floor[m] = np.array([118, 104, 44]) * (0.85 + 0.15 * rng.random())
    img[32:64, 0:32] = floor
    # --- underside / dirt (rows 32-63, x 32-63)
    dirt = col(None, (70, 52, 36), (112, 86, 58), vnoise((32, 32), 2.5, 9))
    img[32:64, 32:64] = dirt
    img += rng.normal(0, 3.5, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB')


# ================================================================== nest block model
ANGLES = (-45.0, -22.5, 0.0, 22.5, 45.0)


def q22(a):
    return min(ANGLES, key=lambda x: abs(x - a))


def norm180(a):
    while a >= 90: a -= 180
    while a < -90: a += 180
    return a


def twig(cx, cz, y, psi, L, t=1.0):
    """twig of length L centred at (cx, y, cz) pointing along direction psi (deg, atan2(z, x))."""
    alpha = norm180(-psi)
    u = rng.uniform(0, 15.9 - L); v = int(rng.integers(0, 4))
    side = [round(u, 2), v, round(u + L, 2), v + t]
    endf = {'uv': [15, v, 16, v + t], 'texture': '#nest'}
    if abs(alpha) <= 45:      # along x
        a = q22(alpha)
        el = {'from': [cx - L / 2, y, cz - t / 2], 'to': [cx + L / 2, y + t, cz + t / 2],
              'rotation': {'origin': [cx, y, cz], 'axis': 'y', 'angle': a},
              'faces': {'north': {'uv': side, 'texture': '#nest'}, 'south': {'uv': side, 'texture': '#nest'},
                        'up': {'uv': side, 'texture': '#nest'}, 'down': {'uv': side, 'texture': '#nest'},
                        'east': dict(endf), 'west': dict(endf)}}
    else:                     # along z
        b = q22(norm180(90 - psi))
        el = {'from': [cx - t / 2, y, cz - L / 2], 'to': [cx + t / 2, y + t, cz + L / 2],
              'rotation': {'origin': [cx, y, cz], 'axis': 'y', 'angle': b},
              'faces': {'east': {'uv': side, 'texture': '#nest'}, 'west': {'uv': side, 'texture': '#nest'},
                        'up': {'uv': side, 'texture': '#nest', 'rotation': 90},
                        'down': {'uv': side, 'texture': '#nest', 'rotation': 90},
                        'north': dict(endf), 'south': dict(endf)}}
    for k in ('from', 'to'): el[k] = [round(x, 3) for x in el[k]]
    return el


def box(f, t, faces):
    return {'from': list(f), 'to': list(t), 'faces': faces}


def nest_model():
    straw = lambda w, h: {'uv': [0, 4, min(16, w), 4 + min(4, h)], 'texture': '#nest'}
    els = []
    els.append(box([1.5, 0, 1.5], [14.5, 1, 14.5], {
        'up': {'uv': [0, 8, 8, 16], 'texture': '#nest'}, 'down': {'uv': [8, 8, 16, 16], 'texture': '#nest', 'cullface': 'down'},
        'north': straw(13, 1), 'south': straw(13, 1), 'east': straw(13, 1), 'west': straw(13, 1)}))
    # bowl lining (straw walls)
    for f, t in (([1, 0, 1], [15, 2.5, 3]), ([1, 0, 13], [15, 2.5, 15]), ([1, 0, 3], [3, 2.5, 13]), ([13, 0, 3], [15, 2.5, 13])):
        w = max(t[0] - f[0], t[2] - f[2])
        els.append(box(f, t, {k: straw(w, 2.5) for k in ('north', 'south', 'east', 'west', 'up')} |
                              {'down': dict(straw(w, 2), cullface='down')}))
    # crossed twigs: 3 rings of layers around the rim
    for layer, (y, rad, n) in enumerate(((0.4, 6.6, 9), (1.4, 6.9, 9), (2.4, 6.4, 8))):
        off = rng.uniform(0, 360)
        for k in range(n):
            th = math.radians(off + k * 360 / n + rng.uniform(-10, 10))
            cx, cz = 8 + rad * math.cos(th), 8 + rad * math.sin(th)
            psi = math.degrees(th) + 90 + rng.uniform(-25, 25)
            els.append(twig(cx, cz, y + rng.uniform(-0.15, 0.15), psi, rng.uniform(6.5, 9.0)))
    for k in range(6):          # a few twigs poking outward on top
        th = math.radians(k * 60 + rng.uniform(0, 40))
        cx, cz = 8 + 7.2 * math.cos(th), 8 + 7.2 * math.sin(th)
        els.append(twig(cx, cz, 3.0, math.degrees(th) + rng.uniform(-20, 20), rng.uniform(3.5, 5.0), 0.8))
    return {'parent': 'minecraft:block/block', 'ambientocclusion': True,
            'textures': {'nest': 'dinoworld:block/nest', 'particle': 'dinoworld:block/nest'}, 'elements': els}


# ================================================================== eggs
SPECIES = {
    'velociraptor': dict(base=(228, 214, 182), base2=(206, 188, 150), spot=(122, 88, 58), spots=260, big=6, blob=1.2),
    'triceratops': dict(base=(198, 200, 178), base2=(170, 176, 150), spot=(92, 100, 76), spots=90, big=18, blob=2.6),
}


def egg_texture(sp, stage, seed):
    P = SPECIES[sp]; r = np.random.default_rng(seed)
    W, H = 64, 32
    yy, xx = np.mgrid[0:H, 0:W]
    shell = col(None, P['base2'], P['base'], vnoise((H, W), 6, seed) * 0.8 + 0.2)
    for _ in range(P['big']):                                         # large soft blotches
        cx, cy, rr = r.uniform(0, W), r.uniform(0, H), r.uniform(1.5, 3.5) * P['blob']
        m = np.hypot(xx - cx, (yy - cy) * 1.2) < rr * (0.8 + 0.4 * vnoise((H, W), 2, int(cx * 7)))
        shell[m] = shell[m] * 0.45 + np.array(P['spot']) * 0.55
    for _ in range(P['spots']):                                       # fine speckles
        x, y = r.integers(0, W), r.integers(0, H)
        shell[y, x] = shell[y, x] * 0.35 + np.array(P['spot']) * 0.65
    img = Image.fromarray(np.clip(shell + r.normal(0, 3, shell.shape), 0, 255).astype(np.uint8), 'RGB')
    if stage:
        d = ImageDraw.Draw(img)
        rc = np.random.default_rng(seed + 100)
        for _ in range((4, 11)[stage - 1]):
            x, y = rc.uniform(2, W - 2), rc.uniform(2, H - 2)
            pts = [(x, y)]
            for _ in range(int(rc.integers(3, (6, 10)[stage - 1]))):
                x += rc.uniform(-2.5, 2.5); y += rc.uniform(-2.5, 2.5); pts.append((x, y))
            d.line([(px + 0.6, py + 0.6) for px, py in pts], fill=(250, 246, 236), width=1)   # chipped light edge
            d.line(pts, fill=(52, 40, 32), width=1)
        if stage == 2:                                                 # a missing chip shows the dark inside
            for _ in range(3):
                x, y = rc.integers(4, W - 4), rc.integers(4, H - 4)
                d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(40, 30, 26))
    return img


def egg_item(sp, seed):
    P = SPECIES[sp]; r = np.random.default_rng(seed)
    S = 32
    yy, xx = np.mgrid[0:S, 0:S].astype(float)
    cx, cy = 15.5, 17.0
    ry = 12.5 if sp == 'velociraptor' else 13.0
    rx = 8.4 if sp == 'velociraptor' else 10.2
    k = np.where(yy < cy, 0.82, 1.0)                                    # narrower top, fuller bottom
    e = ((xx - cx) / (rx * k)) ** 2 + ((yy - cy) / ry) ** 2
    inside = e < 1
    edge = inside & (e > 0.78)
    shade = np.clip(0.55 + 0.6 * (1 - e) - 0.25 * (xx - cx) / rx - 0.15 * (yy - cy) / ry, 0.4, 1.15)
    c = col(None, P['base2'], P['base'], vnoise((S, S), 4, seed)) * shade[..., None]
    for _ in range(P['big'] // 2):
        bx, by = r.uniform(cx - rx, cx + rx), r.uniform(cy - ry, cy + ry)
        m = np.hypot(xx - bx, yy - by) < r.uniform(0.8, 1.8) * P['blob']
        c[m] = c[m] * 0.4 + np.array(P['spot']) * shade[m][..., None] * 0.6
    for _ in range(P['spots'] // 6):
        x, y = r.integers(0, S), r.integers(0, S)
        c[y, x] = np.array(P['spot']) * shade[y, x]
    hl = np.hypot(xx - (cx - rx * 0.35), yy - (cy - ry * 0.45)) < 2.2
    c[hl] = c[hl] * 0.5 + 255 * 0.5
    c[edge] *= 0.72
    out = np.zeros((S, S, 4), np.uint8)
    out[..., :3] = np.clip(c, 0, 255)
    out[..., 3] = np.where(inside, 255, 0)
    o = np.zeros((S, S), bool)                                          # 1 px dark outline
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        o |= np.roll(np.roll(inside, dy, 0), dx, 1)
    o &= ~inside
    out[o] = (48, 38, 30, 255)
    return Image.fromarray(out, 'RGBA')


# ================================================================== preview renderer (mirrors MC element rotation)
def rot_y(p, origin, ang):
    a = math.radians(ang); c, s = math.cos(a), math.sin(a)
    x, z = p[0] - origin[0], p[2] - origin[2]
    return (origin[0] + c * x + s * z, p[1], origin[2] - s * x + c * z)   # +angle: east -> north (CCW from above)


FACE_CORNERS = {   # corner order: (u0,v0) (u1,v0) (u1,v1) (u0,v1) as MC maps them
    'up': lambda f, t: [(f[0], t[1], f[2]), (t[0], t[1], f[2]), (t[0], t[1], t[2]), (f[0], t[1], t[2])],
    'down': lambda f, t: [(f[0], f[1], t[2]), (t[0], f[1], t[2]), (t[0], f[1], f[2]), (f[0], f[1], f[2])],
    'north': lambda f, t: [(t[0], t[1], f[2]), (f[0], t[1], f[2]), (f[0], f[1], f[2]), (t[0], f[1], f[2])],
    'south': lambda f, t: [(f[0], t[1], t[2]), (t[0], t[1], t[2]), (t[0], f[1], t[2]), (f[0], f[1], t[2])],
    'west': lambda f, t: [(f[0], t[1], f[2]), (f[0], t[1], t[2]), (f[0], f[1], t[2]), (f[0], f[1], f[2])],
    'east': lambda f, t: [(t[0], t[1], t[2]), (t[0], t[1], f[2]), (t[0], f[1], f[2]), (t[0], f[1], t[2])],
}
LIGHT = {'up': 1.0, 'down': 0.5, 'north': 0.8, 'south': 0.8, 'west': 0.6, 'east': 0.6}


class Raster:
    def __init__(self, W, H, yaw, pitch, scale, center):
        self.W, self.H = W, H
        self.img = np.zeros((H, W, 3)); self.img[:] = (196, 214, 232)
        self.z = np.full((H, W), 1e9)
        self.yaw, self.pitch, self.scale, self.center = yaw, pitch, scale, center

    def proj(self, p):
        x, y, z = p[0] - self.center[0], p[1] - self.center[1], p[2] - self.center[2]
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        x, z = cy * x + sy * z, -sy * x + cy * z
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        y, z = cp * y - sp * z, sp * y + cp * z
        return (self.W / 2 + x * self.scale, self.H / 2 - y * self.scale, z)

    def quad(self, pts3, uvs, tex, light):
        """pts3: 4 corners, uvs: 4 (u,v) pixel coords in tex"""
        P = [self.proj(p) for p in pts3]
        for tri in ((0, 1, 2), (0, 2, 3)):
            (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = (P[i] for i in tri)
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-9: continue
            xa, xb = int(max(0, math.floor(min(x0, x1, x2)))), int(min(self.W - 1, math.ceil(max(x0, x1, x2))))
            ya, yb = int(max(0, math.floor(min(y0, y1, y2)))), int(min(self.H - 1, math.ceil(max(y0, y1, y2))))
            if xa > xb or ya > yb: continue
            yy, xx = np.mgrid[ya:yb + 1, xa:xb + 1] + 0.5
            w0 = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / den
            w1 = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / den
            w2 = 1 - w0 - w1
            m = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not m.any(): continue
            zz = w0 * z0 + w1 * z1 + w2 * z2
            uv = [uvs[i] for i in tri]
            u = w0 * uv[0][0] + w1 * uv[1][0] + w2 * uv[2][0]
            v = w0 * uv[0][1] + w1 * uv[1][1] + w2 * uv[2][1]
            ui = np.clip(u.astype(int), 0, tex.shape[1] - 1); vi = np.clip(v.astype(int), 0, tex.shape[0] - 1)
            texel = tex[vi, ui]
            sub = self.z[ya:yb + 1, xa:xb + 1]
            ok = m & (zz < sub) & (texel[..., 3] > 10)
            sub[ok] = zz[ok]
            self.img[ya:yb + 1, xa:xb + 1][ok] = texel[..., :3][ok] * light


def render_preview(model, nest_tex, eggs, egg_texs):
    from PIL import Image as I
    tex = np.array(nest_tex.convert('RGBA')).astype(float)
    tiles = []
    for yaw, pitch in ((0.6, -0.6), (2.3, -1.05)):
        R = Raster(560, 420, yaw, pitch, 28, (8, 2, 8))
        tsz = tex.shape[0] / 16.0
        for el in model['elements']:
            f, t = el['from'], el['to']
            rot = el.get('rotation')
            for name, fc in el['faces'].items():
                pts = FACE_CORNERS[name](f, t)
                if rot: pts = [rot_y(p, rot['origin'], rot['angle']) for p in pts]
                u0, v0, u1, v1 = fc['uv']
                uv = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                r = fc.get('rotation', 0) // 90
                uv = uv[-r:] + uv[:-r] if r else uv
                uv = [(a * tsz, b * tsz) for a, b in uv]
                R.quad(pts, uv, tex, LIGHT[name])
        # eggs: same boxes/UV layout as NestRenderer.createEggLayer, scale & lean like the renderer
        boxes = [((-3, -10, -3), (6, 10, 6), (0, 0)), ((-4, -7, -2), (8, 6, 4), (24, 0)),
                 ((-2, -7, -4), (4, 6, 8), (0, 16)), ((-2, -11, -2), (4, 1, 4), (40, 16)),
                 ((-2, -0.6, -2), (4, 0.6, 4), (40, 22)), ((-1, -11.6, -1), (2, 0.6, 2), (40, 28))]
        for (sx, sz, sp, stage, yawd) in eggs:
            et = np.array(egg_texs[(sp, stage)].convert('RGBA')).astype(float)
            s = SPECIES_SCALE[sp]
            lean = math.radians(38)
            yawd = math.degrees(math.atan2(8 - sz, -(8 - sx))) + (yawd % 30) - 15
            def tf(p):
                x, y, z = p[0] * s, -p[1] * s, -p[2] * s                     # scale(s,-s,-s)
                x, y = x * math.cos(lean) - y * math.sin(lean), x * math.sin(lean) + y * math.cos(lean)
                a = math.radians(yawd)
                x, z = x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)
                return (sx + x, 1.8 + y, sz + z)
            for o, d, (tu, tv) in boxes:
                f = o; t = (o[0] + d[0], o[1] + d[1], o[2] + d[2])
                w, h, dd = d
                # MC cube UV: top/bottom at (tu+dd, tv); sides at row tv+dd
                faces = {'down': (tu + dd, tv, tu + dd + w, tv + dd), 'up': (tu + dd + w, tv, tu + dd + 2 * w, tv + dd),
                         'north': (tu + dd, tv + dd, tu + dd + w, tv + dd + h), 'south': (tu + 2 * dd + w, tv + dd, tu + 2 * dd + 2 * w, tv + dd + h),
                         'west': (tu, tv + dd, tu + dd, tv + dd + h), 'east': (tu + dd + w, tv + dd, tu + 2 * dd + w, tv + dd + h)}
                for name, (u0, v0, u1, v1) in faces.items():
                    pts = [tf(p) for p in FACE_CORNERS[name](f, t)]
                    R.quad(pts, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], et, LIGHT.get(name, 0.8))
        tiles.append(I.fromarray(np.clip(R.img, 0, 255).astype(np.uint8)))
    sheet = I.new('RGB', (560 * len(tiles), 420))
    for k, t in enumerate(tiles): sheet.paste(t, (560 * k, 0))
    return sheet


SPECIES_SCALE = {'velociraptor': 0.42, 'triceratops': 0.52}
SLOT_POS = [(4.7, 4.9), (11.3, 4.6), (4.5, 11.3), (11.2, 11.4)]


def main():
    os.makedirs(os.path.join(RES, 'textures/block'), exist_ok=True)
    os.makedirs(os.path.join(RES, 'textures/entity/egg'), exist_ok=True)
    os.makedirs(os.path.join(RES, 'textures/item'), exist_ok=True)
    nt = nest_texture(); nt.save(os.path.join(RES, 'textures/block/nest.png'))
    model = nest_model()
    json.dump(model, open(os.path.join(RES, 'models/block/nest.json'), 'w'), indent=1)
    json.dump({'variants': {'': {'model': 'dinoworld:block/nest'}}}, open(os.path.join(RES, 'blockstates/nest.json'), 'w'), indent=2)
    json.dump({'parent': 'dinoworld:block/nest'}, open(os.path.join(RES, 'models/item/nest.json'), 'w'), indent=2)
    egg_texs = {}
    for k, sp in enumerate(SPECIES):
        for st in range(3):
            im = egg_texture(sp, st, 500 + k * 10)      # same base seed -> cracks appear on the same shell
            im.save(os.path.join(RES, 'textures/entity/egg/%s_%d.png' % (sp, st))); egg_texs[(sp, st)] = im
        egg_item(sp, 900 + k).save(os.path.join(RES, 'textures/item/%s_egg.png' % sp))
        json.dump({'parent': 'minecraft:item/generated', 'textures': {'layer0': 'dinoworld:item/%s_egg' % sp}},
                  open(os.path.join(RES, 'models/item/%s_egg.json' % sp), 'w'), indent=2)
    print('elements', len(model['elements']))
    if '--preview' in sys.argv:
        eggs = [(4.7, 4.9, 'velociraptor', 0, 30), (11.3, 4.6, 'velociraptor', 1, 140),
                (4.5, 11.3, 'triceratops', 0, 250), (11.2, 11.4, 'triceratops', 2, 80)]
        sheet = render_preview(model, nt, eggs, egg_texs)
        icons = Image.new('RGBA', (160, 80), (196, 214, 232, 255))
        for k, sp in enumerate(SPECIES):
            ic = Image.open(os.path.join(RES, 'textures/item/%s_egg.png' % sp)).resize((64, 64), Image.NEAREST)
            icons.paste(ic, (8 + k * 76, 8), ic)
        sheet.paste(icons.convert('RGB'), (0, 0))
        os.makedirs(os.path.join(ROOT, 'out'), exist_ok=True)
        sheet.save(os.path.join(ROOT, 'out', 'nest_preview.png'))
        print('preview saved')


if __name__ == '__main__':
    main()
