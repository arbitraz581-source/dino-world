#!/usr/bin/env python3
"""Velociraptor voice synthesizer v3 (physical vocal tract) -> mono OGG files for the mod.

How a sound is made:
  1. Source: glottal/syringeal pulses (Rosenberg-type) driven by effort, with jitter & shimmer and
     nonlinear regimes that real animal screams show: modal, period doubling (subharmonics),
     deterministic chaos and vocal fry. Optional second, independent source = biphonation (squeal).
     Turbulent breath noise rides on every glottal cycle.
  2. Filter: a Kelly-Lochbaum tube (~30 cm, raptor-sized) turned into an all-pole lattice filter.
     Its area function morphs over time: jaw opening, tongue constriction, throat pouch, lips.
     Long tract = dense, low formants = the ear hears a big animal. Nasal murmur when the jaw is shut.
  3. Life: micro-prosody (onset scoop, tremor, drift), inhalations before calls, wet mouth clicks,
     exhalations after, distant pack replies.
  4. Space: ground reflection, early reflections from trees/rocks and a tail whose highs die first.
Recipe after the classic movie raptor (tortoise barks, goose honks, dolphin screams, walrus roars,
horse breathing).        Usage: python3 tools/raptor_sounds.py [--spectrograms]   (numpy, scipy, ffmpeg)"""
import os, subprocess, sys, tempfile
import numpy as np
import scipy.signal as sg
from scipy.io import wavfile

SR = 44100
C_SOUND = 350.0
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(ROOT), 'src/main/resources/assets/dinoworld/sounds/velociraptor')
rng = np.random.default_rng(2026)


# ================================================================== utilities
def N(sec): return int(round(sec * SR))


def curve(points, n):
    """[(t 0..1, value)] -> smooth array (cosine interpolation)"""
    t = np.linspace(0, 1, n)
    xs = np.array([p[0] for p in points], float); ys = np.array([p[1] for p in points], float)
    i = np.clip(np.searchsorted(xs, t, side='right') - 1, 0, len(xs) - 2)
    f = np.clip((t - xs[i]) / np.maximum(xs[i + 1] - xs[i], 1e-9), 0, 1)
    f = 0.5 - 0.5 * np.cos(np.pi * f)
    return ys[i] * (1 - f) + ys[i + 1] * f


def C(v, n):
    if isinstance(v, np.ndarray): return v
    if isinstance(v, (int, float)): return np.full(n, float(v))
    return curve(v, n)


def wander(n, rate):
    k = max(3, int(n / SR * rate) + 3)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.standard_normal(k))


def bp(x, lo, hi, order=2):
    return sg.sosfilt(sg.butter(order, [max(20.0, lo), min(SR * 0.47, hi)], btype='band', fs=SR, output='sos'), x)


def hp(x, f, order=2): return sg.sosfilt(sg.butter(order, f, btype='high', fs=SR, output='sos'), x)


def lp(x, f, order=2): return sg.sosfilt(sg.butter(order, min(f, SR * 0.47), btype='low', fs=SR, output='sos'), x)


def norm(x):
    m = np.max(np.abs(x)); return x / m if m > 0 else x


def place(buf, sig, t0, gain=1.0):
    i = N(t0)
    if i < 0 or i >= len(buf): return
    m = min(len(sig), len(buf) - i)
    buf[i:i + m] += gain * sig[:m]


def resonator(x, freq, bw):
    r = np.exp(-np.pi * bw / SR); B = 2 * r * np.cos(2 * np.pi * freq / SR); Cc = -r * r
    return sg.lfilter([1 - B - Cc], [1, -B, -Cc], x)


# ================================================================== prosody & regimes
def pitch(n, pts, scoop=0.07, scoop_t=0.04, tremor=(8.5, 0.006), drift=0.015, fall=0.0):
    """organic f0 contour: target curve + onset scoop + physiological tremor + slow drift + end fall"""
    f = C(pts, n).copy()
    t = np.arange(n) / SR
    f *= 1 - scoop * np.exp(-t / scoop_t)
    f *= 1 + tremor[1] * np.sin(2 * np.pi * tremor[0] * t + 3 * wander(n, 2))
    f *= np.exp(drift * wander(n, 4))
    if fall: f *= 1 - fall * curve([(0, 0), (0.8, 0), (1, 1)], n)
    return f


MODAL, SUB, CHAOS, FRY = 0, 1, 2, 3


def regimes(n, segs=None, p_sub=0.0, p_chaos=0.0, base=MODAL):
    """segs: [(t0, t1, regime)] in 0..1 ; plus random short nonlinear episodes"""
    r = np.full(n, base, np.int8)
    if segs:
        for a, b, g in segs: r[int(a * n):int(b * n)] = g
    t = 0
    while t < n:
        L = N(rng.uniform(0.03, 0.11))
        u = rng.random()
        if u < p_chaos: r[t:t + L] = CHAOS
        elif u < p_chaos + p_sub: r[t:t + L] = SUB
        t += L + N(rng.uniform(0.04, 0.15))
    return r


# ================================================================== sources
def glottis(f0, effort, reg, breath=0.12):
    """pulse source following f0/effort/regime arrays. returns (radiated source, flow)"""
    n = len(f0)
    flow = np.zeros(n + 6000)
    t, k = 0.0, 0
    while t < n:
        i = int(t)
        e = effort[i]; g = reg[i]
        T = SR / max(12.0, f0[i])
        A = 0.25 + 0.75 * e
        jit, shim = 0.007, 0.035
        if g == SUB:
            if k % 2: A *= 0.5; T *= 1.08
            jit, shim = 0.012, 0.06
        elif g == CHAOS:
            jit, shim = 0.2, 0.4
        elif g == FRY:
            T *= rng.uniform(2.5, 6.0); jit, shim = 0.15, 0.3; A *= 1.3
        T *= 1 + jit * rng.standard_normal()
        A *= max(0.05, 1 + shim * rng.standard_normal())
        L = max(4, int(T))
        oq = (0.72 - 0.34 * e) if g != FRY else 0.25
        op = max(3, int(L * oq)); rise = max(2, int(op * (0.6 + 0.2 * e))); fall = max(1, op - rise)
        p = 1.0 + 2.5 * e                                           # sharper closure with effort -> brighter
        seg = np.concatenate([0.5 * (1 - np.cos(np.pi * np.arange(rise) / rise)),
                              np.cos(0.5 * np.pi * np.arange(fall) / fall) ** p])
        flow[i:i + len(seg)] += A * seg
        t += max(2.0, T); k += 1
    flow = flow[:n]
    src = np.diff(flow, prepend=0.0)                                 # + lip radiation (derivative)
    fn = flow / (np.max(flow) + 1e-9)
    asp = bp(rng.standard_normal(n), 400, 9000) * (0.2 + fn) * breath * (1.3 - effort)
    s = src / (np.max(np.abs(src)) + 1e-9)
    return s + asp * 0.6, fn


# ================================================================== vocal tract (Kelly-Lochbaum lattice)
def stepup(k):
    a = np.array([1.0])
    for ki in k:
        a = np.concatenate([a, [0.0]]); a = a + ki * a[::-1]
    return a


class Tract:
    def __init__(self, length=0.30, lip_k=0.88, loss=0.9965):
        self.M = int(round(2 * length * SR / C_SOUND))
        self.x = np.linspace(0, 1, self.M)
        self.lip_k, self.loss = lip_k, loss
        self._cache = {}

    def areas(self, jaw, tongue_pos, tongue, pouch, lips):
        x = self.x
        A = np.where(x < 0.1, 0.9, 2.4)                              # larynx -> pharynx
        A = A + pouch * 5.0 * np.exp(-((x - 0.3) / 0.09) ** 2)       # throat pouch / air sac
        mouth = np.clip((x - 0.42) / 0.5, 0, 1)
        A = A * (1 - mouth) + mouth * (1.2 + 7.5 * jaw)              # long snout opens with the jaw
        A = A * (1 - tongue * np.exp(-((x - tongue_pos) / 0.07) ** 2))
        A[-max(2, self.M // 16):] *= 1 - 0.75 * lips                 # lips / snout tip
        return np.maximum(A, 0.12)

    def coeffs(self, *art):
        A = self.areas(*art)
        k = (A[1:] - A[:-1]) / (A[1:] + A[:-1])
        a = stepup(list(k) + [self.lip_k])
        return a * self.loss ** np.arange(len(a))

    def sos(self, *art):
        """tube resonances -> second-order sections with realistic, frequency-dependent losses
        (a lossless tube rings like a metal pipe; real tracts damp high formants by wall & radiation loss)"""
        key = tuple(round(float(v), 3) for v in art)
        if key in self._cache: return self._cache[key]
        r = np.roots(self.coeffs(*art))
        r = r[np.imag(r) > 1e-9]
        fr = np.angle(r) * SR / (2 * np.pi)
        bw0 = -np.log(np.abs(r)) * SR / np.pi
        bw = np.maximum(bw0, 55 + 0.022 * fr + 8e-6 * fr ** 2)      # ~75 Hz @500, ~150 @2k, ~350 @5k
        rad = np.exp(-np.pi * bw / SR)
        rows = []
        for F, R_ in zip(fr, rad):
            B = 2 * R_ * np.cos(2 * np.pi * F / SR); Cc = -R_ * R_
            rows.append([1 - B - Cc, 0, 0, 1, -B, -Cc])
        out = np.array(rows) if rows else np.array([[1, 0, 0, 1, 0, 0]], float)
        if len(self._cache) > 4000: self._cache.clear()
        self._cache[key] = out
        return out

    def filter(self, x, jaw=0.5, tongue_pos=0.7, tongue=0.0, pouch=0.3, lips=0.0, nasal=True, hop=256):
        n = len(x)
        P = [C(v, n) for v in (jaw, tongue_pos, tongue, pouch, lips)]
        # living tissue never holds still: tiny articulation wander keeps formants from sounding frozen
        P[0] = np.clip(P[0] * (1 + 0.06 * wander(n, 3)), 0.0, 1.2)
        P[3] = np.clip(P[3] * (1 + 0.08 * wander(n, 2)), 0.0, 1.5)
        win = sg.get_window('hann', 2 * hop, fftbins=True)
        out = np.zeros(n); warm = 2000
        for start in range(-hop, n, hop):
            c = min(n - 1, max(0, start + hop))
            sos = self.sos(*(p[c] for p in P))
            s0, s1 = max(0, start), min(n, start + 2 * hop)
            if s1 <= s0: continue
            ws = max(0, s0 - warm)
            y = sg.sosfilt(sos, x[ws:s1])[s0 - ws:]
            out[s0:s1] += y * win[s0 - start:s1 - start]
        if nasal:                                                    # nasal murmur when the jaw is shut
            shut = np.clip(1 - P[0] / 0.08, 0, 1)
            if shut.any():
                nz = resonator(x, 270, 90) + 0.5 * resonator(x, 1050, 220) + 0.2 * resonator(x, 2300, 350)
                out = out / (np.max(np.abs(out)) + 1e-9) + 0.35 * shut * nz / (np.max(np.abs(nz)) + 1e-9)
        return out


RAPTOR = Tract(0.30)          # adult
SNOUT = Tract(0.24)           # shorter, for squeal / hiss focus


def voice(dur, f0, amp, effort=0.7, reg=None, breath=0.12, tract=RAPTOR, art=None, bi=None, drive=1.0):
    """bi = (ratio_curve, gain_curve): second independent source (biphonation)"""
    n = N(dur)
    f = f0 if isinstance(f0, np.ndarray) else pitch(n, f0)
    e = C(effort, n); r = reg if reg is not None else np.zeros(n, np.int8)
    s, fl = glottis(f, e, r, breath)
    if bi:
        f2 = f * C(bi[0], n) * np.exp(0.02 * wander(n, 6))
        s2, _ = glottis(f2, np.clip(e, 0, 1), regimes(n, p_chaos=0.15), 0.05)
        s = s + C(bi[1], n) * s2
    y = tract.filter(s, **(art or {}))
    y = norm(y) * C(amp, n)
    if drive > 1: y = np.tanh(drive * y) / np.tanh(drive)
    return y


def noise_through(dur, amp, art, tract=RAPTOR, band=(150, 9000), flutter=0.0, frate=30):
    """breath / hiss / snort: turbulent noise through the moving tract"""
    n = N(dur)
    x = bp(rng.standard_normal(n), *band)
    if flutter: x *= 1 + flutter * np.sin(2 * np.pi * frate * np.arange(n) / SR + 4 * wander(n, 5))
    y = tract.filter(x, **art)
    return norm(y) * C(amp, n)


# ================================================================== mouth & body noises
def click(freq, decay=0.003, bw=1200, amp=1.0):
    n = N(decay * 10)
    x = np.zeros(n); x[0] = 1; x[1] = -0.6
    x += rng.standard_normal(n) * np.exp(-np.arange(n) / (SR * decay * 0.4)) * 0.4
    return amp * norm(resonator(x, freq, bw) * np.exp(-np.arange(n) / (SR * decay)))


def smack(amp=0.5):
    """wet mouth/tongue click (saliva) at the start of a call"""
    n = N(0.03)
    x = rng.standard_normal(n) * np.exp(-np.arange(n) / (SR * 0.004))
    y = resonator(x, rng.uniform(1400, 2200), 500) + 0.5 * resonator(x, rng.uniform(3000, 4200), 900)
    return amp * norm(y)


def bone(amp=1.0, f=1200):
    """jaw / teeth impact: a few inharmonic modes"""
    n = N(0.06); t = np.arange(n) / SR
    y = sum(a * np.sin(2 * np.pi * f * m * t + rng.uniform(0, 6)) * np.exp(-t / d)
            for m, a, d in ((1.0, 1.0, 0.012), (2.37, 0.6, 0.007), (4.1, 0.4, 0.004), (6.3, 0.25, 0.0025)))
    y += 0.3 * rng.standard_normal(n) * np.exp(-t / 0.002)
    return amp * norm(y)


def thud(freq=85, decay=0.016, amp=1.0):
    n = N(decay * 7); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * np.cumsum(freq * (1 + 1.2 * np.exp(-t / 0.006))) / SR) * np.exp(-t / decay)
    y += 0.6 * lp(rng.standard_normal(n), 400) * np.exp(-t / (decay * 0.5))
    return amp * norm(y)


def inhale(dur=0.28, amp=0.25, tract=RAPTOR):
    return noise_through(dur, [(0, 0), (0.75, amp), (1, 0)], dict(jaw=0.25, tongue=0.3, pouch=0.4),
                         tract=tract, band=(300, 7000))


def exhale(dur=0.45, amp=0.22, tract=RAPTOR, flutter=0.0):
    return noise_through(dur, [(0, 0), (0.12, amp), (1, 0)], dict(jaw=0.12, pouch=0.4), tract=tract,
                         band=(150, 5000), flutter=flutter, frate=26)


# ================================================================== space
def outdoors(x, wet=0.16, tail=0.55, ground=True):
    out = np.concatenate([x, np.zeros(N(tail) + N(0.1))])
    dry = out.copy()
    if ground:                                                         # ground bounce: short comb
        d = N(0.0028); out[d:] += -0.32 * lp(dry, 3500)[:-d]
    for dt, g in ((0.031, 0.10), (0.047, 0.07), (0.066, 0.06), (0.089, 0.045)):   # trees / rocks
        d = N(dt); out[d:] += g * lp(dry, 4000)[:-d]
    n = N(tail); t = np.arange(n) / SR
    ir = (lp(rng.standard_normal(n), 900) * np.exp(-t / (tail / 4.0)) +
          bp(rng.standard_normal(n), 900, 3500) * np.exp(-t / (tail / 6.0)) * 0.7 +
          hp(rng.standard_normal(n), 3500) * np.exp(-t / (tail / 12.0)) * 0.4)
    ir[:N(0.02)] *= np.linspace(0, 1, N(0.02))
    ir /= np.sqrt(np.sum(ir ** 2))
    rev = sg.fftconvolve(dry, ir)[:len(out)]
    return out + wet * rev * np.max(np.abs(dry)) / (np.max(np.abs(rev)) + 1e-9) * 2.2


def master(x, peak=0.89, room=True, wet=0.16, tail=0.55, hp_f=50, limit=1.2):
    x = hp(x - np.mean(x), hp_f)
    if room: x = outdoors(x, wet, tail)
    x = norm(x)
    x = np.tanh(limit * x) / np.tanh(limit)
    nf = N(0.003); x[:nf] *= np.linspace(0, 1, nf)
    idx = np.where(np.abs(x) > 0.002)[0]
    if len(idx): x = x[:min(len(x), idx[-1] + N(0.03))]
    tl = N(0.03); x[-tl:] *= np.linspace(1, 0, tl) ** 2
    return norm(x) * peak


# ================================================================== vocal gestures
def honk(dur, f_lo, f_hi, effort=0.75, rough=0.3, jaw=((0, 0.1), (0.2, 0.85), (1, 0.35)), q=False):
    """goose-like nasal honk; rough onset (subharmonics) like real goose / raptor chatter"""
    n = N(dur)
    if q: shape = [(0, f_lo), (0.55, f_lo * 1.05), (0.85, f_hi), (1, f_hi * 0.96)]   # question: rises at the end
    else: shape = [(0, f_lo), (0.22, f_hi), (1, f_lo * 1.02)]
    f = pitch(n, shape, scoop=0.1, scoop_t=0.03, tremor=(9, 0.008))
    reg = regimes(n, [(0, rough * 0.6, SUB)], p_sub=0.15, p_chaos=0.05)
    y = voice(dur, f, [(0, 0), (0.05, 1), (0.6, 0.85), (1, 0)], effort=[(0, 0.6), (0.2, effort), (1, effort * 0.6)],
              reg=reg, breath=0.14, art=dict(jaw=list(jaw), tongue_pos=0.62, tongue=0.45, pouch=0.75, lips=0.15))
    return y


def grunt(dur, pitch_hz=125, rate=1.0):
    """tortoise-like hollow groan: open throat, rough voice, breathy (no low flappy fry)"""
    n = N(dur)
    f = pitch(n, [(0, pitch_hz * 0.9), (0.35, pitch_hz * 1.12), (1, pitch_hz * 0.9)], scoop=0.06)
    reg = regimes(n, base=SUB, p_chaos=0.35)
    return voice(dur, f, [(0, 0), (0.1, 1), (0.7, 0.8), (1, 0)], effort=0.7, reg=reg, breath=0.4,
                 art=dict(jaw=[(0, 0.25), (0.4, 0.55), (1, 0.3)], tongue=0.15, pouch=0.7, lips=0.0))


def purr(dur, rate=24, amp=((0, 0), (0.2, 1), (0.8, 0.9), (1, 0))):
    """big-cat style purr: airflow chopped by the larynx ~20-27 times a second (breathy, not voiced flaps)"""
    n = N(dur)
    ph = 2 * np.pi * np.cumsum(rate * (1 + 0.04 * wander(n, 3))) / SR
    gate = (0.5 + 0.5 * np.sin(ph)) ** 2.5
    x = bp(rng.standard_normal(n), 120, 4500) * (0.15 + gate)
    y = RAPTOR.filter(x, jaw=0.32, tongue=0.2, tongue_pos=0.6, pouch=0.5, lips=0.0, nasal=False)
    y = norm(y + 0.25 * lp(gate - gate.mean(), 300))
    return y * C(list(amp), n)


def scream(dur, f_main, env, f_roar=None, effort=1.0, chaos=0.35, squeal=0.45, jaw=0.95):
    """big scream: pressed voice with chaos + biphonic squeal (dolphin) + low roar layer (walrus)"""
    n = N(dur)
    f = pitch(n, f_main, scoop=0.12, scoop_t=0.05, tremor=(10, 0.012), drift=0.03)
    reg = regimes(n, [(0.0, 0.08, CHAOS)], p_sub=0.25, p_chaos=chaos)
    gate = np.clip(0.45 + 0.7 * wander(n, 8), 0, 1) ** 1.4 * squeal
    main = voice(dur, f, env, effort=effort, reg=reg, breath=0.18,
                 art=dict(jaw=[(0, 0.4), (0.12, jaw), (0.85, jaw * 0.9), (1, 0.4)], tongue_pos=0.55, tongue=0.15,
                          pouch=0.35, lips=0.0),
                 bi=([(0, 2.9), (0.5, 3.3), (1, 2.7)], gate), drive=1.3)
    if f_roar is None: return main
    fr = pitch(n, f_roar, scoop=0.1, tremor=(7, 0.02), drift=0.05)
    roar = voice(dur, fr, env, effort=effort, reg=regimes(n, base=SUB, p_chaos=0.5), breath=0.35,
                 art=dict(jaw=[(0, 0.4), (0.12, jaw), (1, 0.5)], tongue=0.1, pouch=0.9), drive=1.6)
    return norm(main + 0.55 * roar)


THROAT_ART = dict(jaw=0.12, tongue=0.25, tongue_pos=0.5, pouch=1.0, lips=0.4)


# ================================================================== sound events
def ambient(v):
    if v == 0:      # "ha-HONK": inquisitive chatter
        b = np.zeros(N(1.0))
        place(b, smack(0.25), 0.0)
        place(b, honk(0.19, 330, 430, rough=0.5), 0.01)
        place(b, honk(0.3, 360, 520), 0.29)
        place(b, exhale(0.3, 0.12), 0.6)
        return master(b)
    if v == 1:      # tortoise grunts talking, then a honk
        b = np.zeros(N(1.25)); t = 0.0
        for i in range(4):
            d = rng.uniform(0.08, 0.12)
            place(b, grunt(d, 90 + 6 * i), t, 0.7); t += d + rng.uniform(0.04, 0.08)
        place(b, smack(0.2), t + 0.04)
        place(b, honk(0.25, 380, 560, rough=0.45), t + 0.05)
        return master(b)
    if v == 2:      # tongue clicks over a low throat purr
        b = np.zeros(N(1.05))
        t, rate = 0.03, 13.0
        while t < 0.8:
            place(b, click(rng.uniform(1600, 2200), 0.0035, 600, rng.uniform(0.45, 0.8)), t)
            place(b, click(rng.uniform(3000, 3800), 0.002, 900, 0.3), t + 0.002)
            t += 1 / rate; rate = min(28, rate * 1.07)
        place(b, purr(0.95, 23), 0.0, 0.35)
        return master(b)
    if v == 3:      # horse-like snort, then a sharp bark
        b = np.zeros(N(1.05))
        place(b, noise_through(0.34, [(0, 0), (0.04, 1), (0.3, 0.55), (1, 0)], dict(jaw=0.12, pouch=0.3, lips=0.2),
                               tract=SNOUT, band=(600, 8000), flutter=0.3, frate=55), 0.0, 0.75)   # sharp nasal snort
        place(b, smack(0.2), 0.5)
        place(b, honk(0.17, 440, 600, effort=0.9, rough=0.7), 0.51)
        return master(b)
    if v == 4:      # soft rising "coo?"
        b = np.zeros(N(0.95))
        place(b, honk(0.5, 290, 420, effort=0.5, rough=0.2, jaw=((0, 0.05), (0.7, 0.8), (1, 0.5)), q=True), 0.0)
        place(b, exhale(0.3, 0.1), 0.55)
        return master(b)


def call(v):
    def one(d, k=1.0):
        env = [(0, 0), (0.05, 1), (0.6, 0.85), (0.85, 0.55), (1, 0)]
        return scream(d, [(0, 640 * k), (0.15, 900 * k), (0.5, 960 * k), (0.85, 760 * k), (1, 560 * k)], env,
                      f_roar=[(0, 230 * k), (0.15, 300 * k), (1, 210 * k)], chaos=0.3, squeal=0.5)
    if v == 0:      # inhale -> long pack scream -> distant answer
        b = np.zeros(N(3.1))
        place(b, inhale(0.3, 0.3), 0.0)
        place(b, smack(0.3), 0.28)
        place(b, one(1.3), 0.3)
        reply = lp(one(1.0, 1.12), 2200)                               # another raptor, far away
        place(b, outdoors(reply, 0.5, 0.9, ground=False), 1.85, 0.22)
        return master(b, wet=0.22, tail=0.9)
    if v == 1:      # three rising bark-screams
        b = np.zeros(N(1.7))
        place(b, inhale(0.2, 0.25), 0.0)
        for i in range(3):
            k = 1 + 0.12 * i
            env = [(0, 0), (0.07, 1), (0.6, 0.7), (1, 0)]
            y = scream(0.3, [(0, 600 * k), (0.25, 860 * k), (1, 620 * k)], env,
                       f_roar=[(0, 240 * k), (1, 220 * k)], chaos=0.4, squeal=0.4)
            place(b, y, 0.2 + i * 0.37, 0.8 + 0.1 * i)
        return master(b, wet=0.2, tail=0.8)
    # trilled ululating call (tongue trill on the scream)
    d = 1.25; n = N(d)
    trill = 0.55 + 0.45 * np.sin(2 * np.pi * 12.5 * np.arange(n) / SR + 2 * wander(n, 2)) * curve([(0, 0.1), (0.35, 1), (1, 1)], n)
    env = curve([(0, 0), (0.06, 1), (0.8, 0.8), (1, 0)], n) * trill
    b = np.zeros(N(1.9))
    place(b, inhale(0.25, 0.25), 0.0)
    place(b, scream(d, [(0, 700), (0.3, 920), (1, 680)], env, f_roar=[(0, 250), (1, 230)], chaos=0.25, squeal=0.6), 0.25)
    return master(b, wet=0.22, tail=0.9)


def growl(v):
    d = [1.2, 1.55, 0.95][v]; n = N(d)
    env = curve([(0, 0), (0.12, 1), (0.75, 0.9), (1, 0)], n)
    env *= 1 + 0.3 * np.sin(2 * np.pi * [3.6, 3.0, 4.5][v] * np.arange(n) / SR)       # breath pulsation
    f = pitch(n, [(0, 88), (0.5, 104), (1, 84)], tremor=(6, 0.03), drift=0.06)
    reg = regimes(n, base=MODAL, p_sub=0.3, p_chaos=0.45)                            # rough snarl, no fry flaps
    y = voice(d, f, env, effort=0.8, reg=reg, breath=0.45,
              art=dict(jaw=[(0, 0.3), (0.5, 0.5), (1, 0.35)], tongue=0.2, tongue_pos=0.55, pouch=0.6, lips=0.0),
              drive=1.4)
    hiss_ = noise_through(d, env * 0.25, dict(jaw=0.25, tongue=0.85, tongue_pos=0.85), tract=SNOUT, band=(1500, 9000))
    b = np.zeros(N(d + 0.3)); place(b, y + 0.35 * hiss_, 0.0)
    if v == 1:
        t = 0.6
        while t < 1.0: place(b, click(rng.uniform(1500, 2000), 0.004, 600, 0.45), t); t += 1 / 23
    return master(hp(b, 95, 3), wet=0.1, tail=0.4)                                   # no sub-bass flapping


def hurt(v):
    d = [0.34, 0.27, 0.42][v]; k = [1.0, 1.14, 0.9][v]
    env = [(0, 0), (0.025, 1), (0.4, 0.75), (1, 0)]
    y = scream(d, [(0, 900 * k), (0.12, 1150 * k), (1, 700 * k)], env, f_roar=[(0, 300 * k), (1, 240 * k)],
               chaos=0.5, squeal=0.55)
    b = np.zeros(N(d + 0.4)); place(b, y, 0.0); place(b, exhale(0.25, 0.15), d * 0.85)
    return master(b, wet=0.12, tail=0.45)


def death(v):
    d = [1.55, 1.25][v]; n = N(d)
    env = [(0, 0), (0.04, 1), (0.45, 0.75), (0.7, 0.45), (1, 0)]
    y = scream(d, [(0, 950), (0.1, 1050), (0.5, 640), (0.85, 380), (1, 300)], env,
               f_roar=[(0, 300), (0.5, 210), (1, 130)], effort=[(0, 1.0), (0.6, 0.8), (1, 0.4)], chaos=0.55, squeal=0.4)
    g = voice(0.75, pitch(N(0.75), [(0, 110), (1, 70)]), [(0, 0), (0.2, 0.8), (1, 0)], effort=0.4,
              reg=regimes(N(0.75), base=CHAOS), breath=0.7, art=dict(jaw=[(0, 0.45), (1, 0.3)], tongue=0.5, pouch=0.5))
    b = np.zeros(N(d + 1.6))
    place(b, y, 0.0); place(b, g, d * 0.75, 0.6)
    place(b, exhale(0.8, 0.3, flutter=0.5), d * 0.75 + 0.65)
    if v == 1: place(b, thud(65, 0.05, 0.7), d * 0.78)
    return master(b, wet=0.18, tail=0.7)


def attack(v):
    b = np.zeros(N(0.7))
    place(b, noise_through(0.08, [(0, 0), (0.6, 1), (1, 0.4)], dict(jaw=0.15, tongue=0.85, tongue_pos=0.9),
                           tract=SNOUT, band=(1500, 9000)), 0.0, 0.35)       # hiss through the teeth
    n = N(0.3)
    sn = voice(0.3, pitch(n, [(0, 170), (0.25, 260), (1, 190)], tremor=(14, 0.04)), [(0, 0), (0.1, 1), (1, 0)],
               effort=0.9, reg=regimes(n, base=SUB, p_chaos=0.6), breath=0.4,
               art=dict(jaw=[(0, 0.3), (0.3, 0.75), (1, 0.6)], tongue=0.1, pouch=0.6), drive=1.6)
    place(b, sn, 0.05, 0.85)
    t = [0.2, 0.18, 0.23][v]
    place(b, bone(1.2, rng.uniform(1000, 1300)), t)                                   # jaws slam shut
    place(b, click(4200, 0.0018, 1500, 0.6), t + 0.001)                               # teeth
    place(b, thud(120, 0.012, 0.5), t)
    if v == 2:
        place(b, bone(0.9, rng.uniform(1000, 1300)), t + 0.13); place(b, click(4000, 0.0016, 1500, 0.5), t + 0.131)
    return master(b, wet=0.08, tail=0.35)


def sleep(v):
    d = 2.9
    b = np.zeros(N(d))
    place(b, noise_through(0.95, [(0, 0), (0.7, 0.45), (1, 0)], dict(jaw=0.03, pouch=0.6, lips=0.5),
                           band=(250, 6000)), 0.03)                                   # nasal inhale
    place(b, noise_through(1.3, [(0, 0), (0.12, 0.6), (1, 0)], dict(jaw=0.06, pouch=0.6, lips=0.4),
                           band=(300, 5000), flutter=0.15, frate=[21, 25][v]), 1.05, 0.9)
    n = N(1.2)
    place(b, purr(1.2, [21, 24][v], ((0, 0), (0.2, 1), (1, 0))), 1.1, 0.3)
    return master(lp(b, 3500), peak=0.55, wet=0.06, tail=0.3)


def eat(v):
    d = [0.65, 0.8, 0.55][v]
    b = np.zeros(N(d + 0.4)); t = 0.0
    while t < d:
        place(b, bone(rng.uniform(0.4, 0.8), rng.uniform(900, 1800)), t)             # bone crunch
        place(b, click(rng.uniform(2500, 4500), 0.0015, 2500, rng.uniform(0.3, 0.6)), t + 0.002)
        if rng.random() < 0.6:                                                        # wet tearing
            place(b, noise_through(rng.uniform(0.05, 0.11), [(0, 0), (0.2, 1), (1, 0)],
                                   dict(jaw=rng.uniform(0.2, 0.5), tongue=0.4), band=(300, 6000),
                                   flutter=0.9, frate=rng.uniform(45, 75)), t + 0.012, 0.6)
        t += rng.uniform(0.06, 0.13)
    n = N(0.2)
    gulp = voice(0.2, pitch(n, [(0, 210), (1, 130)]), [(0, 0), (0.3, 1), (1, 0)], effort=0.4,
                 art=dict(jaw=0.18, pouch=0.6, lips=0.2))
    place(b, gulp, d * 0.85, 0.45)
    return master(b, peak=0.75, wet=0.05, tail=0.25)


def step(v):
    b = np.zeros(N(0.25))
    place(b, thud([80, 92, 74, 86][v], 0.016, 0.9), 0.0)
    place(b, click([3600, 4100, 3300, 3900][v], 0.0018, 1000, 0.7), 0.01)             # sickle-claw tick
    place(b, click([4500, 4900, 4300, 4700][v], 0.0012, 1200, 0.4), 0.024)
    sc = bp(rng.standard_normal(N(0.07)), 700, 3500) * curve([(0, 0), (0.15, 1), (1, 0)], N(0.07))
    place(b, norm(sc), 0.003, 0.3)
    return master(b, peak=0.7, room=False)


SOUNDS = {'ambient': (ambient, 5), 'call': (call, 3), 'growl': (growl, 3), 'hurt': (hurt, 3),
          'death': (death, 2), 'attack': (attack, 3), 'sleep': (sleep, 2), 'eat': (eat, 3), 'step': (step, 4)}


# ================================================================== QC + export
def qc(name, x):
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    flags = [] if np.all(np.isfinite(x)) else ['NaN']
    if abs(np.mean(x)) > 0.01: flags.append('DC')
    if np.mean(np.abs(x) > 0.995) > 0.001: flags.append('clip')
    return '%-9s %5.2fs  rms %6.1f dB  %s' % (name, len(x) / SR, rms, ' '.join(flags))


def write_ogg(path, x):
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f: tmp = f.name
    wavfile.write(tmp, SR, (x * 32767).astype(np.int16))
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-ac', '1', '-c:a', 'libvorbis', '-q:a', '6', path],
                   check=True)
    os.remove(tmp)


def main():
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    os.makedirs(OUT, exist_ok=True)
    if not only:
        for f in os.listdir(OUT):
            if f.endswith('.ogg'): os.remove(os.path.join(OUT, f))
    made = {}
    for name, (fn, count) in SOUNDS.items():
        if only and name not in only: continue
        for v in range(count):
            x = fn(v); key = '%s%d' % (name, v + 1)
            if not np.all(np.isfinite(x)): sys.exit('non-finite output in ' + key)
            write_ogg(os.path.join(OUT, key + '.ogg'), x)
            made[key] = x
            print(qc(key, x), flush=True)
    if '--spectrograms' in sys.argv:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        keys = list(made); cols = 4; rows = (len(keys) + cols - 1) // cols
        fig, axs = plt.subplots(rows * 2, cols, figsize=(18, rows * 3.6), gridspec_kw={'height_ratios': [3, 1] * rows},
                                squeeze=False)
        for i, k in enumerate(keys):
            r, c = divmod(i, cols); x = made[k]
            a1, a2 = axs[r * 2, c], axs[r * 2 + 1, c]
            a1.specgram(x + 1e-7 * rng.standard_normal(len(x)), NFFT=1024, Fs=SR, noverlap=896, cmap='magma', vmin=-110)
            a1.set_ylim(0, 9000); a1.set_title(k, fontsize=9); a1.tick_params(labelsize=6)
            a2.plot(np.arange(len(x)) / SR, x, lw=0.3); a2.set_ylim(-1, 1); a2.tick_params(labelsize=6)
        for j in range(len(keys), rows * cols):
            r, c = divmod(j, cols); axs[r * 2, c].axis('off'); axs[r * 2 + 1, c].axis('off')
        fig.tight_layout()
        p = os.path.join(ROOT, 'out', 'sounds.png'); os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, dpi=62); print('spectrograms ->', p)


if __name__ == '__main__':
    main()
