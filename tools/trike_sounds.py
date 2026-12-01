#!/usr/bin/env python3
"""Triceratops voice synthesizer: reuses the physical vocal-tract engine of raptor_sounds.py with a long
(~75 cm) tract and a low, heavy larynx -> mono OGG files.
Recipe: cattle / bison bellows, elephant rumbles, hippo grunts, horse snorts; chewing = plant tearing + beak grinding.
No vocal fry through a closed mouth (that read as flatulence on the raptor) - low voices stay modal, mouth open.
Usage: python3 tools/trike_sounds.py [name ...] [--spectrograms]"""
import os, sys
import numpy as np
import raptor_sounds as rs
from raptor_sounds import (N, curve, C, wander, bp, hp, lp, norm, place, resonator, pitch, regimes, voice,
                           noise_through, click, bone, thud, outdoors, master, MODAL, SUB, CHAOS, SR, qc, write_ogg)

OUT = os.path.join(os.path.dirname(rs.ROOT), 'src/main/resources/assets/dinoworld/sounds/triceratops')
TRIKE = rs.Tract(0.75, lip_k=0.85)        # long head + throat: very low, dense formants
NOSE = rs.Tract(0.42, lip_k=0.8)          # big nasal passages for snorts
rng = rs.rng

OPEN = dict(tongue=0.1, tongue_pos=0.55, pouch=0.9, lips=0.1)


def art(jaw, **kw):
    a = dict(OPEN); a.update(kw); a['jaw'] = jaw; return a


def bellow(dur, f, env, effort=0.75, rough=0.3, chaos=0.1, jaw=((0, 0.2), (0.3, 0.75), (1, 0.4)), breath=0.06, drive=1.2, body=2.5):
    """cattle/bison-like bellow through the long tract"""
    n = N(dur)
    f0 = pitch(n, f, scoop=0.08, scoop_t=0.06, tremor=(5.5, 0.012), drift=0.03)
    reg = regimes(n, [(0, rough * 0.4, SUB)], p_sub=rough * 0.5, p_chaos=chaos)
    y = voice(dur, f0, env, effort=effort, reg=reg, breath=breath, tract=TRIKE, art=art(list(jaw)), drive=drive)
    return norm(y + body * lp(y, 320, 2))           # chest/body resonance: puts the weight in 100-400 Hz


def rumble(dur, f=48, amp=((0, 0), (0.2, 1), (0.8, 0.9), (1, 0))):
    """elephant-like infrasonic rumble: felt more than heard, gives weight"""
    n = N(dur)
    f0 = pitch(n, [(0, f), (0.5, f * 1.08), (1, f * 0.95)], scoop=0.03, tremor=(4, 0.01), drift=0.02)
    y = voice(dur, f0, list(amp), effort=0.45, reg=np.zeros(n, np.int8), breath=0.03, tract=TRIKE, art=art(0.3))
    return norm(lp(y + 3.0 * lp(y, 250, 2), 900))


def snort(dur=0.32, amp=1.0, sharp=True):
    """horse-like snort through big nostrils: noise burst + lip flutter, no voicing"""
    env = [(0, 0), (0.05, 1), (0.35, 0.55), (1, 0)] if sharp else [(0, 0), (0.2, 1), (1, 0)]
    y = noise_through(dur, env, dict(jaw=0.1, pouch=0.3, lips=0.3, tongue=0.0, tongue_pos=0.6), tract=NOSE,
                      band=(250, 7000), flutter=0.5 if sharp else 0.2, frate=38)
    return amp * hp(y, 120)


def breath(dur, amp, inhale=False):
    env = [(0, 0), (0.7, amp), (1, 0)] if inhale else [(0, 0), (0.15, amp), (1, 0)]
    return hp(noise_through(dur, env, dict(jaw=0.15, pouch=0.6, lips=0.2), tract=TRIKE, band=(150, 4000)), 90)


def heavy_thud(f=46, decay=0.06, amp=1.0):
    n = N(decay * 6); t = np.arange(n) / SR
    y = np.sin(2 * np.pi * np.cumsum(f * (1 + 0.8 * np.exp(-t / 0.012))) / SR) * np.exp(-t / decay)
    y += 0.5 * lp(rng.standard_normal(n), 300) * np.exp(-t / (decay * 0.35))
    return amp * norm(y)


# ================================================================== sound events
def ambient(v):
    if v == 0:      # long low "mmm-ROOO" lowing
        b = np.zeros(N(2.3))
        place(b, breath(0.35, 0.25, True), 0.0)
        place(b, bellow(1.5, [(0, 68), (0.25, 84), (0.7, 80), (1, 62)], [(0, 0), (0.12, 1), (0.75, 0.85), (1, 0)],
                        effort=0.6, rough=0.15, jaw=((0, 0.12), (0.35, 0.8), (0.8, 0.6), (1, 0.2))), 0.32)
        place(b, rumble(1.6, 44), 0.3, 0.5)
        return master(b, wet=0.2, tail=0.9, hp_f=35)
    if v == 1:      # hippo-ish triple grunt "hm-hm-HUUH"
        b = np.zeros(N(1.6)); t = 0.0
        for i, (d, f) in enumerate(((0.16, 78), (0.16, 82), (0.45, 92))):
            place(b, bellow(d, [(0, f * 0.9), (0.3, f * 1.1), (1, f * 0.85)], [(0, 0), (0.15, 1), (1, 0)],
                            effort=0.7 + 0.1 * i, rough=0.5, chaos=0.15, jaw=((0, 0.25), (0.4, 0.7), (1, 0.3))), t, 0.75 + 0.15 * i)
            t += d + 0.09
        place(b, breath(0.4, 0.2), t)
        return master(b, wet=0.16, tail=0.7, hp_f=35)
    if v == 2:      # soft snort and a contented rumble
        b = np.zeros(N(1.9))
        place(b, snort(0.3, 0.7, sharp=False), 0.0)
        place(b, rumble(1.3, 50), 0.35, 0.8)
        place(b, bellow(0.9, [(0, 60), (0.4, 70), (1, 56)], [(0, 0), (0.3, 0.6), (1, 0)], effort=0.45, rough=0.1,
                        jaw=((0, 0.2), (0.5, 0.45), (1, 0.25))), 0.45, 0.5)
        return master(b, wet=0.18, tail=0.8, hp_f=35)
    if v == 3:      # calling the herd: two rising bellows
        b = np.zeros(N(2.6))
        place(b, breath(0.3, 0.3, True), 0.0)
        place(b, bellow(0.8, [(0, 80), (0.35, 110), (1, 88)], [(0, 0), (0.1, 1), (0.7, 0.8), (1, 0)], effort=0.8,
                        rough=0.35), 0.28)
        place(b, bellow(1.0, [(0, 84), (0.35, 120), (1, 86)], [(0, 0), (0.1, 1), (0.7, 0.8), (1, 0)], effort=0.85,
                        rough=0.35), 1.2)
        return master(b, wet=0.24, tail=1.1, hp_f=35)


def angry(v):
    b = np.zeros(N(1.6))
    place(b, snort(0.3, 1.0), 0.0)
    if v == 1: place(b, snort(0.22, 0.8), 0.32)
    t = 0.38 if v != 1 else 0.6
    d = [0.8, 0.7, 1.0][v]
    place(b, bellow(d, [(0, 105), (0.2, 150), (0.7, 135), (1, 100)], [(0, 0), (0.06, 1), (0.7, 0.8), (1, 0)],
                    effort=1.0, rough=0.6, chaos=0.4, breath=0.12, drive=1.6, jaw=((0, 0.3), (0.2, 0.95), (1, 0.5))), t)
    place(b, rumble(d, 52, ((0, 0), (0.1, 1), (1, 0))), t, 0.4)
    return master(b, wet=0.14, tail=0.7, hp_f=40)


def hurt(v):
    d = [0.45, 0.38, 0.55][v]; k = [1.0, 1.15, 0.92][v]
    b = np.zeros(N(d + 0.5))
    place(b, bellow(d, [(0, 170 * k), (0.15, 230 * k), (1, 140 * k)], [(0, 0), (0.03, 1), (0.5, 0.7), (1, 0)],
                    effort=1.0, rough=0.7, chaos=0.5, breath=0.1, drive=1.5, jaw=((0, 0.5), (0.15, 1.0), (1, 0.45))), 0.0)
    place(b, breath(0.35, 0.2), d * 0.9)
    return master(b, wet=0.12, tail=0.5, hp_f=45)


def death(v):
    d = [1.9, 1.6][v]
    b = np.zeros(N(d + 2.2))
    place(b, bellow(d, [(0, 190), (0.1, 210), (0.5, 120), (0.85, 70), (1, 55)], [(0, 0), (0.04, 1), (0.5, 0.75), (1, 0)],
                    effort=[(0, 1.0), (0.6, 0.7), (1, 0.35)], rough=0.6, chaos=0.5, breath=0.12, drive=1.4,
                    jaw=((0, 0.5), (0.1, 1.0), (0.7, 0.6), (1, 0.2))), 0.0)
    place(b, rumble(d, 46, ((0, 0), (0.1, 1), (1, 0))), 0.0, 0.5)
    place(b, breath(1.1, 0.35), d * 0.92)
    place(b, heavy_thud(38, 0.12, 1.0), d * 0.8)                      # the body hits the ground
    place(b, heavy_thud(44, 0.08, 0.6), d * 0.8 + 0.22)
    return master(b, wet=0.2, tail=1.0, hp_f=30)


def sleep(v):
    d = 3.4
    b = np.zeros(N(d))
    place(b, breath(1.3, 0.5, True), 0.05)
    place(b, breath(1.6, 0.55), 1.45)
    n = N(1.4)                                                         # faint, open-mouthed moan on the out-breath
    place(b, bellow(1.4, [(0, 52), (1, 46)], [(0, 0), (0.3, 0.35), (1, 0)], effort=0.3, rough=0.0, chaos=0.0,
                    breath=0.6, jaw=((0, 0.25), (1, 0.3)), drive=1.0), 1.5, [0.25, 0.4][v])
    return master(lp(b, 3000), peak=0.5, wet=0.06, tail=0.4, hp_f=35)


def eat(v):
    d = [0.9, 1.1, 0.8][v]
    b = np.zeros(N(d + 0.5)); t = 0.0
    while t < d:                                                       # one chew cycle ~0.32 s
        for k in range(rng.integers(2, 5)):                           # leaves & stems tearing in the beak
            dt = t + k * rng.uniform(0.015, 0.035)
            sn = bp(rng.standard_normal(N(0.03)), 1200, 7000) * np.exp(-np.arange(N(0.03)) / (SR * 0.006))
            place(b, norm(sn), dt, rng.uniform(0.25, 0.55))
        place(b, bone(rng.uniform(0.35, 0.6), rng.uniform(500, 800)), t + 0.06)      # beak / tooth batteries grind
        place(b, noise_through(0.16, [(0, 0), (0.3, 1), (1, 0)], dict(jaw=rng.uniform(0.15, 0.35), tongue=0.4),
                               tract=TRIKE, band=(300, 4000), flutter=0.7, frate=rng.uniform(30, 45)), t + 0.08, 0.35)
        t += rng.uniform(0.28, 0.36)
    n = N(0.3)
    gulp = voice(0.3, pitch(n, [(0, 120), (1, 80)]), [(0, 0), (0.3, 1), (1, 0)], effort=0.35, tract=TRIKE,
                 art=art(0.2))
    gulp = norm(gulp + 2.0 * lp(gulp, 300, 2))
    place(b, gulp, d * 0.9, 0.4)
    return master(b, peak=0.7, wet=0.05, tail=0.25, hp_f=60)


def step(v):
    b = np.zeros(N(0.45))
    place(b, heavy_thud([44, 50, 40, 47][v], 0.05, 1.0), 0.0)
    crunch = bp(rng.standard_normal(N(0.09)), 500, 3000) * curve([(0, 0), (0.1, 1), (1, 0)], N(0.09))
    place(b, lp(norm(crunch), 2200), 0.006, 0.12)                                # dirt & grass under the foot
    for k in range(3):                                                 # pebbles / debris settle
        place(b, click(rng.uniform(1800, 3200), 0.002, 900, rng.uniform(0.08, 0.18)), 0.03 + k * rng.uniform(0.02, 0.05))
    return master(b, peak=0.8, room=False, hp_f=28)


SOUNDS = {'ambient': (ambient, 4), 'angry': (angry, 3), 'hurt': (hurt, 3), 'death': (death, 2),
          'sleep': (sleep, 2), 'eat': (eat, 3), 'step': (step, 4)}


def main():
    only = [a for a in sys.argv[1:] if not a.startswith('--')]
    os.makedirs(OUT, exist_ok=True)
    made = {}
    for name, (fn, count) in SOUNDS.items():
        if only and name not in only: continue
        for v in range(count):
            x = fn(v); key = '%s%d' % (name, v + 1)
            if not np.all(np.isfinite(x)): sys.exit('non-finite output in ' + key)
            write_ogg(os.path.join(OUT, key + '.ogg'), x)
            made[key] = x
            lf = np.abs(np.fft.rfft(x)); fr = np.fft.rfftfreq(len(x), 1 / SR)
            low = lf[fr < 120].sum() / (lf.sum() + 1e-9)
            print(qc(key, x), ' low<120Hz %.2f' % low, flush=True)
    if '--spectrograms' in sys.argv:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        keys = list(made); cols = 4; rows = (len(keys) + cols - 1) // cols
        fig, axs = plt.subplots(rows, cols, figsize=(18, rows * 2.8), squeeze=False)
        for i, k in enumerate(keys):
            r, c = divmod(i, cols); x = made[k]
            axs[r, c].specgram(x + 1e-7 * rng.standard_normal(len(x)), NFFT=2048, Fs=SR, noverlap=1792, cmap='magma', vmin=-110)
            axs[r, c].set_ylim(0, 1500 if '--low' in sys.argv else 4000); axs[r, c].set_title(k, fontsize=9); axs[r, c].tick_params(labelsize=6)
        for j in range(len(keys), rows * cols):
            r, c = divmod(j, cols); axs[r, c].axis('off')
        fig.tight_layout()
        p = os.path.join(rs.ROOT, 'out', 'trike_sounds.png'); fig.savefig(p, dpi=62); print('spectrograms ->', p)


if __name__ == '__main__':
    main()
