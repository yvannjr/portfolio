"""Traitement du signal et extraction de caractéristiques — SeismoDetect.

Ce module est volontairement écrit « à la main » (NumPy seulement) et porté à l'identique en
JavaScript (../seismo.js), pour que la page web calcule exactement les mêmes valeurs que
l'entraînement. Un test de parité (parity_check.mjs) vérifie l'écart entre les deux.

Chaîne de traitement (pratiques standard en sismologie) :
  1. retrait de la moyenne et de la tendance linéaire ;
  2. fenêtre d'apodisation (taper de Hann sur 5 % de chaque bord) ;
  3. filtre passe-bande de Butterworth d'ordre 4, 0,5–5 Hz, appliqué aller-retour (phase nulle) ;
  4. détecteur STA/LTA classique (STA 1 s, LTA 20 s) — la méthode de référence des réseaux sismiques ;
  5. caractéristiques temporelles et spectrales → classifieur (forêt aléatoire).
"""
import numpy as np

FS = 20.0            # fréquence d'échantillonnage après rééchantillonnage (Hz)
WIN = 60.0           # durée d'une fenêtre d'analyse (s)
BAND = (0.5, 5.0)    # bande passante (Hz)
STA, LTA = 1.0, 20.0

# Coefficients du filtre (sections du second ordre), calculés une fois avec SciPy :
#   scipy.signal.butter(4, BAND, btype='bandpass', fs=FS, output='sos')
# Ils sont figés ici et dans seismo.js pour garantir la parité Python / JavaScript.
SOS = None


def init_filter():
    global SOS
    if SOS is None:
        from scipy.signal import butter
        SOS = butter(4, BAND, btype='bandpass', fs=FS, output='sos')
    return SOS


def sosfilt(sos, x):
    y = np.asarray(x, dtype=np.float64).copy()
    for b0, b1, b2, a0, a1, a2 in sos:
        z1 = z2 = 0.0
        out = np.empty_like(y)
        for n, xn in enumerate(y):          # forme directe II transposée
            yn = b0 * xn + z1
            z1 = b1 * xn - a1 * yn + z2
            z2 = b2 * xn - a2 * yn
            out[n] = yn
        y = out
    return y


def preprocess(x):
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    t = np.arange(n)
    x = x - np.polyval(np.polyfit(t, x, 1), t)            # moyenne + tendance
    m = max(1, int(0.05 * n))
    w = np.ones(n)
    ramp = 0.5 * (1 - np.cos(np.pi * np.arange(m) / m))
    w[:m], w[-m:] = ramp, ramp[::-1]
    x = x * w                                              # taper
    sos = init_filter()
    y = sosfilt(sos, x)
    y = sosfilt(sos, y[::-1])[::-1]                        # aller-retour : phase nulle
    s = np.std(y)
    return y / s if s > 0 else y


def sta_lta(y, fs=FS, sta=STA, lta=LTA):
    """STA/LTA classique sur l'énergie (fenêtres glissantes centrées sur le passé)."""
    e = y ** 2
    ns, nl = int(sta * fs), int(lta * fs)
    c = np.concatenate([[0.0], np.cumsum(e)])
    r = np.zeros(len(y))
    for i in range(nl, len(y)):
        s = (c[i + 1] - c[i + 1 - ns]) / ns
        l = (c[i + 1] - c[i + 1 - nl]) / nl
        r[i] = s / l if l > 0 else 0.0
    return r


def band_energy(y, fs, lo, hi):
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / fs)
    return spec[(f >= lo) & (f < hi)].sum(), spec, f


FEATURES = [
    'stalta_max', 'stalta_mean', 'stalta_above3_s', 'kurtosis', 'skewness_abs', 'peak_to_rms',
    'energy_ratio_max', 'env_rise_s', 'zcr', 'spec_centroid', 'spec_bandwidth', 'dom_freq',
    'ratio_05_1', 'ratio_1_2', 'ratio_2_5', 'spec_flatness',
]


def features(y, fs=FS):
    """y : signal déjà prétraité (preprocess). Renvoie le vecteur de 16 caractéristiques."""
    n = len(y)
    r = sta_lta(y, fs)
    valid = r[int(LTA * fs):]
    a = np.abs(y)
    mu, sd = y.mean(), y.std() + 1e-12
    kurt = np.mean(((y - mu) / sd) ** 4)
    skew = abs(np.mean(((y - mu) / sd) ** 3))
    rms = np.sqrt(np.mean(y ** 2)) + 1e-12
    # Énergie glissante sur 5 s : rapport entre la fenêtre la plus énergique et la médiane
    k = int(5 * fs)
    c = np.concatenate([[0.0], np.cumsum(y ** 2)])
    seg = (c[k:] - c[:-k]) / k
    e_ratio = seg.max() / (np.median(seg) + 1e-12)
    # Temps de montée de l'enveloppe (lissée sur 1 s) vers son maximum
    k1 = int(fs)
    ca = np.concatenate([[0.0], np.cumsum(a)])
    env = (ca[k1:] - ca[:-k1]) / k1
    imax = int(np.argmax(env))
    base = np.median(env)
    above = np.where(env[:imax + 1] <= base + 0.1 * (env[imax] - base))[0]
    rise = (imax - (above[-1] if len(above) else 0)) / fs
    zcr = np.mean(np.signbit(y[1:]) != np.signbit(y[:-1])) * fs
    total, spec, f = band_energy(y, fs, 0.5, 5.0)
    p = spec / (spec.sum() + 1e-12)
    centroid = float((f * p).sum())
    bw = float(np.sqrt(((f - centroid) ** 2 * p).sum()))
    dom = float(f[np.argmax(spec)])
    e1 = band_energy(y, fs, 0.5, 1.0)[0]
    e2 = band_energy(y, fs, 1.0, 2.0)[0]
    e3 = band_energy(y, fs, 2.0, 5.0)[0]
    tot = e1 + e2 + e3 + 1e-12
    sel = spec[(f >= 0.5) & (f < 5.0)] + 1e-20
    flat = float(np.exp(np.mean(np.log(sel))) / np.mean(sel))
    return np.array([
        valid.max(), valid.mean(), (valid > 3.0).sum() / fs, kurt, skew, a.max() / rms,
        e_ratio, rise, zcr, centroid, bw, dom, e1 / tot, e2 / tot, e3 / tot, flat,
    ], dtype=np.float64)
