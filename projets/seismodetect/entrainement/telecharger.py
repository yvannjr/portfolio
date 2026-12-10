"""Constitution du jeu de données SeismoDetect à partir de données sismiques RÉELLES.

Source : services FDSN d'EarthScope/IRIS (réseaux mondiaux IU et II, composante verticale BHZ).
  - Fenêtres « séisme » : 60 s autour de l'arrivée de l'onde P (calculée avec le modèle de Terre
    IASP91 / TauP) pour des séismes M ≥ 5,5 du catalogue USGS situés entre 20° et 90° de la station.
    L'onde P arrive entre 25 et 45 s dans la fenêtre (position tirée au hasard, pour ne pas
    apprendre une position fixe).
  - Fenêtres « bruit » : 60 s tirées au hasard sur les mêmes stations, en excluant toute fenêtre
    située dans les 45 min qui suivent un séisme M ≥ 4,5 n'importe où dans le monde.

Usage : python telecharger.py          (≈ 20–40 min, résultat dans data/fenetres.npz)
"""
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import locations2degrees
from obspy.taup import TauPyModel

FS, WIN = 20.0, 60.0
OUT = Path(__file__).parent / 'data'
OUT.mkdir(exist_ok=True)
rng = random.Random(2026)

STATIONS = [
    ('IU', 'ANMO'), ('IU', 'COLA'), ('IU', 'HRV'), ('IU', 'KONO'), ('IU', 'MAJO'), ('IU', 'PAB'),
    ('IU', 'SNZO'), ('IU', 'TATO'), ('IU', 'CTAO'), ('IU', 'KIP'), ('IU', 'TUC'), ('IU', 'SFJD'),
    ('IU', 'KMBO'), ('IU', 'RAO'), ('II', 'MBAR'), ('II', 'BFO'), ('II', 'KDAK'), ('IU', 'LSZ'),
]

wave = Client('IRIS', timeout=60)
cat_client = Client('USGS', timeout=60)
taup = TauPyModel('iasp91')
T0, T1 = UTCDateTime('2022-01-01'), UTCDateTime('2025-06-30')


def log(*a):
    print(*a, flush=True)


def station_coords():
    inv = wave.get_stations(network=','.join({n for n, _ in STATIONS}), station=','.join(s for _, s in STATIONS),
                            channel='BHZ', level='station', starttime=T0, endtime=T1)
    coords = {}
    for net in inv:
        for sta in net:
            coords[(net.code, sta.code)] = (sta.latitude, sta.longitude)
    return coords


def fetch(net, sta, t1, t2):
    try:
        st = wave.get_waveforms(net, sta, '00,10,', 'BHZ', t1 - 5, t2 + 5)
        st.merge(fill_value=None)
        tr = max(st, key=lambda tr: tr.stats.npts)
        if np.ma.is_masked(tr.data):
            return None
        tr.detrend('demean')
        tr.filter('lowpass', freq=8.0, corners=4, zerophase=True)   # anti-repliement avant rééchantillonnage
        tr.interpolate(sampling_rate=FS, starttime=t1, npts=int(WIN * FS))
        x = tr.data.astype(np.float32)
        return x if np.isfinite(x).all() and x.std() > 0 else None
    except Exception:
        return None


def main(n_events=140, noise_per_station=90):
    coords = station_coords()
    log(f'{len(coords)} stations disponibles')
    big = cat_client.get_events(starttime=T0, endtime=T1, minmagnitude=5.5, orderby='time')
    quake_times = []
    t = T0 - 3600
    while t < T1:                       # le catalogue USGS limite à 20 000 événements par requête
        t2 = min(T1, t + 180 * 86400)
        quake_times += [e.preferred_origin().time for e in cat_client.get_events(starttime=t, endtime=t2, minmagnitude=4.5)]
        t = t2
    log(f'{len(big)} séismes M≥5,5 ; {len(quake_times)} séismes M≥4,5 pour exclure le bruit contaminé')
    events = rng.sample(list(big), min(n_events, len(big)))

    jobs = []
    for ev in events:
        o, mag = ev.preferred_origin(), ev.preferred_magnitude().mag
        for (net, sta), (la, lo) in coords.items():
            dist = locations2degrees(o.latitude, o.longitude, la, lo)
            if not 20 <= dist <= 90:
                continue
            arr = taup.get_travel_times(source_depth_in_km=max(0, (o.depth or 10000) / 1000), distance_in_degree=dist, phase_list=['P'])
            if not arr:
                continue
            p = o.time + arr[0].time
            off = rng.uniform(25, 45)
            jobs.append(dict(label=1, net=net, sta=sta, t=str(p - off), p_offset=off, mag=mag, dist=dist,
                             event=str(o.time)))
    qt = np.array([float(t) for t in quake_times])
    for (net, sta) in coords:
        n = 0
        while n < noise_per_station:
            t = T0 + rng.uniform(0, T1 - T0 - 120)
            recent = qt[(qt <= float(t) + WIN) & (qt >= float(t) - 45 * 60)]
            if len(recent):
                continue
            jobs.append(dict(label=0, net=net, sta=sta, t=str(t), p_offset=-1, mag=0, dist=-1, event=''))
            n += 1
    log(f'{len(jobs)} fenêtres à télécharger ({sum(j["label"] for j in jobs)} séismes)')

    def run(j):
        t = UTCDateTime(j['t'])
        return j, fetch(j['net'], j['sta'], t, t + WIN)

    X, meta = [], []
    with ThreadPoolExecutor(8) as pool:
        for i, (j, x) in enumerate(pool.map(run, jobs)):
            if x is not None:
                X.append(x)
                meta.append(j)
            if i % 100 == 0:
                log(f'  {i}/{len(jobs)} — {len(X)} fenêtres valides')
    np.savez_compressed(OUT / 'fenetres.npz', X=np.stack(X))
    (OUT / 'fenetres.json').write_text(json.dumps(meta), encoding='utf-8')
    log(f'Terminé : {len(X)} fenêtres ({sum(m["label"] for m in meta)} séismes, {sum(1 - m["label"] for m in meta)} bruit)')


def demo_trace():
    """Trace continue de 12 minutes pour la démonstration « temps réel » (séisme réel, station de test)."""
    ev = cat_client.get_events(starttime=UTCDateTime('2025-01-01'), endtime=UTCDateTime('2025-06-30'),
                               minmagnitude=6.0, limit=40, orderby='time')
    coords = station_coords()
    for e in ev:
        o = e.preferred_origin()
        for key in [('II', 'MBAR'), ('IU', 'KMBO'), ('IU', 'LSZ')]:
            if key not in coords:
                continue
            la, lo = coords[key]
            dist = locations2degrees(o.latitude, o.longitude, la, lo)
            if not 30 <= dist <= 85:
                continue
            p = o.time + taup.get_travel_times(max(0, (o.depth or 10000) / 1000), dist, ['P'])[0].time
            t1 = p - 7 * 60
            try:
                st = wave.get_waveforms(key[0], key[1], '00,10,', 'BHZ', t1 - 5, t1 + 12 * 60 + 5)
                st.merge(fill_value=None)
                tr = max(st, key=lambda tr: tr.stats.npts)
                if np.ma.is_masked(tr.data):
                    continue
                tr.detrend('demean')
                tr.filter('lowpass', freq=8.0, corners=4, zerophase=True)
                tr.interpolate(sampling_rate=FS, starttime=t1, npts=int(12 * 60 * FS))
                info = dict(station=f'{key[0]}.{key[1]}', start=str(t1), p_arrival_s=float(p - t1), mag=e.preferred_magnitude().mag,
                            dist=round(dist, 1), region=(e.event_descriptions[0].text if e.event_descriptions else ''),
                            origin=str(o.time))
                np.save(OUT / 'demo.npy', tr.data.astype(np.float32))
                (OUT / 'demo.json').write_text(json.dumps(info, ensure_ascii=False), encoding='utf-8')
                log('Trace de démonstration :', info)
                return
            except Exception as ex:
                log('  essai suivant :', ex)
    log('Aucune trace de démonstration trouvée')


if __name__ == '__main__':
    if 'demo' in sys.argv:
        demo_trace()
    else:
        main()
