"""SeismoDetect — entraînement et évaluation du détecteur de séismes.

Protocole :
  - Les stations sont réparties en deux groupes : 70 % pour l'entraînement, 30 % pour le test.
    Aucune station de test n'est vue pendant l'entraînement (validation « hors station »), ce qui
    mesure la capacité réelle du modèle à fonctionner sur un capteur qu'il ne connaît pas.
  - Référence : le déclencheur STA/LTA classique utilisé par les réseaux sismiques (seuil 3,0,
    puis seuil optimisé sur l'entraînement).
  - Modèle : forêt aléatoire sur 16 caractéristiques temporelles et spectrales (features.py),
    comparée à du gradient boosting.
Sorties : modele.json (filtre + forêt pour la page web), resultats.json, exemples.json, demo.json.

Usage : python entrainer.py      (après telecharger.py et telecharger.py demo)
"""
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

import features as F

ROOT = Path(__file__).parent
WEB = ROOT.parent
DATA = ROOT / 'data'
rng = np.random.default_rng(2026)


def metrics(y, p, s=None):
    m = {'precision': float(precision_score(y, p)), 'rappel': float(recall_score(y, p)), 'f1': float(f1_score(y, p)),
         'exactitude': float(accuracy_score(y, p)), 'matrice': confusion_matrix(y, p).tolist()}
    if s is not None:
        m['auc'] = float(roc_auc_score(y, s))
    return m


def export_forest(rf):
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        v = t.value[:, 0, :]
        proba = (v[:, 1] / v.sum(1)).round(5)
        trees.append({'l': t.children_left.tolist(), 'r': t.children_right.tolist(), 'f': t.feature.tolist(),
                      't': t.threshold.round(6).tolist(), 'v': proba.tolist()})
    return trees


def main():
    X_raw = np.load(DATA / 'fenetres.npz')['X']
    meta = json.loads((DATA / 'fenetres.json').read_text(encoding='utf-8'))
    y = np.array([m['label'] for m in meta])
    print(f'{len(y)} fenêtres : {y.sum()} séismes, {len(y) - y.sum()} bruit', flush=True)
    filt = np.stack([F.preprocess(x) for x in X_raw])
    feats = np.stack([F.features(f) for f in filt])
    stations = np.array([f"{m['net']}.{m['sta']}" for m in meta])
    uniq = sorted(set(stations))
    rng.shuffle(uniq)
    test_st = set(uniq[: max(3, round(0.3 * len(uniq)))])
    te = np.array([s in test_st for s in stations])
    tr = ~te
    print('Stations de test (jamais vues) :', sorted(test_st), flush=True)

    # Référence STA/LTA : séisme si le rapport dépasse le seuil dans la fenêtre
    stalta_max = feats[:, 0]
    base_fixed = metrics(y[te], (stalta_max[te] >= 3.0).astype(int), stalta_max[te])
    thr = max(np.linspace(1.5, 8, 131), key=lambda t: f1_score(y[tr], stalta_max[tr] >= t))
    base_tuned = metrics(y[te], (stalta_max[te] >= thr).astype(int), stalta_max[te])

    rf = RandomForestClassifier(n_estimators=120, max_depth=11, min_samples_leaf=3, class_weight='balanced',
                                n_jobs=-1, random_state=2026).fit(feats[tr], y[tr])
    s_rf = rf.predict_proba(feats[te])[:, 1]
    m_rf = metrics(y[te], (s_rf >= 0.5).astype(int), s_rf)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=2026).fit(feats[tr], y[tr])
    s_gb = gb.predict_proba(feats[te])[:, 1]
    m_gb = metrics(y[te], (s_gb >= 0.5).astype(int), s_gb)
    for name, m in [('STA/LTA (seuil 3,0)', base_fixed), (f'STA/LTA (seuil {thr:.2f})', base_tuned), ('Forêt aléatoire', m_rf), ('Gradient boosting', m_gb)]:
        print(f"{name:24s} précision {m['precision']:.3f} rappel {m['rappel']:.3f} F1 {m['f1']:.3f} AUC {m.get('auc', 0):.3f}", flush=True)

    # Performance selon la magnitude (fenêtres séisme du test)
    by_mag = []
    for lo, hi in [(5.5, 6.0), (6.0, 6.5), (6.5, 10)]:
        sel = te & (y == 1) & np.array([lo <= m['mag'] < hi for m in meta])
        if sel.sum():
            by_mag.append({'magnitude': f'{lo}–{hi if hi < 10 else "+"}', 'n': int(sel.sum()),
                           'rappel_ml': float((rf.predict_proba(feats[sel])[:, 1] >= .5).mean()),
                           'rappel_stalta': float((stalta_max[sel] >= 3.0).mean())})
    fpr, tpr, _ = roc_curve(y[te], s_rf)
    keep = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
    imp = sorted(zip(F.FEATURES, rf.feature_importances_), key=lambda t: -t[1])

    (WEB / 'modele.json').write_text(json.dumps({
        'config': {'fs': F.FS, 'win': F.WIN, 'band': F.BAND, 'sta': F.STA, 'lta': F.LTA},
        'sos': F.init_filter().round(12).tolist(), 'features': F.FEATURES, 'trees': export_forest(rf),
    }, separators=(',', ':')), encoding='utf-8')
    (WEB / 'resultats.json').write_text(json.dumps({
        'n_fenetres': int(len(y)), 'n_seismes': int(y.sum()), 'n_bruit': int(len(y) - y.sum()),
        'stations_entrainement': sorted(set(stations[tr])), 'stations_test': sorted(test_st),
        'n_test': int(te.sum()), 'stalta_seuil_3': base_fixed, 'stalta_seuil_optimise': {**base_tuned, 'seuil': float(thr)},
        'foret': m_rf, 'gradient_boosting': m_gb, 'par_magnitude': by_mag,
        'roc': {'fpr': fpr[keep].round(4).tolist(), 'tpr': tpr[keep].round(4).tolist()},
        'importance': [{'variable': n, 'importance': round(float(v), 4)} for n, v in imp],
    }, ensure_ascii=False, indent=1), encoding='utf-8')

    # Exemples réels pour la page : uniquement des stations de TEST, avec quelques erreurs (honnêteté)
    idx_te = np.where(te)[0]
    pred = (rf.predict_proba(feats[idx_te])[:, 1] >= .5).astype(int)
    pick = []
    for want_y, want_p, k in [(1, 1, 9), (0, 0, 9), (1, 0, 2), (0, 1, 2)]:
        cand = idx_te[(y[idx_te] == want_y) & (pred == want_p)]
        pick += rng.choice(cand, min(k, len(cand)), replace=False).tolist()
    ex = []
    for i in pick:
        x = X_raw[i]
        scale = float(np.abs(x).max()) / 32000 or 1.0
        m = meta[i]
        ex.append({'station': f"{m['net']}.{m['sta']}", 'debut': m['t'], 'label': int(m['label']), 'mag': m['mag'],
                   'dist': round(m['dist'], 1), 'p_offset': round(m['p_offset'], 2), 'echelle': scale,
                   'data': np.round(x / scale).astype(int).tolist()})
    rng.shuffle(ex)
    (WEB / 'exemples.json').write_text(json.dumps(ex, separators=(',', ':')), encoding='utf-8')

    if (DATA / 'demo.npy').exists():
        d = np.load(DATA / 'demo.npy')
        scale = float(np.abs(d).max()) / 32000
        info = json.loads((DATA / 'demo.json').read_text(encoding='utf-8'))
        (WEB / 'demo.json').write_text(json.dumps({**info, 'fs': F.FS, 'echelle': scale, 'data': np.round(d / scale).astype(int).tolist()},
                                                  ensure_ascii=False, separators=(',', ':')), encoding='utf-8')

    # Vecteurs de contrôle pour vérifier que le JavaScript calcule exactement la même chose
    chk = idx_te[:12]
    (ROOT / 'parite.json').write_text(json.dumps({'raw': X_raw[chk].astype(float).tolist(), 'features': feats[chk].tolist(),
                                                  'proba': rf.predict_proba(feats[chk])[:, 1].tolist()}), encoding='utf-8')
    print('Exports terminés.', flush=True)


if __name__ == '__main__':
    main()
