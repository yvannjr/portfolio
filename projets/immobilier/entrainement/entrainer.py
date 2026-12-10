"""Prédicteur de prix immobiliers — pipeline complet de régression.

Données : California Housing (recensement américain de 1990, 20 640 quartiers), via scikit-learn.
Étapes :
  1. Nettoyage : retrait des quartiers dont le prix est plafonné à 500 001 $ (valeur tronquée par le
     recensement, qui fausserait l'apprentissage) et des valeurs aberrantes de composition des foyers.
  2. Ingénierie de variables : pièces / chambres / habitants par foyer, distance aux grandes villes
     (Los Angeles, San Francisco, San Diego, Sacramento), distance à la côte approchée, log du revenu…
  3. Comparaison de modèles en validation croisée à 5 plis sur l'ensemble d'entraînement :
     régression linéaire (référence), SVR (noyau RBF), forêt aléatoire, XGBoost.
  4. Évaluation finale du meilleur modèle sur un ensemble de test jamais vu (20 %).
  5. Graphiques Matplotlib et export du modèle XGBoost en JSON pour la page web.

Usage : python entrainer.py
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).parent
WEB = ROOT.parent
SEED = 2026
CITIES = {'los_angeles': (34.05, -118.24), 'san_francisco': (37.77, -122.42), 'san_diego': (32.72, -117.16), 'sacramento': (38.58, -121.49)}
ORANGE, INK, GREY = '#F2541B', '#0E0D0B', '#8A847D'


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


# Côte approchée par quelques points (de la frontière mexicaine à l'Oregon)
COAST = [(32.53, -117.12), (33.2, -117.4), (33.75, -118.3), (34.0, -118.8), (34.4, -119.7), (34.6, -120.6),
         (35.4, -120.9), (36.3, -121.9), (36.95, -122.0), (37.6, -122.5), (38.3, -123.0), (39.3, -123.8),
         (40.4, -124.4), (41.75, -124.2)]


def engineer(df):
    """Même transformation que engineer() dans la page web (immobilier.js)."""
    out = pd.DataFrame(index=df.index)
    out['revenu_median'] = df.MedInc
    out['log_revenu'] = np.log1p(df.MedInc)
    out['age_logement'] = df.HouseAge
    out['pieces_par_foyer'] = df.AveRooms
    out['chambres_par_piece'] = df.AveBedrms / df.AveRooms
    out['habitants_par_foyer'] = df.AveOccup
    out['population'] = df.Population
    out['latitude'] = df.Latitude
    out['longitude'] = df.Longitude
    for name, (la, lo) in CITIES.items():
        out[f'dist_{name}'] = haversine(df.Latitude, df.Longitude, la, lo)
    out['dist_grande_ville'] = out[[f'dist_{c}' for c in CITIES]].min(axis=1)
    out['dist_cote'] = np.min([haversine(df.Latitude, df.Longitude, la, lo) for la, lo in COAST], axis=0)
    out['rotation_45'] = df.Latitude + df.Longitude          # axe côtier diagonal de la Californie
    return out


def main():
    raw = fetch_california_housing(as_frame=True).frame
    n0 = len(raw)
    df = raw[raw.MedHouseVal < 5.0]                                   # prix plafonnés
    df = df[(df.AveOccup < 10) & (df.AveRooms < 20) & (df.AveBedrms < 5)]  # foyers aberrants
    cleaning = {'initial': n0, 'prix_plafonnes_retires': int((raw.MedHouseVal >= 5.0).sum()),
                'aberrants_retires': int(n0 - (raw.MedHouseVal >= 5.0).sum() - len(df)), 'final': len(df)}
    print('Nettoyage :', cleaning)
    X, y = engineer(df), df.MedHouseVal.values
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

    models = {
        'Régression linéaire': make_pipeline(StandardScaler(), LinearRegression()),
        'SVR (noyau RBF)': make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.08, gamma='scale')),
        'Forêt aléatoire': RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        'XGBoost': XGBRegressor(n_estimators=900, learning_rate=0.04, max_depth=7, subsample=0.85, colsample_bytree=0.8,
                                min_child_weight=3, reg_lambda=1.0, n_jobs=8, random_state=SEED),
    }
    cv = KFold(5, shuffle=True, random_state=SEED)
    results = []
    for name, m in models.items():
        t0 = time.time()
        s = cross_validate(m, Xtr, ytr, cv=cv, scoring=('neg_root_mean_squared_error', 'neg_mean_absolute_error', 'r2'), n_jobs=1)
        r = {'modele': name, 'rmse': float(-s['test_neg_root_mean_squared_error'].mean()), 'rmse_std': float(s['test_neg_root_mean_squared_error'].std()),
             'mae': float(-s['test_neg_mean_absolute_error'].mean()), 'r2': float(s['test_r2'].mean()), 'secondes': round(time.time() - t0, 1)}
        results.append(r)
        print(f"{name:22s} RMSE {r['rmse']:.3f} ± {r['rmse_std']:.3f}  MAE {r['mae']:.3f}  R² {r['r2']:.3f}  ({r['secondes']} s)", flush=True)

    best_name = min(results, key=lambda r: r['rmse'])['modele']
    best = models[best_name].fit(Xtr, ytr)
    pred = best.predict(Xte)
    test = {'modele': best_name, 'rmse': float(np.sqrt(mean_squared_error(yte, pred))), 'mae': float(mean_absolute_error(yte, pred)),
            'r2': float(r2_score(yte, pred)), 'n_test': int(len(yte)),
            'erreur_mediane_pct': float(np.median(np.abs(pred - yte) / yte) * 100)}
    print('Test final :', test)

    # ─── Graphiques ───
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GREY,
                         'axes.labelcolor': INK, 'xtick.color': GREY, 'ytick.color': GREY, 'figure.dpi': 120})
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(yte * 100, pred * 100, s=4, alpha=.35, color=ORANGE, edgecolors='none')
    ax.plot([0, 500], [0, 500], color=INK, lw=1, ls='--')
    ax.set(xlabel='Prix réel (milliers de $)', ylabel='Prix prédit (milliers de $)', xlim=(0, 510), ylim=(0, 510),
           title=f'{best_name} — test : R² = {test["r2"]:.3f}')
    fig.tight_layout(); fig.savefig(WEB / 'reel_vs_predit.png'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    names = [r['modele'] for r in results]
    ax.barh(names, [r['rmse'] * 100 for r in results], xerr=[r['rmse_std'] * 100 for r in results],
            color=[ORANGE if n == best_name else '#D6D1C8' for n in names], ecolor=GREY)
    ax.invert_yaxis(); ax.set_xlabel('Erreur quadratique moyenne (RMSE, milliers de $) — validation croisée 5 plis')
    fig.tight_layout(); fig.savefig(WEB / 'comparaison_modeles.png'); plt.close(fig)

    booster_model = best if best_name == 'XGBoost' else models['XGBoost'].fit(Xtr, ytr)
    imp = pd.Series(booster_model.get_booster().get_score(importance_type='gain')).reindex(X.columns).fillna(0)
    imp = (imp / imp.sum()).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(imp.index.str.replace('_', ' '), imp.values * 100, color=[ORANGE if v == imp.max() else INK for v in imp.values])
    ax.set_xlabel('Importance (gain, %)')
    fig.tight_layout(); fig.savefig(WEB / 'importance_variables.png'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    err = np.abs(pred - yte) * 100
    sc = ax.scatter(Xte.longitude, Xte.latitude, c=err, s=4, cmap='Oranges', vmax=np.percentile(err, 95))
    ax.set(xlabel='Longitude', ylabel='Latitude', title='Erreur absolue par quartier (test)')
    fig.colorbar(sc, ax=ax, label='milliers de $', shrink=.8)
    fig.tight_layout(); fig.savefig(WEB / 'carte_erreurs.png'); plt.close(fig)

    # ─── Export pour la page web ───
    booster = booster_model.get_booster()
    trees = [json.loads(t) for t in booster.get_dump(dump_format='json')]
    cfg = json.loads(booster.save_config())
    base = float(cfg['learner']['learner_model_param']['base_score'].strip('[]'))
    (WEB / 'modele_xgboost.json').write_text(json.dumps({'features': list(X.columns), 'base_score': base, 'trees': trees}, separators=(',', ':')), encoding='utf-8')
    sample = Xte.iloc[:200]
    (WEB / 'verification.json').write_text(json.dumps({'X': sample.values.tolist(), 'y': booster_model.predict(sample).tolist()}), encoding='utf-8')
    medians = {k: float(v) for k, v in X.median().items()}
    (WEB / 'resultats.json').write_text(json.dumps({
        'nettoyage': cleaning, 'validation_croisee': results, 'test': test, 'meilleur': best_name,
        'importance': imp.sort_values(ascending=False).round(4).to_dict(), 'medianes': medians,
        'export': 'XGBoost' if best_name == 'XGBoost' else f'XGBoost (le meilleur en CV était {best_name})',
    }, ensure_ascii=False, indent=1), encoding='utf-8')
    print('Exports écrits.')
    import compacter  # noqa: F401  (format compact pour la page web + carte)


if __name__ == '__main__':
    main()
