// Prédicteur immobilier — inférence XGBoost dans le navigateur (portage exact de engineer() en Python)
(function (root) {
  'use strict';
  const CITIES = { los_angeles: [34.05, -118.24], san_francisco: [37.77, -122.42], san_diego: [32.72, -117.16], sacramento: [38.58, -121.49] };
  const COAST = [[32.53, -117.12], [33.2, -117.4], [33.75, -118.3], [34.0, -118.8], [34.4, -119.7], [34.6, -120.6], [35.4, -120.9], [36.3, -121.9],
    [36.95, -122.0], [37.6, -122.5], [38.3, -123.0], [39.3, -123.8], [40.4, -124.4], [41.75, -124.2]];

  function haversine(la1, lo1, la2, lo2) {
    const p = Math.PI / 180, a = Math.sin((la2 - la1) * p / 2) ** 2 + Math.cos(la1 * p) * Math.cos(la2 * p) * Math.sin((lo2 - lo1) * p / 2) ** 2;
    return 12742 * Math.asin(Math.sqrt(a));
  }

  // d : { MedInc, HouseAge, AveRooms, AveBedrms, AveOccup, Population, Latitude, Longitude }
  function engineer(d) {
    const o = {
      revenu_median: d.MedInc, log_revenu: Math.log1p(d.MedInc), age_logement: d.HouseAge, pieces_par_foyer: d.AveRooms,
      chambres_par_piece: d.AveBedrms / d.AveRooms, habitants_par_foyer: d.AveOccup, population: d.Population,
      latitude: d.Latitude, longitude: d.Longitude,
    };
    for (const [k, [la, lo]] of Object.entries(CITIES)) o['dist_' + k] = haversine(d.Latitude, d.Longitude, la, lo);
    o.dist_grande_ville = Math.min(...Object.keys(CITIES).map(k => o['dist_' + k]));
    o.dist_cote = Math.min(...COAST.map(([la, lo]) => haversine(d.Latitude, d.Longitude, la, lo)));
    o.rotation_45 = d.Latitude + d.Longitude;
    return o;
  }

  // Arbres compactés (entrainement/compacter.py) : [variable, seuil, oui, non, manquant, feuille] par nœud.
  // Règle d'XGBoost : x < seuil → « oui » ; comparaison en float32 comme XGBoost.
  const f32 = Math.fround;
  function predict(model, feats) {
    const x = Array.isArray(feats) ? feats : model.features.map(f => feats[f]);
    const xf = x.map(f32);
    let s = model.base_score;
    for (const [F, T, Y, N, M, V] of model.trees) {
      let i = 0;
      while (F[i] !== -1) { const v = xf[F[i]]; i = Number.isNaN(v) ? M[i] : (v < T[i] ? Y[i] : N[i]); }
      s += V[i];
    }
    return s;
  }
  // Contribution de chaque variable : variation de la prédiction quand on la remplace par la médiane
  function explain(model, feats, medians) {
    const base = predict(model, feats);
    return model.features.map(f => ({ f, delta: base - predict(model, { ...feats, [f]: medians[f] }) }));
  }

  const api = { engineer, predict, explain, haversine };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Immo = api;
})(typeof window !== 'undefined' ? window : globalThis);
