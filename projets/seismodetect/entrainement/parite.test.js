// Vérifie que seismo.js (navigateur) calcule les mêmes caractéristiques et probabilités que Python.
// Usage : node parite.test.js   (après entrainer.py)
const S = require('../seismo.js'), M = require('../modele.json'), P = require('./parite.json');
let maxRel = 0, maxP = 0;
P.raw.forEach((x, i) => {
  const r = S.analyse(x, M);
  r.features.forEach((v, k) => { const ref = P.features[i][k]; maxRel = Math.max(maxRel, Math.abs(v - ref) / (Math.abs(ref) + 1e-6)); });
  maxP = Math.max(maxP, Math.abs(r.proba - P.proba[i]));
});
console.log(`${P.raw.length} fenêtres — écart relatif max des caractéristiques : ${maxRel.toExponential(2)} ; écart max de probabilité : ${maxP.toExponential(2)}`);
process.exit(maxP < 1e-3 ? 0 : 1);
