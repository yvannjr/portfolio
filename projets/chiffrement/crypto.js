// Chiffrements classiques et cryptanalyse (César, Vigenère) — Yvann Junior Zobo
// Module pur : utilisable dans le navigateur et dans Node (tests).
(function (root) {
  'use strict';

  // Fréquences des lettres en français (%), corpus de référence (Wikipédia, « Fréquence d'apparition des lettres »)
  const FREQ_FR = {
    a: 7.636, b: 0.901, c: 3.260, d: 3.669, e: 14.715, f: 1.066, g: 0.866, h: 0.737, i: 7.529,
    j: 0.613, k: 0.074, l: 5.456, m: 2.968, n: 7.095, o: 5.796, p: 2.521, q: 1.362, r: 6.693,
    s: 7.948, t: 7.244, u: 6.311, v: 1.838, w: 0.049, x: 0.427, y: 0.128, z: 0.326,
  };
  const ALPHA = 'abcdefghijklmnopqrstuvwxyz';
  const EXPECTED = ALPHA.split('').map(c => FREQ_FR[c] / 100);
  const IC_FR = EXPECTED.reduce((s, p) => s + p * p, 0); // ≈ 0.0778
  const IC_RANDOM = 1 / 26;                               // ≈ 0.0385

  // Retire les accents (é → e, ç → c, œ → oe) pour travailler sur l'alphabet latin de 26 lettres
  function normalize(text) {
    return String(text).replace(/œ/g, 'oe').replace(/Œ/g, 'OE').replace(/æ/g, 'ae').replace(/Æ/g, 'AE')
      .normalize('NFD').replace(/[̀-ͯ]/g, '');
  }
  const lettersOnly = text => normalize(text).toLowerCase().replace(/[^a-z]/g, '');
  const mod = (n, m) => ((n % m) + m) % m;

  // Décale chaque lettre en conservant la casse, la ponctuation et les espaces
  function shiftText(text, shiftAt) {
    let k = 0;
    return normalize(text).replace(/[a-zA-Z]/g, ch => {
      const base = ch <= 'Z' ? 65 : 97;
      const s = shiftAt(k++);
      return String.fromCharCode(base + mod(ch.charCodeAt(0) - base + s, 26));
    });
  }

  const caesarEncrypt = (t, s) => shiftText(t, () => s);
  const caesarDecrypt = (t, s) => shiftText(t, () => -s);

  function cleanKey(key) {
    const k = lettersOnly(key);
    if (!k) throw new Error('La clé doit contenir au moins une lettre.');
    return k;
  }
  const vigenereEncrypt = (t, key) => { const k = cleanKey(key); return shiftText(t, i => k.charCodeAt(i % k.length) - 97); };
  const vigenereDecrypt = (t, key) => { const k = cleanKey(key); return shiftText(t, i => -(k.charCodeAt(i % k.length) - 97)); };

  function counts(letters) {
    const c = new Array(26).fill(0);
    for (const ch of letters) c[ch.charCodeAt(0) - 97]++;
    return c;
  }

  // χ² entre les fréquences observées et les fréquences du français
  function chiSquared(letters) {
    const n = letters.length;
    if (!n) return Infinity;
    const c = counts(letters);
    let chi = 0;
    for (let i = 0; i < 26; i++) { const e = EXPECTED[i] * n; chi += (c[i] - e) ** 2 / e; }
    return chi;
  }

  // Indice de coïncidence (Friedman)
  function indexOfCoincidence(letters) {
    const n = letters.length;
    if (n < 2) return 0;
    return counts(letters).reduce((s, x) => s + x * (x - 1), 0) / (n * (n - 1));
  }

  // Attaque de César : on teste les 26 décalages et on garde le χ² le plus faible
  function crackCaesar(text) {
    const letters = lettersOnly(text);
    const scores = [];
    for (let s = 0; s < 26; s++) {
      const dec = letters.replace(/[a-z]/g, ch => ALPHA[mod(ch.charCodeAt(0) - 97 - s, 26)]);
      scores.push({ shift: s, chi: chiSquared(dec) });
    }
    const ranked = [...scores].sort((a, b) => a.chi - b.chi);
    const best = ranked[0];
    return { shift: best.shift, plaintext: caesarDecrypt(text, best.shift), scores, margin: ranked[1].chi / best.chi };
  }

  // Méthode de Kasiski : distances entre répétitions de trigrammes → diviseurs fréquents
  function kasiski(letters, maxLen) {
    const pos = new Map();
    for (let i = 0; i + 3 <= letters.length; i++) {
      const tri = letters.slice(i, i + 3);
      if (!pos.has(tri)) pos.set(tri, []);
      pos.get(tri).push(i);
    }
    const votes = new Array(maxLen + 1).fill(0);
    for (const list of pos.values()) {
      for (let i = 1; i < list.length; i++) {
        const d = list[i] - list[i - 1];
        for (let L = 2; L <= maxLen; L++) if (d % L === 0) votes[L]++;
      }
    }
    return votes;
  }

  function columns(letters, L) {
    const cols = Array.from({ length: L }, () => []);
    for (let i = 0; i < letters.length; i++) cols[i % L].push(letters[i]);
    return cols.map(c => c.join(''));
  }

  // Attaque de Vigenère : longueur de clé (IC de Friedman + Kasiski), puis χ² colonne par colonne
  function crackVigenere(text, maxLen = 20) {
    const letters = lettersOnly(text);
    if (letters.length < 40) throw new Error('Texte trop court : il faut au moins 40 lettres pour une attaque fiable.');
    maxLen = Math.max(1, Math.min(maxLen, Math.floor(letters.length / 8)));
    const kas = kasiski(letters, maxLen);
    const lengths = [];
    for (let L = 1; L <= maxLen; L++) {
      const ic = columns(letters, L).reduce((s, c) => s + indexOfCoincidence(c), 0) / L;
      lengths.push({ length: L, ic, kasiski: kas[L] || 0 });
    }
    // Choix de la longueur : pour chaque longueur L, on retrouve la meilleure clé colonne par colonne
    // (vraisemblance maximale selon les fréquences du français), puis on pénalise chaque lettre de clé
    // supplémentaire (critère de type BIC) pour ne pas « surapprendre » le bruit avec une clé trop longue.
    const LOG = EXPECTED.map(p => Math.log(p));
    const colBest = col => {
      const c = counts(col); let bestS = 0, bestLL = -Infinity;
      for (let s = 0; s < 26; s++) {
        let ll = 0;
        for (let i = 0; i < 26; i++) if (c[i]) ll += c[i] * LOG[mod(i - s, 26)];
        if (ll > bestLL) { bestLL = ll; bestS = s; }
      }
      return { shift: bestS, ll: bestLL };
    };
    const penalty = Math.log(26) + 0.5 * Math.log(letters.length);
    let best = null;
    for (const l of lengths) {
      const cols = columns(letters, l.length).map(colBest);
      l.score = cols.reduce((s, c) => s + c.ll, 0) - penalty * l.length;
      if (!best || l.score > best.score) best = { key: cols.map(c => ALPHA[c.shift]).join(''), score: l.score };
    }
    const threshold = null;
    // Une clé « abcabc » est en réalité « abc » : on la réduit à sa période minimale.
    let key = best.key;
    for (let p = 1; p < key.length; p++) {
      if (key.length % p === 0 && key.slice(0, p).repeat(key.length / p) === key) { key = key.slice(0, p); break; }
    }
    return { key, keyLength: key.length, plaintext: vigenereDecrypt(text, key), lengths, threshold, icFr: IC_FR, icRandom: IC_RANDOM };
  }

  const api = { FREQ_FR, IC_FR, IC_RANDOM, normalize, lettersOnly, caesarEncrypt, caesarDecrypt, vigenereEncrypt, vigenereDecrypt,
    chiSquared, indexOfCoincidence, crackCaesar, crackVigenere, kasiski };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Crypto2 = api;
})(typeof window !== 'undefined' ? window : globalThis);
