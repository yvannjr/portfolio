// Banc d'essai reproductible : node bench.test.js
const C = require('./crypto.js'), T = require('./textes.js');
let seed = 42; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
const randKey = L => Array.from({ length: L }, () => String.fromCharCode(97 + Math.floor(rnd() * 26))).join('');
// 1) Aller-retour
for (const t of T) { const k = randKey(7); if (C.vigenereDecrypt(C.vigenereEncrypt(t, k), k) !== C.normalize(t)) throw new Error('aller-retour'); }
// 2) César
let ok = 0, n = 0;
for (const t of T) for (let s = 1; s < 26; s++) { n++; if (C.crackCaesar(C.caesarEncrypt(t, s)).shift === s) ok++; }
console.log(`César : ${ok}/${n} décalages retrouvés`);
// 3) Vigenère selon la longueur du texte et de la clé
const all = T.join(' ');
for (const len of [150, 300, 600, 1200]) {
  const row = [];
  for (const L of [3, 5, 8, 12]) {
    let good = 0; const trials = 40;
    for (let i = 0; i < trials; i++) {
      const start = Math.floor(rnd() * (all.length - len * 1.4));
      let chunk = all.slice(start); let letters = 0, cut = 0;
      for (; cut < chunk.length && letters < len; cut++) if (/[a-zA-ZÀ-ÿ]/.test(chunk[cut])) letters++;
      chunk = chunk.slice(0, cut);
      const k = randKey(L); const r = C.crackVigenere(C.vigenereEncrypt(chunk, k));
      if (r.key === k) good++;
    }
    row.push(`clé ${L} : ${Math.round(100 * good / trials)} %`);
  }
  console.log(`Vigenère, ${len} lettres → ${row.join(' · ')}`);
}
