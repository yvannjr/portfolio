// Tests : node algos.test.js
const A = require('./algos.js');
let seed = 3; const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
for (const key of Object.keys(A.SORTS)) for (const kind of ['random', 'sorted', 'reversed', 'nearly', 'few']) for (const n of [0, 1, 2, 7, 50, 301]) {
  const arr = A.makeArray(n, kind, rnd), want = arr.slice().sort((a, b) => a - b), got = A.measure(key, arr).sorted;
  if (JSON.stringify(got) !== JSON.stringify(want)) { console.error('ÉCHEC', key, kind, n); process.exit(1); }
}
for (const n of [1, 10, 100]) { const a = A.makeArray(n, 'sorted'); for (const x of [1, n, Math.ceil(n / 2), 0, n + 1]) {
  const run = g => { let r; while (!(r = g.next()).done); return r.value; };
  const want = a.indexOf(x); if (run(A.binarySearch(a, x)) !== want || run(A.linearSearch(a, x)) !== want) { console.error('ÉCHEC recherche', n, x); process.exit(1); } } }
console.log('Tous les tris et recherches sont corrects (6 tris × 5 types × 6 tailles).');
const pts = k => [100, 200, 400, 800, 1600].map(n => ({ n, y: A.measure(k, A.makeArray(n, 'random', rnd)).cmp }));
for (const k of Object.keys(A.SORTS)) { const p = pts(k); const q = A.fit(p, n => n * n), l = A.fit(p, n => n * Math.log2(n));
  console.log(k.padEnd(10), 'R² n² =', q.r2.toFixed(3), ' R² n log n =', l.r2.toFixed(3)); }
