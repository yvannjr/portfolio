// Algorithmes de tri et de recherche instrumentés — Yvann Junior Zobo
// Chaque algorithme est un générateur qui « annonce » ses opérations (comparaison, échange, écriture),
// ce qui permet à la fois l'animation pas à pas et le comptage exact des opérations.
(function (root) {
  'use strict';

  function* bubble(a) {
    const n = a.length;
    for (let i = 0; i < n - 1; i++) {
      let swapped = false;
      for (let j = 0; j < n - 1 - i; j++) {
        yield { t: 'cmp', i: j, j: j + 1 };
        if (a[j] > a[j + 1]) { [a[j], a[j + 1]] = [a[j + 1], a[j]]; swapped = true; yield { t: 'swap', i: j, j: j + 1 }; }
      }
      yield { t: 'done', i: n - 1 - i };
      if (!swapped) break;
    }
  }

  function* insertion(a) {
    for (let i = 1; i < a.length; i++) {
      const x = a[i]; let j = i - 1;
      while (j >= 0) {
        yield { t: 'cmp', i: j, j: j + 1 };
        if (a[j] <= x) break;
        a[j + 1] = a[j]; yield { t: 'set', i: j + 1 }; j--;
      }
      a[j + 1] = x; yield { t: 'set', i: j + 1 };
    }
  }

  function* selection(a) {
    const n = a.length;
    for (let i = 0; i < n - 1; i++) {
      let m = i;
      for (let j = i + 1; j < n; j++) { yield { t: 'cmp', i: m, j }; if (a[j] < a[m]) m = j; }
      if (m !== i) { [a[i], a[m]] = [a[m], a[i]]; yield { t: 'swap', i, j: m }; }
      yield { t: 'done', i };
    }
  }

  function* merge(a) {
    const tmp = a.slice();
    function* rec(lo, hi) {
      if (hi - lo < 1) return;
      const mid = (lo + hi) >> 1;
      yield* rec(lo, mid); yield* rec(mid + 1, hi);
      let i = lo, j = mid + 1, k = lo;
      while (i <= mid && j <= hi) { yield { t: 'cmp', i, j }; tmp[k++] = a[i] <= a[j] ? a[i++] : a[j++]; }
      while (i <= mid) tmp[k++] = a[i++];
      while (j <= hi) tmp[k++] = a[j++];
      for (k = lo; k <= hi; k++) { a[k] = tmp[k]; yield { t: 'set', i: k }; }
    }
    yield* rec(0, a.length - 1);
  }

  // Tri rapide : pivot « médiane de trois » pour éviter le pire cas O(n²) sur les tableaux déjà triés
  function* quick(a) {
    function* part(lo, hi) {
      const mid = (lo + hi) >> 1;
      yield { t: 'cmp', i: lo, j: mid }; if (a[mid] < a[lo]) { [a[mid], a[lo]] = [a[lo], a[mid]]; yield { t: 'swap', i: lo, j: mid }; }
      yield { t: 'cmp', i: lo, j: hi }; if (a[hi] < a[lo]) { [a[hi], a[lo]] = [a[lo], a[hi]]; yield { t: 'swap', i: lo, j: hi }; }
      yield { t: 'cmp', i: mid, j: hi }; if (a[mid] < a[hi]) { [a[mid], a[hi]] = [a[hi], a[mid]]; yield { t: 'swap', i: mid, j: hi }; }
      const p = a[hi]; let i = lo;
      for (let j = lo; j < hi; j++) {
        yield { t: 'cmp', i: j, j: hi };
        if (a[j] < p) { if (i !== j) { [a[i], a[j]] = [a[j], a[i]]; yield { t: 'swap', i, j }; } i++; }
      }
      if (i !== hi) { [a[i], a[hi]] = [a[hi], a[i]]; yield { t: 'swap', i, j: hi }; }
      return i;
    }
    function* rec(lo, hi) {
      if (lo >= hi) { if (lo === hi) yield { t: 'done', i: lo }; return; }
      const p = yield* part(lo, hi);
      yield { t: 'done', i: p };
      yield* rec(lo, p - 1); yield* rec(p + 1, hi);
    }
    yield* rec(0, a.length - 1);
  }

  function* heap(a) {
    const n = a.length;
    function* sift(i, size) {
      while (true) {
        const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < size) { yield { t: 'cmp', i: l, j: m }; if (a[l] > a[m]) m = l; }
        if (r < size) { yield { t: 'cmp', i: r, j: m }; if (a[r] > a[m]) m = r; }
        if (m === i) return;
        [a[i], a[m]] = [a[m], a[i]]; yield { t: 'swap', i, j: m }; i = m;
      }
    }
    for (let i = (n >> 1) - 1; i >= 0; i--) yield* sift(i, n);
    for (let end = n - 1; end > 0; end--) {
      [a[0], a[end]] = [a[end], a[0]]; yield { t: 'swap', i: 0, j: end }; yield { t: 'done', i: end };
      yield* sift(0, end);
    }
  }

  function* linearSearch(a, x) {
    for (let i = 0; i < a.length; i++) { yield { t: 'cmp', i }; if (a[i] === x) { yield { t: 'found', i }; return i; } }
    yield { t: 'notfound' }; return -1;
  }
  function* binarySearch(a, x) {
    let lo = 0, hi = a.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      yield { t: 'range', lo, hi, mid }; yield { t: 'cmp', i: mid };
      if (a[mid] === x) { yield { t: 'found', i: mid }; return mid; }
      if (a[mid] < x) lo = mid + 1; else hi = mid - 1;
    }
    yield { t: 'notfound' }; return -1;
  }

  const SORTS = {
    bubble: { name: 'Tri à bulles', fn: bubble, best: 'O(n)', avg: 'O(n²)', worst: 'O(n²)', space: 'O(1)', stable: true },
    insertion: { name: 'Tri par insertion', fn: insertion, best: 'O(n)', avg: 'O(n²)', worst: 'O(n²)', space: 'O(1)', stable: true },
    selection: { name: 'Tri par sélection', fn: selection, best: 'O(n²)', avg: 'O(n²)', worst: 'O(n²)', space: 'O(1)', stable: false },
    merge: { name: 'Tri fusion', fn: merge, best: 'O(n log n)', avg: 'O(n log n)', worst: 'O(n log n)', space: 'O(n)', stable: true },
    quick: { name: 'Tri rapide', fn: quick, best: 'O(n log n)', avg: 'O(n log n)', worst: 'O(n²)', space: 'O(log n)', stable: false },
    heap: { name: 'Tri par tas', fn: heap, best: 'O(n log n)', avg: 'O(n log n)', worst: 'O(n log n)', space: 'O(1)', stable: false },
  };

  // Exécute un tri sans animation et compte ses opérations
  function measure(key, arr) {
    const a = arr.slice(); let cmp = 0, writes = 0;
    for (const op of SORTS[key].fn(a)) { if (op.t === 'cmp') cmp++; else if (op.t === 'swap') writes += 2; else if (op.t === 'set') writes++; }
    return { cmp, writes, sorted: a };
  }

  function makeArray(n, kind, rnd = Math.random) {
    const a = Array.from({ length: n }, (_, i) => i + 1);
    if (kind === 'reversed') return a.reverse();
    if (kind === 'sorted') return a;
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
    if (kind === 'nearly') { a.sort((x, y) => x - y); for (let k = 0; k < Math.max(1, n / 20); k++) { const i = Math.floor(rnd() * n), j = Math.floor(rnd() * n); [a[i], a[j]] = [a[j], a[i]]; } }
    if (kind === 'few') for (let i = 0; i < n; i++) a[i] = 1 + (a[i] % 5) * Math.ceil(n / 5);
    return a;
  }

  // Ajuste c tel que comparaisons ≈ c·f(n) (moindres carrés) et renvoie le R² de l'ajustement
  function fit(points, f) {
    const num = points.reduce((s, p) => s + p.y * f(p.n), 0), den = points.reduce((s, p) => s + f(p.n) ** 2, 0);
    const c = num / den, mean = points.reduce((s, p) => s + p.y, 0) / points.length;
    const ssr = points.reduce((s, p) => s + (p.y - c * f(p.n)) ** 2, 0), sst = points.reduce((s, p) => s + (p.y - mean) ** 2, 0);
    return { c, r2: 1 - ssr / sst };
  }

  const api = { SORTS, measure, makeArray, fit, linearSearch, binarySearch };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.Algos = api;
})(typeof window !== 'undefined' ? window : globalThis);
