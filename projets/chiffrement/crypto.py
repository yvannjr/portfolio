"""Chiffrements de César et de Vigenère, et leur cryptanalyse (version Python de référence).

Même algorithme que crypto.js (utilisé par la page web) :
  - César : test du χ² sur les 26 décalages ;
  - Vigenère : longueur de clé par maximum de vraisemblance pénalisé (critère de type BIC),
    puis décalage de chaque colonne par maximum de vraisemblance.

Usage :  python crypto.py        (lance les tests)
"""
import math
import random
import unicodedata

FREQ_FR = {
    'a': 7.636, 'b': 0.901, 'c': 3.260, 'd': 3.669, 'e': 14.715, 'f': 1.066, 'g': 0.866, 'h': 0.737, 'i': 7.529,
    'j': 0.613, 'k': 0.074, 'l': 5.456, 'm': 2.968, 'n': 7.095, 'o': 5.796, 'p': 2.521, 'q': 1.362, 'r': 6.693,
    's': 7.948, 't': 7.244, 'u': 6.311, 'v': 1.838, 'w': 0.049, 'x': 0.427, 'y': 0.128, 'z': 0.326,
}
ALPHA = 'abcdefghijklmnopqrstuvwxyz'
EXPECTED = [FREQ_FR[c] / 100 for c in ALPHA]
LOG = [math.log(p) for p in EXPECTED]


def normalize(text: str) -> str:
    text = text.replace('œ', 'oe').replace('Œ', 'OE').replace('æ', 'ae').replace('Æ', 'AE')
    return ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')


def letters_only(text: str) -> str:
    return ''.join(c for c in normalize(text).lower() if 'a' <= c <= 'z')


def _shift(text: str, shift_at) -> str:
    out, k = [], 0
    for ch in normalize(text):
        if 'a' <= ch <= 'z' or 'A' <= ch <= 'Z':
            base = ord('A') if ch <= 'Z' else ord('a')
            out.append(chr(base + (ord(ch) - base + shift_at(k)) % 26))
            k += 1
        else:
            out.append(ch)
    return ''.join(out)


def caesar_encrypt(text, s): return _shift(text, lambda i: s)
def caesar_decrypt(text, s): return _shift(text, lambda i: -s)


def _key(key):
    k = letters_only(key)
    if not k:
        raise ValueError('La clé doit contenir au moins une lettre.')
    return k


def vigenere_encrypt(text, key):
    k = _key(key)
    return _shift(text, lambda i: ord(k[i % len(k)]) - 97)


def vigenere_decrypt(text, key):
    k = _key(key)
    return _shift(text, lambda i: -(ord(k[i % len(k)]) - 97))


def counts(letters):
    c = [0] * 26
    for ch in letters:
        c[ord(ch) - 97] += 1
    return c


def chi_squared(letters):
    n = len(letters)
    c = counts(letters)
    return sum((c[i] - EXPECTED[i] * n) ** 2 / (EXPECTED[i] * n) for i in range(26))


def crack_caesar(text):
    letters = letters_only(text)
    scores = [(chi_squared(''.join(ALPHA[(ord(ch) - 97 - s) % 26] for ch in letters)), s) for s in range(26)]
    return min(scores)[1]


def _best_shift(col):
    c = counts(col)
    return max(((sum(c[i] * LOG[(i - s) % 26] for i in range(26) if c[i]), s) for s in range(26)))


def crack_vigenere(text, max_len=20):
    letters = letters_only(text)
    if len(letters) < 40:
        raise ValueError('Texte trop court (40 lettres minimum).')
    max_len = max(1, min(max_len, len(letters) // 8))
    penalty = math.log(26) + 0.5 * math.log(len(letters))
    best = None
    for L in range(1, max_len + 1):
        cols = [_best_shift(letters[i::L]) for i in range(L)]
        score = sum(ll for ll, _ in cols) - penalty * L
        if best is None or score > best[0]:
            best = (score, ''.join(ALPHA[s] for _, s in cols))
    key = best[1]
    for p in range(1, len(key)):
        if len(key) % p == 0 and key[:p] * (len(key) // p) == key:
            return key[:p]
    return key


if __name__ == '__main__':
    texte = ("La cryptographie classique repose sur des idées simples. César décalait chaque lettre de son message "
             "d'un nombre fixe de positions dans l'alphabet. Plus tard, le chiffrement de Vigenère utilisa une clé "
             "composée de plusieurs lettres, ce qui rendait l'analyse des fréquences beaucoup plus délicate.")
    assert vigenere_decrypt(vigenere_encrypt(texte, 'ufhb'), 'ufhb') == normalize(texte)
    assert all(crack_caesar(caesar_encrypt(texte, s)) == s for s in range(26))
    rng = random.Random(1)
    ok = 0
    for _ in range(50):
        key = ''.join(rng.choice(ALPHA) for _ in range(rng.randint(3, 6)))
        ok += crack_vigenere(vigenere_encrypt(texte, key)) == key
    print(f'César : 26/26 décalages retrouvés · Vigenère : {ok}/50 clés retrouvées')
