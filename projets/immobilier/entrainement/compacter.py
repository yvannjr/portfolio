"""Compacte le modèle XGBoost (format get_dump JSON) en tableaux plats pour la page web, et exporte la carte."""
import json
from pathlib import Path
import numpy as np
from sklearn.datasets import fetch_california_housing

WEB = Path(__file__).parent.parent
m = json.loads((WEB / 'modele_xgboost.json').read_text(encoding='utf-8'))
if 'trees' in m and m['trees'] and isinstance(m['trees'][0], dict) and 'nodeid' in m['trees'][0]:
    idx = {f: i for i, f in enumerate(m['features'])}
    out = []
    for tree in m['trees']:
        nodes = {}
        def walk(n):
            nodes[n['nodeid']] = n
            for c in n.get('children', []): walk(c)
        walk(tree)
        n = max(nodes) + 1
        f, t, y, no, mi, v = [-1] * n, [0.0] * n, [-1] * n, [-1] * n, [-1] * n, [0.0] * n
        for k, nd in nodes.items():
            if 'leaf' in nd: v[k] = float(np.float32(nd['leaf']))
            else: f[k], t[k], y[k], no[k], mi[k] = idx[nd['split']], float(np.float32(nd['split_condition'])), nd['yes'], nd['no'], nd['missing']
        out.append([f, t, y, no, mi, v])
    m['trees'] = out
    (WEB / 'modele_xgboost.json').write_text(json.dumps(m, separators=(',', ':')), encoding='utf-8')
d = fetch_california_housing(as_frame=True).frame
d = d[d.MedHouseVal < 5.0].sample(7000, random_state=1)
(WEB / 'carte.json').write_text(json.dumps(d[['Latitude', 'Longitude', 'MedHouseVal']].round(3).values.tolist(), separators=(',', ':')), encoding='utf-8')
print('ok', (WEB / 'modele_xgboost.json').stat().st_size // 1000, 'ko')
