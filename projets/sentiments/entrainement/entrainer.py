"""Analyse de sentiments en français — fine-tuning d'un modèle BERT (DistilCamemBERT) avec PyTorch.

Données : Allociné (critiques de films en français, positives / négatives), jeu public de référence.
  - entraînement : sous-échantillon équilibré (calcul sur processeur, sans GPU) ;
  - évaluation : jeu de test officiel, jamais vu pendant l'entraînement.
Comparaison : une référence classique TF-IDF + régression logistique entraînée sur tout le jeu.
Export : ONNX quantifié int8, exécuté directement dans le navigateur (transformers.js).

Usage : python entrainer.py
"""
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

torch.manual_seed(2026)
torch.set_num_threads(8)
ROOT = Path(__file__).parent
WEB = ROOT.parent
BASE = 'cmarkea/distilcamembert-base'
N_TRAIN, N_TEST, MAXLEN, EPOCHS, BS = 16000, 4000, 160, 2, 16
LABELS = {0: 'négatif', 1: 'positif'}


def log(*a):
    print(*a, flush=True)


def main():
    ds = load_dataset('tblard/allocine')
    train_full, test_full = ds['train'], ds['test']
    rng = np.random.default_rng(2026)

    # ─── Référence : TF-IDF + régression logistique sur les 160 000 critiques ───
    t0 = time.time()
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=400_000, sublinear_tf=True)
    Xtr = vec.fit_transform(train_full['review'])
    lr = LogisticRegression(C=4.0, max_iter=2000)
    lr.fit(Xtr, train_full['label'])
    p_lr = lr.predict(vec.transform(test_full['review']))
    baseline = {'modele': 'TF-IDF + régression logistique', 'exemples_entrainement': len(train_full),
                'precision': float(accuracy_score(test_full['label'], p_lr)), 'f1': float(f1_score(test_full['label'], p_lr)),
                'n_test': len(test_full), 'secondes': round(time.time() - t0)}
    log('Référence :', baseline)

    # ─── Fine-tuning de DistilCamemBERT ───
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=2, id2label=LABELS,
                                                               label2id={v: k for k, v in LABELS.items()})
    idx_tr = rng.choice(len(train_full), N_TRAIN, replace=False)
    idx_te = rng.choice(len(test_full), N_TEST, replace=False)
    sub_tr, sub_te = train_full.select(idx_tr), test_full.select(idx_te)

    def collate(batch):
        enc = tok([b['review'] for b in batch], truncation=True, max_length=MAXLEN, padding=True, return_tensors='pt')
        enc['labels'] = torch.tensor([b['label'] for b in batch])
        return enc

    tl = DataLoader(sub_tr, batch_size=BS, shuffle=True, collate_fn=collate)
    vl = DataLoader(sub_te, batch_size=64, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-5, weight_decay=0.01)
    steps = EPOCHS * len(tl)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    history = []

    def evaluate():
        model.eval()
        preds, ys = [], []
        with torch.no_grad():
            for b in vl:
                ys.append(b.pop('labels'))
                preds.append(model(**b).logits.argmax(-1))
        model.train()
        return torch.cat(ys).numpy(), torch.cat(preds).numpy()

    model.train()
    t0, step = time.time(), 0
    for ep in range(EPOCHS):
        for b in tl:
            loss = model(**b).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 100 == 0:
                log(f'pas {step}/{steps} — perte {loss.item():.4f} — {(time.time() - t0) / 60:.1f} min')
        y, p = evaluate()
        history.append({'epoque': ep + 1, 'precision_test': float(accuracy_score(y, p))})
        log(f'époque {ep + 1} : précision {history[-1]["precision_test"] * 100:.2f} %')
    y, p = evaluate()
    bert = {'modele': 'DistilCamemBERT affiné (fine-tuning)', 'base': BASE, 'exemples_entrainement': N_TRAIN,
            'precision': float(accuracy_score(y, p)), 'f1': float(f1_score(y, p)), 'n_test': N_TEST,
            'matrice_confusion': confusion_matrix(y, p).tolist(), 'historique': history,
            'minutes_entrainement': round((time.time() - t0) / 60, 1), 'longueur_max_tokens': MAXLEN}
    log('BERT :', bert)

    # ─── Export ONNX quantifié pour transformers.js ───
    out = WEB / 'modele'
    tmp = ROOT / 'export_tmp'
    model.save_pretrained(tmp); tok.save_pretrained(tmp)
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    ort = ORTModelForSequenceClassification.from_pretrained(tmp, export=True)
    ort.save_pretrained(tmp / 'onnx_fp32')
    q = ORTQuantizer.from_pretrained(tmp / 'onnx_fp32')
    q.quantize(save_dir=tmp / 'onnx_q', quantization_config=AutoQuantizationConfig.avx2(is_static=False, per_channel=False))
    (out / 'onnx').mkdir(parents=True, exist_ok=True)
    shutil.copy(tmp / 'onnx_q' / 'model_quantized.onnx', out / 'onnx' / 'model_quantized.onnx')
    for f in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']:
        if (tmp / f).exists():
            shutil.copy(tmp / f, out / f)
    (WEB / 'resultats.json').write_text(json.dumps({'reference': baseline, 'bert': bert}, ensure_ascii=False, indent=1), encoding='utf-8')
    log('Export terminé :', sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) // 1_000_000, 'Mo')


if __name__ == '__main__':
    main()
