"""Vision : reconnaissance de chiffres manuscrits — entraînement du réseau convolutif (PyTorch).

- Données : MNIST (60 000 images d'entraînement, 10 000 de test, jamais vues à l'entraînement).
- Augmentation : petites rotations, translations, zooms et variations d'épaisseur du trait, pour que
  le modèle reconnaisse aussi les chiffres dessinés à la souris ou au doigt (pas seulement MNIST).
- Architecture : 3 blocs convolutifs (Conv-BatchNorm-ReLU ×2 + MaxPool) puis une couche dense.
- Export : ONNX (exécuté dans le navigateur avec onnxruntime-web) + métriques de test en JSON.

Usage : python entrainer.py
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

torch.manual_seed(2026)
torch.set_num_threads(8)
ROOT = Path(__file__).parent
WEB = ROOT.parent


class Thicken(object):
    """Épaissit le trait une fois sur quatre (simule un feutre, la souris ou le doigt)."""
    def __call__(self, x):
        if torch.rand(1).item() < 0.25:
            return F.max_pool2d(x.unsqueeze(0), 3, 1, 1).squeeze(0)
        return x


train_tf = transforms.Compose([
    transforms.RandomAffine(degrees=12, translate=(0.12, 0.12), scale=(0.8, 1.15), shear=8),
    transforms.ToTensor(),
    Thicken(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
test_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.features = nn.Sequential(block(1, 32), block(32, 64), nn.Conv2d(64, 128, 3, bias=False),
                                      nn.BatchNorm2d(128), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 5 * 5, 128), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(128, 10))

    def forward(self, x):
        return self.head(self.features(x))


def evaluate(model, loader):
    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x).argmax(1))
            ys.append(y)
    p, y = torch.cat(preds).numpy(), torch.cat(ys).numpy()
    cm = np.zeros((10, 10), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    return (p == y).mean(), cm


def main(epochs=8):
    tr = datasets.MNIST(ROOT / 'data', train=True, download=True, transform=train_tf)
    te = datasets.MNIST(ROOT / 'data', train=False, download=True, transform=test_tf)
    tl = torch.utils.data.DataLoader(tr, batch_size=128, shuffle=True, num_workers=0)
    vl = torch.utils.data.DataLoader(te, batch_size=1000)
    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=epochs * len(tl))
    history = []
    for ep in range(epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y in tl:
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
        acc, _ = evaluate(model, vl)
        history.append({'epoch': ep + 1, 'loss': tot / len(tr), 'test_accuracy': float(acc)})
        print(f'époque {ep + 1}/{epochs} — perte {tot / len(tr):.4f} — précision test {acc * 100:.2f} % ({time.time() - t0:.0f} s)', flush=True)
    acc, cm = evaluate(model, vl)
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), WEB / 'modele.onnx', input_names=['image'],
                      output_names=['logits'], opset_version=17, dynamo=False)
    errors = [{'vrai': int(i), 'predit': int(j), 'nombre': int(cm[i, j])} for i in range(10) for j in range(10) if i != j and cm[i, j]]
    errors.sort(key=lambda e: -e['nombre'])
    (WEB / 'metriques.json').write_text(json.dumps({
        'jeu_de_test': 'MNIST test (10 000 images jamais vues)',
        'precision': float(acc), 'erreurs': int(cm.sum() - np.trace(cm)), 'matrice_confusion': cm.tolist(),
        'confusions_frequentes': errors[:6], 'historique': history,
        'parametres': int(sum(p.numel() for p in model.parameters())),
    }, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'Précision finale sur 10 000 images de test : {acc * 100:.2f} %')


if __name__ == '__main__':
    main()
