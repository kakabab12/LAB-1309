#!/usr/bin/env python
"""
전환 이후 성공 판정기(가치 함수) 학습 — V-GPS / Q-Planning 의 1080 Ti 축소판.

입력 (switch_experiment.py --log-value 로 모은 것)
  feat   : SmolVLA 가 동작을 만들 때 이미 계산한 prefix 특징 평균 (이미지 + 지시 + 상태, 960차원)
  state  : 끝단 위치 3 + 쿼터니언 4 + 그리퍼 2
  chunk  : 그때 실행한 동작 앞 10스텝 (70차원)
정답
  B 구간의 결정 → 결국 B 성공했나 / A 재개 구간의 결정 → 결국 A 재개 성공했나

두 모델을 같이 학습해 비교한다
  V(상황)       : feat + state 만
  Q(상황, 동작) : feat + state + chunk
Q 가 V 보다 확실히 낫지 않으면 "같은 상황에서 어떤 동작 후보가 나은지"를 구분하지 못한다는 뜻 →
후보 중 고르기(bon/vbon)는 효과가 없을 것.

검증은 에피소드 단위로 나눈다 (같은 에피소드의 결정들이 학습·검증에 섞이면 답을 외움).

사용법:  python train_value.py --data outputs/value_data/value --out outputs/value_model
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", default="outputs/value_model")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load(dirs):
    X_feat, X_state, X_chunk, y, group = [], [], [], [], []
    g = 0
    for d in dirs:
        for f in sorted(Path(d).glob("*.npz")):
            z = np.load(f, allow_pickle=True)
            b_end = int(z["b_end"])
            for i, step in enumerate(z["step"]):
                label = bool(z["b_success"]) if (b_end < 0 or step < b_end) else bool(z["a_resume_success"])
                X_feat.append(z["feat"][i].astype(np.float32))
                X_state.append(z["state"][i])
                X_chunk.append(z["chunk"][i].reshape(-1))
                y.append(float(label))
                group.append(g)
            g += 1
    return (np.stack(X_feat), np.stack(X_state), np.stack(X_chunk), np.array(y, np.float32),
            np.array(group), g)


class MLP(nn.Module):
    def __init__(self, d_in, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def auc(y, s):
    """순위 기반 AUC (0.5 = 무작위, 1.0 = 완벽)."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(X, y, tr, va, args, name):
    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = MLP(X.shape[1], args.hidden).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=1e-3)
    pos_w = torch.tensor((1 - y[tr].mean()) / max(y[tr].mean(), 1e-3), device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.tensor(X[tr], device=dev), torch.tensor(y[tr], device=dev)
    Xv = torch.tensor(X[va], device=dev)
    best, best_state, hist = -1, None, []
    for ep in range(args.epochs):
        m.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = lossf(m(Xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            sv = m(Xv).cpu().numpy()
        a = auc(y[va], sv)
        hist.append(a)
        if a > best:
            best, best_state = a, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    print(f"{name:14s} 검증 AUC 최고 {best:.3f} (마지막 {hist[-1]:.3f})", flush=True)
    return m, best


def main():
    a = parse_args()
    feat, state, chunk, y, group, n_ep = load(a.data)
    print(f"에피소드 {n_ep}, 결정 {len(y)}, 성공 라벨 비율 {y.mean():.2f}")
    rng = np.random.default_rng(a.seed)
    val_eps = set(rng.choice(n_ep, max(1, int(n_ep * a.val_frac)), replace=False).tolist())
    va = np.array([g in val_eps for g in group]); tr = ~va
    Xv = np.concatenate([feat, state], 1)
    Xq = np.concatenate([feat, state, chunk], 1)
    Xc = np.concatenate([state, chunk], 1)
    _, auc_v = fit(Xv, y, tr, va, a, "V(상황)")
    mq, auc_q = fit(Xq, y, tr, va, a, "Q(상황,동작)")
    _, auc_c = fit(Xc, y, tr, va, a, "상태+동작만")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": mq.state_dict(), "d_in": Xq.shape[1], "hidden": a.hidden}, out / "q_model.pt")
    res = {"episodes": n_ep, "decisions": int(len(y)), "pos_rate": float(y.mean()),
           "auc_V": auc_v, "auc_Q": auc_q, "auc_state_chunk": auc_c,
           "q_minus_v": auc_q - auc_v}
    (out / "value_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
    print(json.dumps(res, ensure_ascii=False))
    print("해석: Q 가 V 보다 0.03 이상 높아야 '동작 후보를 보고 구분할 수 있다'고 볼 만함")


if __name__ == "__main__":
    main()
