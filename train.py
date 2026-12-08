"""수집한 인 데이터로 분류기 학습 (넘파이 MLP, 추가 패키지 불필요)

    python train.py
    python train.py --epochs 120 --aug 4

검증: 인마다 녹화가 2회 이상이면 마지막 녹화 1개를 검증용으로 빼서
'처음 보는 녹화'에 대한 정확도를 보여줍니다. 그 후 전체 데이터로 다시 학습해 저장합니다.
"""
import argparse
import glob
import os

import numpy as np

import common as C


def load_sessions():
    sessions = []  # (label_idx, lms, present, path)
    labels = []
    for sid in C.SEAL_IDS:
        files = sorted(glob.glob(os.path.join(C.DATA_DIR, sid, "*.npz")))
        if not files:
            continue
        labels.append(sid)
        for f in files:
            with np.load(f) as d:
                sessions.append((sid, d["lms"].astype(np.float32), d["present"].astype(np.float32), f))
    return labels, sessions


def build(sessions, labels, aug, rng):
    X, y = [], []
    li = {s: i for i, s in enumerate(labels)}
    for sid, lms, pres, _ in sessions:
        for k in range(len(pres)):
            X.append(C.featurize(lms[k], pres[k])); y.append(li[sid])
            for _ in range(aug):
                X.append(C.featurize(C.augment(lms[k], pres[k], rng), pres[k])); y.append(li[sid])
    return np.array(X, np.float32), np.array(y, np.int64)


def train_model(X, y, n_cls, epochs, seed):
    m = C.MLP([X.shape[1], 256, 128, n_cls], seed=seed)
    m.mean = X.mean(axis=0)
    m.std = X.std(axis=0) + 1e-3
    Xn = (X - m.mean) / m.std
    cnt = np.bincount(y, minlength=n_cls).astype(np.float32)
    cw = (cnt.sum() / (n_cls * np.maximum(cnt, 1)))
    m.fit(Xn, y, epochs=epochs, class_weight=cw, seed=seed)
    return m


def report(m, X, y, labels):
    p = m.predict_proba(X).argmax(axis=1)
    acc = (p == y).mean()
    n = len(labels)
    cm = np.zeros((n, n), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    print(f"\n검증 정확도: {acc * 100:.1f}%  ({len(y)} 프레임)")
    w = max(len(C.SEAL_NAME[s]) for s in labels) * 2 + 2
    print("혼동행렬 (행=정답, 열=예측)")
    print(" " * w + " ".join(f"{i:>5d}" for i in range(n)))
    for i, s in enumerate(labels):
        name = f"{i} {C.SEAL_NAME[s]}"
        print(name + " " * max(1, w - len(name) * 2 + 2) + " ".join(f"{v:>5d}" for v in cm[i]) +
              f"   {cm[i, i] / max(1, cm[i].sum()) * 100:5.1f}%")
    return acc


def _nn_dist(A, B, chunk=512):
    """A의 각 행에서 B까지 가장 가까운 거리"""
    out = np.empty(len(A), np.float32)
    b2 = (B * B).sum(axis=1)
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        d2 = (a * a).sum(axis=1)[:, None] + b2[None, :] - 2 * a @ B.T
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0))
    return out


def calibrate(m, sessions, labels, rng, margin=1.3, n_protos=400):
    """'학습한 인과 얼마나 비슷한가' 기준 만들기.

    인마다 대표 샘플(prototype)을 저장하고, 허용 거리 = (처음 보는 녹화의 프레임이
    대표 샘플까지 떨어진 거리의 95백분위) x margin 으로 정합니다.
    녹화가 1회뿐인 인은 녹화를 앞/뒤 절반으로 나눠 서로 비교합니다.
    실행 시 이 거리를 넘으면 확신도가 높아도 '낯선 자세'로 버립니다.
    """
    feats = {}
    for sid, lms, pres, _ in sessions:
        F = np.array([C.featurize(lms[k], pres[k]) for k in range(len(pres))], np.float32)
        feats.setdefault(sid, []).append((F - m.mean) / m.std)
    m.protos, m.dist_thr = {}, {}
    for sid in labels:
        groups = feats[sid]
        if len(groups) == 1:
            g = groups[0]; h = len(g) // 2
            groups = [g[:h], g[h:]]
        ds = []
        for i, g in enumerate(groups):
            other = np.concatenate([x for j, x in enumerate(groups) if j != i])
            if len(other) > 1500:
                other = other[rng.choice(len(other), 1500, replace=False)]
            ds.append(_nn_dist(g, other))
        m.dist_thr[sid] = float(np.percentile(np.concatenate(ds), 95) * margin)
        allf = np.concatenate(feats[sid])
        m.protos[sid] = allf[rng.choice(len(allf), min(n_protos, len(allf)), replace=False)]
    # 인끼리 얼마나 겹치는지: 다른 인 프레임이 이 인의 허용 거리 안에 드는 비율
    print("\n거리 기준 (허용 거리 / 다른 인과 겹침 - 겹침이 크면 그 인끼리 헷갈리기 쉬움)")
    for sid in labels:
        others = [np.concatenate(feats[o]) for o in labels if o != sid]
        if not others:
            continue
        O = np.concatenate(others)
        if len(O) > 3000:
            O = O[rng.choice(len(O), 3000, replace=False)]
        inside = float((_nn_dist(O, m.protos[sid]) <= m.dist_thr[sid]).mean())
        print(f"  {C.SEAL_NAME[sid]}{' ' * max(1, 10 - 2 * len(C.SEAL_NAME[sid]))}{m.dist_thr[sid]:6.2f}   "
              f"겹침 {inside * 100:5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--aug", type=int, default=3, help="프레임당 증강 샘플 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dist-margin", type=float, default=1.3, help="허용 거리 여유 배수 (클수록 너그러움)")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    labels, sessions = load_sessions()
    if len(labels) < 2:
        raise SystemExit("학습하려면 최소 2개 인의 데이터가 필요합니다. 먼저 collect.py로 수집하세요.")
    print("데이터:")
    for s in labels:
        ss = [x for x in sessions if x[0] == s]
        print(f"  {C.SEAL_NAME[s]:<8s} 녹화 {len(ss)}회, {sum(len(x[2]) for x in ss)} 프레임")
    missing = [C.SEAL_NAME[s] for s in C.SEAL_IDS if s not in labels]
    if missing:
        print("  [!] 데이터 없음 (이 인은 인식되지 않습니다):", ", ".join(missing))

    # ---- 검증용 분할: 녹화 단위 ----
    train_s, val_s = [], []
    for s in labels:
        ss = [x for x in sessions if x[0] == s]
        if len(ss) >= 2:
            train_s += ss[:-1]; val_s.append(ss[-1])
        else:
            train_s += ss
    if val_s:
        print(f"\n[1/2] 검증 학습 (검증용 녹화 {len(val_s)}개 제외)")
        Xtr, ytr = build(train_s, labels, args.aug, rng)
        Xva, yva = build(val_s, labels, 0, rng)
        m = train_model(Xtr, ytr, len(labels), args.epochs, args.seed)
        report(m, Xva, yva, labels)
        no_val = [C.SEAL_NAME[s] for s in labels if not any(x[0] == s for x in val_s)]
        if no_val:
            print("  (녹화 1회뿐이라 검증 못 한 인:", ", ".join(no_val) + ")")
    else:
        print("\n(모든 인이 녹화 1회뿐이라 검증은 건너뜁니다. 인마다 2회 이상 녹화를 권장합니다.)")

    print("\n[2/2] 전체 데이터로 최종 학습")
    X, y = build(sessions, labels, args.aug, rng)
    m = train_model(X, y, len(labels), args.epochs, args.seed)
    m.labels = labels
    calibrate(m, sessions, labels, rng, margin=args.dist_margin)
    m.save(C.MODEL_PATH)
    print(f"\n저장: {C.MODEL_PATH}")

    print("인술 (O = 사용 가능):")
    for jid, name, seq, _ in C.resolve_jutsu(set(labels)):
        ok = all(s in labels for s in seq)
        print(f"  {'O' if ok else 'X'} {name}: {' → '.join(C.SEAL_NAME[s] for s in seq)}")


if __name__ == "__main__":
    main()
