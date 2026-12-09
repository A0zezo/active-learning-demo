"""Labels needed to reach 0.85 test accuracy: uncertainty sampling vs random."""
import numpy as np

from aldemo import Pool, entropy, least_confidence, margin, random_sampling


def dataset(seed, n=600, d=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = np.array([1.2, -1.0, 0.7, 0.0, 0.4, -0.6])
    logits = X @ w + 0.8 * rng.normal(size=n)
    y = (logits > 0).astype(int)
    cut = int(n * 0.75)
    return X[:cut], y[:cut], X[cut:], y[cut:]


strategies = [("least_confidence", least_confidence), ("margin", margin),
              ("entropy", entropy), ("random", random_sampling)]
target = 0.85
seeds = [0, 1, 2, 3, 4]

print(f"pool 450 rows, test 150 rows, target test accuracy {target}, batch size 5, start with 10 labels")
print(f"{'strategy':<18}{'labels to target (per seed)':<34}{'mean':>7}{'acc @ 60 labels':>17}")
for name, fn in strategies:
    hits, accs = [], []
    for seed in seeds:
        Xp, yp, Xt, yt = dataset(seed)
        pool = Pool(Xp, yp, Xt, yt, seed=seed)
        history, hit = pool.run(fn, batch_size=5, rounds=60, target=target, n_initial=10)
        hits.append(hit if hit is not None else -1)
        pool2 = Pool(Xp, yp, Xt, yt, seed=seed)
        pool2.start(60)
        accs.append(pool2.accuracy())
    shown = " ".join("none" if h == -1 else str(h) for h in hits)
    found = [h for h in hits if h != -1]
    mean = f"{np.mean(found):.1f}" if found else "none"
    print(f"{name:<18}{shown:<34}{mean:>7}{np.mean(accs):>17.3f}")

print()
print("== the three uncertainty scores rank identically on a binary problem")
proba = np.array([[0.5, 0.5], [0.6, 0.4], [0.95, 0.05]])
print(f"  least_confidence: {least_confidence(proba).round(3)}")
print(f"  margin:           {margin(proba).round(3)}")
print(f"  entropy:          {entropy(proba).round(3)}")
print("  (with two classes all three are monotone in p, so they pick the same rows)")

print()
print("== three classes, where the strategies really do differ")


def three_class(seed, n=600, d=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    W = np.array([[1.2, -1.0, 0.7, 0.0, 0.4, -0.6],
                  [-0.9, 0.3, 1.1, 0.6, -0.5, 0.2]])
    scores = np.hstack([X @ W[0][:, None], X @ W[1][:, None]])
    scores = np.hstack([scores, 1.2 * rng.normal(size=(n, 1))])
    y = scores.argmax(axis=1)
    cut = int(n * 0.75)
    return X[:cut], y[:cut], X[cut:], y[cut:]


print(f"{'strategy':<18}{'labels to 0.75 (per seed)':<30}{'mean':>7}")
for name, fn in strategies:
    hits = []
    for seed in seeds:
        Xp, yp, Xt, yt = three_class(seed)
        pool = Pool(Xp, yp, Xt, yt, seed=seed)
        _, hit = pool.run(fn, batch_size=5, rounds=80, target=0.75, n_initial=15)
        hits.append(hit if hit is not None else -1)
    shown = " ".join("none" if h == -1 else str(h) for h in hits)
    found = [h for h in hits if h != -1]
    mean = f"{np.mean(found):.1f}" if found else "none"
    print(f"{name:<18}{shown:<30}{mean:>7}")
