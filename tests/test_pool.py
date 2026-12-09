import numpy as np

from aldemo import Pool, entropy, least_confidence, margin, random_sampling


def make_data(n=200, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = np.array([1.5, -1.0, 0.5, 0.0])
    y = (X @ w + 0.3 * rng.normal(size=n) > 0).astype(int)
    cut = int(n * 0.75)
    return X[:cut], y[:cut], X[cut:], y[cut:]


def test_strategies_rank_uncertainty_correctly():
    # row 0 is certain, row 1 is a coin flip
    proba = np.array([[0.99, 0.01], [0.5, 0.5]])
    assert least_confidence(proba)[1] > least_confidence(proba)[0]
    assert margin(proba)[1] > margin(proba)[0]
    assert entropy(proba)[1] > entropy(proba)[0]


def test_entropy_of_a_uniform_3class_row_is_log3():
    proba = np.full((1, 3), 1 / 3)
    assert np.isclose(entropy(proba)[0], np.log(3))


def test_margin_uses_the_two_highest_probabilities():
    proba = np.array([[0.2, 0.5, 0.3]])
    assert np.isclose(margin(proba)[0], -(0.5 - 0.3))


def test_random_sampling_is_deterministic():
    a = random_sampling(np.zeros((5, 2)))
    b = random_sampling(np.zeros((5, 2)))
    assert np.allclose(a, b)


def test_pool_learns_and_query_adds_labels():
    Xp, yp, Xt, yt = make_data()
    pool = Pool(Xp, yp, Xt, yt, seed=1)
    pool.start(n_initial=10)
    assert len(pool.labeled) == 10
    initial = set(pool.labeled)
    picked = pool.query(least_confidence, k=7)
    assert len(picked) == 7
    assert len(set(pool.labeled)) == 17
    assert not set(picked) & initial
    pool.fit()
    assert pool.accuracy() > 0.6


def test_active_learning_reaches_target_with_fewer_labels_than_random():
    Xp, yp, Xt, yt = make_data(n=400, seed=3)
    active = Pool(Xp, yp, Xt, yt, seed=2)
    _, active_hit = active.run(least_confidence, batch_size=5, rounds=60, target=0.85, n_initial=10)
    rand = Pool(Xp, yp, Xt, yt, seed=2)
    _, rand_hit = rand.run(random_sampling, batch_size=5, rounds=60, target=0.85, n_initial=10)
    assert active_hit is not None
    assert rand_hit is None or active_hit <= rand_hit


def test_run_stops_when_pool_is_exhausted():
    Xp, yp, Xt, yt = make_data(n=60)
    pool = Pool(Xp, yp, Xt, yt, seed=0)
    history, hit = pool.run(entropy, batch_size=10, rounds=50, target=1.01, n_initial=10)
    assert len(pool.labeled) == len(Xp)
    assert hit is None
    assert history[-1][0] == len(Xp)


def test_predict_proba_rows_sum_to_one():
    Xp, yp, Xt, yt = make_data()
    pool = Pool(Xp, yp, Xt, yt, seed=0).start(20)
    proba = pool.predict_proba(Xt)
    assert np.allclose(proba.sum(axis=1), 1.0)
