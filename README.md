# active-learning-demo

Pool-based active learning with three uncertainty strategies (least confidence, margin, entropy)
against random sampling, measured the only way that matters: how many labels each strategy needs
before the model reaches a target accuracy on a held-out set.

The model is a plain softmax logistic regression trained from scratch in numpy, so the label
budget is the only variable.

## Layout

```
aldemo/pool.py      the pool, the training loop, and the four selection strategies
tests/test_pool.py  8 tests on the scoring functions and the loop
demo.py             the runs whose output is below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
pool 450 rows, test 150 rows, target test accuracy 0.85, batch size 5, start with 10 labels
strategy          labels to target (per seed)          mean  acc @ 60 labels
least_confidence  20 15 35 95 45                       42.0            0.853
margin            20 15 35 95 45                       42.0            0.853
entropy           20 15 35 95 45                       42.0            0.853
random            20 15 15 none 15                     16.2            0.853

== the three uncertainty scores rank identically on a binary problem
  least_confidence: [0.5  0.4  0.05]
  margin:           [-0.  -0.2 -0.9]
  entropy:          [0.693 0.673 0.199]
  (with two classes all three are monotone in p, so they pick the same rows)

== three classes, where the strategies really do differ
strategy          labels to 0.75 (per seed)        mean
least_confidence  70 35 30 55 75                   53.0
margin            85 25 40 95 50                   59.0
entropy           60 55 40 25 140                  64.0
random            125 50 50 20 70                  63.0
```

`python -m pytest -q`:

```
8 passed in 0.08s
```

## What the numbers say

- On the easy binary problem, random sampling reaches 0.85 in 15 to 20 labels on four of five
  seeds, and the uncertainty strategies need 42 labels on average. Active learning loses here. When
  most of the pool is already easy to classify, spending the first labels on the ambiguous rows
  buys nothing, and the noisy synthetic labels make those rows noisy to learn from too.
- On the three-class problem the ordering flips: least confidence needs 53 labels on average
  against 63 for random, margin 59, entropy 64. Still five seeds, still a small budget, so treat
  the ranking as a hint rather than a result.
- Least confidence, margin and entropy pick the same rows on a binary problem, and the demo prints
  the scores that show why: with two classes all three are monotone in the predicted probability.
  They only diverge once there are three or more classes.

## Limits

- Synthetic data only. Two problems, five seeds, one model family.
- The target accuracy and batch size decide the outcome as much as the strategy does.
- No cost-sensitive labels, no diversity or clustering-based selection, no warm start from a
  pretrained model, which is where active learning usually earns its keep.
- The logistic model is trained to a fixed number of passes rather than to convergence.
