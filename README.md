# EM from Scratch: Unsupervised Topic Modelling with Expectation-Maximization

A from-scratch Python implementation of the Expectation-Maximization algorithm applied to a custom mixture model for news article topic discovery — no PyTorch, no scikit-learn, just NumPy.

---

## Overview

News articles are messy: a single article might touch on climate policy, economic impact, and political figures. This project treats each article as a **mixture of latent topics** and uses EM to discover those topics without any labels.

The model has three layers of structure:
- A **shared background topic** (θ) that absorbs common words like "the", "of", "and"
- **K body topics** (φ₁, ..., φₖ) capturing semantic patterns in article bodies
- **K headline topics** (ψ₁, ..., ψₖ) capturing separate patterns in article headlines

Each article gets its own topic mixing weights (πᵢ), learned jointly with the topics themselves.

Because topic assignments are unobserved, direct maximum likelihood is intractable (you'd be maximizing a log of a sum). EM sidesteps this by iterating between two steps:
- **E-step:** compute the posterior probability each word came from each topic ("responsibilities")
- **M-step:** refit all parameters using those soft assignments as weighted counts

---

## Quickstart

```python
from em_mixture_model import MyMixtureModel
import numpy as np

model = MyMixtureModel(K=10)
model.load_data("articles.txt")
model.initialise_parameters()
model.train(num_iterations=100, threshold=0.001)

# Top 10 words per topic
for k in range(model.K):
    top = np.argsort(model.phi[k])[::-1][:10]
    print(f"Body topic {k+1}: {[model.vocab[i] for i in top]}")
```

---

## Requirements

```
numpy>=1.20
```

Install with:
```bash
pip install numpy
```

---

## The Model

### Generative Process

For each article *i* and each body word position *j*:

1. Flip a coin biased by **λ = [λ₁, λ₂]**:
   - With probability λ₁ → draw word from background topic **θ**
   - With probability λ₂ → draw from a topic-specific source
2. If topic-specific: sample topic index *k* from article *i*'s mixing weights **πᵢ**, then draw word from body topic **φₖ**

Headlines follow the same process, using **ρ = [ρ₁, ρ₂]** and headline topics **ψₖ**.

### Parameters

| Symbol | Shape | Meaning |
|--------|-------|---------|
| `theta` (θ) | `(V,)` | Background topic — word probabilities shared by all articles |
| `phi` (φ) | `(K, V)` | K body topics — word probability distributions |
| `psi` (ψ) | `(K, V)` | K headline topics — word probability distributions |
| `pi` (π) | `(N, K)` | Per-article topic mixing weights |
| `lam` (λ) | `(2,)` | Background vs. topic probability for body words |
| `rho` (ρ) | `(2,)` | Background vs. topic probability for headline words |

V = vocabulary size, N = number of articles, K = number of topics.

### Marginal Word Probabilities

Each body word is marginalized over its unknown source:

$$p(w^b_{ij}) = \lambda_1 \theta_{w} + \lambda_2 \sum_{k=1}^{K} \pi_{i,k} \,\phi_{k,w}$$

Headline words follow analogously with ρ and ψ.

The full log-likelihood is the sum of log-marginals over all words in all articles.

---

## The EM Algorithm

### E-Step: Compute Responsibilities

For each unique word *v* in article *i*'s body, compute the posterior probability it came from each source:

$$\gamma^b_{i,v,0} = \frac{\lambda_1\,\theta_v}{D^b_{iv}}, \qquad \gamma^b_{i,v,k} = \frac{\lambda_2\,\pi_{i,k}\,\phi_{k,v}}{D^b_{iv}}$$

where $D^b_{iv} = \lambda_1\,\theta_v + \lambda_2\sum_{k'}\pi_{i,k'}\phi_{k',v}$ is the normalizing denominator.

These responsibilities represent soft topic assignments — a word doesn't have to belong to exactly one topic.

### M-Step: Update Parameters

Parameters are updated by treating responsibilities as weighted counts, then normalizing:

| Parameter | Update Rule |
|-----------|-------------|
| θᵥ | Proportional to total background responsibility for word *v* (body + headline) |
| φₖᵥ | Proportional to total body responsibility for topic *k* on word *v* |
| ψₖᵥ | Proportional to total headline responsibility for topic *k* on word *v* |
| πᵢₖ | Proportional to total responsibility assigned to topic *k* in article *i* |
| λ | Proportional to total background vs. topic responsibility across all body words |
| ρ | Proportional to total background vs. topic responsibility across all headline words |

Each update follows from maximizing the expected complete log-likelihood (Q function) subject to simplex constraints via Lagrange multipliers.

### Convergence

Training monitors the log-likelihood after each iteration and stops early if improvement falls below a threshold:

```python
model.train(num_iterations=100, threshold=0.001)
```

EM is guaranteed to increase (or maintain) the log-likelihood at each step. It converges to a local maximum.

---

## Example Output

Trained with K=10, 100 iterations on a news article corpus:

```
Iteration 0:  -27496488.84
Iteration 10: -27140929.31
Iteration 50: -26526712.77
Iteration 99: -26426697.68

=== Background topic (theta) ===
['of', 'to', 'in', 'and', 'a', 'the', 'on', 'that', 'from', 'at']

=== Body topic 4 ===    → Sports
['the', 'a', 'to', 'for', 'and', 'in', 'is', 'with', 'that', 'game']
=== Headline topic 4 ===
['the', 'to', 'in', 'a', 'for', 'and', 'is', 'olympics', 'of', 'olympic']

=== Body topic 5 ===    → Climate / Environment
['the', 'and', 'to', 'of', 'for', 'in', 'is', 'that', 'are', 'a']
=== Headline topic 5 ===
['the', 'to', 'a', 'for', 'of', 'in', 'and', 'climate', 'is', 'change']

=== Body topic 6 ===    → Politics (Trump)
['the', 'to', 'trump', 'a', 'that', 'for', 'he', 'said', 'his', 'on']
=== Headline topic 6 ===
['trump', 'to', 'donald', 'the', 'for', 'a', 'on', 'trumps', 'of', 'in']

```

The background topic captures stopwords correctly. Topics 4, 5, 6 are recognizable as sports, climate, and US politics, learned with zero labels.

---

## Implementation Notes

**Bag-of-words representation.** Articles are stored as `{word_id: count}` dicts rather than token sequences. This is both compact and correct: in this model, word order doesn't matter, so multiple occurrences of the same word carry identical responsibilities and are handled by multiplying by `cnt` in the M-step.

**Why responsibilities are stored per unique word, not per token position.** For any article *i* and word type *v*, every occurrence of *v* has the same responsibility vector (since γ depends only on the current parameters, not on position). Storing one vector per unique word saves significant memory.

**Numerical stability.** The log-likelihood computation adds `1e-300` to prevent `log(0)` in cases of floating-point underflow. The M-step guards against zero-sum rows before normalizing.

**Local optima.** EM finds a local maximum of the likelihood, not necessarily the global one. Results vary with random initialization. To get the best solution, train multiple times and keep the run with the highest final log-likelihood.

---

## Background Reading and Other Sources

- Bishop, *Pattern Recognition and Machine Learning*, Chapter 9 — EM algorithm
- Ritvik Math, *EM Algorithm : Data Science Concepts*, https://www.youtube.com/watch?v=xy96ArOpntA 