# NHDSD Sarcasm Detector — Model Architecture

> **Diagrams:** Standalone Mermaid source files live in [`docs/`](docs/). Each section below embeds the diagram inline. Render with any Mermaid-compatible viewer (GitHub, VS Code Mermaid Preview, `mmdc` CLI).

---

## Overview

This system detects sarcasm in news headlines from the NHDSD (News Headlines Dataset for Sarcasm Detection). It goes beyond a standard text classifier by combining four complementary mechanisms into a single unified architecture:

| Module | Purpose | Key Idea |
|--------|---------|----------|
| **ENC** | Encoder backbone | Contextualised headline representation via BERT |
| **DSIN** | Dual Sentiment Incongruity Network | Sarcasm often arises from a mismatch between literal and contextual sentiment |
| **CSP** | Contrastive Sarcasm Pretraining | Pull same-label headlines together and push opposite-label headlines apart in embedding space |
| **ADV** | Adversarial Shortcut Debiasing | Prevent the model from relying on superficial lexical/style cues (punctuation, length, capitalisation) |

### Why each module?

A plain BERT classifier (ENC alone) learns *which words* tend to co-occur with sarcasm. This works surprisingly well, but it has two systematic failure modes:

1. **Literal-contextual confusion.** Sarcasm is defined by the gap between what is said and what is meant. A word-level model has no explicit mechanism to represent this gap — it can only pick it up implicitly if the training data is rich enough.

2. **Shortcut reliance.** If 90 % of headlines from The Onion end with exclamation marks, a classifier can get high training accuracy by keying on punctuation alone, without learning anything about sarcasm. This hurts generalisation.

DSIN addresses (1) by explicitly computing an incongruity score and feeding it directly into the classification head. CSP improves the embedding space so that semantically similar headlines cluster together regardless of exact wording. ADV addresses (2) by adversarially erasing shortcut signals from the representation.

### Full Architecture Overview

> Source: [`docs/arch_overview.mmd`](docs/arch_overview.mmd)

```mermaid
flowchart TD
    INPUT(["input_ids / attention_mask"])

    INPUT --> BERT["BERT-base-uncased  ·  110M params"]
    BERT --> H["h  ·  768-dim sentence vector"]

    H --> LIT_HEAD["Literal Sentiment Head<br/>DSIN"]
    H --> CTX_HEAD["Contextual Sentiment Head<br/>DSIN"]
    H --> PROJ["Projection Head<br/>CSP"]
    H --> GRL["Gradient Reversal Layer<br/>ADV"]

    LIT_HEAD --> PLIT["p_lit  ·  2-class softmax"]
    CTX_HEAD --> PCTX["p_ctx  ·  2-class softmax"]
    PLIT --> G["g = [g1, g2]  ·  incongruity vector"]
    PCTX --> G
    H --> U["u = [h ; g]  ·  770-dim"]
    G --> U
    U --> SHEAD["Sarcasm Head  MLP  768 to 256 to 1"]
    SHEAD --> PRED(["ŷ  prediction"])

    PROJ --> Z["z  ·  128-dim  L2-normalised"]
    GRL --> ADVH["Adversary MLP  768 to 192 to 32"]

    PRED --> LS["L_sarc  BCE"]
    PLIT --> LL["L_lit  literal CE"]
    G --> LI["L_inc  margin ranking"]
    Z --> LC["L_csp  InfoNCE"]
    ADVH --> LA["L_adv  shortcut CE"]

    LS --> LOSS(["L = L_sarc + α·L_lit + μ·L_inc + γ·L_csp + β·L_adv"])
    LL --> LOSS
    LI --> LOSS
    LC --> LOSS
    LA --> LOSS
```

**Reading the diagram:** All four modules branch from the same encoder output `h`. This means they share the same representation but specialise it for different signals. The losses from each module all flow back through the shared encoder, which must simultaneously satisfy all objectives.

---

## 1. Encoder (ENC)

**File:** `src/models/encoder.py`

### Why BERT?

BERT (Bidirectional Encoder Representations from Transformers) is pre-trained on a massive corpus to produce *contextualised* token representations — the same word gets a different representation depending on its surrounding context. This is crucial for sarcasm: the meaning of "great day" in *"Great day to lose my wallet"* is very different from its meaning in a straightforward context. Fixed word embeddings cannot capture this.

`bert-base-uncased` has 12 transformer layers, 12 attention heads, 768-dimensional hidden states, and ~110 M parameters in total. It is fine-tuned end-to-end during training (encoder weights are *not* frozen by default).

### Architecture

> Source: [`docs/arch_encoder.mmd`](docs/arch_encoder.mmd)

```mermaid
flowchart TD
    X(["Input tokens x"])

    X --> BERT["BERT-base-uncased<br/>AutoModel  ·  110M params"]
    BERT --> HS["H  ·  B x L x 768<br/>last hidden states"]

    HS --> POOL{"Pooling strategy"}
    POOL -->|cls| CLS["H at position 0<br/>CLS token representation"]
    POOL -->|mean| MEAN["sum H·mask / sum mask<br/>attention-masked mean  ·  masked positions excluded"]
    CLS --> h["h  ·  B x 768"]
    MEAN --> h

    h --> L1["Linear  768 to 256"]
    L1 --> RELU["ReLU"]
    RELU --> DROP["Dropout  0.1"]
    DROP --> L2["Linear  256 to 1"]
    L2 --> LOGIT["logit  ·  scalar"]
    LOGIT --> PRED(["sigmoid > 0.5  →  ŷ<br/>BCEWithLogitsLoss during training"])
```

```
Input tokens x
       |
  [BERT-base-uncased]     (110M params, HuggingFace AutoModel)
       |
  H in R^{B x L x 768}   (last hidden states)
       |
  [Pooling]                CLS token or mean-pool over attention-masked tokens
       |
  h in R^{B x 768}        (sentence representation)
```

### Pooling strategies

After BERT processes the token sequence, we need a single fixed-size vector to represent the whole headline. Two strategies are supported:

- **`cls`** (default): Takes the `[CLS]` token representation `H[:, 0, :]`. BERT's pre-training includes a Next Sentence Prediction (NSP) task that specifically trains the `[CLS]` token to encode sentence-level information, making it a natural choice for sentence classification. It is also the most common approach in the original BERT paper.

- **`mean`**: Computes the attention-mask-weighted mean over all non-padding token representations: `h = sum(H * mask_expanded) / sum(mask)`. Masked positions (padding tokens) are excluded. This strategy can be more robust for very short headlines where the `[CLS]` token may not have had enough context to attend to, and is often used in sentence embedding literature (e.g., Sentence-BERT).

In practice, both strategies produce similar results for news headlines (which are short and well-formed), but `cls` is the default because it aligns with how BERT was pre-trained.

### Sarcasm head

A two-layer MLP produces a scalar logit for binary classification:

```
h (768)  -->  Linear(768, 256)  -->  ReLU  -->  Dropout(0.1)  -->  Linear(256, 1)  -->  logit
```

**Why this shape?** The hidden layer (256 neurons) provides enough capacity to learn non-linear combinations of BERT features, while staying small enough to avoid overfitting the ~23 k training examples. The bottleneck from 768 → 256 also acts as a compression that forces the head to focus on the most discriminative features.

**Why ReLU?** ReLU is computationally cheap and avoids vanishing gradients in the hidden layer. Sigmoid/tanh are not needed here because the output is a single logit, not a probability at this stage.

**Why Dropout(0.1)?** BERT already has internal dropout; the additional dropout on the head provides light regularisation to prevent the head from memorising the training set.

The logit is passed through sigmoid at inference (`pred = sigmoid(logit) > 0.5`). Training uses `BCEWithLogitsLoss` which combines sigmoid + binary cross-entropy in a single numerically stable operation — this avoids overflow/underflow that would occur if sigmoid were applied separately.

**When DSIN is enabled**, the sarcasm head receives `u in R^{770}` (h concatenated with the 2D incongruity vector) instead of `h in R^{768}`. The head's first linear layer is instantiated with `input_dim = 770` in this case.

---

## 2. DSIN — Dual Sentiment Incongruity Network

**File:** `src/models/dsin.py`

### Motivation

Sarcasm frequently manifests as a contradiction between what is literally said and what is contextually meant. For example:

- *"What a great day to lose your wallet"* — literally positive (great day), contextually negative (losing a wallet is bad)
- *"Our economy is doing so well"* — may be literally positive but contextually sarcastic given context
- *"Another brilliant performance"* — could be sarcastic praise

A standard classifier can only pick up on these patterns if they appear frequently enough in the training data with consistent wording. DSIN makes the incongruity *explicit* and *measurable* by running two parallel sentiment classifiers — one trained to capture the face-value (literal) sentiment, one capturing the contextual sentiment — and computing a quantitative incongruity score from their disagreement.

### Architecture

> Source: [`docs/arch_dsin.mmd`](docs/arch_dsin.mmd)

```mermaid
flowchart TD
    H["h  ·  768-dim encoder output"]

    H --> LIT["Literal Head<br/>Linear 768→192  ReLU  Dropout<br/>Linear 192→2  softmax"]
    H --> CTX["Contextual Head<br/>Linear 768→192  ReLU  Dropout<br/>Linear 192→2  softmax"]

    LIT --> PLIT["p_lit  ·  B x 2<br/>p(negative)  p(positive)"]
    CTX --> PCTX["p_ctx  ·  B x 2<br/>p(negative)  p(positive)"]

    PLIT --> G1["g1 = |p_lit(pos) - p_ctx(pos)|<br/>probability gap"]
    PLIT --> G2["g2 = KL(p_lit || p_ctx)<br/>probs clamped to 1e-8 ... 1-1e-8<br/>for numerical stability"]
    PCTX --> G2

    G1 --> G["g = [g1, g2]  ·  B x 2<br/>incongruity vector"]
    G2 --> G
    H --> U(["u = [h ; g]  ·  B x 770<br/>Sarcasm Head input"])
    G --> U

    PLIT --> LLIT["L_lit = CrossEntropy(p_lit, pseudo-label)<br/>heuristic keyword labels  ·  weight α"]
    G --> SCORE["I(x) = g1 + g2<br/>total incongruity score"]
    SCORE --> LINC["L_inc = mean max(0, m - I(sarc_i) + I(non-sarc_j))<br/>minibatch pairing  ·  margin m=0.5  ·  weight μ"]
```

Two parallel sentiment classification heads, both operating on the same encoder representation `h`:

```
                      h (768)
                     /       \
            [Literal Head]   [Contextual Head]
                 |                  |
           p_lit (B, 2)       p_ctx (B, 2)
                 \                /
                  [Incongruity g]
                        |
                    g = [g1, g2]     (B, 2)
                        |
                  u = [h ; g]        (B, 770)
```

Each sentiment head has the architecture:
```
h (768)  -->  Linear(768, 192)  -->  ReLU  -->  Dropout  -->  Linear(192, 2)  -->  softmax  -->  p
```

Note: `192 = 768 // 4`. This bottleneck is intentional — the heads are kept lightweight relative to the encoder to avoid overfitting. The 2-class softmax output represents `[p(negative), p(positive)]` — index 0 is negative sentiment, index 1 is positive sentiment.

**What makes the two heads different?** The literal head is supervised by a keyword pseudo-label (`L_lit`), which encourages it to learn what the words *literally say*. The contextual head is only supervised indirectly through the sarcasm task (via the final prediction and `L_sarc`), so it learns what the words *mean in context*. This separation of supervision signals is what creates the meaningful two-way tension between the heads.

### Incongruity vector g

Two scalar features measure how much the literal and contextual sentiment heads disagree:

**g1 — Probability gap:**
```
g1 = |p_lit(positive) - p_ctx(positive)|
```
A large g1 means the two heads assign very different probabilities to the positive class. For example, if `p_lit(positive) = 0.9` (the words sound positive) but `p_ctx(positive) = 0.1` (the context makes it sound negative), then `g1 = 0.8` — a strong signal of sentiment incongruity.

**g2 — KL divergence:**
```
g2 = KL(p_lit || p_ctx) = sum_s  p_lit(s) * log(p_lit(s) / p_ctx(s))
```
KL divergence is a more general measure of distributional difference. It is zero when the two distributions are identical and grows as they diverge. It captures asymmetric differences that g1 alone might miss — for instance, when both heads differ substantially in both the positive *and* negative probability, not just the positive class probability. Note that KL is asymmetric: `KL(p_lit || p_ctx) ≠ KL(p_ctx || p_lit)`. We treat the literal head's distribution as the "reference" and ask how much the contextual head deviates from it.

**Numerical stability:** All probabilities are clamped to `[1e-8, 1 - 1e-8]` before computing KL to prevent `log(0)` (which would be -∞) or division-by-zero.

### Augmented representation

The incongruity vector `g = [g1, g2]` is concatenated with the encoder output to form the final representation:

```
u = [h ; g]    in R^{770}
```

The sarcasm head then operates on `u` instead of `h`, giving it direct access to the incongruity signal as two additional input features. This is a key design choice: rather than hoping the sarcasm head can *discover* incongruity from the encoder features alone, we *explicitly hand it* a pre-computed incongruity measure. The head can then learn to weight this signal appropriately alongside the 768-dimensional semantic features.

### DSIN losses

**L_lit — Literal sentiment loss (weight alpha):**

Trains the literal head to predict a pseudo-label derived from the raw headline text. The pseudo-labeller (`src/data/sentiment_pseudo.py`) uses a deterministic keyword-matching heuristic:
- Counts positive keyword matches from a fixed set (e.g., "good", "great", "win", "happy", "triumph")
- Counts negative keyword matches from a fixed set (e.g., "bad", "worst", "disaster", "death", "fraud")
- If positive count > negative count: pseudo-label = 1 (positive)
- If negative count > positive count: pseudo-label = 0 (negative)
- Tie or no keyword matches: default to 1 (positive)

This is deliberately a *surface-level* analysis — it captures what the words *say* at face value, not what they *mean* in context. The intentional crudeness is a feature, not a bug: it creates a clear distinction between the literal head's signal and the contextual head's signal. A more sophisticated sentiment model as the pseudo-labeller would blur this distinction.

The `alpha` weight (default `0.3`) is kept below 1.0 so that the literal head's supervision does not dominate over the sarcasm prediction task. Setting `alpha = 0` effectively disables `L_lit` while keeping the DSIN architecture.

**L_inc — Incongruity margin loss (weight mu):**

Ensures sarcastic headlines have *higher* incongruity scores than non-sarcastic ones. Without this loss, the two heads might both collapse — agreeing with each other on everything — producing `g ≈ [0, 0]` always. A model could still learn sarcasm from the 768-dimensional `h` component of `u` while ignoring `g` entirely, defeating the purpose of DSIN.

For each pair `(i, j)` where `y_i = 1` (sarcastic) and `y_j = 0` (non-sarcastic):
```
L_inc = mean( max(0, m - I(i) + I(j)) )
```
where `I(x) = g1(x) + g2(x)` is the total incongruity score and `m = 0.5` is the margin.

This is a hinge / margin-ranking loss: it is zero (no penalty) when `I(sarcastic) - I(non-sarcastic) >= m`, i.e., when sarcastic examples already have sufficiently higher incongruity scores. The loss only activates when the margin is violated. This is the same principle used in metric learning and siamese networks.

**Minibatch pairing:** Rather than expensive global pairing over all training examples, all sarcastic examples in the current batch are paired with all non-sarcastic examples in the same batch using broadcasting (no nested loops). If a batch has only one class present (all sarcastic or all non-sarcastic), `L_inc = 0` for that batch. This is efficient and still provides a useful gradient signal as long as batch sizes are large enough (>= 32).

---

## 3. CSP — Contrastive Sarcasm Pretraining

**File:** `src/models/csp.py`

### Motivation

Standard cross-entropy classification losses only care whether the predicted class is correct. They say nothing about the *geometry* of the embedding space. Two correct predictions might end up in completely different parts of the space, making the representations brittle and hard to generalise.

Contrastive learning provides a direct signal about the *relative* structure of the embedding space: sarcastic headlines should cluster together and be far from non-sarcastic headlines. A model with well-structured embeddings generalises better, because:
1. It has found features that are *consistently* associated with sarcasm across many examples, not just memorised specific training examples.
2. New test examples that look semantically similar to training examples will land in the correct region of the space.

### Architecture

> Source: [`docs/arch_csp.mmd`](docs/arch_csp.mmd)

```mermaid
flowchart TD
    H["h  ·  768-dim encoder output"]

    H --> P1["Linear  768 → 384"]
    P1 --> RELU["ReLU"]
    RELU --> P2["Linear  384 → 128"]
    P2 --> NORM["L2-Normalise"]
    NORM --> Z["z  ·  128-dim<br/>unit hypersphere"]

    Z --> SIM["sim(z_i, z_j) = z_i · z_j<br/>cosine similarity  =  dot product on unit vectors"]

    subgraph MINER["Hard Miner  (optional  ·  config: mining.enabled)"]
        CACHE["Embedding cache<br/>artifacts/cache/mined_pairs_hash.json<br/>refreshed every N epochs"]
        CACHE -->|"same-label · highest sim"| POS["hardest positive  p+"]
        CACHE -->|"diff-label · highest sim"| NEG["hard negative  n-"]
    end

    Z --> CACHE

    POS --> INFONCE["InfoNCE<br/>-log exp(sim(i,pos) / τ) / (exp(sim(i,pos) / τ) + Σ exp(sim(i,neg_k) / τ))"]
    NEG --> INFONCE
    SIM --> INFONCE
    INFONCE --> LCSP(["L_csp  ·  temperature τ = 0.07<br/>zero if no valid anchor in batch"])
```

A projection head maps encoder outputs to a normalised embedding space:

```
h (768)  -->  Linear(768, 384)  -->  ReLU  -->  Linear(384, 128)  -->  L2-normalize  -->  z (128)
```

**Why a separate projection head?** Research in contrastive learning (SimCLR, MoCo) has found that using a separate projection head for the contrastive loss — rather than computing it directly on the classifier's representation — leads to better downstream performance. The projection head absorbs contrastive-specific transformations that might conflict with the classification task, leaving the encoder free to develop general-purpose representations.

**Why L2 normalisation?** Normalising embeddings to the unit hypersphere (`||z|| = 1`) means the dot product `z_i . z_j` equals the cosine similarity. This bounds all similarities to [-1, 1] and makes the contrastive loss well-conditioned regardless of the magnitude of individual embeddings.

**Why 128 dimensions?** 128-dim is a standard choice in contrastive learning literature (SimCLR uses 128 for the projection head). It is large enough to capture fine-grained structure but small enough to avoid redundancy.

### InfoNCE loss

InfoNCE (Noise-Contrastive Estimation loss) is derived from maximising a lower bound on mutual information between an anchor and its positive. Intuitively, it trains the model to distinguish a "real" positive from a set of "noise" negatives.

For each anchor `i` in the batch:

1. **Positive selection:** All other examples with the same label as `i` are positive candidates. The one with the **highest cosine similarity** to `i` is selected — this is the "hardest" positive within the batch. Selecting the hardest (most similar) positive is actually a form of curriculum: if the model already clusters same-label examples well, the hardest positive is close by and the loss is small. If not, the hardest positive provides the strongest training signal.

2. **Negatives:** All examples with a *different* label from `i` are negatives.

The loss for anchor `i`:
```
L_CSP(i) = -log( exp(sim(i, pos) / tau) / (exp(sim(i, pos) / tau) + sum_k exp(sim(i, neg_k) / tau)) )
```

This is equivalent to cross-entropy loss where the "correct answer" is the positive and all negatives are wrong answers. Minimising it pushes `sim(i, pos)` to be much higher than any `sim(i, neg_k)`.

**Temperature tau:** Controls the sharpness of the distribution. Lower tau (e.g., 0.07) creates a "peaked" distribution that focuses heavily on the hardest negative — the model is forced to distinguish even very similar-looking sarcastic vs. non-sarcastic examples. Higher tau (e.g., 0.5) creates a flatter distribution that treats all negatives more uniformly. The default `tau = 0.07` is standard in contrastive learning (SimCLR uses 0.07, MoCo uses 0.2). Too low can make training unstable; too high can underfit.

The final CSP loss is the mean over all anchors that have at least one valid positive and one valid negative in the batch.

### Edge case handling

- **Batch size 1:** Returns 0 loss — can't form a pair.
- **All same label in batch:** Returns 0 loss — no negatives available.
- **Anchor has no same-label peer:** Anchor is skipped — no positive available.

These cases produce no gradient update, which is safe (they're rare with a well-shuffled dataloader and batch sizes of 32+).

---

## 4. ADV — Adversarial Shortcut Debiasing via GRL

**Files:** `src/models/grl.py`, `src/data/shortcuts.py`

> Source: [`docs/arch_adv.mmd`](docs/arch_adv.mmd)

```mermaid
flowchart TD
    subgraph SHORTCUT["Shortcut Proxy Label  c  (deterministic  ·  no learning)"]
        RAW["raw headline text"]

        RAW --> PUNCT["Punctuation bucket  0-4<br/>0 none  ·  1 has !  ·  2 has ?<br/>3 has quotes  ·  4 multiple punct"]
        RAW --> LEN["Length bucket  0-3<br/>word count thresholds: 6 · 10 · 15<br/>thresholds fitted on train split only"]
        RAW --> CAPS["Caps ratio bucket  0-2<br/>0 ratio &lt; 0.05  low<br/>1 ratio 0.05-0.20  mid<br/>2 ratio &gt;= 0.20  high"]

        PUNCT --> HASH["hash(punct, length, caps)  mod  C<br/>C = 32  (config: shortcuts.C)"]
        LEN --> HASH
        CAPS --> HASH
        HASH --> C["shortcut label  c  in  0 ... 31"]
    end

    H["h  ·  768-dim encoder output"] --> GRL["Gradient Reversal Layer<br/>forward:   GRL(x) = x<br/>backward:  dL/dx  *=  -lambda_grl"]
    GRL --> ADVMLP["Adversary MLP<br/>Linear 768→192  ReLU  Dropout<br/>Linear 192→32"]
    ADVMLP --> PC["p(c | x)  ·  32-class softmax"]

    PC --> LADV(["L_adv = CrossEntropy(c_true, p(c|x))<br/>weight β  ·  encoder receives negated gradient<br/>representation becomes invariant to shortcuts"])
    C --> LADV
```

### Motivation

Text classifiers can easily latch onto superficial **shortcuts** that correlate with the label in the training set but do not reflect the true phenomenon. For NHDSD, The Onion (sarcastic source) and HuffPost (non-sarcastic source) differ systematically in ways beyond their content:

- The Onion headlines often use more exclamation marks and exaggerated punctuation
- They tend to be longer or have particular length patterns
- They may use different capitalisation conventions

A model that learns these source-specific style patterns will achieve good training accuracy while being brittle to domain shift and failing to understand sarcasm as a linguistic phenomenon. The ADV module **adversarially removes** these shortcut signals from the encoder's representation.

### Shortcut proxy label c

A categorical label `c` is deterministically computed from the raw headline text by combining three surface features — features that are *easy to measure* and *known to differ between sources* but are *not related to sarcasm semantics*:

**1. Punctuation bucket (5 categories):**
| Bucket | Condition | Rationale |
|--------|-----------|-----------|
| 0 | No special punctuation | neutral/baseline |
| 1 | Contains `!` | exclamatory style |
| 2 | Contains `?` | interrogative style |
| 3 | Contains quotes (`"` or `'`) | quotative style |
| 4 | Multiple punctuation (`?!`, `!!`, `...`) | emphatic/satirical style |

Note: bucket 4 (multiple punctuation) takes priority over single-character checks. The buckets are ordered by specificity. The actual code checks for multi-punctuation first, then `?`, then `!`, then quotes.

**2. Length bucket (4 categories):**

Headline word count (whitespace-split) bucketed by fixed thresholds `[6, 10, 15]` words:
| Bucket | Word count |
|--------|-----------|
| 0 | 1–6 words |
| 1 | 7–10 words |
| 2 | 11–15 words |
| 3 | 16+ words |

These thresholds approximate quartiles of typical news headline length distributions and were selected to create roughly equal-sized groups.

**3. Caps ratio bucket (3 categories):**

Ratio of uppercase to total alphabetic characters — a proxy for stylistic "shouting" or title-case conventions:
| Bucket | Ratio | Meaning |
|--------|-------|---------|
| 0 (low) | < 0.05 | Mostly lowercase |
| 1 (mid) | 0.05 – 0.20 | Standard title case or mixed |
| 2 (high) | >= 0.20 | Heavy capitalisation |

**Combining into c:** The three buckets are combined into a single categorical label by hashing:
```
c = hash((punct_bucket, length_bucket, caps_bucket)) mod C
```
where `C = 32` by default. The theoretical maximum distinct combinations is `5 × 4 × 3 = 60`; hashing into 32 bins provides a compact representation that still separates most distinct style profiles. Because the hash is computed from a tuple of small integers (not from raw strings), it is stable across Python versions and platforms within the same session (important note: Python's `hash()` of tuples of ints is stable across runs in CPython 3.6+ with the same PYTHONHASHSEED, or deterministic because it's based on the integer values).

**Why not use c directly as a training signal?** We don't want the model to *predict* shortcuts — we want it to *ignore* them. The GRL mechanism achieves this by turning the prediction task adversarial.

### Gradient Reversal Layer (GRL)

The GRL is the key mechanism. It acts as identity during the forward pass but *negates and scales* gradients during backpropagation:

```python
# Forward
def forward(ctx, x, lambda_grl):
    ctx.lambda_grl = lambda_grl
    return x.clone()          # identity: output = input

# Backward
def backward(ctx, grad_output):
    return -ctx.lambda_grl * grad_output, None   # negate + scale
```

This creates a **minimax adversarial game**:
- The **adversary head** sees reversed gradients, so it still tries to *minimise* adversary loss (predict `c` correctly) — from its perspective, nothing unusual is happening
- The **encoder** sees negated gradients from the adversary, so it is pushed to make `h` *less* predictive of `c` — the encoder tries to *maximise* adversary loss

At Nash equilibrium, the encoder produces representations from which `c` cannot be predicted better than chance — the representation has become **invariant** to the shortcut features. The sarcasm head can still use `h` to predict sarcasm, but it must do so using features that are *not* correlated with punctuation, length, or capitalisation patterns.

This approach is derived from domain-adversarial neural networks (Ganin et al., 2016), where the same technique is used to learn domain-invariant features for transfer learning.

### Adversary head

```
h (768)  -->  GRL(lambda_grl)  -->  Linear(768, 192)  -->  ReLU  -->  Dropout  -->  Linear(192, 32)  -->  p(c|x)
```

`192 = 768 // 4`, consistent with the DSIN heads. The output is 32-dimensional (matching `C = 32`), followed by cross-entropy loss against the true shortcut label `c`.

**Loss:**
```
L_adv = CrossEntropy(c_true, p(c|x))
```

The gradient reversal scaling `lambda_grl` is set equal to the loss weight `beta` (default `0.1`). This coupling means the GRL scaling and the loss weight are consistent — the adversary receives gradients of magnitude `beta × (dL_adv/dh)`.

---

## 5. Full Model Composition

**File:** `src/models/full_model.py`

### Forward pass

The `FullModel` class composes all modules. The key design choices:

1. **Shared encoder, independent heads:** All four modules receive the *same* `h` from the encoder. This means the encoder must learn a single representation that simultaneously satisfies all objectives.

2. **DSIN augments the sarcasm head input:** When DSIN is enabled, the sarcasm head receives `u = [h; g]` (770-dim) rather than `h` (768-dim). The `SarcasmHead` is instantiated with `input_dim = 770` accordingly.

3. **CSP and ADV branch independently from h:** Neither CSP nor ADV changes `h` — they only contribute auxiliary losses. This is important: the contrastive loss and adversarial loss shape the encoder's representations through gradient flow, not by modifying the forward pass output.

4. **Stage parameter controls which losses are active:** During Stage 1 (pretrain), the `stage="pretrain"` argument suppresses `L_sarc` and DSIN losses. Only CSP and ADV losses are active, allowing the encoder to first learn a clean embedding space before adding the sarcasm prediction task.

```
input_ids, attention_mask
          |
      [Encoder]
          |
     h in R^{768}
       /  |   \  \
   [DSIN] [CSP] [ADV]  (if enabled)
     |      |      |
     u    L_csp  L_adv
     |
  [Sarcasm Head]
     |
   logit  -->  L_sarc (BCE)
```

### Combined loss function

```
L = L_sarc + alpha * L_lit + mu * L_inc + gamma * L_csp + beta * L_adv
```

| Term | Weight | Default | When active | Purpose |
|------|--------|---------|-------------|---------|
| L_sarc | 1.0 (fixed) | always | Stage 2 only | Binary cross-entropy for sarcasm prediction — the primary task |
| L_lit | alpha | 0.3 | Stage 2, DSIN on | Literal sentiment pseudo-label supervision for the literal head |
| L_inc | mu | 0.1 | Stage 2, DSIN on | Incongruity margin ranking — prevents DSIN collapse |
| L_csp | gamma | 0.2 | Both stages, CSP on | Contrastive InfoNCE — shapes embedding space |
| L_adv | beta | 0.1 | Both stages, ADV on | Adversarial shortcut invariance — erases shortcut signals |

**Weight rationale:** `L_sarc` is fixed at 1.0 as the primary objective. The auxiliary losses are weighted below 1.0 to prevent them from overriding sarcasm learning. `alpha = 0.3` is higher than `mu = 0.1` because the literal head supervision is a relatively informative signal, while the margin loss is a weaker constraint (many batches will have `L_inc = 0`). `gamma = 0.2` and `beta = 0.1` for CSP and ADV are kept small to avoid destabilising the main task.

### Module toggling

Each module (DSIN, CSP, ADV) is enabled/disabled via boolean config flags (`dsin_enabled`, `csp_enabled`, `adv_enabled`). When disabled:
- The module is **not instantiated** (no extra parameters loaded)
- Its loss weight is irrelevant (the module contributes no gradient)
- The forward pass is simpler and faster

This enables clean ablation studies comparing identical models except for the one variable being tested:

| Variant | DSIN | CSP | ADV | Active losses |
|---------|------|-----|-----|---------------|
| ENC | off | off | off | L_sarc |
| ENC+DSIN | on | off | off | L_sarc + alpha·L_lit + mu·L_inc |
| ENC+CSP | off | on | off | L_sarc + gamma·L_csp |
| ENC+ADV | off | off | on | L_sarc + beta·L_adv |
| FULL | on | on | on | L_sarc + alpha·L_lit + mu·L_inc + gamma·L_csp + beta·L_adv |

---

## 6. Training Protocol

**File:** `src/train.py`

> Source: [`docs/training_protocol.mmd`](docs/training_protocol.mmd)

```mermaid
flowchart TD
    START(["python -m src.train --config configs/full.yaml"])

    START --> CHECK{"epochs_stage1 > 0<br/>AND  CSP or ADV enabled?"}

    CHECK -->|Yes| S1["Stage 1  ·  Pretrain<br/>γ·L_csp  +  β·L_adv  only<br/>no sarcasm prediction or DSIN losses<br/>shapes embedding space and removes shortcut info"]
    CHECK -->|No| S2

    S1 --> S2

    S2["Stage 2  ·  Fine-tune<br/>L = L_sarc + α·L_lit + μ·L_inc + γ·L_csp + β·L_adv<br/>all enabled losses active"]

    S2 --> EPOCH["Run one training epoch<br/>AdamW  lr=2e-5  weight_decay=0.01<br/>gradient clip max-norm 1.0"]
    EPOCH --> EVALV["Evaluate on validation set<br/>compute macro-F1"]

    EVALV --> ISBEST{"New best<br/>val macro-F1?"}
    ISBEST -->|Yes| SAVE["Save  best.pt<br/>model_state_dict · epoch · val_f1 · config"]
    SAVE --> RESETP["Reset patience counter  →  0"]
    ISBEST -->|No| INCP["Increment patience counter"]

    RESETP --> EARLY{"patience >=<br/>early_stop_patience  (default 3)?"}
    INCP --> EARLY
    EARLY -->|No| S2
    EARLY -->|Yes| ESTOP["Early stop"]

    ESTOP --> LOAD["Load  best.pt"]
    LOAD --> TEST["Evaluate on test set"]
    TEST --> ART(["Save artifacts<br/>best.pt  ·  metrics.json  ·  report.md<br/>config.yaml  ·  split_indices.json  ·  train.log"])
```

### Two-stage training

The full model uses two training stages:

**Stage 1 — Pretrain (`epochs_stage1 = 3` by default):**
- Only CSP and ADV losses are active: `L = gamma*L_csp + beta*L_adv`
- The sarcasm head *does not produce predictions* (its gradients are not computed)
- **Purpose:** Let the encoder first learn a clean embedding structure (contrastive) and erase shortcut signals (adversarial) before the main task adds noise. Adding all losses from the start can cause interference — the encoder may learn shortcuts to minimise `L_sarc` before the adversary has a chance to suppress them.
- Skipped when `epochs_stage1 = 0` or when neither CSP nor ADV is enabled (no reason to pretrain without at least one auxiliary loss)

**Stage 2 — Fine-tune (`epochs_stage2 = 10` by default):**
- All enabled losses are active
- Early stopping on validation macro-F1 with patience (default 3 epochs) — training stops when the validation metric has not improved for 3 consecutive epochs
- The best checkpoint (by val macro-F1) is saved throughout and restored at the end before test evaluation

**Why early stopping on macro-F1 (not loss)?** The validation loss includes auxiliary terms (CSP, ADV) that don't directly reflect sarcasm classification quality. Macro-F1 is a direct measure of classification performance on the actual task, and it is robust to class imbalance — the NHDSD dataset is approximately balanced but not perfectly so.

### Optimiser

**AdamW** with:
- Learning rate: `2e-5` — a standard fine-tuning learning rate for BERT. Higher values risk catastrophic forgetting of BERT's pre-trained knowledge; lower values slow convergence.
- Weight decay: `0.01` — L2 regularisation on all parameters *except* biases and LayerNorm parameters. AdamW applies weight decay correctly (decoupled from the adaptive gradient update), unlike the original Adam with L2.
- Gradient clipping: max norm `1.0` — prevents exploding gradients, which can occur when the contrastive or adversarial losses produce large gradients at the start of training.

All parameters (encoder + all heads) share the same learning rate. A more sophisticated setup could use a lower learning rate for the pre-trained encoder and a higher rate for the newly initialised heads, but the single learning rate is simpler and typically works well for BERT fine-tuning.

### Mixed precision

On CUDA GPUs:
- **bf16** (default on H100): `torch.amp.autocast("cuda", dtype=torch.bfloat16)` — bfloat16 has the same range as float32 (8 exponent bits) but half the precision. It is numerically stable enough that no loss scaling is needed. H100 has dedicated bf16 Tensor Cores.
- **fp16**: `torch.amp.autocast("cuda", dtype=torch.float16)` + `GradScaler` — float16 has limited range, so loss scaling is required to prevent underflow in gradients. The `GradScaler` automatically adjusts the scale factor.
- **TF32**: `torch.backends.cuda.matmul.allow_tf32 = True` enables TensorFloat-32 for matrix multiplications on Ampere+ GPUs. TF32 uses the same 8-bit exponent as float32 but only 10 mantissa bits (vs. 23 for float32), giving roughly 8x speedup on matmul with negligible accuracy loss for neural network training.
- Falls back to **fp32** on CPU (mixed precision is a no-op).

### NaN detection

If any loss term becomes non-finite (NaN or ±Inf) during training, the system:
1. Logs which loss term diverged and its value
2. Dumps the value of every scalar output tensor for debugging
3. **Raises a hard error** — fail-fast rather than silently producing garbage results

The most likely causes of NaN are: KL divergence with near-zero probabilities (guarded by clamping), InfoNCE with extreme similarity values (rare with L2-normalised embeddings), or very large gradients (guarded by gradient clipping).

---

## 7. Dataset

> Source: [`docs/data_pipeline.mmd`](docs/data_pipeline.mmd)

```mermaid
flowchart TD
    START(["build_dataloaders(cfg)"])

    START --> ENV{"NHDSD_PATH<br/>env var set?"}
    ENV -->|Yes| ENVL["Load from NHDSD_PATH"]
    ENV -->|No| CSV{"data/raw/nhdsd.csv<br/>exists?"}
    CSV -->|Yes| CSVL["Load CSV"]
    CSV -->|No| JSON{"data/raw/nhdsd.json<br/>exists?"}
    JSON -->|Yes| JSONL["Load JSON  line-by-line"]
    JSON -->|No| ERR(["Hard error  ·  FileNotFoundError<br/>clear message: where to put the dataset<br/>no silent download  ·  no interactive prompt"])

    ENVL --> DF["DataFrame<br/>headline  ·  is_sarcastic  columns"]
    CSVL --> DF
    JSONL --> DF

    DF --> SPLIT["Stratified split  ·  seed from config<br/>80% train  /  10% val  /  10% test<br/>stratified on sarcasm label"]
    SPLIT --> IDX["Save split_indices.json<br/>→ artifacts/runs/run_id/"]

    SPLIT --> TOK["HuggingFace Tokenizer<br/>matches encoder  bert-base-uncased<br/>max_length=128  ·  padding=max_length  ·  truncation=True"]
    TOK --> DS["NHDSDDataset  per split<br/>__getitem__ returns:<br/>input_ids  ·  attention_mask  ·  y  ·  raw_headline  ·  idx"]

    DS --> DL["DataLoader<br/>batch_size from config<br/>shuffle train only  ·  num_workers=0"]
    DL --> OUT(["train_loader  /  val_loader  /  test_loader<br/>→ src.train"])
```

**NHDSD** — News Headlines Dataset for Sarcasm Detection (v2)

- ~28,600 headlines with binary labels (`is_sarcastic: 0/1`)
- Sarcastic headlines sourced from **The Onion** (a satirical news website)
- Non-sarcastic headlines sourced from **HuffPost** (a real news outlet)
- The two sources have different editorial styles, which creates the shortcut problem ADV is designed to address

### Splits

- **80 / 10 / 10** train / val / test, stratified by label with `seed = 42`
- **Stratification** ensures each split has the same class ratio as the full dataset — important when the dataset has class imbalance, and good practice even for balanced datasets to avoid unlucky splits
- Split indices are saved to `run_dir/split_indices.json` for exact reproducibility — loading the same indices in a future run gives identical train/val/test sets
- **Why 10 % val?** With ~28k examples, 10 % gives ~2,860 validation examples — enough for stable macro-F1 estimates. A larger val set would reduce training data.

### Tokenisation

Uses the HuggingFace tokenizer matching the encoder (`bert-base-uncased`):
- `max_length = 128` tokens — news headlines are typically 5–20 words, well within this limit; very rare long headlines are truncated
- `padding = "max_length"` — pads all sequences to 128 tokens for batched matrix operations; padded positions are excluded via `attention_mask`
- `truncation = True` — handles the rare case of extremely long headlines

**Why must the tokenizer match the encoder?** BERT's vocabulary and subword tokenisation (WordPiece) is specific to its pre-training setup. Using a different tokenizer would produce token IDs that do not correspond to BERT's vocabulary, producing garbage outputs.

### DataLoader

Each split is wrapped in a PyTorch `DataLoader`:
- `batch_size` from config (typically 32 or 64)
- `shuffle = True` for train, `False` for val/test — random ordering ensures the model sees examples in varied batches (important for DSIN's minibatch pairing and CSP's in-batch negatives)
- `num_workers = 0` — avoids multiprocessing issues with HuggingFace tokenizers (which can deadlock with forked processes)

Each batch item contains: `input_ids`, `attention_mask`, `y` (label), `raw_headline` (original text string), `idx` (dataset index). The `raw_headline` is needed by DSIN (for pseudo-labelling) and ADV (for shortcut label computation); the `idx` is needed for saving split indices.

---

## 8. Evaluation Metrics

Computed on validation (for early stopping and model selection) and test (for final reporting):

| Metric | Description | Why used |
|--------|-------------|----------|
| **Macro-F1** (primary) | Unweighted average of per-class F1 scores | Robust to class imbalance; directly reflects per-class performance; used for early stopping |
| Accuracy | Fraction of correct predictions | Simple and interpretable; can be misleading if classes are imbalanced |
| Precision (macro) | Average of per-class precision: TP / (TP + FP) | Measures how many predicted sarcastic (or non-sarcastic) headlines are correct |
| Recall (macro) | Average of per-class recall: TP / (TP + FN) | Measures how many actual sarcastic (or non-sarcastic) headlines are detected |
| Confusion matrix | 2×2 matrix of TP / FP / TN / FN | Shows the breakdown of error types — whether the model is better at detecting one class |

**Why macro-F1 as primary?** The NHDSD dataset is approximately balanced (slightly more non-sarcastic than sarcastic), but macro-F1 is still preferred over accuracy because:
1. It penalises a model that is good at one class but poor at the other
2. It is the standard metric in sarcasm detection literature, enabling comparison to prior work
3. It is more robust to mild class imbalance than accuracy

**Metrics are computed in `src/utils/metrics.py`** using scikit-learn's `f1_score`, `accuracy_score`, `precision_score`, `recall_score`, and `confusion_matrix` with `average="macro"` where applicable.

---

## 9. Artifacts Contract

Every completed training run writes the following files into its run directory `artifacts/runs/<run_id>/`:

| File | Contents | Notes |
|------|----------|-------|
| `config.yaml` | Exact YAML snapshot of the config used | Written immediately at run start, before any training |
| `best.pt` | Best model checkpoint | Contains `model_state_dict`, `epoch`, `val_f1`, `config` |
| `metrics.json` | Val and test metrics at best checkpoint | Written after test evaluation; presence signals run completion |
| `report.md` | Human-readable run summary | Includes GPU info, config summary, metrics table |
| `train.log` | Full structured training log | One line per batch/epoch/event |
| `split_indices.json` | Train/val/test indices into the dataset | Enables exact reproduction of the same splits |
| `run_info.json` | Machine-readable summary | `{run_id, run_dir, artifacts_root, best_epoch, val_f1, test_f1, gpu_name}` |

**Incomplete run detection:** A run is considered complete only if `metrics.json` is present. Any summarisation or logging tool that reads run directories must check for `metrics.json` before reading metrics — and must skip or mark as incomplete any directory that lacks it.

**`run_info.json` schema:**
```json
{
  "run_id": "baseline_enc_20260222_143022",
  "run_dir": "/path/to/artifacts/runs/baseline_enc_20260222_143022",
  "artifacts_root": "/path/to/artifacts",
  "best_epoch": 4,
  "val_f1": 0.872,
  "test_f1": 0.861,
  "gpu_name": "NVIDIA H100 80GB HBM3"
}
```

---

## 10. File Map

```
src/
  models/
    encoder.py          BERT encoder + CLS/mean pooling + sarcasm MLP head
    dsin.py             Literal & contextual sentiment heads, KL divergence, incongruity
    csp.py              Projection head, InfoNCE contrastive loss
    grl.py              Gradient reversal layer + adversary classifier
    full_model.py       Composes all modules, routes losses, handles stage logic
  data/
    nhdsd.py            Dataset loading, stratified splits, tokenisation, dataloaders
    sentiment_pseudo.py Keyword-based pseudo-label generator for literal sentiment
    shortcuts.py        Punctuation/length/caps bucketing for shortcut proxy labels
  train.py              Two-stage training loop, GPU probe, checkpointing, early stopping
  eval.py               Checkpoint evaluation, ablation summary generation
  utils/
    config.py           YAML config loading + validation
    seed.py             Deterministic seeding (Python, NumPy, PyTorch, CUDA)
    metrics.py          Macro-F1, accuracy, precision, recall, confusion matrix
    io.py               Run directory management, GPU probe, report generation
    logging.py          Structured stdout + file logging
```

---

## 11. Ablation Study Design

The ablation study isolates the contribution of each module by running 5 variants with **identical hyperparameters, seed, and data splits** — only the module toggles differ. This is the standard approach for fair module-level evaluation in NLP.

**Why use the same seed and splits?** Any performance difference between variants must come from the architectural change, not from a lucky/unlucky random split or different initialisation. Fixing these controls all confounders.

**Expected findings and reasoning:**

| Variant | Expected result | Why |
|---------|----------------|-----|
| **ENC** | Solid baseline (e.g., F1 ~0.83–0.87) | BERT is a strong pre-trained model; even without auxiliary losses it captures many sarcasm patterns |
| **ENC+DSIN** | Modest improvement over ENC | Explicit incongruity signal gives the head a better feature; effect size depends on how much the two heads diverge |
| **ENC+CSP** | Improvement in generalisation | Better-structured embeddings reduce overfitting to training-specific patterns |
| **ENC+ADV** | Improvement or no degradation | Removing shortcut reliance may hurt on the in-domain test set (which has the same shortcuts) but should hurt less than it helps on out-of-domain data |
| **FULL** | Best or near-best | All three signals complement each other; some interaction effects may slightly reduce individual contributions |

**Interpreting failure cases:**
- If ENC+ADV underperforms ENC: the shortcut removal is hurting in-domain performance (the shortcuts are also real signals in this dataset). This is expected and not a bug.
- If FULL underperforms ENC+DSIN or ENC+CSP individually: there may be gradient conflict between losses. Check loss weights and consider reducing beta/gamma.
- If all variants perform identically: check that the module toggles are actually having an effect (log enabled losses each epoch).

Results are saved to `artifacts/reports/ablation_summary.md` and `ablation_summary.json` with a comparison table. The summary generator reads per-run `metrics.json` files — it never defaults missing metrics to 0 and skips any run without a completed `metrics.json`.

