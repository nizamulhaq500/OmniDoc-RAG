# Mathematical Notes for OmniDoc-RAG

This file explains the math actually used in the OmniDoc-RAG codebase, step by step, without claiming results that were not derived or measured. Every formula here corresponds directly to code under `models/`, `losses/`, `data/`, and `evaluate_benchmarks.py`.

---

## 1. Document Images as 2D Patch Grids

A rendered PDF page or scanned image is resized isotropically onto a white square canvas of size $H \times W$ (default $1024 \times 1024$, RGB channels $C = 3$) and normalized with ImageNet channel statistics (`data/pdf_processor.py`):

$$\mathbf{I}_{\text{norm}}[c, y, x] = \frac{\mathbf{I}[c, y, x] / 255 - \mu_c}{\sigma_c}$$

A non-overlapping `Conv2d` layer with kernel size and stride $P = 32$ maps the image to $H_p \times W_p = 32 \times 32 = 1{,}024$ patch vectors of dimension $D = 768$:

$$\mathbf{X} \in \mathbb{R}^{B \times N \times D}, \quad N = \frac{H}{P} \cdot \frac{W}{P} = 1{,}024$$

Each patch covers a $32 \times 32$-pixel region of the page. Note that this is a single linear projection learned from scratch — it is **not** a pretrained ViT.

---

## 2. 1D Flattening vs. 2D Rotary Position Embeddings (2D-RoPE)

When a $H_p \times W_p$ grid is flattened in row-major order, patch $(r, c)$ gets sequence index:

$$\pi(r, c) = r \cdot W_p + c$$

Two horizontally adjacent patches $(r, c)$ and $(r, c+1)$ differ by $1$ in both 2D Euclidean distance and 1D index. Two vertically adjacent patches $(r, c)$ and $(r+1, c)$ also have 2D Euclidean distance $1$, yet their 1D index difference is $W_p$ (for $W_p = 32$, that is a ratio of $32\times$). This is a basic indexing property of row-major arrays.

### 2.1 How `models/rope2d.py` Works

Following RoPE (Su et al., 2021) extended to 2D grids (as in RoPE-2D / EVA-02 / Qwen2-VL), each attention head dimension $D_h$ (divisible by 4; here $D_h = 64$) is split into two halves of size $D_h / 2 = 32$:

- Half 1 rotates according to the vertical row coordinate $y \in \{0, \dots, H_p - 1\}$.
- Half 2 rotates according to the horizontal column coordinate $x \in \{0, \dots, W_p - 1\}$.

The inverse frequencies for each axis ($k = 0, \dots, D_h/4 - 1$) are:

$$\theta_k = \text{base}^{-\frac{2k}{D_h / 2}} = 10000^{-\frac{4k}{D_h}}$$

Given a vector $\mathbf{u} = [\mathbf{u}_1, \mathbf{u}_2]$ where each half has length $D_h / 2$, `apply_rotary_emb_2d` computes:

$$\text{RoPE}_{2D}(\mathbf{u}, y, x) = \mathbf{u} \odot \cos(\boldsymbol{\phi}) + [-\mathbf{u}_2, \mathbf{u}_1] \odot \sin(\boldsymbol{\phi})$$

where $\boldsymbol{\phi} = [y\boldsymbol{\theta}, x\boldsymbol{\theta}, y\boldsymbol{\theta}, x\boldsymbol{\theta}]$. That pairs each coordinate $j$ in the first quarter ($y$) with $j + D_h/2$, and each coordinate in the second quarter ($x$) with $j + D_h/2$, applying an exact 2D planar rotation matrix:

$$\begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}$$

In `models/rope2d.py`, angles and trigonometric tables are computed in `float32` first and then cast to the tensor dtype to avoid precision loss in `float16`.

### 2.2 Important Distinction: Self-Attention vs. Cross-Attention

- **Applied to both $\mathbf{q}$ and $\mathbf{k}$ (self-attention on the 2D grid):** Because $\mathbf{R}(y_1)^\top \mathbf{R}(y_2) = \mathbf{R}(y_2 - y_1)$ and $\mathbf{R}(x_1)^\top \mathbf{R}(x_2) = \mathbf{R}(x_2 - x_1)$, the dot product depends only on the relative offset $(\Delta y, \Delta x) = (y_1 - y_2, x_1 - x_2)$. Shifting both tokens by the same grid vector $(\delta y, \delta x)$ leaves the dot product unchanged (up to floating-point rounding).
- **Applied only to $\mathbf{k}$ (Perceiver cross-attention in `models/perceiver.py`):** Learned latent queries do **not** live on the 2D grid, so only keys $\mathbf{k}$ are rotated. In that case $\langle \mathbf{q}, \mathbf{R}(y, x)\mathbf{k} \rangle$ is **not** translation-invariant — it acts as a sinusoidal absolute 2D positional encoding injected into the keys.

---

## 3. Perceiver Resampler (`models/perceiver.py`)

Directly indexing all $N = 1{,}024$ patch vectors of dimension $D = 768$ in `float16` takes:

$$1{,}024 \times 768 \times 2\text{ bytes} = 1{,}536\text{ KB/page}\; (\approx 1.5\text{ MB/page})$$

A Perceiver Resampler introduces $K = 64$ learned latent query vectors $\mathbf{Z} \in \mathbb{R}^{K \times D}$ and attends over the $N$ visual patch tokens:

$$\mathbf{Q} = \text{LN}(\mathbf{Z}) \mathbf{W}_Q, \quad \mathbf{K} = \text{LN}(\mathbf{X}) \mathbf{W}_K, \quad \mathbf{V} = \text{LN}(\mathbf{X}) \mathbf{W}_V$$

$$\mathbf{A} = \text{softmax}\!\left(\frac{\mathbf{Q} \mathbf{K}_{\text{RoPE}}^\top}{\sqrt{D_h}}\right) \in \mathbb{R}^{B \times H \times K \times N}$$

$$\mathbf{Z}' = \mathbf{Z} + (\mathbf{A}\mathbf{V})\mathbf{W}_O, \qquad \mathbf{Z}_{\text{out}} = \mathbf{Z}' + \text{MLP}(\text{LN}(\mathbf{Z}'))$$

Two variants exist in the repository:

1. **`SingleLayerPerceiverResampler` (`resampler_v1`)**: 1 cross-attention + FFN layer, no latent self-attention, L2-normalized outputs. This is the exact architecture saved in `checkpoints/omnidoc_step_12000.pt`.
2. **`PerceiverResampler` (`resampler_v2`)**: Multi-layer blocks (`depth=2` by default), each with cross-attention, latent self-attention ($K \times K$), and FFN, followed by `LayerNorm`.

With $K = 64$ latents of dimension $768$:

- Storage in `float16`: $64 \times 768 \times 2 = 98{,}304\text{ bytes} = 96\text{ KB/page}$ ($16\times$ smaller than storing all $1{,}024 \times 768$ patches).
- Note: Comparing against ColPali's $1{,}024 \times 128$ index ($256\text{ KB/page}$ in `float16`), our current checkpoint stores $96\text{ KB/page}$ ($2.67\times$ smaller, not $16\times$, because our latent dimension is $768$ rather than $128$). Adding a projection down to $d = 128$ would yield $16\text{ KB/page}$ ($16\times$ smaller than ColPali).
- Cross-attention matrix cost scales as $\mathcal{O}(K N)$ instead of $\mathcal{O}(N^2)$ for patch self-attention.

### 3.1 Effective Rank and Cross-Attention Entropy

To monitor whether latent tokens collapse onto identical features, we measure two real diagnostic quantities:

- **Singular-value effective rank (Roy & Vetterli, 2007):** Given singular values $\sigma_1 \ge \dots \ge \sigma_K \ge 0$ of a latent matrix $\mathbf{Z} \in \mathbb{R}^{K \times D}$, let $p_i = \sigma_i / \sum_j \sigma_j$. Then $\text{erank}(\mathbf{Z}) = \exp\!\left(-\sum_i p_i \ln p_i\right) \in [1, K]$.
- **Cross-attention entropy:** For each head and latent row $\mathbf{a} \in \Delta^{N-1}$, $H(\mathbf{a}) = -\sum_{n=1}^N a_n \ln a_n \in [0, \ln N]$. For $N = 1{,}024$, maximum (uniform) entropy is $\ln 1024 \approx 6.931\text{ nats}$.

Note that high-dimensional i.i.d. Gaussian vectors in $\mathbb{R}^{768}$ are already nearly orthogonal by concentration of measure, so standard `N(0, 0.02^2)` initialization does **not** automatically collapse to rank 1. (Stiefel/row-orthonormal initialization satisfies $\mathbf{Z}\mathbf{Z}^\top = \mathbf{I}_K$, not $\mathbf{Z}^\top \mathbf{Z} = \mathbf{I}_K$, since $K < D$.)

---

## 4. MaxSim Late Interaction & Symmetric InfoNCE (`losses/contrastive_loss.py`)

Both query token vectors $\mathbf{Q}_i \in \mathbb{R}^{L \times D}$ and document latents $\mathbf{D}_j \in \mathbb{R}^{K \times D}$ are L2-normalized along $D$. Following ColBERT (Khattab & Zaharia, 2020), the relevance score is the masked sum of per-query-token maxima:

$$S_{i,j} = \sum_{l=1}^{L} m_{i,l} \cdot \max_{k \in \{1,\dots,K\}} \left(\hat{\mathbf{q}}_{i,l}^\top \hat{\mathbf{d}}_{j,k}\right)$$

where $m_{i,l} \in \{0, 1\}$ zeroes out padding tokens.

During training on a batch of $B$ paired queries and pages with temperature $\tau \in [0.01, 1.0]$ (parameterized via `log_tau` or `log_inv_tau`), the symmetric InfoNCE loss is:

$$\mathcal{L}_{Q \to D} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(S_{i,i}/\tau)}{\sum_{j=1}^{B} \exp(S_{i,j}/\tau)}, \qquad \mathcal{L}_{D \to Q} = -\frac{1}{B} \sum_{j=1}^{B} \log \frac{\exp(S_{j,j}/\tau)}{\sum_{i=1}^{B} \exp(S_{i,j}/\tau)}$$

$$\mathcal{L}_{\text{sym}} = \frac{1}{2}\left(\mathcal{L}_{Q \to D} + \mathcal{L}_{D \to Q}\right)$$

When multiple queries in a batch share the same `doc_id` (common in DocVQA, which has roughly 3.9 questions per page), passing `doc_ids` masks those off-diagonal entries to $-10^9$ so a page is not penalized as a negative against itself.

In the backward pass, the gradient of $\max_k (\hat{\mathbf{q}}_{i,l}^\top \hat{\mathbf{d}}_{j,k})$ flows only to the winning latent $k^*(l) = \arg\max_k (\hat{\mathbf{q}}_{i,l}^\top \hat{\mathbf{d}}_{j,k})$ (ties break to the first index in PyTorch).

---

## 5. Retrieval Metrics & Uniform Random Baseline (`evaluate_benchmarks.py`)

For a query whose single relevant page ranks at 1-indexed position $r \in \{1, \dots, N\}$:

- **Recall@K:** $\mathbb{1}[r \le K]$, averaged over queries and reported as a percentage.
- **MRR (Mean Reciprocal Rank):** $\frac{1}{|Q|} \sum_{q \in Q} \frac{1}{r_q}$.
- **nDCG@K:** $\mathbb{1}[r \le K] / \log_2(r + 1)$ (binary relevance with one relevant page per query).

Under a uniform random ranking over $N$ unique pages ($\mathbb{P}(r = k) = 1/N$):

$$\mathbb{E}[1/r] = \frac{H_N}{N} = \frac{1}{N} \sum_{k=1}^{N} \frac{1}{k} \approx \frac{\ln N + \gamma}{N}$$

$$\mathrm{Var}(1/r) = \frac{1}{N} \sum_{k=1}^{N} \frac{1}{k^2} - \left(\frac{H_N}{N}\right)^2$$

where $\gamma \approx 0.5772$ is the Euler–Mascheroni constant. This is a standard sanity-check baseline (not a novel theorem). Note that for DocVQA validation, multiple questions map to the same document page, so queries are not strictly independent when forming a normal-approximation $z$-statistic.
