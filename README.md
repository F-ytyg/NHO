# NHO: Neural Homeostatic Optimizer

A drop-in optimizer wrapper that adds neuron-level homeostatic feedback on top of AdamW.

`NHO` keeps AdamW's first/second moment estimates and decoupled weight decay untouched. It tracks the mean activation of every hidden unit, compares it with a set-point fixed at the first training step, and rescales that unit's update by a bounded gain. The idea is borrowed from homeostatic plasticity in computational neuroscience, where individual neurons defend their own average firing rate instead of the whole population being clamped to one value.

The implementation is a single file (`NHO.py`, ~70 lines) built on `torch.optim.AdamW`.

---

## Key idea

For a hidden layer with `d` units and a mini-batch of size `B`:

1. **Activity** — average activation of unit `j` over the batch
   $$a_j = \frac{1}{B}\sum_{b=1}^{B} h_j(x_b)$$
2. **State** — exponential moving average with memory coefficient `alpha`
   $$e_j \leftarrow (1-\alpha)\,e_j + \alpha\,a_j$$
3. **Set-point** — the mean activity at step 1, a single scalar shared by all units and **kept fixed** for the whole run
   $$a^\star = \frac{1}{d}\sum_{j=1}^{d} a_j^{(1)}$$
4. **Standardized deviation** — deviation measured in units of the between-unit spread
   $$\delta_j = \frac{a^\star - e_j}{\sigma_e + \epsilon}$$
5. **Bounded gain** — saturation by `tanh`, positive by construction, hard-clipped
   $$\gamma_j = \mathrm{clip}\big(\exp(\lambda \tanh \delta_j),\, \gamma_{\min},\, \gamma_{\max}\big)$$
6. **Update** — AdamW takes its step, then the per-unit gain rescales the delta of the first layer
   $$\theta \leftarrow \theta_{\text{old}} + \gamma \odot (\theta_{\text{new}} - \theta_{\text{old}})$$

With `lambda = 0.2` the gain lives in `[0.82, 1.22]`, i.e. at most 22% amplification or 18% suppression per step. Setting `lambda = 0` makes NHO identical to AdamW, which is what makes the ablation trivially clean.

Because the gain multiplies the *whole* AdamW delta, weight decay of that layer is rescaled along with the gradient term. See [Implementation notes](#implementation-notes).

---

## Results

Synthetic nonlinear regression, single-hidden-layer MLP (20-64-1, tanh), 500 steps, batch 128, three seeds. Both methods share every hyperparameter (`lr=1e-3`, `weight_decay=1e-4`) — the baseline was **not** tuned separately.

| Method | Seed | Test MSE | Train loss (last 50) |
|---|---|---|---|
| AdamW | 1 | 0.222009 | 0.275896 |
| AdamW | 2 | 0.229430 | 0.285536 |
| AdamW | 3 | 0.224645 | 0.278473 |
| AdamW | mean | **0.225361** | 0.279968 |
| NHO | 1 | 0.215071 | 0.269372 |
| NHO | 2 | 0.224872 | 0.282539 |
| NHO | 3 | 0.216097 | 0.268940 |
| NHO | mean | **0.218680** | 0.273617 |

- Test MSE: `0.225361 → 0.218680`, a relative reduction of **2.96%** (3/3 seeds improve)
- Train loss: `0.279968 → 0.273617`, **2.27%** lower (3/3 seeds improve)
- Paired over seeds: mean difference `6.68e-3`, std `2.01e-3`, `t = 5.77`, `df = 2`, two-sided `p ≈ 0.029`
- Seed-to-seed std: `0.00539` (NHO) vs `0.00376` (AdamW) — NHO is *not* more stable here

Read the numbers with care: at 500 steps both methods sit at a training loss around `0.27`, two orders of magnitude above the `0.0025` noise floor implied by the data. The run is in the under-trained regime, so the gap is better described as a difference in early convergence speed than in final solution quality. With three seeds the t-test has very little power.

---

## Repository layout

```
.
├── NHO.py        # optimizer, model, synthetic data, training loop, CLI
└── README.md
```

`NHO.py` is self-contained: an `MLP`, the `NeuroHomeoAdamW` optimizer, a synthetic dataset generator, and an `argparse` entry point that runs AdamW and NHO back to back under identical seeds.

---

## Requirements

- Python 3.9+
- PyTorch 2.0+ (CPU is enough; CUDA optional)

```bash
pip install torch
```

---

## Usage

```bash
python NHO.py
python NHO.py --steps 500 --seeds 3 --device cuda
python NHO.py --steps 2000 --seeds 5 --lambda-homeo 0.4 --alpha 0.005
```

| Flag | Default | Meaning |
|---|---|---|
| `--steps` | `500` | optimization steps per run |
| `--seeds` | `3` | number of random seeds per method |
| `--device` | `cuda` if available else `cpu` | torch device |
| `--lambda-homeo` | `0.2` | feedback strength `lambda` |
| `--alpha` | `0.01` | EMA memory coefficient (time constant ≈ `1/alpha` steps) |

Expected output:

```
device=cuda, steps=500, seeds=3
adamw        seed=1 test_mse=0.222009 train_last50=0.275896 time=0.3s
...
adamw        mean_test_mse=0.225361

neurohomeo   seed=1 test_mse=0.215071 train_last50=0.269372 time=0.3s
...
neurohomeo   mean_test_mse=0.218680
```

Each run: fresh seeds, same data (generator seed is fixed at 7), 1792 train / 256 test split, 500 steps of 128-sample batches drawn with replacement.

---

## What the script actually trains

Data — 20-dimensional standard normal input, deterministic target with a linear part, a periodic term, a multiplicative interaction, and Gaussian noise:

```python
y = 0.7*x[:,0:1] - 0.4*x[:,1:2] + torch.sin(1.5*x[:,2:3]) + 0.25*x[:,3:4]*x[:,4:5] + 0.05*torch.randn(n,1)
```

Model — `Linear(20, 64) → Tanh → Linear(64, 1)`, 1409 parameters.

Optimizers — identical settings for both arms; the only difference is whether the per-unit gain is injected before each `step()`.

---

## Algorithm

```
input : params theta, lr eta, memory alpha, feedback lambda, betas, gain bounds, weight decay
init  : m <- 0, v <- 0, e <- 0, t <- 0
repeat
  1  sample a mini-batch, forward to get h and the prediction, backward to get g
  2  a_j <- batch-mean activation of unit j
  3  t <- t + 1
     if t == 1: e <- a, set-point a* <- mean_j a_j
     else     : e <- (1 - alpha) e + alpha a
  4  delta <- (a* - e) / (std(e) + eps)
     gamma <- clip(exp(lambda * tanh(delta)), gamma_min, gamma_max)
  5  theta_old <- copy of the first-layer parameters
  6  update m, v with bias correction, run one AdamW step -> theta_new
  7  theta <- theta_old + gamma * (theta_new - theta_old)   # first layer only
until step budget exhausted
```

Complexity: `O(P)` per step, same order as AdamW. The extra work is one batch reduction (`O(Bd)`), one `d`-dimensional EMA and standardization (`O(d)`), and one copy of the first-layer parameters (`O(P1)`). State overhead is `O(d)` — an activity vector, a scalar set-point, a gain vector.

---

## Implementation notes

- **Granularity.** The gain is per hidden unit, not per layer. `fc1.weight` has shape `(64, 20)`, so the gain is reshaped to `(64, 1)` and broadcast across each row; `fc1.bias` gets the same 64 values element-wise. Every input weight of a unit is scaled by one positive scalar, so the unit's update direction is unchanged — only its speed.
- **Scope.** Only `fc1` is regulated. With a single hidden layer that covers every hidden unit; `fc2` stays pure AdamW.
- **Weight decay is rescaled.** The gain is applied to the difference between the pre- and post-step parameters, and AdamW's decoupled decay lives inside that difference. A unit with a large gain therefore also gets relatively weaker weight decay. Moving the decay outside the gain is a one-line change (`p.mul_(1 - lr*wd)` after the rescale) if you need the two effects separated.
- **Fixed set-point.** The target is computed once and never updated, so the feedback measures drift relative to the *start* of training, not to the current population mean. If the whole layer's activity drifts down together, every gain goes above 1 and the mechanism degrades into a global multiplier instead of a balancing term.
- **Statistical, not biological.** The activity variable is a batch-mean activation, not a firing rate; the set-point does not develop; the gain acts on gradient updates rather than on synaptic efficacy. It is an abstraction of the homeostatic loop, not a simulation of it.
- **No extra tuning.** `alpha = 0.01` corresponds to a ~100-step memory, roughly a fifth of the 500-step run. `lambda = 0.2` bounds the per-step correction at ±22%. Both were chosen from the mechanism, not searched.

---

## Limitations

1. Activity is only a proxy for how much a unit contributes. A quiet unit may simply be unneeded, in which case amplifying its update injects noise.
2. The fixed set-point penalizes legitimate movement of the operating point during training.
3. Validated on one synthetic regression task, one architecture, 500 steps. No classification, no transformers, no long training.
4. No ablation: the code compares NHO against AdamW only, so the separate contributions of activity estimation and feedback are not isolated.
5. Three seeds. The reported p-value says the direction is consistent, not that the effect is established.

---

## Citation

```bibtex
@misc{xiao2026nho,
  title  = {Design and Study of an Adaptive Optimizer Based on Neural Homeostatic Regulation},
  author = {Xiao, Junyuan},
  year   = {2026},
  note   = {Course project, Wuhan University of Technology}
}
```

## License

MIT
