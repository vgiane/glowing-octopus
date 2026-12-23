# Neural Networks and LLMs: Self-Study Schema

Oct 20, 2026 · @Valerio Gianella · revised 22.12.2026

## Objective

Technical understanding of the basics and of the main architectural advances in neural networks, with the application layer (the LLM pipeline) as an overview only.

The field is a common trunk plus three axes; every real system is one choice per axis.

| Part | Question it answers | Block | Depth |
| --- | --- | --- | --- |
| Trunk | How does any deep network train at all | 1 | build |
| Axis A, architecture | What structure of the data is built into the model | 2 | build |
| Axis B, objective | Where the learning signal comes from | 3 | build |
| Axis C, adaptation | How a trained model is put to use | 4 | read |

Core = blocks 0 to 4, about 150 to 180 h, free, everything runs on the MacBook. Block 5 (tabular, actuarial) is optional, 20 to 30 h.

## How to use this file

1. Follow the path table below top to bottom. "Needs" lists steps that must be done first, beyond the previous one. Put the date in the last column when a step's "Done when" is met.
2. Each step has a card with the same five fields:
   - **Objective**: what you can do or explain afterwards.
   - **Do**: the tasks, in order.
   - **Use**: the material for the tasks.
   - **Done when**: the check that tells you the step is finished; usually a pytest test against a PyTorch primitive or a closed form.
   - **Optional**: material around the topic, not part of the course.
3. Working mode for blocks 1 to 3: derive on paper, implement in 50 to 150 lines, test against the oracle, one small run on MNIST or CIFAR-10. Block 4 is reading and arithmetic on paper.
4. Code goes in `src/glowing_octopus/<topic>.py`, tests in `tests/test_<topic>.py`, notes as markdown in the repo root.
5. Reference text for the whole programme: UDL (Prince, Understanding Deep Learning, free PDF at [udlbook.github.io](https://udlbook.github.io/udlbook/)). One chapter per branch: 6 to 9 trunk, 10 convolution, 11 residuals, 12 transformers, 13 graphs, 15 GANs, 17 VAEs, 18 diffusion, 19 RL. Each chapter has notebooks that can serve as extra exercises.

Rules: derive before watching; no video without the IDE or paper open; video under 25 percent of hours; weekly commit.

Abbreviations: DD = Karpathy, Deep Dive into LLMs; Z2H = Karpathy, Neural Networks Zero to Hero; UDL = Prince, Understanding Deep Learning; CS336 = Stanford, Language Modeling from Scratch; GDL = Bronstein et al., Geometric Deep Learning.

## The path

| # | Step | Hours | Objective | Needs | Date |
| --- | --- | --- | --- | --- | --- |
| **0** | **Primer and tooling** | **12 to 14** | | | |
| 0.1 | Map of the field | 5 | Name every stage of the LLM pipeline | | 21.10 |
| 0.2 | Statistics to deep learning map | 4 | Translate the DL vocabulary into statistics | | 22.10 |
| 0.3 | Matrix calculus | 0.5 | Read Jacobian notation fluently | | 26.10 |
| 0.4 | PyTorch | 3 | Tensors, autograd and reshapes without bugs or lookups | | |
| 0.5 | Your repository | 1 | A place where every step leaves code and a test | | 21.10 |
| **1** | **Trunk** | **31 to 38** | | | |
| 1.1 | Scalar autograd | 5 to 6 | Backprop as the chain rule on a graph, built yourself | 0.4 | |
| 1.2 | MLP training dynamics | 6 to 8 | Read activation and gradient statistics; why init matters | | |
| 1.3 | Residuals and normalisation | 6 to 7 | Why depth needs both; what each norm normalises over | | |
| 1.4 | Optimisers | 5 to 6 | Adam as preconditioned SGD; why AdamW decouples decay | 0.2 | |
| 1.5 | Regularisation | 6 to 7 | Which regulariser helps when, measured | | |
| 1.6 | Debugging from curves | 3 to 4 | Diagnose common bugs from loss curves alone | 1.2 | |
| **2** | **Architectures, axis A** | **43 to 50** | | | |
| 2.1 | Convolution, ResNet, U-Net | 8 to 10 | Conv as a Linear layer with shared weights; why it wins on images | 1.3 | |
| 2.2 | Recurrence and gating | 7 to 9 | Vanishing gradients and how gating fixes them | 1.3 | |
| 2.3 | Attention and the transformer | 18 to 20 | Write a decoder-only transformer from memory | 0.4, 1.3 | |
| 2.4 | Graph networks | 6 to 7 | Message passing; architecture as symmetry | 2.1, 2.3 | |
| 2.5 | Architecture map | 4 | Compare all families on one page | 2.1 to 2.4 | |
| **3** | **Objectives, axis B** | **41 to 50** | | | |
| 3.1 | Self-supervised learning | 6 to 7 | Three ways to learn without labels | 2.3 | |
| 3.2 | VAE and the ELBO | 6 to 7 | Derive the ELBO and the reparameterisation trick | 3.1 | |
| 3.3 | GANs | 3 | Minimax objective as a JS divergence; why GANs were replaced | | |
| 3.4 | Diffusion theory | 6 to 8 | Derive the DDPM loss from the ELBO | 3.2 | |
| 3.5 | Diffusion practice | 8 to 10 | Train and sample a DDPM | 2.1, 3.4 | |
| 3.6 | Flow matching | 6 to 8 | Derive the flow-matching loss; diffusion as a special case | 3.5 | |
| 3.7 | Reinforcement learning | 6 to 7 | Derive the policy gradient; train an agent | 0.2 | |
| **4** | **LLM pipeline overview, axis C** | **23 to 27** | | | |
| 4.1 | Tokenisation | 2 | BPE and why perplexity depends on the tokenizer | | |
| 4.2 | Pretraining, data, scaling | 4 to 5 | What goes in, how it is filtered, what scaling laws claim | | |
| 4.3 | Post-training | 3 to 4 | SFT, RLHF, DPO, GRPO and the loss of each | 3.7 | |
| 4.4 | Inference | 3 | KV cache, quantisation, compute and memory arithmetic | 2.3 | |
| 4.5 | Evaluation | 2 | What a benchmark number can and cannot tell | | |
| 4.6 | Interpretability | 3 to 4 | Residual stream, attention heads, induction heads | 2.3 | |
| 4.7 | Reading a current model | 2 to 3 | Trace every component of a frontier model to block 2 | 2.3 | |
| 4.8 | Systems around the model | 2 | LoRA, mixture of experts, retrieval, tools and agents | | |
| 4.9 | Synthesis | 2 | The three axes for five real systems, from memory | all | |
| **5** | **Optional: tabular and actuarial** | **20 to 30** | | | |
| 5.1 | Nets vs trees | 6 to 8 | When a network beats gradient boosting on tables | block 1 | |
| 5.2 | Categorical embeddings | 4 to 5 | The design choice that matters on tabular data | 5.1 | |
| 5.3 | Distributional outputs | 6 to 8 | Calibrated distributional heads and proper scores | 5.2 | |
| 5.4 | Insurance benchmark | 8 to 10 | GLM vs FFNN vs CANN against a published result | 5.3 | |

Schedule at 25 h/week, about 7 weeks; at 10 h/week, about 16 weeks.

| Week | Steps |
| --- | --- |
| 1 | 0.4, 1.1, 1.2 |
| 2 | 1.3 to 1.6 |
| 3 | 2.1, 2.2 |
| 4 | 2.3 to 2.5 |
| 5 | 3.1 to 3.4 |
| 6 | 3.5 to 3.7 |
| 7 | 4.1 to 4.9 |

## Block 0: Primer and tooling

### 0.1 Map of the field (5 h, done)

- **Objective**: name every stage of the LLM pipeline (pretraining, SFT, RLHF, tokenisation, inference) and what each optimises.
- **Do**: 1. Watch DD once, in full. 2. Write a one-page map from memory.
- **Use**: Karpathy, Deep Dive into LLMs like ChatGPT (3.5 h) on the [Karpathy YouTube channel](https://www.youtube.com/@AndrejKarpathy).
- **Done when**: the one-page map exists.
- **Optional**: Karpathy, Intro to LLMs (1 h, 2023), an older and shorter version of the same map.

### 0.2 Statistics to deep learning map (4 h, done)

- **Objective**: translate the deep-learning vocabulary into statistics you already know.
- **Do**: write the ten identities (LM, cross-entropy, perplexity, SGD, Adam, weight decay, temperature, DPO, GRPO, scaling laws), each with where it breaks.
- **Use**: your own knowledge; no lookup.
- **Done when**: `Statistics to Deep Learning Map.md` and its Anki deck exist.
- **Optional**: Murphy, Probabilistic Machine Learning: An Introduction (PDF in the repo) ch 1, 4, 8.

### 0.3 Matrix calculus (0.5 h, done)

- **Objective**: read Jacobian and gradient notation fluently.
- **Do**: skim for notation only.
- **Use**: Parr and Howard, [The Matrix Calculus You Need for Deep Learning](https://explained.ai/matrix-calculus/).
- **Done when**: you can write the shape of ∂L/∂W for a Linear layer y = Wx + b without thinking.
- **Optional**: Petersen and Pedersen, The Matrix Cookbook, as a lookup table.

### 0.4 PyTorch (3 h)

- **Objective**: use tensors, autograd and einops without bugs or lookups.
- **Do**:
  1. Tensors: broadcasting, view vs reshape vs contiguous, in-place ops, dtype, `torch.device("mps")`. Exercise: pairwise squared distances between x (n×d) and y (m×d) by broadcasting only.
  2. Autograd: call `backward()` twice and watch `.grad` double (why `zero_grad` exists); leaf vs non-leaf; `no_grad` vs `detach` vs `eval`. Exercise: OLS by gradient descent with a manual update `w -= lr * w.grad`.
  3. nn.Module: count your CIFAR Net's parameters by hand, 3072·256 + 256 + 256·10 + 10 = 789,258; look at `state_dict()`.
  4. Training loop: extend `pytorch_exploration.py` with a validation loss per epoch; time one epoch on MPS and on CPU.
  5. einops: `rearrange`, `reduce`, `repeat`, `einsum` on four patterns: patchify `b c (h p1) (w p2) -> b (h w) (p1 p2 c)`, head split `b n (h d) -> b h n d`, attention scores `b h i d, b h j d -> b h i j`, global average pool `b c h w -> b c`.
- **Use**: [PyTorch 60-minute blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) parts 1 and 2 (parts 3 and 4 are already covered by `pytorch_exploration.py`); [einops docs](https://einops.rocks/).
- **Done when**: `tests/test_pytorch_basics.py` passes, with oracles `torch.cdist(x, y)**2`, closed-form OLS (XᵀX)⁻¹Xᵀy, `sum(p.numel() for p in net.parameters())`, and the view/permute/matmul/mean equivalents of the einops patterns.
- **Optional**: ezyang, PyTorch internals (blog), for how autograd is implemented.

### 0.5 Your repository (1 h, done)

- **Objective**: a place where every step leaves code and a test.
- **Do**: uv project, pytest, pre-commit; layout `src/glowing_octopus/` plus `tests/`.
- **Use**: [uv](https://docs.astral.sh/uv/).
- **Done when**: `uv run pytest` runs.
- **Optional**: plain CSV plus matplotlib for run tracking.

## Block 1: Trunk

What every deep network shares. Run all experiments on your CIFAR-10 MLP from 0.4 unless stated otherwise.

### 1.1 Scalar autograd (5 to 6 h)

- **Objective**: explain backprop as the chain rule on a computation graph, and build it.
- **Do**:
  1. On paper: forward and backward pass of a 2-layer MLP for one example.
  2. Implement a `Value` class with `+`, `*`, `tanh`, `relu`, and `backward()` via topological sort.
  3. Train a tiny MLP on a 2-D toy dataset (two moons) with it.
- **Use**: UDL ch 7; [micrograd](https://github.com/karpathy/micrograd) as the diff target only after your own attempt.
- **Done when**: gradients match central finite differences (relative error below 1e-6) and match `torch.autograd` on the same expression.
- **Optional**: Z2H micrograd video, only if stuck.

### 1.2 MLP training dynamics (6 to 8 h)

- **Objective**: read activation, gradient and update statistics, and know why initialisation scale matters.
- **Do**:
  1. Build along with makemore part 3.
  2. Reproduce its diagnostics: activation histograms, fraction of saturated units, update-to-data ratio per layer.
  3. Apply them to your CIFAR MLP with a bad init (weights × 10) and with Kaiming init.
- **Use**: Z2H, makemore part 3 (activations, gradients, BatchNorm) on the [Z2H page](https://karpathy.ai/zero-to-hero.html). Skip parts 1, 2, 4, 5.
- **Done when**: initial loss ≈ ln 10 = 2.30 (already tested); one plot of bad vs Kaiming init; update-to-data ratio plotted per layer, near 1e-3.
- **Optional**: makemore parts 1 and 2 as text; part 4 (manual backprop) as a 2 h exercise.

### 1.3 Residual connections and normalisation (6 to 7 h)

- **Objective**: explain why depth needs both, and which statistic each normalisation uses.
- **Do**:
  1. On paper: the Jacobian of x + f(x) is I + ∂f/∂x, so the gradient path through the identity never vanishes.
  2. Implement BatchNorm (with running statistics), LayerNorm, RMSNorm. Note what each normalises over: batch, features, features without centring.
  3. Train a 20-layer MLP in four variants: plain, residual, norm, both.
- **Use**: UDL ch 11; [ResNet, arXiv 1512.03385](https://arxiv.org/abs/1512.03385) sections 1 to 3.
- **Done when**: differential tests pass against `nn.BatchNorm1d` (train and eval mode), `nn.LayerNorm`, `nn.RMSNorm`; a four-curve plot with one paragraph.
- **Optional**: Ioffe and Szegedy, [Batch Normalization, arXiv 1502.03167](https://arxiv.org/abs/1502.03167); Ba et al., [Layer Normalization, arXiv 1607.06450](https://arxiv.org/abs/1607.06450).

### 1.4 Optimisers (5 to 6 h)

- **Objective**: explain Adam as diagonally preconditioned SGD, and why AdamW decouples the decay.
- **Do**:
  1. Implement SGD with momentum, Adam and AdamW as `torch.optim.Optimizer` subclasses.
  2. Implement a cosine schedule with warmup.
  3. Compare the three on CIFAR.
- **Use**: UDL ch 6; items 4 to 6 of your statistics map.
- **Done when**: after 100 steps on a toy quadratic, your parameters equal those of `torch.optim` (allclose); one comparison plot.
- **Optional**: Loshchilov and Hutter, Decoupled Weight Decay (arXiv 1711.05101).

### 1.5 Regularisation (6 to 7 h)

- **Objective**: know which regulariser helps when, from measurement rather than folklore.
- **Do**:
  1. Read UDL ch 8 and 9 fast, for the argument; you know bias-variance.
  2. Write a prediction for each experiment, then run: weight decay, dropout, early stopping, label smoothing, each against the baseline.
- **Use**: UDL ch 8, 9.
- **Done when**: a table of train loss, validation loss and test accuracy per variant, next to your predictions.
- **Optional**: UDL ch 20, Why does deep learning work.

### 1.6 Debugging from curves (3 to 4 h)

- **Objective**: diagnose common bugs from loss and gradient curves alone.
- **Do**:
  1. Write a script that applies one of four bugs at random to a copy of your training loop without telling you which: init scale × 10, missing `zero_grad`, learning rate × 10, test data leaked into training.
  2. Diagnose each run from the curves before opening the code.
- **Use**: your repo.
- **Done when**: at least three of four bugs diagnosed blind.
- **Optional**: Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).

## Block 2: Architectures, axis A

Each architecture hard-codes an assumption about the data. For each family you learn the forward equation, the assumption, the parameter count and the cost in the input size n.

| Family | Data structure | Built-in assumption | Cost in input size n |
| --- | --- | --- | --- |
| MLP | flat vector | none | O(n²) parameters per layer |
| CNN | grid | locality, translation equivariance | O(n) compute, parameters independent of n |
| RNN, LSTM | sequence | order, fixed-size state | O(n) compute, sequential |
| Transformer | set of tokens plus positions | almost none | O(n²) compute, parallel |
| GNN | graph | permutation equivariance | O(edges) |

### 2.1 Convolution, ResNet, U-Net (8 to 10 h)

- **Objective**: derive convolution as a Linear layer with shared weights on patches, and see why it beats an MLP on images.
- **Do**:
  1. On paper: output size (n − k + 2p)/s + 1, parameter count, receptive field.
  2. Implement conv2d as `F.unfold` plus matmul.
  3. A ResNet block; a small CNN on CIFAR-10 against your MLP at equal parameter count.
  4. A small U-Net (two down, two up, skip connections) trained to denoise MNIST. Keep it for 3.5.
- **Use**: UDL ch 10; [ResNet, arXiv 1512.03385](https://arxiv.org/abs/1512.03385).
- **Done when**: your conv equals `nn.Conv2d` (allclose) for several stride and padding settings; a CNN vs MLP table; the U-Net returns the input shape.
- **Optional**: Stanford CS231n notes on ConvNets; Ronneberger et al., U-Net (arXiv 1505.04597); LeCun et al. 1998 for LeNet-5.

### 2.2 Recurrence and gating (7 to 9 h)

- **Objective**: explain the vanishing gradient in an RNN and how gating fixes it; know where state-space models fit.
- **Do**:
  1. On paper: ∂h_T/∂h_1 as a product of T Jacobians, and why it vanishes or explodes; the LSTM cell state as an additive path, the same idea as a residual.
  2. Implement an RNN cell and an LSTM cell.
  3. Train a character-level LSTM on Tiny Shakespeare.
  4. Read Mamba sections 1 to 3: a selective linear state space as a linear-time substitute for attention.
- **Use**: Olah, [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/); [Mamba, arXiv 2312.00752](https://arxiv.org/abs/2312.00752).
- **Done when**: your cells equal `nn.RNN` and `nn.LSTM` with copied weights; a plot of gradient norm against time step, RNN vs LSTM.
- **Optional**: d2l.ai ch 9 and 10; Karpathy, The Unreasonable Effectiveness of RNNs (2015); [The Annotated S4](https://srush.github.io/annotated-s4/); Mamba 2; Chronos or TimesFM if forecasting interests you.

### 2.3 Attention and the transformer (18 to 20 h)

- **Objective**: write a decoder-only transformer from memory and explain every component.
- **Do**:
  1. On paper: attention as a softmax-weighted average with data-dependent weights, softmax(QKᵀ/√d)V; why √d (variance of a dot product of d unit-variance terms); the causal mask.
  2. Build along with Let's build GPT.
  3. Rewrite it from memory in an empty file.
  4. On paper: encoder vs decoder vs encoder-decoder; positional encodings, sinusoidal, learned and RoPE.
  5. ViT: patchify with einops (from 0.4), then your transformer on CIFAR-10.
  6. Implement one modern component (pre-norm with RMSNorm, SwiGLU, or grouped-query attention) and compare loss before and after.
- **Use**: UDL ch 12; Z2H, Let's build GPT from scratch (2 h) on the [Z2H page](https://karpathy.ai/zero-to-hero.html); [Attention Is All You Need, arXiv 1706.03762](https://arxiv.org/abs/1706.03762); [ViT, arXiv 2010.11929](https://arxiv.org/abs/2010.11929).
- **Done when**: your multi-head attention equals `F.scaled_dot_product_attention` with and without the causal mask; your GPT's validation loss on Tiny Shakespeare is well below the bigram baseline of about 2.5 from the video; one before-and-after table for the modern component.
- **Optional**: Alammar, The Illustrated Transformer; Lilian Weng, The Transformer Family v2; [RoFormer, arXiv 2104.09864](https://arxiv.org/abs/2104.09864); the 3-D visualisation at [bbycroft.net/llm](https://bbycroft.net/llm).

### 2.4 Graph networks and geometric deep learning (6 to 7 h)

- **Objective**: message passing, and the unifying view that an architecture is a choice of symmetry.
- **Do**:
  1. Read the Distill introduction.
  2. Implement a GCN layer, H' = σ(ÂHW), and train it for node classification on Zachary's karate club or Cora.
  3. Write one paragraph: CNN = translation symmetry on a grid, GNN = permutation symmetry on a graph, transformer = GNN on a complete graph with learned edge weights.
- **Use**: Distill, [A Gentle Introduction to Graph Neural Networks](https://distill.pub/2021/gnn-intro/); UDL ch 13; [GDL, arXiv 2104.13478](https://arxiv.org/abs/2104.13478) ch 1 and 5; [GCN, arXiv 1609.02907](https://arxiv.org/abs/1609.02907).
- **Done when**: a test shows permutation equivariance, f(PX, PAPᵀ) = P f(X, A); the GCN beats an MLP that ignores the edges.
- **Optional**: GDL lectures at [geometricdeeplearning.com](https://geometricdeeplearning.com/); AlphaFold 2 as the showcase of equivariant attention.

### 2.5 Architecture map (4 h)

- **Objective**: compare all families on one page.
- **Do**: write `Architecture Map.md` from memory, in the style of the statistics map: per family the equation, the symmetry, the parameter count, the cost, where it is used, where it breaks. Then check it against your code and UDL.
- **Use**: your notes from 2.1 to 2.4.
- **Done when**: the note exists, plus one paragraph on why the transformer replaced the RNN and what that costs.
- **Optional**: an Anki deck built from it with the `anki/build_deck.py` pattern.

## Block 3: Objectives, axis B

Where the learning signal comes from. The most probabilistic block, so your statistics does most of the work.

| Paradigm | Optimises | Examples |
| --- | --- | --- |
| Supervised | p(y \| x) from labels | classification, regression (block 1) |
| Self-supervised | predict part of x from the rest | next token, masked token, contrastive |
| Generative | p(x), then sample | autoregressive, VAE, GAN, diffusion, flow matching |
| Reinforcement | E[reward], no targets | policy gradient, Q-learning |

### 3.1 Self-supervised and representation learning (6 to 7 h)

- **Objective**: the three ways to learn without labels: reconstruct, fill in, tell apart.
- **Do**:
  1. Autoencoder on MNIST with a 2-D bottleneck; plot the latent space coloured by digit.
  2. On paper: InfoNCE as the NLL of a K-way classification of the true pair among negatives.
  3. Read BERT section 3 (masked prediction) and CLIP section 2 (contrastive alignment of two encoders); write zero-shot classification as nearest text embedding.
- **Use**: Lilian Weng, [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/); [BERT, arXiv 1810.04805](https://arxiv.org/abs/1810.04805); [CLIP, arXiv 2103.00020](https://arxiv.org/abs/2103.00020).
- **Done when**: latent plot in the repo; your hand-written InfoNCE (explicit log-softmax) equals `F.cross_entropy` on the similarity matrix.
- **Optional**: [SimCLR, arXiv 2002.05709](https://arxiv.org/abs/2002.05709); [Contrastive Predictive Coding, arXiv 1807.03748](https://arxiv.org/abs/1807.03748) for the original InfoNCE.

### 3.2 VAE and the ELBO (6 to 7 h)

- **Objective**: derive the ELBO and the reparameterisation trick; generate samples from a latent model.
- **Do**:
  1. On paper: the ELBO from Jensen, and as log p(x) − KL(q ‖ posterior); the closed-form KL between two Gaussians.
  2. Implement a VAE on MNIST with a 2-D latent space.
  3. Compare its latent plot with the autoencoder of 3.1; sample from the prior.
- **Use**: UDL ch 17.
- **Done when**: your Gaussian KL equals `torch.distributions.kl_divergence`; test ELBO reported; latent plot and a grid of samples.
- **Optional**: Kingma and Welling, Auto-Encoding Variational Bayes (arXiv 1312.6114).

### 3.3 GANs (3 h)

- **Objective**: the minimax objective as a Jensen-Shannon divergence, and why diffusion replaced GANs.
- **Do**:
  1. On paper: the optimal discriminator D* = p_data / (p_data + p_g); substitute to get 2 JS(p_data ‖ p_g) − log 4.
  2. Note mode collapse and training instability as the reasons for the switch.
- **Use**: UDL ch 15; [GAN, arXiv 1406.2661](https://arxiv.org/abs/1406.2661).
- **Done when**: one-page derivation; UDL notebook 15.1 run.
- **Optional**: UDL ch 16 on normalizing flows, the other exact-likelihood family.

### 3.4 Diffusion theory (6 to 8 h)

- **Objective**: derive the DDPM training loss from the ELBO.
- **Do**:
  1. Forward process: the closed form q(x_t | x_0) = N(√ᾱ_t x_0, (1 − ᾱ_t) I).
  2. The Gaussian posterior q(x_{t−1} | x_t, x_0).
  3. The simplified loss ‖ε − ε_θ(x_t, t)‖² and its link to score matching.
- **Use**: Lilian Weng, [What are Diffusion Models](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/); UDL ch 18; [DDPM, arXiv 2006.11239](https://arxiv.org/abs/2006.11239).
- **Done when**: one-page derivation; a Monte Carlo test that iterating the chain t steps and sampling the closed form give the same mean and variance.
- **Optional**: Song et al., Score-Based Generative Modeling through SDEs (arXiv 2011.13456).

### 3.5 Diffusion practice (8 to 10 h)

- **Objective**: train and sample a DDPM, and see what the knobs do.
- **Do**:
  1. DDPM on MNIST with your U-Net from 2.1 plus a time embedding.
  2. Experiments: number of sampling steps; linear vs cosine noise schedule; classifier-free guidance on the digit label.
- **Use**: your derivation from 3.4; [HF diffusion course](https://github.com/huggingface/diffusion-models-class) as the reference after your own attempt.
- **Done when**: a grid of samples per digit; loss curve; experiment table.
- **Optional**: [DiT, arXiv 2212.09748](https://arxiv.org/abs/2212.09748), your transformer as the backbone; latent diffusion as diffusion in a VAE latent space.

### 3.6 Flow matching (6 to 8 h)

- **Objective**: derive the conditional flow-matching loss, and see diffusion as one choice of probability path.
- **Do**:
  1. On paper: regress a velocity field along the straight path x_t = (1 − t) x_0 + t x_1; the conditional loss.
  2. Flow matching on 2-D toy data (two moons) with an Euler ODE sampler.
  3. Flow matching on MNIST with your U-Net.
- **Use**: [MIT 6.S184](https://diffusion.csail.mit.edu/) lecture notes and labs; [Flow Matching, arXiv 2210.02747](https://arxiv.org/abs/2210.02747).
- **Done when**: two-moons samples plotted over the data; MNIST samples, with the number of steps compared to 3.5.
- **Optional**: Meta, Flow Matching Guide and Code (arXiv 2412.06264); one applied paper: GenCast, AlphaFold 3 or Stable Diffusion 3.

### 3.7 Reinforcement learning basics (6 to 7 h)

- **Objective**: derive the policy gradient, train an agent, and know how value functions and search fit in.
- **Do**:
  1. On paper: the policy gradient theorem (item 9 of your statistics map has the estimator).
  2. REINFORCE with and without a baseline on CartPole-v1.
  3. Read value functions, the Bellman equation, Q-learning.
  4. Read AlphaZero: network plus self-play plus tree search.
- **Use**: UDL ch 19; Spinning Up, [Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html); [Gymnasium](https://gymnasium.farama.org/); [AlphaZero, arXiv 1712.01815](https://arxiv.org/abs/1712.01815).
- **Done when**: average return of at least 475 over 100 episodes (the CartPole-v1 solved threshold); a plot of gradient variance with and without the baseline.
- **Optional**: Sutton and Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) ch 3, 6, 13; Lilian Weng, [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/).

## Block 4: LLM pipeline overview, axis C

Reading, lectures and arithmetic on paper; nothing is built. Each step ends in a short note, collected in `LLM Pipeline.md`.

### 4.1 Tokenisation (2 h)

- **Objective**: BPE, and why perplexity depends on the tokenizer.
- **Do**: watch the tokenizer video; write BPE as an algorithm in five lines.
- **Use**: Z2H, Let's build the GPT tokenizer, on the [Z2H page](https://karpathy.ai/zero-to-hero.html).
- **Done when**: the five lines, plus a link to item 3 of your statistics map.
- **Optional**: minbpe repo; tiktoken source.

### 4.2 Pretraining, data and scaling laws (4 to 5 h)

- **Objective**: what goes into pretraining, how data is filtered, what a scaling law claims.
- **Do**: CS336 lectures on architecture, data and scaling; Chinchilla paper.
- **Use**: [CS336](https://cs336.stanford.edu/); [Chinchilla, arXiv 2203.15556](https://arxiv.org/abs/2203.15556).
- **Done when**: a note with the data pipeline stages, the Chinchilla rule (about 20 tokens per parameter) and what a scaling law cannot claim (item 10 of your map).
- **Optional**: Kaplan et al. (arXiv 2001.08361); FineWeb dataset card; OLMo 2 report.

### 4.3 Post-training (3 to 4 h)

- **Objective**: the stages from base model to assistant, with the loss of each.
- **Do**: CS336 alignment lecture; DeepSeek-R1 paper, sections 1 and 2.
- **Use**: [CS336](https://cs336.stanford.edu/); items 8 and 9 of your map; [R1, arXiv 2501.12948](https://arxiv.org/abs/2501.12948).
- **Done when**: a note: SFT = cross-entropy with the prompt masked; reward model = Bradley Terry; RLHF, DPO and GRPO objectives; what RL on verifiable rewards added in R1.
- **Optional**: DPO (arXiv 2305.18290); GRPO in DeepSeekMath (arXiv 2402.03300); Lilian Weng on reward hacking.

### 4.4 Inference (3 h)

- **Objective**: KV cache, quantisation, and the compute and memory arithmetic of a real model.
- **Do**: CS336 inference lecture; compute on paper for Llama 3 8B (32 layers, 8 KV heads, head dimension 128).
- **Use**: [CS336](https://cs336.stanford.edu/).
- **Done when**: a note with: training FLOPs ≈ 6ND; weight memory = parameters × bytes per parameter in bf16 and in 4 bit; KV cache per token = 2 × layers × KV heads × head dimension × bytes, and its size at 8k context.
- **Optional**: Transformer Inference Arithmetic (kipply blog); vLLM docs on paged attention; LM Studio to run a quantised model locally.

### 4.5 Evaluation (2 h)

- **Objective**: what a benchmark number can and cannot tell.
- **Do**: CS336 evaluation lecture.
- **Use**: [CS336](https://cs336.stanford.edu/).
- **Done when**: the 95 % CI for an accuracy of 0.7 on a 500-question benchmark, the smallest difference between two models it can detect, and one paragraph each on contamination and prompt sensitivity.
- **Optional**: lm-evaluation-harness README.

### 4.6 Interpretability (3 to 4 h)

- **Objective**: residual stream, attention heads and induction heads, mechanistically.
- **Do**: read the first half closely.
- **Use**: Anthropic, [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html).
- **Done when**: one page: residual stream as a shared channel, QK and OV circuits, how two heads compose into an induction head.
- **Optional**: one ARENA notebook on induction heads at [arena.education](https://arena.education/); Anthropic, scaling monosemanticity.

### 4.7 Reading a current model (2 to 3 h)

- **Objective**: read a frontier model report and recognise every component.
- **Do**: before reading, predict the architecture choices; then read.
- **Use**: [Llama 3, arXiv 2407.21783](https://arxiv.org/abs/2407.21783) sections 3 and 4, or [DeepSeek-V3, arXiv 2412.19437](https://arxiv.org/abs/2412.19437) architecture section.
- **Done when**: every architectural component named and traced to a step of block 2, with your predictions marked right or wrong.
- **Optional**: Qwen3 technical report.

### 4.8 Systems around the model (2 h)

- **Objective**: the main techniques around a trained model, one paragraph each.
- **Do**: one paragraph each on LoRA (W + BA, rank r), mixture of experts, retrieval-augmented generation, tools and agents.
- **Use**: [LoRA, arXiv 2106.09685](https://arxiv.org/abs/2106.09685); [RAG, arXiv 2005.11401](https://arxiv.org/abs/2005.11401); Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents).
- **Done when**: the four paragraphs exist.
- **Optional**: Hugging Face [LLM Course](https://huggingface.co/learn/llm-course) for the tooling view.

### 4.9 Synthesis (2 h)

- **Objective**: place any system in the three axes.
- **Do**: from memory, fill the table below; then draw the LLM pipeline on one page with the objective at each stage.
- **Use**: nothing, then check against your notes.
- **Done when**: both pages exist.

| System | Architecture | Objective | Adaptation |
| --- | --- | --- | --- |
| An LLM assistant | | | |
| An image generator (Stable Diffusion, Flux) | | | |
| AlphaZero | | | |
| AlphaFold | | | |
| CLIP | | | |

## Block 5, optional: Tabular and actuarial

When a neural network beats a GLM or gradient boosting on tabular data, and how to get calibrated distributional outputs from one.

### 5.1 Nets vs trees, the evidence (6 to 8 h)

- **Objective**: know honestly when a network beats gradient boosting on tabular data.
- **Do**: read both papers; reproduce one comparison, MLP with embeddings vs LightGBM or XGBoost on one open dataset.
- **Use**: [Grinsztajn et al., arXiv 2207.08815](https://arxiv.org/abs/2207.08815); [Gorishniy et al., arXiv 2106.11959](https://arxiv.org/abs/2106.11959).
- **Done when**: your result next to the published one.
- **Optional**: TabPFN v2 (Nature 2025).

### 5.2 Categorical embeddings (4 to 5 h)

- **Objective**: the one design choice that matters on tabular data.
- **Do**: MLP with learned embeddings for categoricals, numeric normalisation, residual blocks; compare to one-hot.
- **Use**: your repo.
- **Done when**: comparison table.
- **Optional**: FT-Transformer from Gorishniy.

### 5.3 Distributional outputs and calibration (6 to 8 h)

- **Objective**: a network that outputs a calibrated distribution, not a point.
- **Do**: Poisson, gamma or mixture head; NLL as loss, deviance as metric; reliability diagram; temperature scaling.
- **Use**: [Guo et al., arXiv 1706.04599](https://arxiv.org/abs/1706.04599).
- **Done when**: reliability diagram before and after calibration; deviance against a GLM.
- **Optional**: conformal prediction, Angelopoulos and Bates (arXiv 2107.07511).

### 5.4 Insurance benchmark (8 to 10 h)

- **Objective**: GLM vs FFNN vs CANN on freMTPL2, against a published result.
- **Do**: follow Wuthrich and Merz ch 7; reproduce the benchmark.
- **Use**: [Wuthrich and Merz, Springer](https://link.springer.com/book/10.1007/978-3-031-12409-9); [Holvoet et al., arXiv 2310.12671](https://arxiv.org/abs/2310.12671).
- **Done when**: your deviances next to the published ones.
- **Optional**: Kuo, DeepTriangle (arXiv 1804.09253); Wuthrich's neural chain-ladder papers.

## Compute and tools

Everything runs on the MacBook (MPS or CPU): MNIST, CIFAR-10, CartPole, Tiny Shakespeare are all small. No rented GPU, no paid course; planned spend zero. Colab free tier as fallback if a diffusion run is too slow.

Tools: Python, PyTorch 2.x, torchvision, einops, pytest, matplotlib, Gymnasium. Avoid frameworks that hide the training loop (Lightning, Keras).

## Parked: hands-on LLM track

The earlier version of this schema (git history, before 21.12.2026) built a modern LLM end to end, about 150 to 200 h more. Parked, not rejected; take it up after block 4 if you want the engineering depth.

- CS336 assignment 1 (BPE, RMSNorm, RoPE, SwiGLU, AdamW, training loop under tests): [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)
- TinyStories and OpenWebText pretraining runs to the a1 reference loss; your own 4-size scaling fit; one data-filter experiment
- SFT with loss masking, then TRL on a small open model: [nanochat](https://github.com/karpathy/nanochat), [Smol Course](https://github.com/huggingface/smol-course)
- DPO and GRPO from scratch: [Raschka repo](https://github.com/rasbt/LLMs-from-scratch), [CS336 assignment 5](https://github.com/stanford-cs336/assignment5-alignment)
- KV cache and quantisation implemented in your own model
- Eval harness run on your own model: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- Engineering: mixed precision, torch.compile, flash attention, from Z2H, Let's reproduce GPT-2 (124M)
- Ablation capstone on your own model
- Guided alternative: Raschka, Build a Large Language Model (From Scratch)
- Compute for this track: Colab Pro or rented GPU hours, about 200 to 300 USD
