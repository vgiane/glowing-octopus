# Neural Networks and LLMs: Self-Study Schema

Oct 20, 2026 · @Valerio Gianella · revised 21.12.2026

## How to read this schema

Goal: technical understanding of the basics and of the main architectural advances; the application layer (the LLM pipeline) as an overview only.

Five core blocks, about 155 to 185 hours, all free, all runnable on the MacBook. Block 5 is optional (20 to 30 h). The earlier build-an-LLM-from-scratch track is parked at the end of this file.

The field is organised along three axes on top of a common trunk; every real system is one choice per axis.

| Part | Question it answers | Block | Depth |
| --- | --- | --- | --- |
| Trunk | How does any deep network train at all | 1 | deep |
| Axis A, architecture | What structure of the data is built into the model | 2 | deep |
| Axis B, objective | Where the learning signal comes from | 3 | deep |
| Axis C, adaptation | How a trained model is put to use | 4 | overview |

Working mode for every mechanism in blocks 1 to 3:

1. Derive it on paper.
2. Implement it in 50 to 150 lines of PyTorch.
3. Differential test against the PyTorch primitive with torch.allclose.
4. One small run on MNIST or CIFAR-10, on MPS or CPU.

Criteria applied to every row:

1. Oracle: a differential target against a PyTorch primitive, a reference number or a published result, so a solo learner can tell right from wrong.
2. Tacit over derivable: videos only for content you cannot derive in 15 minutes; derivable objects are derived on paper first, then implemented as confirmation.
3. One repository: every mechanism gets a module and a test; no large training runs, no course assignments.
4. No novelty before its baseline: each advance is studied against what it replaced.
5. Artefact per unit: code in the repo, a derivation page, or a note; video is capped at 25 percent of hours.

Columns: Resource = what to use, in order; Link = where to find it; Date = when you engaged with or completed the row, left blank until then. Below each table, one line per subject: Comments = how to use it and what to skip; after the divider, Optional = material around the topic that is not part of the course.

Abbreviations: DD = Karpathy Deep Dive into LLMs; Z2H = Karpathy Neural Networks Zero to Hero; UDL = Prince, Understanding Deep Learning; CS336 = Stanford Language Modeling from Scratch; GDL = Bronstein et al., Geometric Deep Learning.

## Block 0: Primer and tooling (10 to 15 h)

Goal: a map of the whole LLM pipeline, PyTorch in your hands, and your own repository started.

| Subject | Resource | Link | Date |
| --- | --- | --- | --- |
| Map of the field | Karpathy, Deep Dive into LLMs like ChatGPT (3.5 h video) | [Karpathy YouTube channel](https://www.youtube.com/@AndrejKarpathy) | 21.10 |
| Statistics to deep learning map | Your own 2-page note | none | 22.10 |
| Matrix calculus | Parr and Howard, The Matrix Calculus You Need for Deep Learning | [explained.ai](https://explained.ai/matrix-calculus/) | 26.10 |
| PyTorch | PyTorch 60-minute blitz, then einops | [Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html), [einops](https://einops.rocks/) |  |
| Your repository | A GitHub repo, pytest, uv or pip, pre-commit | [GitHub](https://github.com/), [uv](https://docs.astral.sh/uv/) | 21.10 |

**Comments**

- **Map of the field**: Watch once, in full, before anything else. Pretraining, SFT, RLHF, tokenisation, hallucination, all in one pass. Write a one-page map from memory afterwards.
- **Statistics to deep learning map**: Write it yourself: LM = autoregressive conditional density; cross-entropy = NLL; perplexity = exp(mean NLL); SGD = Robbins Monro; Adam = diagonally preconditioned SGD; weight decay = Gaussian prior (approximate under AdamW); temperature = tempering; DPO = Bradley Terry MLE; GRPO = REINFORCE with group baseline; scaling laws = power-law regression. 3 to 4 h.
- **Matrix calculus**: 30-minute skim for notation; you know the content.
- **PyTorch**: Tensors, autograd, nn.Module, a training loop. 3 to 4 h. Use einops for every reshape from day one.
- **Your repository**: Every block adds modules and tests. Commit weekly at minimum. 1 h setup.

---

**Optional**

- **Map of the field**: Karpathy, Intro to LLMs (1 h, 2023) on the same channel: older, shorter version of the same map
- **Statistics to deep learning map**: Murphy, Probabilistic Machine Learning: An Introduction (free PDF) ch 1, 4, 8 if you want the mapping done for you
- **Matrix calculus**: Petersen and Pedersen, The Matrix Cookbook, as a lookup table
- **PyTorch**: PyTorch internals (ezyang blog) if you want to know how autograd is implemented
- **Your repository**: plain CSV plus matplotlib for run tracking

## Block 1: Trunk (40 to 45 h)

Goal: what every deep network shares. Backprop, MLPs, residual connections, normalisation, optimisation and regularisation, implemented, tested and debugged from loss curves.

| Subject | Resource | Link | Date |
| --- | --- | --- | --- |
| Backprop and autograd | Self-derivation on paper, then a micrograd-style scalar autograd in your repo with a finite-difference gradient check | [micrograd repo](https://github.com/karpathy/micrograd) as the diff target after your attempt |  |
| MLP training dynamics | Z2H makemore part 3: activations, gradients, BatchNorm | [Z2H page](https://karpathy.ai/zero-to-hero.html) |  |
| Residual connections and normalisation | UDL ch 11; implement BatchNorm, LayerNorm and RMSNorm; train a 20-layer MLP with and without residuals | [UDL PDF](https://udlbook.github.io/udlbook/), [ResNet, arXiv 1512.03385](https://arxiv.org/abs/1512.03385) |  |
| Optimisation | Implement SGD with momentum, Adam and AdamW yourself; differential test against torch.optim on a toy quadratic | [UDL ch 6](https://udlbook.github.io/udlbook/) |  |
| Regularisation and generalisation | UDL ch 8 and 9 read fast; experiments on your MLP: weight decay, dropout, early stopping, label smoothing | [UDL PDF](https://udlbook.github.io/udlbook/) |  |
| Debugging from curves | Injected-bug exercise on your own MLP: wrong init scale, forgotten zero\_grad, learning rate 10x too high, data leakage | your repo |  |
| Reference text | UDL, Prince (free PDF) | [udlbook.github.io](https://udlbook.github.io/udlbook/) |  |

**Comments**

- **Backprop and autograd**: Chain rule on a DAG; derive in under an hour, implement in 3 to 4 h, check against finite differences and against torch.autograd. Skip the Z2H micrograd video, it is derivable.
- **MLP training dynamics**: The one video with content you cannot derive: what dead activations look like, why init scale matters, how to read gradient and update histograms. Build along, 6 to 8 h. Skip makemore parts 1, 2, 4, 5.
- **Residual connections and normalisation**: The two ideas that make depth trainable and that appear in every architecture of block 2. Derive why x + f(x) keeps the gradient path open (Jacobian = I + ∂f/∂x). Differential tests against nn.BatchNorm1d, nn.LayerNorm, nn.RMSNorm. Know which statistic each one normalises over (batch, features, features without centring) and why sequence models avoid the batch one. 5 to 6 h.
- **Optimisation**: Why Adam: diagonal preconditioning with EMA second moments. Why AdamW: decoupled decay. Cosine schedule with warmup. 4 to 5 h.
- **Regularisation and generalisation**: Read for argument, not vocabulary; your statistics covers bias-variance. Run the experiments, 4 to 5 h.
- **Debugging from curves**: Diagnose each from loss and gradient curves only, before looking at the code. 3 to 4 h. This is the skill no lecture teaches.
- **Reference text**: The one book for the whole programme, one chapter per branch: 6 to 9 trunk, 10 convolution, 11 residuals, 12 transformers, 13 graphs, 15 GANs, 17 VAEs, 18 diffusion, 19 RL. Each chapter has notebooks that serve as an oracle. Ch 3 to 5 are below your level. About 10 h of reading in this block.

---

**Optional**

- **Backprop and autograd**: UDL ch 7 (Gradients and initialization) as the reference; the Z2H micrograd video if you get stuck
- **MLP training dynamics**: makemore parts 1 and 2 as text only if you want the bigram and MLP setup; part 4 (manual backprop) is a good 2 h exercise, not required
- **Residual connections and normalisation**: Ioffe and Szegedy, Batch Normalization ([arXiv 1502.03167](https://arxiv.org/abs/1502.03167)); Ba et al., Layer Normalization ([arXiv 1607.06450](https://arxiv.org/abs/1607.06450))
- **Optimisation**: Loshchilov and Hutter, Decoupled Weight Decay (AdamW paper, arXiv 1711.05101)
- **Regularisation and generalisation**: UDL ch 20 (Why does deep learning work) for the open questions
- **Debugging from curves**: Karpathy, [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/) (blog, 2019)
- **Reference text**: d2l.ai (Dive into Deep Learning) as the code-first alternative reference; Fleuret, The Little Book of Deep Learning (free PDF, 160 pages) as a compact overview

## Block 2: Architectures, axis A (45 to 50 h)

Goal: for each family, the forward equation, the assumption about the data it hard-codes, its parameter count and its cost in the input size; each core layer implemented and tested against the PyTorch primitive.

| Family | Data structure | Built-in assumption | Cost in input size n |
| --- | --- | --- | --- |
| MLP | flat vector | none | O(n²) parameters per layer |
| CNN | grid | locality, translation equivariance | O(n) compute, parameters independent of n |
| RNN, LSTM | sequence | order, fixed-size state | O(n) compute, sequential |
| Transformer | set of tokens plus positions | almost none | O(n²) compute, parallel |
| GNN | graph | permutation equivariance | O(edges) |

| Subject | Resource | Link | Date |
| --- | --- | --- | --- |
| Convolution, ResNet, U-Net | UDL ch 10; derive conv as a weight-tied Linear layer; a ResNet block; a minimal conv U-Net on MNIST | [UDL PDF](https://udlbook.github.io/udlbook/), [ResNet, arXiv 1512.03385](https://arxiv.org/abs/1512.03385) |  |
| Recurrence and gating | Olah, Understanding LSTM Networks (blog); an RNN and an LSTM cell from scratch; Mamba paper as reading | [Olah post](https://colah.github.io/posts/2015-08-Understanding-LSTMs/), [Mamba, arXiv 2312.00752](https://arxiv.org/abs/2312.00752) |  |
| Attention and the transformer | UDL ch 12; Z2H, Let's build GPT from scratch (2 h video); Vaswani et al.; ViT paper | [Z2H page](https://karpathy.ai/zero-to-hero.html), [Attention Is All You Need, arXiv 1706.03762](https://arxiv.org/abs/1706.03762), [ViT, arXiv 2010.11929](https://arxiv.org/abs/2010.11929) |  |
| Graph networks and geometric deep learning | Distill, A Gentle Introduction to Graph Neural Networks; UDL ch 13; GDL ch 1 and 5; one GCN layer | [Distill](https://distill.pub/2021/gnn-intro/), [GDL, arXiv 2104.13478](https://arxiv.org/abs/2104.13478), [GCN, arXiv 1609.02907](https://arxiv.org/abs/1609.02907) |  |
| Architecture map | Your own note, in the style of the statistics to deep learning map | none |  |

**Comments**

- **Convolution, ResNet, U-Net**: Derive on paper: output size (n − k + 2p)/s + 1, parameter count, receptive field, and conv as a Linear layer on unfolded patches with shared weights; oracle: your F.unfold plus matmul against nn.Conv2d. Then a ResNet block and a small U-Net (two down, two up, skip connections), reused as the diffusion backbone in block 3. Compare to your CIFAR-10 MLP at equal parameter count. 8 to 10 h.
- **Recurrence and gating**: h_t = f(h_{t−1}, x_t). Derive the vanishing gradient from the product of Jacobians, then see how the LSTM cell state gives an additive path, the same idea as a residual connection. Oracle: your cells against nn.RNN and nn.LSTM with copied weights. Mamba as reading only: a selective linear state space as a linear-time substitute for attention. 7 to 9 h.
- **Attention and the transformer**: The largest row. Derive attention as a softmax-weighted average with data-dependent weights, softmax(QKᵀ/√d)V, and why √d. Build along with the video, then rewrite from memory. Oracle: your attention against F.scaled\_dot\_product\_attention. Then on paper: causal mask, residual stream, encoder vs decoder vs encoder-decoder, positional encodings (sinusoidal, learned, RoPE), and ViT as image = sequence of patches. Modern block (pre-norm, RMSNorm, SwiGLU, grouped-query attention) as reading, one of them implemented with a test. 18 to 20 h.
- **Graph networks and geometric deep learning**: Message passing: aggregate neighbours with a permutation-invariant function, update. Implement one GCN layer on a small graph (Cora or Zachary's karate club). Then the unifying view: CNN = translation symmetry on a grid, GNN = permutation symmetry on a graph, transformer = GNN on a complete graph with learned edge weights. 6 to 7 h.
- **Architecture map**: The closing artefact of the block: per family the equation, the symmetry, the parameter count, the cost, where it is used and where it breaks. Written from memory. 4 h.

---

**Optional**

- **Convolution, ResNet, U-Net**: Stanford CS231n notes on ConvNets; Ronneberger et al., U-Net (arXiv 1505.04597); LeCun et al., Gradient-Based Learning Applied to Document Recognition (1998) for LeNet-5
- **Recurrence and gating**: d2l.ai ch 9 and 10 for a code-first treatment; Karpathy, The Unreasonable Effectiveness of RNNs (2015 blog); [The Annotated S4](https://srush.github.io/annotated-s4/); Mamba 2 paper; time-series foundation models (Chronos, TimesFM) if forecasting interests you
- **Attention and the transformer**: Alammar, The Illustrated Transformer (blog); Lilian Weng, The Transformer Family v2 (blog); RoFormer ([arXiv 2104.09864](https://arxiv.org/abs/2104.09864)) for RoPE; the 3-D visualisation at [bbycroft.net/llm](https://bbycroft.net/llm)
- **Graph networks and geometric deep learning**: the GDL lectures at [geometricdeeplearning.com](https://geometricdeeplearning.com/); AlphaFold 2 as the showcase of equivariant attention
- **Architecture map**: an Anki deck built from it with the existing anki/build\_deck.py pattern

## Block 3: Objectives, axis B (40 to 50 h)

Goal: derive the loss of each learning paradigm and train one small model for the main ones. The most probabilistic block, so your statistics does most of the work.

| Paradigm | Optimises | Examples |
| --- | --- | --- |
| Supervised | p(y \| x) from labels | classification, regression (done in block 1) |
| Self-supervised | predict part of x from the rest | next token, masked token, contrastive |
| Generative | p(x), then sample | autoregressive, VAE, GAN, diffusion, flow matching |
| Reinforcement | E[reward], no targets | policy gradient, Q-learning |

| Subject | Resource | Link | Date |
| --- | --- | --- | --- |
| Self-supervised and representation learning | Lilian Weng, Contrastive Representation Learning (blog); BERT and CLIP papers; derive InfoNCE; a small autoencoder | [Weng post](https://lilianweng.github.io/posts/2021-05-31-contrastive/), [BERT, arXiv 1810.04805](https://arxiv.org/abs/1810.04805), [CLIP, arXiv 2103.00020](https://arxiv.org/abs/2103.00020) |  |
| VAEs and the ELBO | UDL ch 17; derive the ELBO yourself; implement a VAE on MNIST | [UDL PDF](https://udlbook.github.io/udlbook/) |  |
| GANs | UDL ch 15; Goodfellow et al.; derivation only | [GAN, arXiv 1406.2661](https://arxiv.org/abs/1406.2661) |  |
| Diffusion theory | Lilian Weng, What are Diffusion Models (blog); UDL ch 18; DDPM paper | [Weng post](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/), [DDPM, arXiv 2006.11239](https://arxiv.org/abs/2006.11239) |  |
| Diffusion practice | Implement DDPM from scratch on MNIST with your U-Net from block 2 | [HF diffusion course](https://github.com/huggingface/diffusion-models-class) as the reference after your attempt |  |
| Flow matching | MIT 6.S184 Introduction to Flow Matching and Diffusion Models (lecture notes and labs); Lipman et al. paper | [MIT 6.S184](https://diffusion.csail.mit.edu/), [Flow Matching, arXiv 2210.02747](https://arxiv.org/abs/2210.02747) |  |
| Reinforcement learning basics | UDL ch 19; Spinning Up, Intro to Policy Optimization; REINFORCE on CartPole; AlphaZero paper | [Spinning Up](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html), [Gymnasium](https://gymnasium.farama.org/), [AlphaZero, arXiv 1712.01815](https://arxiv.org/abs/1712.01815) |  |

**Comments**

- **Self-supervised and representation learning**: Three ways to get a signal without labels: reconstruct (autoencoder), fill in (masked token, next token), tell apart (contrastive). Derive InfoNCE as the NLL of a K-way classification of the true pair among negatives. Implement a small autoencoder on MNIST with a 2-D bottleneck and plot it. Read CLIP for how two encoders are aligned and why that gives zero-shot classification. 6 to 7 h.
- **VAEs and the ELBO**: Variational inference you already know, with an encoder network. Reparameterisation trick as the pathwise gradient estimator. Keep the latent space 2-D so you can compare the plot with the autoencoder. 6 to 7 h.
- **GANs**: Derive the minimax objective, the optimal discriminator D* = p\_data / (p\_data + p\_g), and the generator loss as a Jensen-Shannon divergence. Understand mode collapse and why diffusion replaced GANs. No training run. 3 h.
- **Diffusion theory**: Forward process as a Gaussian Markov chain, reverse as learned denoising, loss as a weighted score-matching objective. Derive the simplified loss yourself. 6 to 8 h.
- **Diffusion practice**: From scratch first, reference second. Sampling steps, noise schedule and classifier-free guidance as small experiments. 8 to 10 h.
- **Flow matching**: The formulation used by Flux, SD3 and most new image and video models: regress a velocity field, sample with an ODE solver. Derive the conditional flow-matching loss; do the first labs. 6 to 8 h.
- **Reinforcement learning basics**: Derive the policy gradient theorem (item 9 of your statistics map already has the estimator); implement REINFORCE with a baseline on CartPole. Value functions, the Bellman equation and Q-learning as reading. AlphaZero for how a network, self-play and tree search combine. 6 to 7 h.

---

**Optional**

- **Self-supervised and representation learning**: SimCLR ([arXiv 2002.05709](https://arxiv.org/abs/2002.05709)); van den Oord et al., Contrastive Predictive Coding ([arXiv 1807.03748](https://arxiv.org/abs/1807.03748)) for the original InfoNCE
- **VAEs and the ELBO**: Kingma and Welling, Auto-Encoding Variational Bayes (arXiv 1312.6114)
- **GANs**: UDL ch 16 on normalizing flows, the other exact-likelihood family
- **Diffusion theory**: Song et al., Score-Based Generative Modeling through SDEs (arXiv 2011.13456) for the continuous-time view
- **Diffusion practice**: your transformer as the backbone, Peebles and Xie, DiT ([arXiv 2212.09748](https://arxiv.org/abs/2212.09748)); latent diffusion = diffusion in the latent space of a VAE
- **Flow matching**: Meta's Flow Matching Guide and Code (arXiv 2412.06264); one applied paper: GenCast (weather), AlphaFold 3 structure module, or Stable Diffusion 3
- **Reinforcement learning basics**: Sutton and Barto, [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html) ch 3, 6, 13; Lilian Weng, [Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)

## Block 4: LLM pipeline overview, axis C (20 to 25 h)

Goal: explain every stage from raw text to a deployed assistant, with the objective and the cost at each stage. Reading, lectures and arithmetic on paper; nothing is built.

| Subject | Resource | Link | Date |
| --- | --- | --- | --- |
| Tokenisation | Z2H, Let's build the GPT tokenizer (2 h video), watched, not built | [Z2H page](https://karpathy.ai/zero-to-hero.html) |  |
| Pretraining, data and scaling laws | CS336 lectures on architecture, data and scaling; Chinchilla paper | [CS336 site](https://cs336.stanford.edu/), [Chinchilla, arXiv 2203.15556](https://arxiv.org/abs/2203.15556) |  |
| Post-training | CS336 alignment lecture; items 8 and 9 of your statistics map; DeepSeek-R1 paper | [CS336 site](https://cs336.stanford.edu/), [R1, arXiv 2501.12948](https://arxiv.org/abs/2501.12948) |  |
| Inference | CS336 inference lecture; your own arithmetic for Llama 3 8B | [CS336 site](https://cs336.stanford.edu/) |  |
| Evaluation | CS336 evaluation lecture | [CS336 site](https://cs336.stanford.edu/) |  |
| Interpretability | Anthropic, A Mathematical Framework for Transformer Circuits | [Framework](https://transformer-circuits.pub/2021/framework/index.html) |  |
| Reading a current model | Llama 3 paper sections 3 and 4, or the DeepSeek-V3 architecture section | [Llama 3, arXiv 2407.21783](https://arxiv.org/abs/2407.21783), [DeepSeek-V3, arXiv 2412.19437](https://arxiv.org/abs/2412.19437) |  |
| Systems around the model | Your own note: LoRA, mixture of experts, retrieval, tools and agents | [LoRA, arXiv 2106.09685](https://arxiv.org/abs/2106.09685), [RAG, arXiv 2005.11401](https://arxiv.org/abs/2005.11401), [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) |  |

**Comments**

- **Tokenisation**: BPE as greedy merging of the most frequent pair. Know why perplexity depends on the tokenizer (item 3 of your map). 2 h.
- **Pretraining, data and scaling laws**: What is in the data, how it is filtered, what a scaling law claims. You already see through the regression (item 10 of your map). 4 to 5 h.
- **Post-training**: SFT = same loss on chat-formatted data with the prompt masked; RLHF, DPO and GRPO as you derived them. R1 for what RL on verifiable rewards adds. 3 to 4 h.
- **Inference**: KV cache = store keys and values of the prefix so each new token costs O(n) instead of O(n²); quantisation = fewer bits per weight. On paper for Llama 3 8B: 6ND training FLOPs, memory = parameters times bytes, KV cache size per token. 3 h.
- **Evaluation**: Your statistics is the advantage here: CIs on accuracy with small n, contamination, prompt sensitivity. 2 h.
- **Interpretability**: Enough to know what a residual stream, an attention head and an induction head are mechanistically. Read the first half closely. 3 to 4 h.
- **Reading a current model**: Active protocol: identify every component you met in block 2 and predict the ablation table before reading it. 2 to 3 h.
- **Systems around the model**: One paragraph each, with the equation where there is one (LoRA: W + BA with rank r). 2 h.

---

**Optional**

- **Tokenisation**: minbpe repo (Karpathy); tiktoken source
- **Pretraining, data and scaling laws**: Kaplan et al. (arXiv 2001.08361); FineWeb dataset card on Hugging Face; OLMo 2 report for a fully open training recipe
- **Post-training**: DPO paper (arXiv 2305.18290); GRPO in DeepSeekMath (arXiv 2402.03300); Lilian Weng on RLHF and reward hacking
- **Inference**: Transformer Inference Arithmetic (kipply blog); vLLM docs on paged attention and continuous batching; LM Studio to run a quantised model locally
- **Evaluation**: lm-evaluation-harness README for what a benchmark run consists of
- **Interpretability**: one ARENA notebook on induction heads at [arena.education](https://arena.education/); Anthropic scaling monosemanticity paper
- **Reading a current model**: Qwen3 technical report
- **Systems around the model**: Hugging Face LLM Course at [huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course) for the tooling view

## Block 5, optional: Tabular and structured data (20 to 30 h)

Goal: know honestly when a neural network beats a GLM or gradient boosting on tabular data, and how to get calibrated distributional outputs from one. Mostly experiments on data you understand.

| Subject | Resource | Link | Date |
| --- | --- | --- | --- |
| Nets vs trees, the evidence | Grinsztajn et al., Why do tree-based models still outperform deep learning on tabular data; Gorishniy et al., Revisiting Deep Learning Models for Tabular Data | [Grinsztajn, arXiv 2207.08815](https://arxiv.org/abs/2207.08815), [Gorishniy, arXiv 2106.11959](https://arxiv.org/abs/2106.11959) |  |
| Categorical embeddings and architecture | Implement an MLP with learned embeddings for categoricals, numeric normalisation, residual blocks; compare to one-hot | your repo |  |
| Distributional outputs and calibration | Output a Poisson, gamma or mixture distribution via a parametric head; proper scoring rules; reliability diagrams; Guo et al. on calibration | [Guo, arXiv 1706.04599](https://arxiv.org/abs/1706.04599) |  |
| Insurance-flavoured benchmark | Wuthrich and Merz, Statistical Foundations of Actuarial Learning (open access), ch 7 on feed-forward networks; Holvoet, Antonio and Henckaerts benchmark on the freMTPL2 data | [Wuthrich and Merz, Springer](https://link.springer.com/book/10.1007/978-3-031-12409-9), [Holvoet et al., arXiv 2310.12671](https://arxiv.org/abs/2310.12671) |  |

**Comments**

- **Nets vs trees, the evidence**: Read both, then reproduce one comparison: MLP with embeddings vs LightGBM or XGBoost on one open dataset. 6 to 8 h.
- **Categorical embeddings and architecture**: The one design choice that matters on tabular data. 4 to 5 h.
- **Distributional outputs and calibration**: Your home ground: NLL as the loss, deviance as the metric, temperature scaling as post-hoc calibration. 6 to 8 h.
- **Insurance-flavoured benchmark**: Optional inside the block, but the best checkable experiment for you: GLM vs FFNN vs CANN with a published result to compare against. 8 to 10 h.

---

**Optional**

- **Nets vs trees, the evidence**: TabPFN v2 (Nature 2025) for the foundation-model approach to small tables
- **Categorical embeddings and architecture**: FT-Transformer from Gorishniy as the attention-based variant
- **Distributional outputs and calibration**: Conformal prediction (Angelopoulos and Bates, gentle introduction, arXiv 2107.07511) for distribution-free intervals
- **Insurance-flavoured benchmark**: Kuo, DeepTriangle (arXiv 1804.09253) for reserving; Wuthrich's neural chain-ladder papers

## Compute and tools

Everything runs on the MacBook (MPS or CPU): MNIST, CIFAR-10, CartPole and a character-level GPT are all small. No rented GPU and no paid course; planned spend is zero. Colab free tier is the fallback if a diffusion run is too slow.

Tools: Python, PyTorch 2.x, torchvision, einops, pytest, matplotlib, Gymnasium for CartPole. Avoid frameworks that hide the training loop (Lightning, Keras).

## Self-tests and schedule

Core = blocks 0 to 4, about 155 to 185 h: about 7 weeks at 25 h/week, about 17 weeks at 10 h/week. Block 5 adds 1 to 3 weeks.

| Week (25 h/week) | Block | Milestone | Date |
| --- | --- | --- | --- |
| 1 | 0, 1 | PyTorch blitz done, scalar autograd passing finite-difference checks, makemore 3 built along | |
| 2 | 1 | Normalisation layers and optimisers passing differential tests, 20-layer residual MLP trained, injected bugs diagnosed | |
| 3 | 2 | Conv, ResNet block and U-Net; RNN and LSTM cells; all tested against the PyTorch primitives | |
| 4 | 2 | Let's build GPT rebuilt from memory, attention tested, GCN layer, architecture map written | |
| 5 | 3 | Autoencoder and VAE with 2-D latent plots, InfoNCE and GAN derivations, diffusion theory | |
| 6 | 3 | DDPM on MNIST, flow matching labs, REINFORCE on CartPole | |
| 7 | 4 | LLM pipeline page, Llama 3 8B arithmetic, one model report read, systems note | |

Self-test after block 2:

- [ ] For MLP, CNN, LSTM, transformer and GNN: forward equation, built-in symmetry, parameter count and cost in the input size, written from memory
- [ ] Conv, LSTM cell, attention and one normalisation layer each written from memory and passing a differential test against the PyTorch primitive
- [ ] Vanishing gradient in an RNN and the residual fix derived on one page
- [ ] Three injected bugs diagnosed from loss curves alone
- [ ] One page: why the transformer replaced the RNN and what it costs

Self-test after block 4:

- [ ] ELBO, DDPM simplified loss, flow-matching loss, InfoNCE and the policy gradient each derived on one page
- [ ] DDPM samples and a VAE latent plot in the repo
- [ ] The three-axis table (architecture, objective, adaptation) filled from memory for five current systems: an LLM, an image generator, AlphaZero, AlphaFold, CLIP
- [ ] The LLM pipeline drawn on one page with the objective at each stage: tokenisation, pretraining, SFT, RL, inference
- [ ] KV-cache memory and compute trade-off computed on paper for Llama 3 8B
- [ ] One current model report read with every architectural component named and traced to block 2

Rules that keep a solo learner honest: derive before watching; no video without the IDE or paper open; video under 25 percent of hours; one test per mechanism; weekly commit; one short note per block.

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

Sources: the links in each table, plus [Understanding Deep Learning](https://udlbook.github.io/udlbook/), [Karpathy Zero to Hero](https://karpathy.ai/zero-to-hero.html), the [CS336 course site](https://cs336.stanford.edu/), [MIT 6.S184](https://diffusion.csail.mit.edu/) and [Geometric Deep Learning](https://geometricdeeplearning.com/). Hour estimates are about 1.5 to 2.5 times video length plus derivation and implementation time.
