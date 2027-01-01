# Deep Learning in Finance (Baruch MFE)

This repository hosts the lecture material, notebooks, homework, and final project for the Baruch College MFE elective **Deep Learning in Finance (Fall 2026)**.

The course runs seven sessions. **All seven weeks and the final project are now published:** slides, companion notebooks, and an optional homework for every week.

## Course Syllabus
- Download the full syllabus from [`Syllabus/DeepLearningInFinance_Syllabus_BaruchMFE_Fall2026.pdf`](Syllabus/DeepLearningInFinance_Syllabus_BaruchMFE_Fall2026.pdf).
- **Grading.** Research paper presentation 40%, final project 60%. Weekly homeworks are optional and ungraded — they are provided as practice and as preparation for the final project.
- **Paper presentation.** The Assignment 1 handout is at [`Assignments/DeepLearningInFinance_Assignment1_PaperPresentation_BaruchMFE_Fall2026.pdf`](Assignments/DeepLearningInFinance_Assignment1_PaperPresentation_BaruchMFE_Fall2026.pdf).
- **Changes for Fall 2026.** The asset pricing papers that previously filled a session of their own are now distributed to the week whose architecture they use: the virtue of complexity work moves to Week 1, deep learning statistical arbitrage to Week 2, and deep learning in asset pricing to Week 5, alongside GANs. Two sessions are new this year: **Foundation Models for Tabular Data**, which grew out of the Week 2 Part III material into a session of its own, and **Deep Factor Models**, which replaces the planned lecture on Bayesian deep networks (Dixon & Polson stay on as readings). **Graph Neural Networks** is taught as Week 7 in place of Neural ODEs and neural point processes, which are dropped this year to keep the course at seven sessions; the Neural ODE lecture remains in the syllabus source, commented out.

## Week 1 — Theoretical Foundations and the Virtue of Complexity

Approximation power of deep versus shallow networks, the Universal Approximation Theorem, double descent and overparameterization, scaling laws, and the spectral view of trained weights.

- **Slides.** [`lecture_slides/week1/TheoreticalFoundation.pdf`](lecture_slides/week1/TheoreticalFoundation.pdf) — Theoretical Foundations of Deep Learning, Parts I–III (110 slides).
- **Theory notebooks** in [`src/notebooks/theory/`](src/notebooks/theory/):
  - [approximation.ipynb](src/notebooks/theory/approximation.ipynb) — compositional functions and the depth advantage
  - [double_descent.ipynb](src/notebooks/theory/double_descent.ipynb) — the double descent risk curve
  - [scaling_laws.ipynb](src/notebooks/theory/scaling_laws.ipynb) — how error falls with model and data size
  - [spectral_analysis.ipynb](src/notebooks/theory/spectral_analysis.ipynb) — weight spectra of a fine-tuned language model
- **Virtue of complexity.** The double descent and overparameterization material closes with Kelly et al., *The Virtue of Complexity in Return Prediction*. Replication code: [TheVirtueOfComplexity_PaperReplication](https://github.com/omroot/TheVirtueOfComplexity_PaperReplication).
- **Homework (optional).** Start with [`homeworks/week1/hw01.md`](homeworks/week1/hw01.md). Four notebooks sit alongside it: depth versus width on compositional functions, double descent, spectral analysis of a fine-tuned language model, and the virtue of complexity in market timing (random features and ridge regression as the number of features grows past the number of observations). Part 3 needs `weightwatcher`.

The theory notebooks import their helper functions from `src/dlf/theory/`, so run them from inside `src/notebooks/theory/` — each one adds the repository root to `sys.path` on its first cell. The homework notebooks are self-contained and need no course code.

## Week 2 — Transformers

Attention and the Transformer architecture, applied to financial time series, to tabular data, and to statistical arbitrage.

- **Slides** in [`lecture_slides/week2/`](lecture_slides/week2/):
  - [Part I — Attention & Transformers](lecture_slides/week2/Transformers_AttentionFoundations_Part1.pdf) (41 slides)
  - [Part II — Transformers for Financial Time Series](lecture_slides/week2/Transformers_FinTSForecasting_Part2.pdf) (28 slides)
  - [Part III — Transformers for Tabular Data](lecture_slides/week2/Transformers_StructuredData_Part3.pdf) (42 slides) — expanded into the standalone Week 3 session below
  - [Part IV — Deep Learning Statistical Arbitrage](lecture_slides/week2/Transformers_StatArb_Part4.pdf) (46 slides)
- **Statistical arbitrage.** Part IV follows Guijarro-Ordonez, Pelger & Zanotti, *Deep Learning Statistical Arbitrage*, as a sequence-model application. Replication code: [DeepLearningStatisticalArbitrage_PaperReplication](https://github.com/omroot/DeepLearningStatisticalArbitrage_PaperReplication).
- **Notebooks — time-series forecasting** (Part II), both runnable against `src/dlf/`:
  - [transformer_univariate_timeseries_forecasting.ipynb](src/notebooks/transformer/transformer_univariate_timeseries_forecasting.ipynb) — encoder-decoder Transformer for univariate forecasting, step by step
  - [auto_regressive_transformer_univariate_timeseries_forecasting.ipynb](src/notebooks/transformer/auto_regressive_transformer_univariate_timeseries_forecasting.ipynb) — the autoregressive variant
- **Notebook — tabular foundation models:** [`src/notebooks/transformer/tabpfn_tabular_foundation_models.ipynb`](src/notebooks/transformer/tabpfn_tabular_foundation_models.ipynb) — the companion to Part III and to Week 3. Runs TabPFN zero-shot on an S&P 500 cross-section against ElasticNet, Random Forest and XGBoost, sweeps the training-set size to locate the small-sample regime, hits TabPFN's row-count ceiling on purpose, and closes with a return-prediction control. Needs `tabpfn` (`pip install tabpfn`).

- **Homework (optional).** Start with [`homeworks/week2/hw02.md`](homeworks/week2/hw02.md): an ablation study of three Transformer architectures for univariate forecasting, with the notebook alongside it.

## Week 3 — Foundation Models for Tabular Data

What a foundation model means for tabular data, the one regime where gradient-boosted trees have long resisted deep learning.

- **Slides.** [`lecture_slides/week3/FoundationModels_TabularData_AssetPricing.pdf`](lecture_slides/week3/FoundationModels_TabularData_AssetPricing.pdf) — *Foundation Models for Tabular Data* (81 slides). Expands Week 2 Part III into a full session.
- **Notebook:** [tabpfn_tabular_foundation_models.ipynb](src/notebooks/transformer/tabpfn_tabular_foundation_models.ipynb) — TabPFN zero-shot on an S&P 500 cross-section against ElasticNet, Random Forest and XGBoost. Needs `tabpfn` (`pip install tabpfn`).
- **Prior-data fitted networks (PFNs).** A transformer pre-trained on synthetic datasets drawn from a prior over data-generating mechanisms, which approximates the posterior predictive in a single forward pass — no gradient updates, no per-dataset training.
- Covers the PFN training principle, the TabPFN architecture and its attention over both rows and features, the link to in-context learning in LLMs, and the scaling line from TabPFN v2 through TabICL and TabFM.
- **Asset pricing application.** FinPFN and meta-learning for return prediction under shifting market regimes (Wang & Lera, 2025), set against Gu, Kelly & Xiu and the AI asset pricing models of Kelly et al.
- **Homework (optional).** Start with [`homeworks/week3/hw03.md`](homeworks/week3/hw03.md). You compute a posterior predictive by hand, train a small PFN from scratch on synthetic datasets and compare it with the exact Bayesian answer, and then run TabPFN in a FinPFN-style setup on the S&P 500 data from the final project. Needs `tabpfn`; the model weights download once from Hugging Face.

## Week 4 — Deep Factor Models

The cross-section of returns as a latent factor problem, and what deep learning adds to it.

- **Slides.** [`lecture_slides/week4/DeepFactorModels.pdf`](lecture_slides/week4/DeepFactorModels.pdf) — *Deep Factor Models* (71 slides).
- **Notebooks** in [`src/notebooks/deepfm/`](src/notebooks/deepfm/), one per part of the lecture, with helpers in `src/dlf/deepfm/`. Notebooks 02–04 score every model on the simulated panel of Gu, Kelly & Xiu (2021), where the true betas are known:
  - [01_pca_and_autoencoders.ipynb](src/notebooks/deepfm/01_pca_and_autoencoders.ipynb) — PCA on S&P 500 returns: the two-step solution, eigenportfolios, why static betas cannot forecast, a linear autoencoder converging to the PCA subspace, and what nonlinearity buys
  - [02_ipca_managed_portfolios.ipynb](src/notebooks/deepfm/02_ipca_managed_portfolios.ipynb) — managed portfolios, IPCA by alternating least squares, rotation, unbalanced panels and unseen stocks, the bootstrap alpha test
  - [03_conditional_autoencoder.ipynb](src/notebooks/deepfm/03_conditional_autoencoder.ipynb) — the CA0–CA3 zoo against PCA and IPCA across K, LASSO and ensembling, why the factor network's input matters, characteristic importance
  - [04_vae_and_factorvae.ipynb](src/notebooks/deepfm/04_vae_and_factorvae.ipynb) — the reparameterisation trick, a VAE as a scenario generator, and FactorVAE's teacher–student ablation with Rank IC and predicted risk
- Classical factor models and static PCA, the number-of-factors question (Bai–Ng, eigenvalue ratio), and the Eckart–Young link between PCA and low-rank approximation.
- A linear autoencoder recovers the principal subspace (Baldi–Hornik), which makes the autoencoder the natural nonlinear generalization. Instrumented PCA lets loadings depend on characteristics; the conditional autoencoder of Gu, Kelly & Xiu makes both loadings and factors nonlinear in them.
- Closes on probabilistic factors — the variational autoencoder and FactorVAE — which return a predictive distribution over the cross-section rather than a point estimate.
- Dixon & Polson, *Bayesian Deep Fundamental Factor Models*, Chapter 32 in Capponi & Lehalle (eds.), [*Machine Learning and Data Sciences for Financial Markets*](https://www.cambridge.org/core/books/abs/machine-learning-and-data-sciences-for-financial-markets/bayesian-deep-fundamental-factor-models/DEE56793B55116E1D68BB72848C7D7B4) (Cambridge University Press, 2023), together with their earlier [*Deep Fundamental Factor Models*](https://arxiv.org/abs/1903.07677), remain on the reading list.
- **Homework (optional).** Start with [`homeworks/week4/hw04.md`](homeworks/week4/hw04.md). On a simulated Gu–Kelly–Xiu panel with known betas, you build static PCA and a linear autoencoder, IPCA by alternating least squares, and a conditional autoencoder, and you finish with a linear-Gaussian version of FactorVAE's predictive distribution. The notebook is self-contained.

## Week 5 — Generative Adversarial Networks and Deep Learning in Asset Pricing

Adversarial training as a way to learn distributions, and the same minimax structure used to estimate a stochastic discount factor.

- **Slides** in [`lecture_slides/week5/`](lecture_slides/week5/):
  - [Generative Adversarial Networks](lecture_slides/week5/GANs.pdf) (60 slides) — the GAN game and its theoretical guarantees, evaluation, conditional GANs, InfoGAN, mode collapse and training instability, and the Wasserstein GAN with its critic and Lipschitz constraint
  - [Deep Learning in Asset Pricing](lecture_slides/week5/DeepLearningAssetPricing.pdf) (63 slides) — Chen, Pelger & Zhu: an SDF network priced against an adversarial network that searches for the conditional moments the SDF fails to price
- **Notebooks** in [`src/notebooks/gan/`](src/notebooks/gan/), each on toy data where the target distribution is known:
  - [vanilla_gan_illustration.ipynb](src/notebooks/gan/vanilla_gan_illustration.ipynb) — a GAN learning 2D distributions
  - [wgan_illustration.ipynb](src/notebooks/gan/wgan_illustration.ipynb) — the Wasserstein GAN and mode collapse
  - [conditional_gan_classification_illustration.ipynb](src/notebooks/gan/conditional_gan_classification_illustration.ipynb) and [conditional_gan_regression_illustration.ipynb](src/notebooks/gan/conditional_gan_regression_illustration.ipynb) — controlled generation and predictive distributions
  - [infogan_illustration.ipynb](src/notebooks/gan/infogan_illustration.ipynb) — unsupervised discovery of interpretable codes
  - [rnn_gan_illustration.ipynb](src/notebooks/gan/rnn_gan_illustration.ipynb) — time-series generation
- **Homework (optional).** Start with [`homeworks/week5/hw05.md`](homeworks/week5/hw05.md). Three notebooks, all on simulated data: mode collapse against WGAN-GP and InfoGAN on a ring of Gaussians, a conditional GAN for bond returns with interval coverage and portfolio VaR, and an adversarial SDF on a simulated stock panel.

## Week 6 — Diffusion Models

Why variational autoencoders blur and miss modes, and how many small denoising steps fix that.

- **Slides.** [`lecture_slides/week6/DiffusionModels.pdf`](lecture_slides/week6/DiffusionModels.pdf) — *Diffusion Models* (120 slides). The limitations of VAEs, hierarchical VAEs, DDPM with its forward process, reverse kernel and simple loss, score matching and Langevin dynamics, the SDE perspective, and a review of diffusion models in finance.
- **Notebooks** in [`src/notebooks/diffusion/`](src/notebooks/diffusion/):
  - [vae_limitations_vs_diffusion.ipynb](src/notebooks/diffusion/vae_limitations_vs_diffusion.ipynb) — on synthetic bull/bear and market-regime data: why a Gaussian VAE blurs, why a one-bump posterior is too simple, the exact cost of a Gaussian reverse step, and a DDPM whose samples sharpen as the number of steps grows
  - [posterior_collapse_vs_diffusion.ipynb](src/notebooks/diffusion/posterior_collapse_vs_diffusion.ipynb) — posterior collapse on simulated return paths as the decoder gets stronger, and why diffusion cannot collapse
  - [ddpm_2d_illustration.ipynb](src/notebooks/diffusion/ddpm_2d_illustration.ipynb) and [ddpm_hyperparameter_tuning.ipynb](src/notebooks/diffusion/ddpm_hyperparameter_tuning.ipynb) — DDPM on 2D data, and how its settings matter (the tuning notebook needs `ray[tune]`)
  - [score_matching_diffusion.ipynb](src/notebooks/diffusion/score_matching_diffusion.ipynb), [ncsn_multiscale_score_matching.ipynb](src/notebooks/diffusion/ncsn_multiscale_score_matching.ipynb) and [score_sde_diffusion.ipynb](src/notebooks/diffusion/score_sde_diffusion.ipynb) — score matching, multi-scale noise, and the SDE view
- **Homework (optional).** Start with [`homeworks/week6/hw06.md`](homeworks/week6/hw06.md). You implement the forward process, the simple loss and the sampler in the lecture's notation, measure how a VAE and a DDPM fill the gap between two market regimes, and use a DDPM to denoise the covariance of 11 sector ETFs in a monthly minimum-variance backtest against Ledoit–Wolf.

## Week 7 — Graph Neural Networks

Asset returns are not independent: stocks are linked through sectors, supply chains and common exposures, and a graph is the natural way to encode those links.

- **Slides.** [`lecture_slides/week7/GNNs.pdf`](lecture_slides/week7/GNNs.pdf) — *Graph Neural Networks* (91 slides). Graph tasks, adjacency matrices and permutation symmetry, neural message passing and graph convolutions, graph attention, edge and graph embeddings, depth and over-smoothing, and an application to emerging-market equity indices.
- **Notebooks** in [`src/notebooks/gnn/`](src/notebooks/gnn/):
  - [gnn_regression_illustration.ipynb](src/notebooks/gnn/gnn_regression_illustration.ipynb) and [gnn_classification_illustration.ipynb](src/notebooks/gnn/gnn_classification_illustration.ipynb) — cross-sectional regression and classification on synthetic graphs
  - [gnn_regression_neighbor_aggregation.ipynb](src/notebooks/gnn/gnn_regression_neighbor_aggregation.ipynb) and [gnn_classification_neighbor_aggregation.ipynb](src/notebooks/gnn/gnn_classification_neighbor_aggregation.ipynb) — what neighbour aggregation does, step by step
  - [gnn_edge_and_graph_level.ipynb](src/notebooks/gnn/gnn_edge_and_graph_level.ipynb) — updating edges and global features
  - [gnn_emerging_markets.ipynb](src/notebooks/gnn/gnn_emerging_markets.ipynb) and [gnn_emerging_markets_edge_graph_level.ipynb](src/notebooks/gnn/gnn_emerging_markets_edge_graph_level.ipynb) — walk-forward return prediction for emerging-market indices on a correlation graph
- **Homework (optional).** Start with [`homeworks/week7/hw07.md`](homeworks/week7/hw07.md). You check permutation equivariance by shuffling the nodes, implement the Kipf–Welling graph convolution and a graph attention layer, watch deep GCNs over-smooth and residual connections prevent it, and finish with the lecture's walk-forward on emerging-market indices. The emerging-market index data come from a licensed vendor extract and are not distributed here; the synthetic parts run without it.

## Final Project — Deep Learning Enhanced Systematic Equity Strategy

The capstone asks you to take a complete, working systematic equity strategy and improve it with deep learning, then analyze honestly whether it helped. It is worth 60% of the grade, so start reading early even though the deep learning weeks are still ahead.

- **Assignment:** [`final_project/final_project_assignment.md`](final_project/final_project_assignment.md) — requirements, deliverables, and the grading rubric.
- **Baseline pipeline:** [`final_project/systematic_equity_strategy.ipynb`](final_project/systematic_equity_strategy.ipynb) — Fama-French 5-factor alpha estimation, 21 engineered technical features, ML alpha models (ElasticNet / XGBoost / RandomForest), portfolio optimization with PyPortfolioOpt, and walk-forward backtesting with transaction costs.
- **Data:** S&P 500 daily adjusted closes with sector metadata ([`final_project/sp500_prices_with_metadata.parquet.zip`](final_project/sp500_prices_with_metadata.parquet.zip) — unzip before use), GICS sectors ([`final_project/sp500_metadata.csv`](final_project/sp500_metadata.csv)), and [`final_project/FamaFrench_5_Factors_daily_returns.csv`](final_project/FamaFrench_5_Factors_daily_returns.csv). Restrict your analysis to the **top 100 names** by market cap or average volume to keep run times manageable.
- **Where deep learning comes in:** a deep alpha model (cross-sectional or temporal Transformer, LSTM/GRU/TCN, a deep factor model, or a GNN using the repository notebooks as a starting point) and/or a deep risk model (diffusion- or autoencoder-based covariance denoising). You must use at least one.

**Beating the baseline is not required for a strong grade.** Methodological rigor — no look-ahead, honest validation, and a clear account of why something did or did not work — carries more weight than the Sharpe ratio you land on.

Note: the large raw vendor extracts, the derived price matrix, and the reference performance CSVs are not tracked in git. Ask if you want the reference numbers for comparison.

## Repository Layout
- `homeworks/`: optional weekly practice notebooks and starter code. Solutions are distributed separately.
- `final_project/`: capstone assignment, baseline strategy notebook, and project datasets.
- `src/`: Python modules and interactive notebooks (see below).
- `Syllabus/`, `Assignments/`: syllabus and the paper presentation handout.

### `src/` structure
- `src/dlf/`: reusable course library code.
  - `theory/`: helper functions behind the Week 1 theory notebooks.
  - `models/`: model implementations used in later weeks.
  - `preprocess/`: data preparation utilities.
- `src/notebooks/`: illustrative notebooks used to demystify concepts discussed in class, organized by topic. Each week's section above lists its notebooks.

## Getting Started
1. Clone the repository: `git clone https://github.com/omroot/DLinFinance-BaruchMFE2026.git`
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv && source .venv/bin/activate
   ```
3. Install the shared dependencies: `pip install -r requirements.txt`
4. A few notebooks need extras beyond the shared file — install them as you reach the relevant week:
   - `weightwatcher` (Week 1, spectral analysis and homework part 3)
   - `tabpfn` (Week 3 notebook and homework)
   - `ray[tune]` (Week 6, DDPM hyperparameter tuning notebook)
   - `torch-geometric` (Week 7 GNN notebooks)
   - `PyPortfolioOpt`, `xgboost`, `pyarrow` (final project)

## Use of AI in Course Material Preparation

AI tools were used to assist in the preparation of this course material, primarily for code refactoring and polishing the presentation of homework and illustration notebooks. The instructor wrote the original code and concepts, and AI was employed to improve code quality, consistency, and presentation.

**The following remain the sole responsibility of the instructor:**
- Selection and sequencing of topics
- Conceptual content and pedagogical approach
- Lecture structure and ordering
- Preparation of all lecture slides
- Academic integrity and accuracy of course material

Lecturer: **Oualid Missaoui** — reach out at `oualid.missaoui@baruch.cuny.edu` or during office hours.
