# DDPM, Rectified Flow, DDIM, and the Score Function

This note builds up two generative recipes as **separate units** first — **DDPM** (denoising diffusion) and **Rectified Flow** — then covers **DDIM**, and finally shows how the **score function** ties all of them together (with **Flow Matching** as the umbrella). The goal is to understand DDPM and Rectified Flow on their own terms, and *then* see why they are two dialects of one language.

The unifying section follows the framing of the **MIT "Flow Matching and Diffusion Models" course** (see [Sources](#sources)); a companion note, `classifier-guidance-diffusion.md`, already introduces the score view and a short flow-vs-diffusion section that this note expands.

---

## Table of Contents

- [Shared Setup and a Warning About Time](#shared-setup-and-a-warning-about-time)
- [Part 1 — DDPM (Denoising Diffusion Probabilistic Models)](#part-1--ddpm-denoising-diffusion-probabilistic-models)
  - [1.0 The picture first](#10-the-picture-first)
  - [1.1 The forward process, one step at a time](#11-the-forward-process-one-step-at-a-time)
  - [1.2 Jumping to any noise level in one shot](#12-jumping-to-any-noise-level-in-one-shot)
  - [1.3 The reverse process: why it's hard, and why a Gaussian](#13-the-reverse-process-why-its-hard-and-why-a-gaussian)
  - [1.4 What the network predicts, and why the variance is fixed](#14-what-the-network-predicts-and-why-the-variance-is-fixed)
  - [1.5 Training: from likelihood, to ELBO, to "predict the noise"](#15-training-from-likelihood-to-elbo-to-predict-the-noise)
  - [1.6 From a noise prediction to a denoising step](#16-from-a-noise-prediction-to-a-denoising-step)
  - [1.7 Sampling, step by step](#17-sampling-step-by-step)
  - [1.8 Recap, and a teaser](#18-recap-and-a-teaser)
- [Part 2 — Rectified Flow](#part-2--rectified-flow)
  - [2.0 The picture first, and the two DDPM pains it targets](#20-the-picture-first-and-the-two-ddpm-pains-it-targets)
  - [2.1 The straight-line idea](#21-the-straight-line-idea)
  - [2.2 Why the velocity must be learned](#22-why-the-velocity-must-be-learned)
  - [2.3 Crossings, and why it is called "rectified"](#23-crossings-and-why-it-is-called-rectified)
  - [2.4 Reflow: straighten the flow by re-pairing](#24-reflow-straighten-the-flow-by-re-pairing)
  - [2.5 Sampling](#25-sampling)
  - [2.6 Why editing and inversion are easy (the point diffusion buries)](#26-why-editing-and-inversion-are-easy-the-point-diffusion-buries)
  - [2.7 Contrast recap, and what Part 4 will settle](#27-contrast-recap-and-what-part-4-will-settle)
- [Part 3 — DDIM (Denoising Diffusion Implicit Models)](#part-3--ddim-denoising-diffusion-implicit-models)
  - [3.0 The picture first: same network, a smarter sampler](#30-the-picture-first-same-network-a-smarter-sampler)
  - [3.1 The key observation: training never saw the chain](#31-the-key-observation-training-never-saw-the-chain)
  - [3.2 One DDIM step: predict the clean image, then re-noise](#32-one-ddim-step-predict-the-clean-image-then-re-noise)
  - [3.3 A whole family of samplers, one noise dial](#33-a-whole-family-of-samplers-one-noise-dial)
  - [3.4 "Just switch off DDPM's noise" is not DDIM](#34-just-switch-off-ddpms-noise-is-not-ddim)
  - [3.5 Skipping steps: where the speed comes from](#35-skipping-steps-where-the-speed-comes-from)
  - [3.6 Inversion and editing](#36-inversion-and-editing)
  - [3.7 Recap, and the bridge to Part 4](#37-recap-and-the-bridge-to-part-4)
- [Part 4 — The Universal View: The Score Function Ties It All Together](#part-4--the-universal-view-the-score-function-ties-it-all-together)
  - [4.1 Primer: what an ODE is](#41-primer-what-an-ode-is)
  - [4.2 Primer: what an SDE is](#42-primer-what-an-sde-is)
  - [4.3 The score function](#43-the-score-function)
  - [4.4 DDPM is secretly an SDE (this is where the SDE "was hiding")](#44-ddpm-is-secretly-an-sde-this-is-where-the-sde-was-hiding)
  - [4.5 The probability-flow ODE (and where DDIM fits)](#45-the-probability-flow-ode-and-where-ddim-fits)
  - [4.6 Rectified Flow in the same language](#46-rectified-flow-in-the-same-language)
  - [4.7 Two sides of the same coin](#47-two-sides-of-the-same-coin)
  - [4.8 Flow Matching: the umbrella that names the whole game](#48-flow-matching-the-umbrella-that-names-the-whole-game)
  - [4.9 Recap](#49-recap)
- [Extras — Optional Deep-Dives](#extras--optional-deep-dives)
  - [Extra 1 — A Probability Primer](#extra-1--a-probability-primer)
  - [Extra 2 — The Other Root: Score Matching Across Noise Scales (NCSN)](#extra-2--the-other-root-score-matching-across-noise-scales-ncsn)
- [Sources](#sources)

---

## Shared Setup and a Warning About Time

All these methods do the same job: learn to transform **pure noise** into **data** (e.g. images), by building a continuum of intermediate distributions between the two and learning to walk along it.

| Symbol | Meaning |
|---|---|
| $x_0$ (or "data") | A clean data sample — a real image drawn from the data distribution $p_{\text{data}}$. |
| noise | A sample from a simple reference distribution, almost always a standard Gaussian $\mathcal{N}(0, I)$. |
| $t$ | Time / noise-level index, interpolating between data and noise. |
| $x_t$ | The intermediate (partly noised) sample at time $t$. |
| $\epsilon$ | A standard Gaussian noise sample, $\epsilon \sim \mathcal{N}(0, I)$, same shape as the data. |
| $\epsilon_\theta, v_\theta, s_\theta$ | Neural networks predicting, respectively, the noise / a velocity / the score (defined where used). |

> **⚠️ The two communities index time in opposite directions.** This trips everyone up.
> - **DDPM** uses discrete steps $t = 0, 1, \dots, T$ with $t=0$ = **data** and $t=T$ = **noise**. "Forward" means *adding* noise; sampling runs *backward* $T \to 0$.
> - **Rectified Flow / Flow Matching** use continuous $t \in [0,1]$ with $t=0$ = **noise** and $t=1$ = **data**. Generation runs *forward* $0 \to 1$.
>
> I keep each section in its own paper's convention and reconcile them in [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together). When comparing, just remember: one counts up toward noise, the other counts up toward data.

---

## Part 1 — DDPM (Denoising Diffusion Probabilistic Models)

*(Ho, Jain, Abbeel, 2020. Convention: $t=0$ data, $t=T$ noise.)*

### 1.0 The picture first

DDPM is built from two processes that are mirror images of each other.

- A **forward process** that takes a clean image and, over many small steps, *drowns it in noise* until nothing is left but static. This process is **fixed** — we design it by hand, it has no learnable parameters, and it always ends in the same place: pure Gaussian noise.
- A **reverse process** that starts from that pure noise and, step by step, *removes a little noise at a time* until a clean image emerges. This process is **learned** — a neural network is trained to undo one step of the corruption.

Why bother destroying an image just to rebuild it? Because the forward process gives us free, perfectly-labeled training data: for any clean image we can cheaply produce "slightly noised" and "slightly-more noised" versions, so we always know exactly what noise was added between two levels. The network's job is only ever the small, local task of "given this noisy image, guess what got added." Generation is then just: start from noise (which we can sample trivially) and apply that small denoising step over and over. The rest of this section makes each half precise, one equation at a time.

![A 2-D two-moons dataset shown at five noise levels: at alpha-bar=1 it is the clean two-moons shape, and as alpha-bar decreases to 0 the point cloud dissolves into an isotropic Gaussian blob.](./assets/forward_reverse_moons.jpg){ width=100% }

*The two processes on a 2-D toy (each dot is one data point). Left to right is the fixed **forward** process dissolving the two-moons data into a featureless Gaussian; right to left is the learned **reverse** process a trained model performs to generate. $\bar\alpha_t$ (defined in §1.2) is the fraction of signal still present.*

### 1.1 The forward process, one step at a time

Take the image at step $t-1$, call it $x_{t-1}$, and produce the slightly noisier $x_t$ by shrinking it a touch and adding a dab of Gaussian noise:

$$
x_t = \sqrt{1 - \beta_t}\; x_{t-1} \;+\; \sqrt{\beta_t}\; \epsilon_{t-1}, \qquad \epsilon_{t-1} \sim \mathcal{N}(0, I)
$$

Read the two terms:

- $\sqrt{1-\beta_t}\, x_{t-1}$ — the **surviving signal**. We multiply the previous image by a number slightly less than 1, so it fades a little.
- $\sqrt{\beta_t}\, \epsilon_{t-1}$ — the **injected noise**. Fresh Gaussian noise, scaled by $\sqrt{\beta_t}$.

Here $\beta_t \in (0,1)$ is the **noise schedule**: a small, pre-chosen number saying *how much noise to add at step $t$*. If $\beta_t$ is tiny, we keep almost all of the image and add a whiff of noise; if $\beta_t$ is larger, we fade more signal and add more noise. In equation form, $\beta_t$ directly sets the split between how much of $x_{t-1}$ survives ($\sqrt{1-\beta_t}$) and how much noise comes in ($\sqrt{\beta_t}$).

**Why those particular square-root coefficients?** They are chosen so the step is **variance-preserving**. Suppose $x_{t-1}$ has unit variance (roughly true for normalized images). The variance of the two independent terms adds: $(\sqrt{1-\beta_t})^2 + (\sqrt{\beta_t})^2 = (1-\beta_t) + \beta_t = 1$. So $x_t$ again has unit variance. Without this balancing, repeatedly adding noise would make the numbers grow without bound over hundreds of steps; with it, every $x_t$ stays on the same scale, and the endpoint is a clean standard Gaussian rather than some huge-variance mess.

**How the schedule progresses.** In the original paper $\beta_t$ increases *linearly* over time, e.g. from $\beta_1 = 10^{-4}$ up to $\beta_T = 0.02$, with $T = 1000$. Two design intuitions:

- **Small** — each step is a gentle nudge. A small change is nearly reversible: a network can plausibly guess "what did this tiny bit of noise hide?", whereas one giant noising step would destroy too much to invert. This is why we use *many* small steps rather than a few big ones.
- **Increasing** — near the start ($x_t$ still close to a real image) we tread carefully so as not to wreck structure prematurely; later, when the image is already mostly noise, extra noise costs little, so we can afford larger $\beta_t$ to reach pure noise in a finite number of steps.

The forward process is the Markov chain formed by applying this step over and over; in the paper's conditional notation the single step is written $q(x_t \mid x_{t-1}) = \mathcal{N}\big(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\big)$, which is exactly the sentence "$x_t$ is Gaussian, centered at the faded previous image, with variance $\beta_t$."

### 1.2 Jumping to any noise level in one shot

Training will need $x_t$ for a *randomly chosen* $t$. Running the chain $t$ times for each sample would be painfully slow — but we don't have to, because a sum of Gaussians is again Gaussian, and the steps compose in closed form.

Fold the recursion. Define $\alpha_t = 1 - \beta_t$ (the fraction of signal a *single* step keeps) and substitute one step into the next:

$$
x_t = \sqrt{\alpha_t}\, x_{t-1} + \sqrt{1-\alpha_t}\,\epsilon_{t-1}
= \sqrt{\alpha_t}\big(\sqrt{\alpha_{t-1}}\,x_{t-2} + \sqrt{1-\alpha_{t-1}}\,\epsilon_{t-2}\big) + \sqrt{1-\alpha_t}\,\epsilon_{t-1} = \cdots
$$

Keep unrolling to $x_0$. The signal picks up a factor of $\sqrt{\alpha_s}$ at every step, so after $t$ steps it carries $\sqrt{\prod_{s=1}^t \alpha_s}$. The many independent noise terms, each Gaussian, merge into **one** Gaussian (their variances add). Define the **cumulative signal-retention** $\bar\alpha_t = \prod_{s=1}^{t}\alpha_s$, and everything collapses to a single equation:

$$
q(x_t \mid x_0) = \mathcal{N}\big(x_t;\ \sqrt{\bar\alpha_t}\, x_0,\ (1 - \bar\alpha_t) I\big)
\quad\Longleftrightarrow\quad
x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon,\quad \epsilon \sim \mathcal{N}(0,I)
$$

Digest it term by term — this is the workhorse of the whole method:

- $\sqrt{\bar\alpha_t}\, x_0$ — **how much of the original image survives** to step $t$. Since $\bar\alpha_t$ is a product of numbers less than 1, it shrinks as $t$ grows, so the image fades.
- $\sqrt{1-\bar\alpha_t}\, \epsilon$ — **the total accumulated noise**, collapsed into a single Gaussian draw $\epsilon$.
- The two weights satisfy $\bar\alpha_t + (1-\bar\alpha_t) = 1$: at every level $x_t$ is a variance-1 blend of "signal" and "noise," with a dial $\bar\alpha_t$ sliding from all-signal to all-noise.

**Why $\bar\alpha_t \to 0$ as $t \to T$, and why that matters.** $\bar\alpha_t = \prod_{s=1}^t \alpha_s$ multiplies many factors each slightly below 1, so like $0.999 \times 0.999 \times \cdots$ it decays toward 0. As $\bar\alpha_t \to 0$: the signal weight $\sqrt{\bar\alpha_t} \to 0$ and the noise weight $\sqrt{1-\bar\alpha_t} \to 1$, so $x_T \approx \epsilon \sim \mathcal{N}(0, I)$ — **pure standard Gaussian noise, with the original image completely washed out.** This is crucial: it means at generation time we can start sampling from a plain $\mathcal{N}(0,I)$, needing no knowledge of any real image to begin.

This closed form is also exactly what makes training cheap: to get a training example at level $t$, draw one $\epsilon$ and evaluate the formula — no chain simulation.

![Left: the per-step noise beta_t rising linearly from about 0.0001 to 0.02. Right: the cumulative signal power alpha-bar_t and the signal coefficient sqrt(alpha-bar_t) both falling from 1 to 0 while the noise coefficient sqrt(1 - alpha-bar_t) rises from 0 to 1, crossing near the middle.](./assets/noise_schedule.jpg){ width=92% }

*The schedule, made concrete (linear $\beta_t$, $T=1000$). Left: $\beta_t$ is small and increasing (§1.1). Right: because $\bar\alpha_t=\prod\alpha_s$ is a product of numbers just below 1, it decays to $0$ — so the signal coefficient $\sqrt{\bar\alpha_t}$ falls to $0$ while the noise coefficient $\sqrt{1-\bar\alpha_t}$ rises to $1$; their crossover is where a noisy $x_t$ is a $50/50$ signal–noise blend.*

### 1.3 The reverse process: why it's hard, and why a Gaussian

To generate, we must go the other way: given $x_t$, produce a slightly cleaner $x_{t-1}$. The honest object we'd want is the reverse conditional $q(x_{t-1} \mid x_t)$. *(New to terms like "conditional," "posterior," or "marginal"? See [Extra 1 — A Probability Primer](#extra-1--a-probability-primer).)*

**Why it's intractable.** By Bayes' rule, $q(x_{t-1}\mid x_t) \propto q(x_t \mid x_{t-1})\, q(x_{t-1})$. The first factor is easy (it's our forward step), but $q(x_{t-1})$ is the distribution of *all possible slightly-noised images at level $t-1$* — which depends on the entire data distribution (you'd have to average over every image that could have produced this $x_t$). We don't have that distribution in closed form; it's the very thing generative modeling is trying to capture. So the exact reverse step can't be written down.

**Why we can still use a Gaussian.** A classic result about diffusions: when each forward step is *small* (tiny $\beta_t$), the corresponding reverse step is itself approximately **Gaussian**. Intuitively, if going forward only nudged the image a little, then going backward only requires a little correction, and over an infinitesimally small move the reverse distribution is locally bell-shaped. This is precisely why the schedule uses many small $\beta_t$ steps: it keeps every reverse step in the regime where a Gaussian is a good model. So we approximate the intractable reverse by a **learned** Gaussian:

$$
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\big(x_{t-1};\ \mu_\theta(x_t, t),\ \Sigma_\theta(x_t, t)\big)
$$

**The bridge that makes learning possible.** Although $q(x_{t-1}\mid x_t)$ is intractable, the same conditional *with $x_0$ also given* is a tractable Gaussian:

$$
q(x_{t-1} \mid x_t, x_0) = \mathcal{N}\big(x_{t-1};\ \tilde\mu_t(x_t, x_0),\ \tilde\beta_t I\big)
$$

Why is this one easy while the plain reverse was hard? Because fixing $x_0$ removes the need to average over the whole dataset — with both endpoints pinned, "where was $x_{t-1}$?" is a simple Gaussian interpolation between $x_t$ and $x_0$, and both its mean $\tilde\mu_t$ and variance $\tilde\beta_t$ come out in closed form from the schedule. During training we *have* $x_0$ (we made $x_t$ from it), so we can use this exact posterior as the target the network should match. This posterior is the hinge the whole training objective swings on.

### 1.4 What the network predicts, and why the variance is fixed

The learned reverse Gaussian has two parameters, a mean $\mu_\theta$ and a covariance $\Sigma_\theta$. DDPM **learns the mean and fixes the covariance** to $\Sigma_\theta = \sigma_t^2 I$ with $\sigma_t^2$ set to a schedule constant (either $\beta_t$ or the posterior variance $\tilde\beta_t$ from §1.3). Why this split?

- **The mean must be learned** because it says *where* to move — "given this noisy blob, which direction is the clean image?" That answer is entirely **data-dependent**: it's the only place the model's knowledge of what real images look like enters. Get the mean wrong and you denoise toward garbage.
- **The variance can be fixed** because the *spread* of one small reverse step is, to good approximation, **not data-dependent** — it's governed by how much noise the schedule added at that level, which we already know ($\tilde\beta_t$). So there's little to gain by learning it, and the paper found that simply setting $\Sigma_\theta = \sigma_t^2 I$ works well.
- **Why not fix both?** Because the mean is exactly the useful, image-specific signal — fixing it would leave nothing for the network to learn. **Why not learn both?** You can, and later work (Improved DDPM) *does* learn $\Sigma_\theta$ for modest gains; the original chose to fix it for **simplicity and training stability** (one fewer thing to balance, and the variance's optimum is already roughly known).

So the entire learning problem reduces to: **model the mean of each small reverse step.**

### 1.5 Training: from likelihood, to ELBO, to "predict the noise"

We'd like to train by **maximum likelihood** — make the model assign high probability $p_\theta(x_0)$ to real images. But $p_\theta(x_0) = \int p_\theta(x_0, x_1, \dots, x_T)\, dx_{1:T}$ requires integrating over *all* the intermediate noisy versions $x_1,\dots,x_T$ (the latent variables), which is intractable. We can't compute the likelihood directly, so we can't maximize it directly. *(Unsure what "likelihood," "marginal," "ELBO," or "Jensen's inequality" mean? See [Extra 1 — A Probability Primer](#extra-1--a-probability-primer).)*

**What ELBO is.** The **Evidence Lower BOund** is a quantity we *can* compute that is guaranteed to sit **below** the true log-likelihood: $\text{ELBO} \le \log p_\theta(x_0)$. Because it's a lower bound, pushing the ELBO *up* pushes the (uncomputable) log-likelihood up with it — so we maximize the ELBO as a tractable stand-in for maximizing likelihood. (It becomes computable precisely because it's written using the *known* forward process and the *tractable* posterior $q(x_{t-1}\mid x_t,x_0)$ from §1.3, instead of the intractable marginal.)

**What the ELBO turns into here.** For DDPM the ELBO breaks apart into a sum of per-timestep terms, and each term has the same shape: make the learned reverse step $p_\theta(x_{t-1}\mid x_t)$ **match the tractable posterior** $q(x_{t-1}\mid x_t,x_0)$. Since both are Gaussians with the same fixed variance (§1.4), "match them" reduces to "make their **means** agree." So training = *learn to denoise one step so it agrees with the true posterior mean*. (We are not deriving these terms here — just noting that the scary ELBO collapses to a per-step mean-matching regression.)

**The reparameterization that makes it clean.** Recall $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$. The posterior mean $\tilde\mu_t$ we're trying to match can be rewritten in terms of that same $\epsilon$. So instead of asking the network for the mean, we can ask it for the one unknown piece — **the noise $\epsilon$ that was added** — and recover everything else by algebra. Doing so, and dropping a per-term weight that the paper found unnecessary, gives the famous simple objective:

$$
L_{\text{simple}} = \mathbb{E}_{x_0,\, \epsilon,\, t}\Big[\ \big\| \epsilon - \epsilon_\theta(x_t, t) \big\|^2\ \Big],
\qquad x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon
$$

In words, the *entire* training loop is: pick a clean image $x_0$; pick a random timestep $t$ and a random noise $\epsilon$; build the noisy $x_t$ from the closed form; ask the network to **guess $\epsilon$ back**; penalize the squared error. A plain regression — no chain simulation, no adversary, no likelihood evaluation.

**Three equivalent things to predict.** Because $x_t$, $x_0$, $\epsilon$, and the posterior mean are all linked by the closed-form equation, predicting any one determines the others. Predicting the **noise** $\epsilon$, predicting the **clean image** $x_0$, and predicting the **reverse mean** $\mu$ are three interchangeable views of the same network — DDPM just found that predicting $\epsilon$ trains best (it's the best-scaled target). Keep this equivalence in mind; it's exactly what the next subsection uses.

### 1.6 From a noise prediction to a denoising step

This resolves a natural confusion: *if the network predicts noise, why do we ever talk about a mean $\mu_\theta$?* Answer: **there is only one network, $\epsilon_\theta$. $\mu_\theta$ is not a second model — it's algebra applied to $\epsilon_\theta$.** The chain is:

1. The network outputs a noise estimate $\epsilon_\theta(x_t, t)$.
2. Invert the closed form to get an estimate of the clean image:
   $$
   \hat{x}_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\,\epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}}
   $$
   (just solving $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ for $x_0$, with $\epsilon_\theta$ in place of the unknown $\epsilon$).
3. Plug $\hat{x}_0$ into the tractable posterior mean $\tilde\mu_t(x_t, \hat{x}_0)$ from §1.3. After simplification this becomes:
   $$
   \mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1 - \bar\alpha_t}}\, \epsilon_\theta(x_t, t)\right)
   $$

Unpack the final formula: start at the current noisy $x_t$, **subtract off a scaled version of the predicted noise** (remove what the network thinks is junk), then **rescale by $1/\sqrt{\alpha_t}$** to undo that step's shrink factor. So $\mu_\theta$ is literally "$x_t$ with a bit of its estimated noise removed." It is needed because *sampling draws from the reverse Gaussian, and a Gaussian needs a mean* — and that mean is manufactured on the fly from the single noise prediction.

### 1.7 Sampling, step by step

Generation runs the reverse chain from pure noise down to a clean image:

$$
x_{t-1} = \mu_\theta(x_t, t) + \sigma_t\, z, \qquad z \sim \mathcal{N}(0, I)
$$

Walk through what actually happens:

- **Start.** Set $x_T \sim \mathcal{N}(0, I)$. We can do this because §1.2 showed the forward process drives *any* image to standard Gaussian noise — so pure noise is the correct starting distribution, and it needs no real image.
- **Each step.** Given $x_t$: run the network to get $\epsilon_\theta$, form $\mu_\theta$ (§1.6) — this is our best guess of the slightly-cleaner image — then draw $x_{t-1}$ from the Gaussian centered there with the fixed variance $\sigma_t^2$. Concretely: **estimate the clean image, step partway back toward it, and re-add the amount of noise appropriate to the next (lower) level.**
- **Why add $\sigma_t z$ instead of just taking $\mu_\theta$?** Because we are *sampling from a distribution*, not computing a point estimate. Each reverse step is genuinely uncertain (many clean images could explain a noisy one), and the noise $z$ injects that uncertainty. Always taking the bare mean collapses this randomness: samples lose diversity and come out blurry/over-smoothed, since means average over possibilities. The $\sigma_t z$ term keeps the trajectory stochastic and the outputs sharp and varied.
- **The last step ($t = 1 \to 0$) drops the noise** ($z = 0$): we want the final, committed clean image, not one more noisy draw, so we return the mean.
- **"Ancestral sampling"** just names this procedure: sample down the chain one link at a time, $x_T \to x_{T-1} \to \cdots \to x_0$, each conditioned on the previous — like walking down a lineage of ancestors.
- **Why so many steps?** Each reverse step is only *approximately Gaussian when the move is small* (§1.3). To stay in that regime you take many small steps — hundreds to $T=1000$ network evaluations. That accuracy is why DDPM samples look great, and the step count is the **speed** cost that DDIM (§Part 3) and flows (§Part 2) exist to cut down.

### 1.8 Recap, and a teaser

Forward = a fixed, variance-preserving random walk that dissolves any image into standard Gaussian noise, with a closed form that lets us hop to any noise level in one draw. Reverse = a learned Gaussian denoiser trained by a plain "predict the added noise" regression (the tamed form of maximizing likelihood via the ELBO), from which the reverse-step mean — and thus sampling — follows by algebra. Many small steps buy accuracy at the price of speed.

One thread to carry forward: predicting the noise $\epsilon_\theta$ is secretly predicting the **score** of the noisy distribution — the exact link we cash in during [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together), and the reason DDPM, DDIM, and Rectified Flow turn out to be one thing.

Here are the two loops of DDPM in their classic form — training and sampling side by side:

![DDPM Algorithm 1 (Training) and Algorithm 2 (Sampling) as stated in the DDPM paper.](./assets/ddpm_algorithm.png){ width=100% }

*The canonical Training and Sampling algorithms from the DDPM paper (Ho, Jain & Abbeel, 2020). The notation matches this note almost exactly: **Algorithm 1** is our training loss $L_{\text{simple}}$ (§1.5) — sample $x_0$, a timestep $t$, and noise $\epsilon$, then regress $\epsilon_\theta(\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\,t)$ onto $\epsilon$; **Algorithm 2** is our sampler (§1.7) — start at $x_T\sim\mathcal N(0,I)$ and apply $x_{t-1}=\tfrac{1}{\sqrt{\alpha_t}}\big(x_t-\tfrac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\big)+\sigma_t z$, with the noise term $\sigma_t z$ dropped on the last step. (Their $1-\alpha_t$ is our $\beta_t$.)*

---

## Part 2 — Rectified Flow

*(Liu, Gong, Liu, 2022. Convention: $t=0$ noise, $t=1$ data — the opposite of DDPM, so watch the direction.)*

### 2.0 The picture first, and the two DDPM pains it targets

DDPM works, but §1.7 left us with two structural annoyances, and Rectified Flow is best understood as a direct attack on both.

- **DDPM's reverse process is stochastic.** Every reverse step draws fresh noise $\sigma_t z$. That randomness is what keeps samples sharp, but it means the map from starting noise to final image is *not a clean function* — the same $x_T$ can yield different images, and there is no reliable way to run the process *backward* to ask "what noise produced this image?" That makes **editing and inversion hard** (more in §2.6).
- **DDPM's trajectory is curved, so it needs many steps.** The reverse walk drifts along a bent path from noise to data, and a bent path can only be followed accurately with many small steps (hundreds to a thousand network calls).

Rectified Flow asks the cleaner geometric question: instead of a random, meandering walk, can we transport noise to data along a **straight, deterministic path**? If the path is *straight*, we can traverse it in very few steps (even one); if it is *deterministic*, the noise→data map is an invertible function, so editing becomes easy. Those are exactly the two payoffs.

To do this, Rectified Flow works with an **ODE** (an ordinary differential equation: a deterministic rule "at position $x$ and time $t$, move with velocity $v(x,t)$") rather than DDPM's noisy chain. *Why an ODE is the right tool, how it relates to DDPM's stochastic process (which secretly corresponds to an SDE), and the claim that the two are the "same object in different coordinates" — all of that is unpacked in [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together). For now we build Rectified Flow on its own terms.*

![From one shared starting point, a single thick smooth line traces the deterministic ODE path, while several thin jagged lines trace stochastic SDE runs that wander differently and end scattered around the target region.](./assets/sde_vs_ode.jpg){ width=60% }

*The stochastic-vs-deterministic contrast, on a toy pull-toward-origin process. The **SDE** (DDPM-like) injects fresh noise every step, so each run is a different jittery path — great for sample variety, but not a reproducible function, hence hard to invert (§2.6). The **ODE** (flow) is one smooth, reproducible curve you can integrate in few steps and run backward.*

### 2.1 The straight-line idea

We have two distributions to connect: $\pi_0$, the **noise** distribution (a standard Gaussian, at $t=0$), and $\pi_1$, the **data** distribution (real images, at $t=1$). Draw one sample from each and pair them — by default an **independent** pairing, $X_0 \sim \pi_0$ and $X_1 \sim \pi_1$ picked with no relationship. Connect that specific pair by the **straight line** between them:

$$
X_t = (1 - t)\, X_0 + t\, X_1, \qquad t \in [0, 1]
$$

Unpack it: at $t=0$ the point sits exactly on the noise sample $X_0$; at $t=1$ it sits exactly on the data sample $X_1$; in between it slides linearly from one to the other. Differentiate with respect to time and the **velocity is constant along the line**:

$$
\frac{d X_t}{d t} = X_1 - X_0
$$

which is just "displacement = destination − start," and it does not depend on $t$ — the point moves in a fixed direction at fixed speed. **Why a straight line?** It is the shortest path between the two endpoints and it has constant velocity, so *if* we knew this velocity we could walk from noise to data in principle in a single big step. That is the dream Rectified Flow chases.

### 2.2 Why the velocity must be learned

There is an immediate problem: the per-pair velocity $X_1 - X_0$ requires knowing the destination $X_1$ — the very data sample we are trying to *generate*. At generation time we start from a noise sample and have no idea which $X_1$ it should end at. So we cannot follow $X_1 - X_0$ directly.

The fix is to learn a **velocity field** $v_\theta(x, t)$ that depends only on *where we currently are* $(x)$ and *when* $(t)$ — never on the unknown destination. We fit it by plain least-squares regression: put the point at $X_t$ on some pair's line and ask the network to predict that pair's displacement direction:

$$
L_{\text{RF}} = \mathbb{E}_{t,\, X_0,\, X_1}\Big[\ \big\| (X_1 - X_0) - v_\theta(X_t, t) \big\|^2\ \Big]
$$

In words: sample a noise point and a data point, pick a random time $t$, place yourself at the interpolated point $X_t$, and train $v_\theta$ to output the straight-line direction $X_1 - X_0$ that produced it. This is the flow analogue of DDPM's "predict the noise" — a bare regression, with **no ELBO and no noise schedule**.

What does the network converge to? For a given location $x$ and time $t$, *many different pairs* pass through $x$, each demanding its own displacement direction. A squared-error regression against conflicting targets is minimized by their **average**, so the optimal field is the conditional expectation:

$$
v^\star(x, t) = \mathbb{E}\big[\, X_1 - X_0 \ \big|\ X_t = x \,\big]
$$

Read it as: "the average displacement direction over all noise→data pairs whose straight line happens to pass through $x$ at time $t$." This averaging is the whole game, and it has a subtle consequence we unpack next.

### 2.3 Crossings, and why it is called "rectified"

Here is a subtlety that is easy to miss: **each pair's line is straight, but the learned flow as a whole is generally curved.**

Why: straight lines from different pairs **cross**. Two different noise→data pairs can pass through the same point $x$ at the same time $t$ heading in *different* directions. But a valid flow — the solution of an ODE — **cannot** cross itself: from a given $(x,t)$ there is one and only one velocity, hence one onward trajectory (otherwise a starting point wouldn't have a well-defined destination). The learning resolves the conflict by taking the **average** direction (§2.2), which "**rectifies**" the tangle of crossing straight lines into a single, consistent, non-crossing flow — this rewiring is what gives the method its name.

The price of that rewiring: to avoid the crossings, the averaged marginal trajectories must **bend**. So although every *reference* line is straight, the *actual* flow the model follows is curved, and a curved flow still needs several ODE steps. In short — **straight at the level of individual pairs, curved at the aggregate level.** (We will contrast this curvature with DDPM's curvature, and the "coordinates" view of it, in [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together).)

![Left: eight noise points on the left paired by straight lines to eight data points on the right, with the lines crossing in a tangle near the center. Right: the same endpoints connected instead by smooth, non-crossing curved trajectories that bow around the central region.](./assets/rectified_crossings.jpg){ width=92% }

*Why the marginal flow bends. Left: with a random pairing, the per-pair straight reference lines **cross**. Right: an ODE flow cannot cross itself, so the learned velocity — the **average** displacement through each point — reroutes the pairings into smooth, non-crossing, and therefore **curved** trajectories. (Reflow, §2.4, re-pairs endpoints to reduce the crossings and straighten these.)*

### 2.4 Reflow: straighten the flow by re-pairing

If the curvature comes from *crossings*, and crossings come from the *random* pairing of noise with data, then we can straighten the flow by choosing a **smarter pairing**. That is exactly what **reflow** does.

Run the trained flow once to generate data: each starting noise $Z_0$ deterministically produces some $Z_1$. Now retrain a *fresh* rectified flow using these model-generated pairs $(Z_0, Z_1)$ instead of random ones. Because these pairs already come from a non-crossing flow, their straight lines cross far less, so the new flow bends less. Rectified Flow proves this re-pairing has **non-increasing transport cost** (the new coupling is never worse) and yields **straighter** trajectories. Iterate a couple of times and the paths become nearly straight lines — at which point a **single Euler step**,

$$
Z_1 \approx Z_0 + v_\theta(Z_0, 0),
$$

already produces a good sample. This is how Rectified Flow reaches **one-/few-step generation**, and it underpins fast distilled text-to-image models.

### 2.5 Sampling

Generation is just solving the ODE forward from a noise sample:

$$
\frac{d Z_t}{d t} = v_\theta(Z_t, t), \qquad Z_0 \sim \pi_0\ (\text{noise}),\ \text{integrate } t: 0 \to 1 \ \Rightarrow\ Z_1\ (\text{data})
$$

Hand it to any off-the-shelf ODE solver (e.g. Euler: $Z_{t+\Delta} = Z_t + \Delta\, v_\theta(Z_t, t)$). Two properties matter: it is **deterministic** (no noise is injected — the same $Z_0$ always maps to the same $Z_1$), and it needs **few steps** when the flow is straight (one, after enough reflow), versus DDPM's hundreds. The deterministic property is not just about speed; it is what makes the next point possible.

### 2.6 Why editing and inversion are easy (the point diffusion buries)

This is the practical payoff, and it is worth doing carefully because it hinges on a precise difference between a **function** and a **random draw**.

**What "integrate the ODE" means, concretely.** Generation solves $\frac{dZ_t}{dt} = v_\theta(Z_t, t)$ numerically. The simplest solver is forward Euler: pick a step size $h$, and repeatedly take a small step along the current velocity. Going **forward** (noise → data, $t: 0 \to 1$):

$$
Z_{t+h} = Z_t + h\, v_\theta(Z_t, t)
$$

The crucial fact: $v_\theta(Z_t, t)$ is a **fixed function of where you are and what time it is** — no randomness enters. So the update is a plain deterministic map. That means you can also run the *same* rule **backward** (data → noise, $t: 1 \to 0$) just by stepping in the negative direction:

$$
Z_{t-h} = Z_t - h\, v_\theta(Z_t, t)
$$

Each backward step undoes a forward step (to the solver's accuracy), because both use the same velocity field evaluated at the point you're actually standing on. The trajectory is a single curve in space-time that you may traverse either way.

**Inversion, made explicit.** Given a real image $Z_1$, start there and apply the backward step from $t=1$ down to $t=0$:

$$
Z_1 \;\xrightarrow{\,-h\,v_\theta\,}\; Z_{1-h} \;\xrightarrow{\,-h\,v_\theta\,}\; \cdots \;\xrightarrow{}\; Z_0
$$

The result $Z_0$ is the **exact noise latent that regenerates the image**: integrate forward from this $Z_0$ and you land back on $Z_1$. The round-trip is faithful up to discretization error, which shrinks with smaller $h$ or a better ODE solver. You now hold a reversible handle on any real image.

**Editing / interpolation, made explicit.** With latents in hand, edits are arithmetic in latent space. Invert two images to $Z_0^A$ and $Z_0^B$, blend

$$
Z_0^{\text{mix}} = (1-\lambda)\, Z_0^A + \lambda\, Z_0^B, \qquad \lambda \in [0,1],
$$

then integrate **forward** from $Z_0^{\text{mix}}$ to get a coherent image that semantically interpolates the two. Because the noise→image map is a deterministic function, a small change in the latent produces a small, **reproducible** change in the image — the property that makes controllable editing possible.

**Now watch DDPM fail — and see exactly where the noise is.** Recall the DDPM generation step (§1.7). To produce $x_{t-1}$ from $x_t$ you compute the mean and then **add a fresh random vector**:

$$
x_{t-1} = \mu_\theta(x_t, t) + \sigma_t\, z_t, \qquad z_t \sim \mathcal{N}(0, I)\ \text{drawn fresh at this step}
$$

where, writing the mean out (§1.6), $\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\big)$.

Suppose we try to "run it backward": we have $x_{t-1}$ and want to recover the $x_t$ it came from. Rearranging the step to isolate $x_t$:

$$
\underbrace{x_{t-1} - \sigma_t\, z_t}_{\text{but we don't know } z_t!} = \mu_\theta(x_t, t)
$$

The obstruction is right there on the left: $z_t$ was a fresh sample drawn during generation and then **thrown away**. Given only $x_{t-1}$, you cannot tell how much of it was the deterministic mean $\mu_\theta$ and how much was the random kick $\sigma_t z_t$ — infinitely many pairs $(x_t, z_t)$ produce the *same* $x_{t-1}$. There is no single $x_t$ to solve for.

Said structurally: DDPM's forward-generation step is **not a function of $x_t$ alone** — it is $x_{t-1} = g(x_t, z_t)$ with an external coin flip $z_t$ baked in. A relation that depends on a hidden random input has **no deterministic inverse**. (And this is on top of a milder nuisance: $\mu_\theta$ contains $\epsilon_\theta(x_t,t)$ evaluated *at the unknown $x_t$*, so even the deterministic part is only implicitly defined.) That is the precise sense in which "DDPM injects fresh noise every step" ruins invertibility — not a vague statement, but the literal term $\sigma_t z_t$ that you cannot subtract off.

**The fix is to delete that term, and rebalance the step.** Setting $\sigma_t = 0$ alone makes the step a deterministic function, but DDPM's mean $\mu_\theta$ was tuned to be followed by that noise, so the bare mean over-denoises and samples collapse (§3.4). DDIM deletes the noise *and* rebalances the step, which gives a deterministic, invertible map exactly like the flow ODE above. That is why DDIM (unlike DDPM) supports inversion and editing. Under the hood it is the **probability-flow ODE**, the deterministic twin of DDPM's noisy process, which is the bridge we make precise in [Part 3](#part-3--ddim-denoising-diffusion-implicit-models) and [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together). Determinism buys invertibility; invertibility buys editing.

### 2.7 Contrast recap, and what Part 4 will settle

| | DDPM | Rectified Flow |
|---|---|---|
| Process | Stochastic (noise every step; an SDE in the limit) | Deterministic ODE |
| Trajectory | Curved | Straight per-pair; curved in aggregate → straightened by reflow |
| Steps to sample | Many (~1000; ~50 with DDIM) | Few, or one after reflow |
| Network learns | The added noise $\epsilon_\theta$ | The velocity $v_\theta$ |
| Editing / inversion | Hard (not cleanly invertible) | Easy (invertible ODE) |

These look like opposites, but they are closer than they seem. Two threads are deliberately **deferred to [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together)**: (1) *where the SDE fits* — DDPM's stochastic process has a deterministic **probability-flow ODE** twin with the same marginals, which is the common ground with Rectified Flow; and (2) the claim that **DDPM's curved path and a flow's straight path are the same object in different coordinates** — a change of variables / time-reparameterization can turn one into the other. We will make both precise once the score function is on the table.

---

## Part 3 — DDIM (Denoising Diffusion Implicit Models)

*(Song, Meng, Ermon, 2020. DDPM convention: $t=0$ data, $t=T$ noise.)*

### 3.0 The picture first: same network, a smarter sampler

DDPM's weakness is speed: sampling walks down all ~1000 levels with one network call each (§1.7). **DDIM fixes this without retraining.** It takes the *same* trained $\epsilon_\theta$ and uses it inside a different sampling rule that is deterministic and can take big strides, typically 20–100 steps instead of 1000.

The whole idea fits in one sentence: **at every step, ask the network "where is the clean image?", then jump to the next noise level by re-mixing that guess with the *same* noise the network just identified, instead of with fresh random noise.**

An analogy: DDPM's sampler is a walker coming down a foggy hill who takes a small step, gets jostled randomly, takes another small step, gets jostled again, and so on. DDIM is the same walker with the same compass (the network), but nobody jostles them. They simply keep walking where the compass points, and because they are never knocked off course they can take much longer strides.

The obvious objection is that the network was trained for DDPM's particular noisy chain, so how can it be reused by a different sampler? The answer is the key observation of DDIM.

### 3.1 The key observation: training never saw the chain

Look again at DDPM's training loss (§1.5):

$$
L_{\text{simple}} = \mathbb{E}_{x_0,\,\epsilon,\,t}\Big[\,\big\|\epsilon - \epsilon_\theta(x_t, t)\big\|^2\,\Big], \qquad x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon.
$$

Every training example $x_t$ is built in one shot from the closed form $q(x_t\mid x_0)$ (§1.2), the **marginal** at level $t$. The step-by-step chain $q(x_t\mid x_{t-1})$, with its per-step $\beta_t$ and its Markov structure, never appears in the loss. All the network ever learned is this: "given an image at noise level $t$, made by mixing a clean image and Gaussian noise in proportions $\sqrt{\bar\alpha_t} : \sqrt{1-\bar\alpha_t}$, say what the noise was."

The consequence is that **any forward process with the same per-level marginals $q(x_t\mid x_0)$ gives the identical loss, and therefore the identical trained network.** DDPM's Markov chain is just one of many such processes. DDIM picks a different one, a **non-Markovian** process in which $x_{t-1}$ may depend on $x_0$ as well as on $x_t$, chosen so that its reverse step can be deterministic. It gets that new process for free with the old network.

Analogy: the network was trained on individual *snapshots* ("an image at noise level $t$"), never on the *movie* of how one snapshot turns into the next. So we may choose a different movie, as long as each frame still looks like the right snapshot.

### 3.2 One DDIM step: predict the clean image, then re-noise

Concretely, suppose we are at level $t$ holding $x_t$.

**Step 1: predict the clean image.** The network outputs $\epsilon_\theta(x_t, t)$, its estimate of the noise mixed into $x_t$. Inverting the closed form, exactly as in §1.6, gives

$$
\hat{x}_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\, \epsilon_\theta(x_t, t)}{\sqrt{\bar\alpha_t}}.
$$

This is the network's current best guess of the *final* image. (§4.4 shows it is the posterior average $\mathbb{E}[x_0\mid x_t]$, i.e. Tweedie's formula.) Early on, when $x_t$ is mostly noise, it is a blurry average of many plausible images, and it sharpens as $t$ decreases.

**Step 2: re-noise to the next level, reusing the same noise.** We want a point at level $t-1$. By the marginal, such a point looks like $\sqrt{\bar\alpha_{t-1}}\cdot(\text{clean image}) + \sqrt{1-\bar\alpha_{t-1}}\cdot(\text{noise})$. We already have estimates of both ingredients, so we just re-mix them in the new proportions:

$$
x_{t-1} = \sqrt{\bar\alpha_{t-1}}\, \hat{x}_0 + \sqrt{1 - \bar\alpha_{t-1}}\, \epsilon_\theta(x_t, t).
$$

Term by term:

- $\sqrt{\bar\alpha_{t-1}}\,\hat x_0$ is the predicted clean image at level $t-1$'s slightly *larger* signal weight.
- $\sqrt{1-\bar\alpha_{t-1}}\,\epsilon_\theta$ is the *same* noise pattern at level $t-1$'s slightly *smaller* noise weight.
- Nothing random is added. One step means "turn the signal knob up a notch and the noise knob down a notch, on the same picture."

**Why reuse $\epsilon_\theta$ instead of drawing fresh noise?** The noise in $x_t$ is one specific pattern. Going backward, most of that same pattern should still be present at level $t-1$, just fainter, because the forward process added noise gradually and the reverse should remove it gradually. Swapping it for a brand-new random pattern throws information away and creates fresh noise that later steps must clean up again. Reusing it means every step makes only forward progress.

![One DDIM run on a two-moons toy: a black path of 20 points goes from a blue starting noise point at the top right down onto the upper moon. Colored stars show the predicted clean image at each step: the first ones sit near the centre of the data, and later ones slide along toward the final sample on the moon.](./assets/ddim_step.jpg){ width=62% }

*One 20-step DDIM run with a perfect (exact-score) network on a two-moons toy. Black is the path $x_t$. Each star is that step's prediction $\hat x_0$ (dark = early, yellow = late), and the dotted line links each $x_t$ to it. The first predictions sit at the **centre of the data**, the blurry "average of everything" guess you make from pure noise. As the noise falls, the guess commits and slides onto the upper moon, and the path follows it, re-noised a little less each step.*

**Sanity check.** Suppose the network were perfect and the dataset were a single image. Then $\hat x_0$ is exact at every step, $\epsilon_\theta$ is always the same $\epsilon$, and DDIM walks back exactly along the closed-form curve $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$, which is the forward noising path run in reverse. With real data the guess $\hat x_0$ changes from step to step, as in the figure, and the path bends to follow it.

### 3.3 A whole family of samplers, one noise dial

The DDIM paper actually derives a more general step that allows a portion $\sigma_t$ of *fresh* noise:

$$
x_{t-1} = \sqrt{\bar\alpha_{t-1}}\, \hat{x}_0 + \sqrt{1 - \bar\alpha_{t-1} - \sigma_t^2}\; \epsilon_\theta(x_t, t) + \sigma_t\, z, \qquad z \sim \mathcal{N}(0, I).
$$

Read it as a **noise budget**. At level $t-1$ the total noise variance must be $1-\bar\alpha_{t-1}$. The formula splits that budget between *reused* noise (variance $1-\bar\alpha_{t-1}-\sigma_t^2$) and *fresh* noise (variance $\sigma_t^2$). The two add up to the right total, so whatever $\sigma_t$ you pick, $x_{t-1}$ has the correct noise level. That is why one trained network serves the entire family.

It is convenient to write $\sigma_t = \eta\cdot\sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}}\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}}$, with a single dial $\eta \ge 0$:

- **$\eta = 1$ is exactly DDPM.** With this choice $\sigma_t^2 = \tilde\beta_t$, the posterior variance from §1.3, and the step reduces term by term to DDPM's ancestral step from §1.7 (the version with $\sigma_t^2 = \tilde\beta_t$). So DDPM is one member of the DDIM family.
- **$\eta = 0$ is DDIM**: no fresh noise, which is the deterministic step of §3.2.
- **In between** gives partially stochastic samplers.

This is the same dial as $\eta_t$ in the reverse SDE of §4.4. It trades randomness for determinism without changing what was learned.

**What the dial does in practice.** These are the paper's CIFAR-10 numbers (FID, lower is better), all from the *same* trained network:

| Sampling steps | $\eta=0$ (DDIM) | $\eta=1$ (DDPM) |
|---|---|---|
| 10 | **13.36** | 41.07 |
| 1000 | **4.04** | 4.73 |

With many steps the choice barely matters. (DDPM's other variance choice, $\sigma_t^2=\beta_t$, is even slightly better at 1000 steps, 3.17, but falls apart at 10 steps with an FID of 367.) With few steps, determinism wins by a wide margin. The intuition is that each stochastic step injects fresh noise that the *remaining* steps must remove. With 1000 steps there is plenty of room to do that, but with 10 there isn't, and the leftover noise shows up in the samples. DDIM injects nothing, so there is nothing to clean up. Part 4 adds the deeper reason: DDIM discretizes a smooth ODE (§4.5), and smooth paths tolerate big steps far better than jittery ones.

### 3.4 "Just switch off DDPM's noise" is not DDIM

A tempting shortcut is to take DDPM's step $x_{t-1} = \mu_\theta(x_t,t) + \sigma_t z$ and simply set $z = 0$. That is deterministic too, but it fails badly, and seeing why makes clear what DDIM actually does. (§1.7 already warned that always taking the bare mean over-smooths.)

Compare how hard each step pushes toward the data. In score language, with $s_\theta = -\epsilon_\theta/\sqrt{1-\bar\alpha_t}$ (derived in §4.4), DDPM's mean step is $\frac{1}{\sqrt{\alpha_t}}\big(x_t + \beta_t\,s_\theta\big)$, a push of size $\beta_t$ up the score. Expand DDIM's step the same way and its push is only about $\tfrac12\beta_t\,s_\theta$ (numerically the ratio is $0.50$ at every $t$ of the standard schedule). **DDIM pushes half as hard.**

DDPM needs the doubled push because it is balanced against the fresh kick $\sigma_t z$ that comes right after. Half of the push undoes the forward spreading, and the other half pre-compensates for the spreading the new kick is about to cause. This is the same $\tfrac{1+\eta^2}{2}$ bookkeeping as in §4.4. Remove the kick but keep the doubled push, and every step over-corrects: samples get dragged too hard toward high-density regions and pile up there, collapsing onto a few points (panel (b) below). DDIM rebalances both sides. It drops the kick *and* halves the push, and it keeps the noise budget through the reused $\epsilon_\theta$ term instead. **Determinism alone isn't enough; the step has to be rebalanced too.**

This also answers where DDIM's *diversity* comes from. All of its randomness is in the starting noise $x_T$, which is then carried deterministically to an image. Different $x_T$ give different images, and the same $x_T$ always gives the same image.

![Four scatter plots of samples over a grey two-moons dataset. (a) DDPM with 1000 stochastic steps covers both moons. (b) DDPM's mean step with the noise switched off collapses all samples into two tiny clumps. (c) DDIM with 1000 steps covers both moons like (a). (d) DDIM with only 20 steps still covers both moons, with a few stray points between them.](./assets/ddim_samplers.jpg){ width=100% }

*Same exact-score "network", four samplers (grey = data). **(a)** DDPM ancestral sampling, the reference. **(b)** DDPM's mean with the noise switched off: the doubled push with no kick to balance it drags everything into a couple of clumps. **(c)** DDIM, deterministic but rebalanced, recovers the right distribution. **(d)** DDIM with 20 steps instead of 1000 is still good, with a few stragglers. (On a 2-D toy with a perfect score, $\eta=1$ at 20 steps also does fine. DDIM's big few-step advantage, in the table above, shows up with learned networks on real images.)*

### 3.5 Skipping steps: where the speed comes from

Nothing in the step of §3.2 required $t-1$ to be the *adjacent* level. "Re-noise to the next level" works just as well for any lower level $s < t$:

$$
x_s = \sqrt{\bar\alpha_s}\, \hat{x}_0 + \sqrt{1 - \bar\alpha_s}\, \epsilon_\theta(x_t, t).
$$

So you choose a short decreasing subsequence of the 1000 levels, for example every 20th level, $1000, 980, 960, \dots, 20$, and jump between them with one network call per jump. That is the entire speed-up: 50 calls instead of 1000 is $20\times$ faster, and practitioners often spread the levels more densely near the data end, where the fine details get decided.

**Why can't DDPM just do the same?** Its step formula is built around a single step's $\beta_t$, and its reverse step is only Gaussian when the step is small (§1.3). DDIM's step was never built from one small step. It only uses the marginals at the two levels, and those are known exactly for *any* pair of levels.

**Where it breaks.** The hidden approximation is that the network's guess ($\hat x_0$ and $\epsilon_\theta$) made at level $t$ stays valid all the way down to level $s$. For a big jump that guess can be quite wrong, so quality degrades gracefully as you cut steps (FID 13 at 10 steps versus 4 at 1000). Later higher-order solvers such as DPM-Solver do much better at 10–20 steps by combining several network calls to correct the guess. That only became possible once DDIM made clear that sampling is solving an ODE (Part 4).

### 3.6 Inversion and editing

Because the DDIM map from noise to image is deterministic, it can be run *backward* to find the noise that produces a given image, just as §2.6 did for flows. To go from level $t$ up to the noisier level $t+1$:

$$
x_{t+1} = \sqrt{\bar\alpha_{t+1}}\, \hat{x}_0 + \sqrt{1 - \bar\alpha_{t+1}}\, \epsilon_\theta(x_t, t), \qquad \hat x_0 \text{ computed from } x_t.
$$

It is the same "predict, then re-noise" recipe, with the noise knob turned up instead of down. Start from a real image $x_0$ and repeat up to $T$, and you get a latent $x_T$ that regenerates (approximately) that image when you DDIM-sample forward from it.

**The one subtlety.** An exact inverse of the forward step would use $\epsilon_\theta(x_{t+1}, t+1)$, the noise prediction at the point we are *about to reach*, which we don't know yet. So we approximate it with $\epsilon_\theta(x_t, t)$ from where we are standing. With many small steps the two are nearly equal and reconstruction is close to perfect. With few steps, or with strong classifier-free guidance, the mismatch accumulates and the reconstruction drifts. This is the same kind of discretization error as for flows in §2.6, and it is why fixes like null-text inversion exist (see `training-free-image-editing.md`).

**What it enables.**

- **Editing.** Invert a real photo, then sample forward from its latent with a modified prompt or modified attention. This "invert, then regenerate" template is the backbone of most training-free editing methods (`training-free-image-editing.md`).
- **Interpolation.** Invert two images and blend their latents. One uses *spherical* interpolation (slerp) rather than a straight average, because a high-dimensional Gaussian sample almost always has length close to $\sqrt{d}$ (where $d$ is the number of pixels). The straight midpoint of two such vectors is shorter (about $\sqrt{d/2}$), which is an atypical, "too quiet" noise the model never saw. Slerp stays on the right shell.
- **A meaningful latent code.** The paper observes that the same $x_T$ yields images with the same high-level content regardless of how many sampling steps are used. $x_T$ behaves like a GAN's latent code, and this explains the name. With $\eta=0$ the model is an **implicit** generative model: a deterministic map from latent noise to image, like a GAN generator, whose density is never written down explicitly.

### 3.7 Recap, and the bridge to Part 4

- DDPM's loss only ever sees the per-level marginals, so the *same* network can drive a different, deterministic sampler (§3.1).
- A DDIM step is **predict $\hat x_0$, then re-noise with the same $\epsilon_\theta$** at the next level's proportions (§3.2).
- The $\eta$ dial interpolates between DDIM ($\eta=0$) and DDPM ($\eta=1$), all with one network (§3.3).
- Switching off DDPM's noise is *not* DDIM. You also have to halve the push up the score, or samples collapse (§3.4).
- Jumping between widely spaced levels gives a 20–50× speed-up (§3.5), and determinism gives inversion and editing (§3.6).

Two threads are cashed in during Part 4. First, with $\eta=0$, DDIM is a discretization of the **probability-flow ODE** (§4.5), and the "half push" of §3.4 is exactly the $\tfrac12 g^2$ versus $g^2$ difference between that ODE and the reverse SDE (§4.4–4.5). Second, with the straight-line schedule, DDIM's step is *identical* to a flow-matching Euler step (§4.7). DDIM is DDPM's stochastic SDE collapsed into a deterministic flow, which is exactly the kind of object Rectified Flow learns directly.

---

## Part 4 — The Universal View: The Score Function Ties It All Together

This is the section the whole note was written for. So far DDPM and Rectified Flow look like opposites — stochastic vs deterministic, curved vs straight, "predict noise" vs "predict velocity." We now show they are the **same object seen through different lenses**, and the lens that unifies them is the **score function**. Along the way we settle the questions left hanging in Parts 1–2:

- Where does an **SDE** fit in? (DDPM never mentioned one.)
- What is the **probability-flow ODE**, and where does **DDIM** sit?
- In what sense are DDPM's **curved** path and a flow's **straight** path "the same thing in different coordinates"?
- Why is the **score** the common language, and how is **Flow Matching** the umbrella over all of it?

Because the whole section leans on ODEs and SDEs, and those may be unfamiliar, we build them from scratch first.

### 4.1 Primer: what an ODE is

Forget generative models for a moment. Imagine a particle moving in space, and suppose someone hands you a rule: *"if you are at position $x$ at time $t$, your velocity is $v(x, t)$."* That rule is an **ordinary differential equation (ODE)**:

$$
\frac{d x_t}{d t} = v(x_t, t)
$$

Read it literally: the left side is "how fast and in what direction $x$ is changing right now"; the right side is the rule that tells you. A **velocity field** $v(x,t)$ is just an arrow attached to every point of space (possibly changing with time). Drop a particle somewhere and it follows the arrows.

Given a starting point $x_0$, this rule produces one **definite** trajectory — there is no randomness, so the same start always yields the same path and the same endpoint. To actually compute it, you take small time steps (the **Euler method**): "look at the arrow here, step a little along it, repeat":

$$
x_{t+\Delta} \approx x_t + \Delta\, v(x_t, t)
$$

Smaller steps $\Delta$ = more accurate but more evaluations. Two facts we'll lean on: (a) an ODE trajectory is **deterministic**, and (b) it is **reversible** — flip the sign and run time backward and you retrace the exact same path. That reversibility is precisely why Rectified Flow made editing easy (§2.6).

### 4.2 Primer: what an SDE is

Now add randomness. A **stochastic differential equation (SDE)** is an ODE with a "jitter" term bolted on:

$$
d x_t = \underbrace{f(x_t, t)\, dt}_{\text{drift}} \;+\; \underbrace{g(t)\, dw}_{\text{diffusion}}
$$

Unpack the two pieces:

- **Drift** $f(x_t,t)\,dt$ — the deterministic part, exactly like the ODE velocity: a systematic pull in some direction over the small time $dt$.
- **Diffusion** $g(t)\,dw$ — a random kick. Here $dw$ is an increment of **Brownian motion**: think of it as a tiny fresh Gaussian nudge at every instant, mean zero, independent of everything before, with size growing like $\sqrt{dt}$. The scalar $g(t)$ sets how big those kicks are.

To simulate it on a computer you use the SDE version of Euler's method (**Euler–Maruyama**): the ODE step plus a Gaussian kick,

$$
x_{t+\Delta} \approx x_t + \Delta\, f(x_t, t) + g(t)\sqrt{\Delta}\; z, \qquad z \sim \mathcal{N}(0, I).
$$

The kick scales like $\sqrt{\Delta}$ rather than $\Delta$ because independent random nudges add up in *variance*, not in size: $n$ tiny kicks of variance $\Delta$ each give a total variance $n\Delta$, i.e. a typical size $\sqrt{n\Delta}$. Keep this update in mind — in §4.4 we'll recognise DDPM's forward step as exactly this.

So at each instant the particle is pulled deterministically (drift) **and** randomly jostled (diffusion). Because of the jostling, the *same* starting point now produces a **different** trajectory every run — the path is random. An **ODE is just the special case $g(t) = 0$** (kicks turned off), which is why "deterministic" sits inside "stochastic" as a limiting case.

Why would anyone *want* the randomness? Because injecting noise while denoising lets the process explore and keeps samples sharp and diverse (the same reason DDPM added $\sigma_t z$ at each reverse step in §1.7). The cost is that a jittery path can't be followed in big steps — you need many small ones — and it isn't cleanly reversible. Hold onto that trade-off; it is the whole DDPM-vs-flow story in one sentence.

### 4.3 The score function

For a probability density $p(x)$, the **score** is the gradient of its log-density with respect to $x$:

$$
s(x) = \nabla_x \log p(x)
$$

It is a **vector field** the same shape as the data: at every point it gives an arrow pointing in the direction of **steepest increase in probability** — "which way is more likely / more realistic." (Same object as in `classifier-guidance-diffusion.md`.) Two things make it the star of this section: (1) if you know the score at every noise level you know which way to move to turn noise into data, and (2) as we'll see, it is exactly the arrow that appears in the drift of both the reverse SDE and the probability-flow ODE. Every method in this note is, underneath, a way to estimate and then follow this field.

**A concrete example: the score of a Gaussian.** Take a single Gaussian $p(x) = \mathcal{N}(x;\ \mu,\ \sigma^2 I)$ with mean $\mu$ and standard deviation $\sigma$. Its log-density is $\log p(x) = -\frac{\|x-\mu\|^2}{2\sigma^2} + \text{const}$, and differentiating gives

$$
\nabla_x \log p(x) = -\frac{x-\mu}{\sigma^2} = \frac{\mu - x}{\sigma^2}.
$$

Read it: the arrow points from where you are, $x$, **straight back to the mean** $\mu$; it gets longer the farther away you are; and it is scaled by $1/\sigma^2$, so a narrow Gaussian pulls hard and a wide one pulls gently. Keep this formula handy. It is the seed of every score formula below, because every noising step in this note is Gaussian.

**Why the gradient of the *log*, and not of $p$ itself?** Two reasons, and the first is the big one.

- **The normalizing constant disappears.** Most models only know a density up to a constant, $p(x) = \tilde p(x)/Z$, where $Z = \int \tilde p(x)\,dx$ is a hopeless integral over all possible images. The log turns division into subtraction, $\log p = \log \tilde p - \log Z$, and since $\log Z$ does not depend on $x$, its gradient is zero: $\nabla_x \log p = \nabla_x \log \tilde p$. So the score never needs $Z$, the most intractable quantity in generative modeling.
- **It stays informative far from the data.** $\nabla_x p$ is nearly zero wherever $p$ is tiny (which is most of image space), so it gives no guidance out there. $\nabla_x \log p = \nabla_x p\,/\,p$ divides by $p$, which keeps the arrow meaningful even in low-density regions. For the Gaussian above it *grows* linearly with distance instead of vanishing.

**Analogy: hiking in fog.** You can't see a map of the whole mountain range (the full density, normalizer included), but you can always feel which way the ground slopes up at your feet. The score is that local "uphill" direction on the log-probability landscape. To climb you only need the slope, not your absolute altitude.

**From arrows to samples: Langevin dynamics.** If you know the score everywhere, you can *generate* by following it with a little noise:

$$
x \leftarrow x + \eta\, \nabla_x \log p(x) + \sqrt{2\eta}\; z, \qquad z \sim \mathcal{N}(0, I),
$$

where $\eta$ is a small step size. The score term climbs toward high density. The noise term stops everything from piling onto the single highest peak, and its exact size $\sqrt{2\eta}$ is what balances the climb. After many steps the points are spread out *according to* $p$, more where $p$ is high and fewer where it is low, rather than collapsed onto its mode. Remember the shape of this update, "step up the score, add a bit of noise". In §4.4 DDPM's sampler turns out to be exactly this.

![Left: arrows of the score field over a three-mode density all point inward toward the modes. Right: several Langevin trajectories starting from scattered points wander uphill and settle at the three modes.](./assets/score_field_langevin.jpg){ width=94% }

*The score, on a 2-D three-mode toy density. Left: the score $\nabla_x\log p(x)$ is a field of arrows pointing "uphill," toward the high-density modes. Right: **Langevin sampling** turns that field into a generator — start anywhere and repeatedly step along the score with a dash of noise, $x \leftarrow x + \eta\,\nabla_x\log p(x) + \sqrt{2\eta}\,z$, and you drift to where the data lives. (Recreated in our notation; cf. Yang Song's [score blog](https://yang-song.net/blog/2021/score/), which animates this and the multi-noise-scale "annealed Langevin" version.)*

### 4.4 DDPM is secretly an SDE (this is where the SDE "was hiding")

DDPM was written as a *discrete* chain — add a little Gaussian noise, 1000 times — and never mentioned SDEs. But look again at one forward step (§1.1), $x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$, and rearrange it into "change over one step":

$$
x_t - x_{t-1} = \underbrace{\big(\sqrt{1-\beta_t}-1\big)x_{t-1}}_{\text{a small shrink} \,\approx\, -\frac{\beta_t}{2}x_{t-1}} \;+\; \underbrace{\sqrt{\beta_t}\,\epsilon}_{\text{a small Gaussian kick}}
$$

That is *exactly* the shape of the Euler–Maruyama step from §4.2: a **drift** that gently pulls the signal toward zero, plus a **diffusion** kick of size $\sqrt{\beta_t}$. To match the pieces, think of one DDPM step as a short time interval $\Delta$ and write $\beta_t = \beta(t)\,\Delta$, where $\beta(t)$ is a continuous *noise rate*. Then the kick $\sqrt{\beta_t}\,\epsilon = \sqrt{\beta(t)}\sqrt{\Delta}\,\epsilon$ has the form $g\sqrt{\Delta}\,z$ and the shrink $-\tfrac12\beta(t)\Delta\,x$ has the form $f\Delta$, so

$$
f(x, t) = -\tfrac{1}{2}\beta(t)\, x, \qquad g(t) = \sqrt{\beta(t)}.
$$

Take the steps infinitely small and DDPM's chain becomes a continuous **forward SDE** that carries data → noise. It is called the **variance-preserving (VP) SDE**, for the same reason as §1.1: the shrink exactly offsets the variance the kicks add. So the SDE was there all along, written in discrete clothing. (This is the continuous-time view of Song et al.)

**Why reversing it needs the score: noise is an outward drift.** Generation has to go the *other* way, noise → data. Before writing the formula, here is the one idea that explains it (and the next subsection too). **Random kicks spread probability mass out, and that spreading is equivalent to a deterministic drift pointing *downhill* in density.** Think of a drop of ink in water. Each molecule jiggles randomly, but the cloud as a whole flows outward, from where it is concentrated to where it isn't, as though a wind were blowing away from the peak. More precisely, kicks of size $g$ change the density exactly as a deterministic velocity $-\tfrac12 g^2 \nabla_x \log p_t$ would: the score with a minus sign, pointing *away* from high density. (This follows from the Fokker–Planck equation, which describes how a density evolves under an SDE; we skip the derivation.) To play the movie backward and *un*-spread the mass, the reverse process has to push mass **uphill**, along $+\nabla_x\log p_t$. That is why the score appears. A classic result (Anderson's time-reversal, 1982) makes this exact: every forward SDE has a **reverse-time SDE**, and its drift contains the **score**:

$$
d x_t = \Big[\, f(x_t,t) - \tfrac{1+\eta_t^2}{2}\,g(t)^2\,\nabla_{x_t}\log p_t(x_t) \,\Big] dt \;+\; \eta_t\, g(t)\, dw
$$

Don't be scared by it. Read it as "the forward drift $f$, plus a push **uphill in probability** (the score term), plus an optional random kick." Term by term:

- $p_t$ is the **marginal** distribution of noisy images at level $t$: every training image noised to level $t$, all pooled into one cloud. Its score $\nabla_{x_t}\log p_t$ is the only unknown in the equation.
- Time runs **backward**, from noise ($t=T$) to data ($t=0$), so $dt < 0$. Here $dw$ is fresh Brownian noise, as in §4.2.
- $\eta_t \ge 0$ is a dial for how much randomness to keep. $\eta_t = 1$ is Anderson's original reverse SDE, which is what DDPM does. $\eta_t = 0$ removes the noise entirely (§4.5).
- **Where the $\tfrac{1+\eta_t^2}{2}$ comes from** follows directly from the ink picture. A push of $\tfrac12 g^2$ uphill undoes the spreading the *forward* noise caused. If we also inject fresh kicks of size $\eta_t g$ on the way back, those kicks spread the mass again by another $\tfrac12\eta_t^2 g^2$, so we add that much more uphill push to cancel them. That gives $\tfrac12 + \tfrac12\eta_t^2$.

**The score of one noised image, from DDPM's own closed form.** The score of the marginal $p_t$ is unknown, but the score of a *single* known image noised to level $t$ is easy. By §1.2, $q(x_t\mid x_0) = \mathcal{N}\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big)$ is a Gaussian, so the Gaussian-score formula from §4.3 applies with mean $\mu = \sqrt{\bar\alpha_t}\,x_0$ and variance $\sigma^2 = 1-\bar\alpha_t$:

$$
\nabla_{x_t}\log q(x_t\mid x_0) = -\frac{x_t - \sqrt{\bar\alpha_t}\,x_0}{1-\bar\alpha_t} = -\frac{\sqrt{1-\bar\alpha_t}\,\epsilon}{1-\bar\alpha_t} = -\frac{\epsilon}{\sqrt{1-\bar\alpha_t}},
$$

where the middle step uses the closed form rearranged, $x_t - \sqrt{\bar\alpha_t}\,x_0 = \sqrt{1-\bar\alpha_t}\,\epsilon$. So for a single known (image, noise) pair, **the score is just the added noise, flipped and rescaled**. The way back to the clean image is the opposite of the noise that was added, which is no surprise. This is the **conditional score**: conditional on knowing which $x_0$ you started from.

**From conditional to marginal: the network learns the average.** At sampling time we *don't* know $x_0$, so we need the score of the pooled marginal $p_t$. This is the key step. The same noisy point $x_t$ could have come from many different clean images, each with its own noise draw. During training the network sees $x_t$ paired with whichever $\epsilon$ actually produced it, so for (nearly) the same input it gets told conflicting answers. A squared-error regression against conflicting targets converges to their **average**, which is the same fact that drove Rectified Flow in §2.2:

$$
\epsilon_\theta(x_t, t) \;\longrightarrow\; \mathbb{E}[\epsilon \mid x_t].
$$

And the average of the conditional scores is *exactly* the marginal score. To see it, write the marginal as a mixture, $p_t(x_t) = \int q(x_t\mid x_0)\,p_{\text{data}}(x_0)\,dx_0$. Differentiate under the integral using $\nabla q = q\,\nabla\log q$, then divide by $p_t$:

$$
\nabla_{x_t}\log p_t(x_t) = \int \underbrace{\frac{q(x_t\mid x_0)\,p_{\text{data}}(x_0)}{p_t(x_t)}}_{=\ p(x_0\mid x_t)\ \text{(Bayes)}}\ \nabla_{x_t}\log q(x_t\mid x_0)\,dx_0 = \mathbb{E}\big[\nabla_{x_t}\log q(x_t\mid x_0)\,\big|\,x_t\big] = -\frac{\mathbb{E}[\epsilon\mid x_t]}{\sqrt{1-\bar\alpha_t}}.
$$

In words, the marginal score is the conditional score averaged over the posterior $p(x_0\mid x_t)$, i.e. over "which clean images could have produced this noisy one, and how plausibly." Put the two displays together:

$$
s_\theta(x_t,t) = -\,\frac{\epsilon_\theta(x_t,t)}{\sqrt{1-\bar\alpha_t}} \;\approx\; \nabla_{x_t}\log p_t(x_t)
$$

(the $\approx$ is only "up to how well the network has trained"). So **DDPM's "predict the noise" is literally "predict the score,"** up to the known scale $-\sqrt{1-\bar\alpha_t}$. Training it with $L_{\text{simple}}$ is called **denoising score matching** (Vincent, 2011). You never see the true score, only easy per-sample targets, and the regression averages them into the true score for you.

![Two panels showing the same noisy point z and six clean data points. Grey arrows go from z to every data point, with thickness proportional to that point's posterior weight. A red arrow goes from z to the weighted average. At high noise the weights are spread out and the average is pulled toward the centre of the data; at low noise one nearby point dominates and the average snaps toward it.](./assets/score_posterior_average.jpg){ width=95% }

*Denoising score matching, pictured (signal shrink omitted for clarity). The blue dot is a noisy point $z$, and the dashed circle shows the noise level $\sigma$. Each grey arrow is one **per-sample target**: "if $z$ came from *this* clean image, the score points straight at it." The numbers are the posterior weights $p(x_0\mid z)$. The network can't know which image it was, so it learns the **weighted average** (red arrow), which points at $\mathbb{E}[x_0\mid z]$. **Left, high noise:** almost any image could have produced $z$, so the average is a coarse guess pulled toward the centre of the data. **Right, low noise:** only nearby images are plausible, so the average snaps toward the nearest one. This is why diffusion samples settle the coarse layout first and the fine detail last. The same picture describes Rectified Flow's velocity regression (§2.2, §4.6).*

**Tweedie's formula: the score points at the average clean image.** The figure suggests the score points toward $\mathbb{E}[x_0\mid x_t]$, and we can make that exact. Take the closed form $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$, average both sides given $x_t$, and replace $\mathbb{E}[\epsilon\mid x_t]$ with $-\sqrt{1-\bar\alpha_t}\,\nabla\log p_t$ from above. Rearranging gives

$$
\mathbb{E}[x_0 \mid x_t] = \frac{x_t + (1-\bar\alpha_t)\,\nabla_{x_t}\log p_t(x_t)}{\sqrt{\bar\alpha_t}}.
$$

Read it as: "the best guess of the clean image = take the noisy image, step along the score by $(1-\bar\alpha_t)$, then undo the signal shrink $\sqrt{\bar\alpha_t}$." This is **Tweedie's formula**. Substitute $\nabla\log p_t \approx -\epsilon_\theta/\sqrt{1-\bar\alpha_t}$ and it becomes exactly the $\hat x_0$ that §1.6 computed at every sampling step. So the "predicted clean image" DDPM forms along the way *is* the score-based best guess. It also explains why $\hat x_0$ looks blurry at high noise: it is the average of many plausible images (left panel above).

**DDPM's sampler, rewritten as a step up the score.** Now substitute $\epsilon_\theta = -\sqrt{1-\bar\alpha_t}\,s_\theta$ into the reverse mean of §1.6. The noise term becomes $\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta = -\beta_t\, s_\theta$, so the whole sampling step (§1.7) reads

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}}\Big(x_t + \beta_t\, s_\theta(x_t, t)\Big) + \sigma_t\, z.
$$

That is: **step up the score** by $\beta_t$, **undo the forward shrink** with $1/\sqrt{\alpha_t}$, and **add a kick**. Compare it with Langevin from §4.3, $x + \eta\,\nabla\log p + \sqrt{2\eta}\,z$. It has the same shape, except that the score being climbed belongs to a noise level that drops every step, so each step sharpens the target a little (coarse to fine, as in the figure). It is also the Euler–Maruyama discretization of the reverse SDE with $\eta_t = 1$. One backward step of size $\Delta$ with $f = -\tfrac12\beta x$ and $g^2 = \beta$ gives $x + \big(\tfrac12\beta x + \beta s\big)\Delta + \sqrt{\beta\Delta}\,z$, and since $1/\sqrt{\alpha_t} = 1/\sqrt{1-\beta_t} \approx 1 + \tfrac12\beta_t$, the two agree to first order (with $\sigma_t^2 = \beta_t$). That answers "where does the SDE fit": **DDPM's ancestral sampler *is* a reverse-SDE sampler, driven by the score.**

### 4.5 The probability-flow ODE (and where DDIM fits)

The reverse SDE has a dial $\eta_t$ for the random kicks. Turn them **all the way off** ($\eta_t = 0$) and you are left with a pure, deterministic ODE:

$$
\frac{d x_t}{d t} = f(x_t,t) - \tfrac{1}{2}\,g(t)^2\,\nabla_{x_t}\log p_t(x_t)
$$

This is the **probability-flow ODE**. Its remarkable property: it produces the **same sequence of marginal distributions $p_t$** as the stochastic reverse SDE — at every noise level the *population* of samples matches — even though each individual trajectory is now smooth and deterministic. Same destinations in aggregate, no jitter along the way.

**Why the marginals match: the ink picture again.** Recall from §4.4 that random kicks of size $g$ change a density exactly as a deterministic outward velocity $-\tfrac12 g^2\nabla\log p_t$ would. So take the *forward* SDE and swap its kicks for that equivalent drift. The particles now move smoothly, but the *cloud* spreads at exactly the same rate as before, because that is what "equivalent" means. The result is $\frac{dx_t}{dt} = f - \tfrac12 g^2\nabla\log p_t$, which is the equation above. (Formally, both the SDE and this ODE give the same Fokker–Planck equation for $p_t$; see Song et al.) Two consequences:

- **It is one equation for both directions.** Integrate it forward in $t$ and it carries data → noise. Integrate it backward and it carries noise → data. Nothing needs re-deriving, because an ODE is reversible (§4.1).
- **Why the coefficient is $\tfrac12$ and not $\tfrac{1+\eta^2}{2}$.** In the reverse SDE, the extra $\tfrac12\eta^2 g^2$ only existed to cancel the spreading from the reverse kicks. With $\eta = 0$ there are no reverse kicks, so there is nothing to cancel.

An analogy: watch a crowd leave a stadium. You can describe it as individuals each randomly wandering toward the exits (SDE), or as a smooth, orderly stream along fixed lanes (ODE). Any one person's path differs between the two, but an aerial photo of the crowd's *density* at every moment is identical.

![Three panels. (a) A two-peaked 1-D density and a slightly flatter version a moment later, with red arrows below pointing away from each peak. (b) A heatmap of the noisy density over time from noise on the left to data on the right; smooth black ODE paths and jagged orange SDE paths both run through the shaded region and end in the three data modes. (c) Histograms of final samples from both samplers lying on top of the true three-mode data density.](./assets/pf_ode_vs_sde.jpg){ width=100% }

*A real 1-D VP diffusion with an exact (Gaussian-mixture) score, no training. **(a)** Noise flattens a density, and the effect is the same as a deterministic velocity $-\tfrac12 g^2\nabla\log p$ that points away from each peak. That is the whole reason the PF-ODE exists. **(b)** The shaded background is the marginal $p_t$ at each time. From the same starting noise, the **reverse SDE** (orange, DDPM-style) jitters while the **probability-flow ODE** (black) glides, yet both stay within the same shaded density throughout. **(c)** The final samples of both have the same distribution, which matches the data. Same marginals, different individual paths.*

Because it's a deterministic ODE, it can be integrated in **big steps** (§4.1) — so it is fast — and it is **reversible** — so it enables inversion/editing. And here is the punchline for Part 3: **DDIM is a discretization of this probability-flow ODE.** That is precisely why DDIM (i) needs far fewer steps and (ii) is deterministic and invertible — it's the same score field as DDPM, with the noise turned off. So the picture so far: DDPM = follow the score **stochastically** (reverse SDE); DDIM = follow the **same** score **deterministically** (probability-flow ODE).

### 4.6 Rectified Flow in the same language

Rectified Flow never mentions a score. It learns a **velocity** $v_\theta$ for an ODE (§2.5). But its ODE and DDPM's probability-flow ODE turn out to be the **same kind of object**, because for Gaussian noising paths the velocity and the score are **linearly related**:

$$
v_t(x) = a_t\, x + b_t\, \nabla_x \log p_t(x)
$$

where $a_t, b_t$ are scalars fixed by the noise schedule (not learned). Let's derive them in Rectified Flow's own convention from §2.1, $X_t = (1-t)\,X_0 + t\,X_1$, with $X_0$ noise at $t=0$ and $X_1$ data at $t=1$. The derivation reuses the §4.4 reasoning almost line for line, and it shows *why* the two quantities carry the same information.

**Step 1: RF's noisy distribution is Gaussian once you fix the data point.** Fix a data point $X_1$. Then $X_t = t\,X_1 + (1-t)\,X_0$ with $X_0 \sim \mathcal{N}(0, I)$, which is a Gaussian with mean $t X_1$ and standard deviation $(1-t)$. This is DDPM's closed form (§1.2) with different coefficients: the signal weight is $t$ instead of $\sqrt{\bar\alpha_t}$, and the noise weight is $(1-t)$ instead of $\sqrt{1-\bar\alpha_t}$. The §4.4 steps carry over unchanged. The conditional score is $-\frac{X_t - tX_1}{(1-t)^2} = -\frac{X_0}{1-t}$ (the noise, flipped and rescaled), and averaging over the posterior gives the marginal score:

$$
\nabla_x \log p_t(x) = -\frac{\mathbb{E}[X_0 \mid X_t = x]}{1-t}
\qquad\Longleftrightarrow\qquad
\mathbb{E}[X_0 \mid X_t = x] = -(1-t)\,\nabla_x\log p_t(x).
$$

So "the best guess of which noise sample I started from" *is* the score, rescaled. This is the RF counterpart of DDPM's $\epsilon_\theta$.

**Step 2: the velocity is "how far I've come, divided by how long it took."** From §2.2, the learned velocity is the average displacement, $v^\star(x,t) = \mathbb{E}[X_1 - X_0 \mid X_t = x]$. Both averages inside are tied together by the line itself. Every pair passing through $x$ at time $t$ satisfies $x = (1-t)X_0 + tX_1$, so averaging gives $x = (1-t)\,\mathbb{E}[X_0\mid x] + t\,\mathbb{E}[X_1\mid x]$. Solve this for $\mathbb{E}[X_1\mid x]$, substitute, and simplify:

$$
v^\star(x,t) = \mathbb{E}[X_1\mid x] - \mathbb{E}[X_0\mid x] = \frac{x - \mathbb{E}[X_0 \mid x]}{t}.
$$

This has a nice reading. Along a straight line the speed is constant, so the velocity is "(where I am now − where I think I started) / (time elapsed)." Finally, plug in Step 1 for $\mathbb{E}[X_0\mid x]$:

$$
v^\star(x,t) = \frac{x + (1-t)\,\nabla_x\log p_t(x)}{t} = \underbrace{\frac{1}{t}}_{a_t}\,x \;+\; \underbrace{\frac{1-t}{t}}_{b_t}\,\nabla_x\log p_t(x).
$$

These are the explicit constants. The $a_t x$ term says "keep moving away from the origin, where the noise lives," and the $b_t\,\nabla\log p_t$ term says "bend toward where the data is likely."

**Sanity check with a one-point dataset.** Suppose all the "data" is a single point at the origin, $X_1 = 0$. Then $X_t = (1-t)X_0$, so $p_t = \mathcal{N}(0, (1-t)^2 I)$ and its score is $-x/(1-t)^2$. The formula gives $v = \frac{x}{t} - \frac{1-t}{t}\cdot\frac{x}{(1-t)^2} = \frac{x}{t}\big(1 - \frac{1}{1-t}\big) = -\frac{x}{1-t}$. Directly, every particle travels from $X_0$ to $0$ at the constant velocity $-X_0 = -\frac{x}{1-t}$, so the two agree. (I also checked the formula numerically against a brute-force $\mathbb{E}[X_1 - X_0\mid x]$ for a three-component Gaussian mixture, and it matches to machine precision.)

**What this buys us.** The velocity and the score carry the **same information in different units**. With a score network you can compute the velocity, and with an RF network you can read off the score by inverting the formula: $\nabla_x\log p_t = \frac{t\,v_\theta - x}{1-t}$. Rectified Flow's deterministic ODE is therefore just another way to ride the score field from noise to data. (`classifier-guidance-diffusion.md` uses exactly this relation to port classifier guidance to flow models.)

The deeper point is that the two *trainings* are the same trick. DDPM regresses on a per-sample $\epsilon$ and converges to $\mathbb{E}[\epsilon\mid x_t]$. RF regresses on a per-sample $X_1 - X_0$ and converges to $\mathbb{E}[X_1 - X_0\mid X_t]$. Both are averages under the same kind of posterior, "which (noise, data) pairs could pass through this point?" The figure in §4.4 is literally the picture for both. And because the straight-line (or Gaussian) relation pins $\mathbb{E}[X_1\mid x]$ and $\mathbb{E}[X_0\mid x]$ to each other, knowing any one average gives all the others: one network, several readouts. A side-by-side dictionary:

| | DDPM (§1; $t=0$ is data) | Rectified Flow (§2; $t=0$ is noise) |
|---|---|---|
| Noisy sample | $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon$ | $X_t = t\,X_1 + (1-t)\,X_0$ |
| Signal / noise weight | $\sqrt{\bar\alpha_t}$ / $\sqrt{1-\bar\alpha_t}$ | $t$ / $1-t$ |
| Per-sample regression target | $\epsilon$ | $X_1 - X_0$ |
| What the network converges to | $\mathbb{E}[\epsilon\mid x_t]$ | $\mathbb{E}[X_1 - X_0\mid X_t]$ |
| Score, read off the network | $-\epsilon_\theta/\sqrt{1-\bar\alpha_t}$ | $(t\,v_\theta - x)/(1-t)$ |
| Best guess of the clean image | $\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta)/\sqrt{\bar\alpha_t}$ | $\hat X_1 = x + (1-t)\,v_\theta$ |

The last row of the RF column is worth a second look. "Best clean-image guess = current point + remaining time × velocity" is one Euler step all the way to $t=1$. It also shows why a perfectly straight flow can be sampled in **one step** (§2.4): if the velocity never changes along the path, that one big step is exact.

### 4.7 Two sides of the same coin

This is the deepest claim in the note, so let's actually unpack the math. Following Dieleman et al. ("Diffusion Meets Flow Matching"), write **every** method with one **unified Gaussian interpolation** between a clean data sample $x$ and a noise sample $\epsilon$:

$$
z_t = \alpha_t\, x + \sigma_t\, \epsilon, \qquad x \sim \text{data},\ \ \epsilon \sim \mathcal{N}(0,I)
$$

Here $\alpha_t$ is the **signal coefficient** and $\sigma_t$ the **noise coefficient**, two scalar functions of time. We'll use the convention $t=0$ = data ($\alpha_0=1,\sigma_0=0$) and $t=1$ = noise ($\alpha_1=0,\sigma_1=1$). Each model is just a *choice of the curve* $(\alpha_t,\sigma_t)$:

- **DDPM (variance-preserving):** $\alpha_t^2 + \sigma_t^2 = 1$ (our earlier $\sqrt{\bar\alpha_t},\ \sqrt{1-\bar\alpha_t}$).
- **Rectified Flow / flow matching (straight line):** $\alpha_t = 1-t,\ \sigma_t = t$.

#### The four "predictions" are one object

At a given $z_t$, a network could be asked to output any of: the clean image $\hat x$, the noise $\hat\epsilon$, the score $s$, or the flow velocity $\hat u$. The point is that **all four are fixed linear functions of each other**, given $z_t$ and the schedule. Start from the defining line $z_t = \alpha_t \hat x + \sigma_t \hat\epsilon$ and solve it both ways:

$$
\hat x = \frac{z_t - \sigma_t\,\hat\epsilon}{\alpha_t}, \qquad
\hat\epsilon = \frac{z_t - \alpha_t\,\hat x}{\sigma_t}
$$

**Score.** The conditional density is $p_t(z_t\mid x)=\mathcal N(\alpha_t x,\ \sigma_t^2 I)$, so its log-gradient (the score of a Gaussian, pointing from the sample back to the mean) is

$$
\nabla_{z_t}\log p_t(z_t\mid x) = -\frac{z_t-\alpha_t x}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}
$$

using $z_t-\alpha_t x=\sigma_t\epsilon$. Averaging over which $x$ could explain $z_t$ (the posterior-averaging argument of §4.4, stated in general in §4.8) turns the true $\epsilon$ into the network's best estimate $\hat\epsilon=\mathbb E[\epsilon\mid z_t]$, so the **marginal score is just the noise prediction rescaled**:

$$
s(z_t) = \nabla_{z_t}\log p_t(z_t) = -\frac{\hat\epsilon}{\sigma_t}
$$

(This is the general form of the DDPM formula from §4.4, with $\sigma_t=\sqrt{1-\bar\alpha_t}$.)

**Velocity.** The flow velocity is the time-derivative of the interpolation along a fixed $(x,\epsilon)$ pair. Differentiate $z_t=\alpha_t x+\sigma_t\epsilon$:

$$
u_t = \frac{d z_t}{dt} = \dot\alpha_t\, x + \dot\sigma_t\, \epsilon
$$

where $\dot\alpha_t,\dot\sigma_t$ are the time-derivatives of the coefficients. For the straight-line schedule $\alpha_t=1-t,\sigma_t=t$ we get $\dot\alpha_t=-1,\dot\sigma_t=1$, so $u_t=\epsilon-x$ — exactly the "velocity $=\hat\epsilon-\hat x$" the blog quotes. Substituting the expressions for $\hat x,\hat\epsilon$ shows $u_t$ is again a linear combination of $z_t$ and the score — recovering the $v_t(x)=a_t x+b_t\nabla\log p_t$ relation from §4.6, now with explicit coefficients $a_t,b_t$ built from $\alpha_t,\sigma_t,\dot\alpha_t,\dot\sigma_t$.

**Takeaway:** $\hat x,\ \hat\epsilon,\ s,\ \hat u$ are four *coordinates for the same underlying quantity*. Which one the network outputs is a **parameterization** choice — it changes the scaling of the regression target (hence the effective loss weighting and optimization behavior), but **not the function being learned**.

#### Why the deterministic samplers coincide (DDIM = flow-matching Euler)

Now the sampler equivalence, which we can show in four lines. Given the current $z_t$, run the network once to get the pair $(\hat x,\hat\epsilon)$ — and note they are pinned together by $z_t=\alpha_t\hat x+\sigma_t\hat\epsilon$, so they define a *fixed* pair for this step. The **DDIM** update to a new time $s$ is "re-mix the same $\hat x,\hat\epsilon$ at the new noise level":

$$
z_s^{\text{DDIM}} = \alpha_s\,\hat x + \sigma_s\,\hat\epsilon
$$

The **flow-matching Euler** update is "step along the velocity":

$$
z_s^{\text{FM}} = z_t + (s-t)\,u_t = \alpha_t\hat x+\sigma_t\hat\epsilon + (s-t)\big(\dot\alpha_t\hat x+\dot\sigma_t\hat\epsilon\big)
= \big[\alpha_t+(s-t)\dot\alpha_t\big]\hat x + \big[\sigma_t+(s-t)\dot\sigma_t\big]\hat\epsilon
$$

Compare the two: $z_s^{\text{FM}}$ is exactly the **first-order Taylor expansion** of $z_s^{\text{DDIM}}=\alpha_s\hat x+\sigma_s\hat\epsilon$ around $t$ (with $\alpha_s\approx\alpha_t+(s-t)\dot\alpha_t$, same for $\sigma$). For the **straight-line schedule** $\alpha_t,\sigma_t$ are *linear* in $t$, so that Taylor expansion is **exact** — the two updates are *identical*. For curved schedules they trace the **same underlying ODE**, differing only by discretization order. That is the precise sense of "DDIM = flow-matching sampler."

#### What is actually invariant: the signal-to-noise ratio

Notice that both samplers move along the line spanned by $\hat x$ and $\hat\epsilon$; only the *ratio* of their coefficients matters for the direction. Define the **signal-to-noise ratio** $\text{SNR}(t)=\alpha_t^2/\sigma_t^2$ (often used as log-SNR $\lambda_t=\log\text{SNR}(t)$). If you rescale the whole schedule by a common time-dependent factor $(\alpha_t,\sigma_t)\to(c_t\alpha_t,c_t\sigma_t)$, the *point* $z_t$ changes but the SNR — and the sampler's trajectory in a rescaled coordinate — does not. So the schedule's genuine content is its **SNR trajectory**, not the absolute values of $\alpha_t,\sigma_t$. This is why "DDIM is invariant to a linear scaling of the schedule": scaling is a coordinate choice, not a modeling choice.

#### This resolves "curved vs straight"

The schedule is a *curve in the $(\alpha,\sigma)$ plane*, and the shape of the sampling trajectory is inherited from the shape of that curve:

- For **flow matching**, $(\alpha_t,\sigma_t)=(1-t,\,t)$ traces a **straight segment** from $(1,0)$ to $(0,1)$ → straight-looking paths.
- For **DDPM (VP)**, $\alpha_t^2+\sigma_t^2=1$ traces a **quarter-circle arc** → curved-looking paths.

These two curves look different, but they are the **same trajectory in different coordinates**. Let's show it concretely.

**The straight segment and the arc differ by a per-time radial rescaling.** Take a point on the flow-matching segment, $(\alpha_t,\sigma_t)=(1-t,\ t)$. Its distance from the origin is

$$
L(t) = \sqrt{(1-t)^2 + t^2},
$$

which is *not* constant along the segment: it dips from $L(0)=1$ down to $L(0.5)=\tfrac{1}{\sqrt2}\approx0.707$ and back to $L(1)=1$. Now divide the point by its own length to force it onto the unit circle:

$$
(\tilde\alpha_t,\ \tilde\sigma_t) = \frac{(1-t,\ t)}{L(t)}, \qquad \tilde\alpha_t^2+\tilde\sigma_t^2 = 1.
$$

That renormalized point sits on the VP quarter-circle. For example at $t=0.5$ the segment point $(0.5,0.5)$ has length $0.707$, and dividing gives $(0.707,0.707)$ — a point on the arc. So the VP schedule is exactly the flow-matching schedule multiplied by the common positive scalar $c_t = 1/L(t)$:

$$
(\alpha_t^{\text{VP}},\ \sigma_t^{\text{VP}}) = c_t\,(\alpha_t^{\text{FM}},\ \sigma_t^{\text{FM}}), \qquad c_t = \frac{1}{\sqrt{(1-t)^2+t^2}}.
$$

This is precisely a "linear rescaling of the schedule" of the kind the [SNR subsection](#what-is-actually-invariant-the-signal-to-noise-ratio) said the model is invariant to — the *same* scalar $c_t$ multiplies both coordinates.

![The schedule as a curve in the (alpha, sigma) plane: flow matching is the straight chord, VP the quarter-circle arc; dividing each point by its length maps one onto the other, and after that normalization both lie on the identical unit arc.](./assets/schedule_alpha_sigma_plane.jpg){ width=95% }

*Left: the two schedules are different curves in the $(\alpha_t,\sigma_t)$ plane — flow matching a straight chord, VP a quarter-circle arc — but each dashed radial line shows a chord point and its rescaled twin on the arc, related by the single factor $c_t$. Right: divide every point by its length and both schedules land on the exact same unit quarter-arc.*

**What that rescaling does to the plotted path.** Recall $z_t=\alpha_t x+\sigma_t\epsilon$, so scaling $(\alpha_t,\sigma_t)$ by $c_t$ scales the noisy sample itself: $z_t^{\text{VP}} = c_t\, z_t^{\text{FM}}$. In other words, the VP trajectory is the flow-matching trajectory **stretched radially by a factor $c_t$ that changes with time**. A straight path, radially stretched by a *time-varying* amount, comes out **bent** — different points along the line get pulled in or out by different factors, so the plotted curve can no longer be straight. That, geometrically, is the whole of "flow is straight, diffusion is curved": one is the radial re-inflation of the other. Nothing about the underlying pairing of data and noise changed.

**Why the SNR is the thing that's actually preserved.** The signal-to-noise ratio is unchanged by a common rescaling, because the $c_t$ cancels:

$$
\text{SNR}^{\text{VP}}(t) = \frac{(c_t\alpha_t)^2}{(c_t\sigma_t)^2} = \frac{\alpha_t^2}{\sigma_t^2} = \text{SNR}^{\text{FM}}(t).
$$

For the straight-line schedule this is $\text{SNR}(t) = (1-t)^2/t^2$, which runs monotonically from $+\infty$ at $t=0$ (all signal, no noise → data) down to $0$ at $t=1$ (all noise). The rest of this subsection unpacks, slowly, why that monotonicity lets us call the two schedules "the same path."

**First: what does it mean to "use $t$ as a clock"?** The time variable $t$ is just a *label* we stuck on the stages of noising — "$t=0$ means clean, $t=1$ means pure noise, $t=0.5$ means halfway." But the label is arbitrary. Compare it to describing a road trip: you could index your position by *hours elapsed*, or equally well by *miles remaining*. As long as one increases whenever the other does (a monotonic relationship), either number tells you unambiguously where you are. You can navigate by either and throw the other away.

**$\text{SNR}$ is exactly such an alternative label.** Since $\text{SNR}(t)$ is *strictly* monotonic in $t$ (it only ever decreases as $t$ grows), each SNR value corresponds to one and only one $t$, and vice-versa. So instead of asking "what does the state look like at time $t=0.3$?" we can ask "what does the state look like when $\text{SNR}=5$?" — and get an unambiguous answer. We have swapped the clock from $t$ to $\text{SNR}$.

**Why the state at a given SNR is schedule-independent.** Here is the key computation. Fix a scale by looking at the *normalized* state (unit norm, $\alpha^2+\sigma^2=1$ — we deal with scale separately below). Given a target $\text{SNR}=s=\alpha^2/\sigma^2$, the two equations $\alpha^2/\sigma^2=s$ and $\alpha^2+\sigma^2=1$ pin down $\alpha,\sigma$ **uniquely**:

$$
\alpha = \sqrt{\frac{s}{1+s}}, \qquad \sigma = \sqrt{\frac{1}{1+s}}
$$

There is no schedule in this formula — only the SNR value $s$. So *whatever* schedule you use, the moment it reaches $\text{SNR}=s$ its (normalized) state is the same mix $z = \sqrt{\tfrac{s}{1+s}}\,x + \sqrt{\tfrac{1}{1+s}}\,\epsilon$. Tabulating a few values:

| $\text{SNR}=s$ | normalized $\alpha$ (signal) | normalized $\sigma$ (noise) | state $z$ |
|---|---|---|---|
| $\infty$ | $1$ | $0$ | $x$ (clean data) |
| $9$ | $0.949$ | $0.316$ | $0.949\,x + 0.316\,\epsilon$ |
| $1$ | $0.707$ | $0.707$ | $0.707\,x + 0.707\,\epsilon$ |
| $1/9$ | $0.316$ | $0.949$ | $0.316\,x + 0.949\,\epsilon$ |
| $0$ | $0$ | $1$ | $\epsilon$ (pure noise) |

This table is the **one underlying trajectory**, indexed by SNR. Every Gaussian schedule — DDPM's arc, flow matching's line — walks through exactly these signal/noise mixes, in this order, from top to bottom. That is what "literally the same path" means.

**So where do the schedules actually differ? Two coordinate choices, neither in the table.**

1. **A time reparameterization — *when* on your clock you reach each SNR.** Flow matching reaches $\text{SNR}=1$ at $t=0.5$ (solve $(1-t)^2/t^2=1$). A different schedule with a different $t\mapsto\text{SNR}$ mapping might reach $\text{SNR}=1$ at $t=0.7$. Both pass through the *same* $\text{SNR}=1$ state (same row of the table) — they just print a different clock reading when they get there. This only affects the *spacing of sampling steps*, not which states are visited.
2. **An overall radial scale $c_t$ — how *big* you draw $z_t$.** This is the $c_t$ from the rescaling above. VP normalizes every state to length 1 (on the unit circle); flow matching lets the length dip to $0.707$ at the midpoint. Same *direction* (same signal/noise mix, same SNR), different *length*. The length of $z_t$ carries no generative information — the network and score adapt to whatever scale you use, just as a distance is the same fact whether written in centimetres or inches.

Strip both coordinate choices away — index by SNR instead of $t$, and normalize the scale — and DDPM and flow matching collapse onto the single trajectory in the table above. Neither choice touches the pairing of $x$ with $\epsilon$, the ordered sequence of SNR values, or the field the network learns.

![Log-SNR versus time for two schedules that trace the same straight chord but on different clocks; both sweep SNR from high to low, crossing SNR=1 at t=0.5 and t=0.707 respectively.](./assets/snr_clock.jpg){ width=62% }

*Coordinate choice #1, visualized: two schedules that are the identical path in $(\alpha,\sigma)$ but run on different clocks. Both sweep the same log-SNR range from $+\infty$ (data) to $-\infty$ (noise); they merely reach $\text{SNR}=1$ at different times ($t=0.5$ vs $t\approx0.707$) — a time-reparameterization, not a different model.*

**That is why "curved vs straight" is not about the model.** Plot $z_t$ in flow matching's raw coordinates (no normalization) and the path is a straight segment; plot the *same* trajectory in VP's unit-norm coordinates and it's a circular arc. The difference is entirely the radial rescaling $c_t$ you applied when drawing — **the bending lives in the coordinate system, not in the generative process.**

![For a single fixed data point x and noise point epsilon, the interpolation z_t traces a straight line under the flow-matching schedule and a curved arc under the VP schedule, between the exact same two endpoints.](./assets/curved_vs_straight_paths.jpg){ width=62% }

*The payoff, in data space: fix one clean point $x$ and one noise point $\epsilon$ and plot $z_t=\alpha_t x+\sigma_t\epsilon$. Both schedules start at $x$ and end at $\epsilon$ and pass the signal/noise mixes in the same order — flow matching draws a straight line, VP a curved one. Same journey, different-shaped drawing.*

There are therefore **two distinct reasons** a diffusion/flow path can look curved, and it is worth keeping them separate:

1. **Aggregate curvature from crossings** (§2.3): even a straight-schedule *conditional* path becomes a curved *marginal* flow because the learned velocity averages over crossing pairs. Reflow attacks this by re-pairing.
2. **Apparent curvature from coordinates** (here): even the identical model looks curved or straight depending on whether you view $z_t$ or a rescaled $\tilde z_t$ — a change of variables.

In one sentence: **DDPM and flow are related by a change of coordinates (schedule + parameterization + loss weighting), the deterministic samplers coincide, and "curved vs straight" is a statement about the coordinate system, not about two different models.**

### 4.8 Flow Matching: the umbrella that names the whole game

*(Lipman et al., 2022.)* Flow Matching states the general recipe directly: choose a **probability path** $p_t$ that morphs noise ($p_0$) into data ($p_1$), and learn the **velocity field** that transports it; then sample by solving the ODE. Every method above is a choice of path.

The reason it's trainable is the same trick DDPM and RF each used, stated once and for all. The exact marginal velocity is intractable, but it is an **average of tractable per-example targets** — the **marginalization trick**:

$$
u_t(x) = \mathbb{E}\big[\, u_t(x \mid z)\ \big|\ x_t = x \,\big]
$$

"the marginal velocity at $x$ is the average of the simple conditional velocities of all data points $z$ that could pass through $x$." (The score obeys the identical averaging, which is the derivation in §4.4.)

**Why regressing on the easy target is enough.** We can't compute the left-hand side, but we can sample the per-example target $u_t(x\mid z)$ on the right. Training on the easy target works because of the bias–variance split of a squared error. At any fixed $x$, for any network output $v$,

$$
\mathbb{E}\big[\,\|v - u_t(x\mid z)\|^2 \,\big|\, x\big] = \|v - u_t(x)\|^2 + \underbrace{\mathbb{E}\big[\,\|u_t(x\mid z) - u_t(x)\|^2 \,\big|\, x\big]}_{\text{spread of the targets; doesn't depend on } v}.
$$

The second term is the irreducible disagreement between the conflicting targets (the grey arrows in the §4.4 figure), and the network cannot change it. So minimizing the easy loss on the left is *exactly* minimizing the distance to the true marginal $u_t(x)$ (the red arrow). The two losses differ only by a constant, so they have the **same gradient**, and training is **simulation-free**: just a regression, with no ODE solved during training. This is literally DDPM's denoising score matching (§1.5, §4.4) and Rectified Flow's displacement regression (§2.2) seen as one principle. Pick the Gaussian path with a variance-preserving schedule and you get diffusion; pick the straight-line schedule and you get Rectified Flow.

### 4.9 Recap

| | DDPM | DDIM | Rectified Flow |
|---|---|---|---|
| Machinery | Reverse **SDE** (stochastic) | Probability-flow **ODE** (deterministic) | **ODE** (deterministic) |
| Trajectory | Jittery, curved | Smooth | Straight per-pair; straightened by reflow |
| Steps | Many (~1000) | Few (~50) | Few, or one after reflow |
| Network learns | Noise = **score** (scaled) | Same score, reused | Velocity = linear fn of **score** |
| Editing / inversion | Hard (not invertible) | Easy (invertible) | Easy (invertible) |

The unifying statements:

- There is one **score field** at each noise level (the arrow toward more-realistic data). Everything estimates and follows it.
- **DDPM** follows it **stochastically** (reverse SDE). **DDIM** follows the *same* field **deterministically** (probability-flow ODE). **Rectified Flow** rides it as a **velocity** ODE along straight paths. **Flow Matching** is the umbrella: pick a probability path, learn the field that transports it — diffusion and rectified flow are two choices.
- DDPM and flows are the **same Gaussian-path model** up to schedule, parameterization, and loss weighting; the deterministic samplers (DDIM = flow-matching Euler) coincide; and "curved vs straight" is a choice of coordinates.

**Score is the noun; SDE vs ODE and curved vs straight are just adverbs.**

---

## Extras — Optional Deep-Dives

> *Two self-contained extras; nothing in Parts 1–4 depends on either, so skip freely. **Extra 1** is a short probability primer (marginal, posterior, Bayes, likelihood, Jensen) — the background the main text quietly leans on. **Extra 2** fills in the prequel to [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together): the score-matching root of diffusion.*

### Extra 1 — A Probability Primer

This gathers the handful of probability ideas the note leans on — especially in [§1.3](#13-the-reverse-process-why-its-hard-and-why-a-gaussian) (marginal, posterior) and [§1.5](#15-training-from-likelihood-to-elbo-to-predict-the-noise) (likelihood, ELBO, Jensen). Each idea is built from the one before it.

**A density $p(x)$.** A probability density says how likely each value $x$ is; for continuous $x$ it integrates to one, $\int p(x)\,dx = 1$, and a larger $p(x)$ means $x$ is more typical. Everything below is bookkeeping about how the densities of several variables relate.

**Joint and conditional.** With two variables $x$ and $z$, the **joint** $p(x,z)$ is how likely the pair is *together*; the **conditional** $p(x\mid z)$ is how likely $x$ is *once $z$ is known*. They are tied by the **product rule**:

$$
p(x,z) = p(x\mid z)\,p(z)
$$

read as "probability of both = probability of $z$, times probability of $x$ given $z$."

**Marginal — "integrate out the rest."** If you hold the joint but care only about $x$, you **marginalize**: integrate the other variable away.

$$
p(x) = \int p(x,z)\,dz
$$

You are adding up the probability of $x$ over *every* way $z$ could have turned out. (The name is literal: picture the joint as a table and write each row's total in the margin.) This is not a footnote for us — a generative model defines a joint over the data $x_0$ and all its latents (the noisy versions $x_1,\dots,x_T$), and the number we ultimately want, the probability the model assigns to a real image, is the **marginal** $p_\theta(x_0)=\int p_\theta(x_0,x_1,\dots,x_T)\,dx_{1:T}$. That integral over all latent trajectories is exactly the intractable object [§1.5](#15-training-from-likelihood-to-elbo-to-predict-the-noise) had to sidestep.

**Bayes' rule, and its four names.** Writing the product rule the two possible ways, $p(x,z)=p(x\mid z)\,p(z)=p(z\mid x)\,p(x)$, and solving for one conditional gives **Bayes' rule**:

$$
p(z\mid x) = \frac{p(x\mid z)\,p(z)}{p(x)}
$$

Its four pieces are worth memorizing: the **prior** $p(z)$ (belief about the hidden $z$ before seeing data), the **likelihood** $p(x\mid z)$ (how well a given $z$ explains the observed $x$), the **posterior** $p(z\mid x)$ (updated belief about $z$ after seeing $x$), and the **evidence** $p(x)$ (a marginal, $\int p(x\mid z)\,p(z)\,dz$, that just normalizes). This exact rearrangement drives the reverse posterior in [§1.3](#13-the-reverse-process-why-its-hard-and-why-a-gaussian) and the whole classifier-guidance idea in the companion note.

**Posterior — belief after seeing data.** The posterior $p(z\mid x)$ is the payoff of Bayesian reasoning: *given what I observed ($x$), what should I now believe about the hidden $z$?* It is usually hard to compute because its denominator $p(x)$ is a marginal — that integral again. This is precisely why [§1.3](#13-the-reverse-process-why-its-hard-and-why-a-gaussian) said the reverse conditional is intractable in general, yet becomes a clean Gaussian once you *also* condition on $x_0$ (which removes the need to integrate over all data).

**Likelihood — a density read as a function of the parameters.** The likelihood is the *same* density $p_\theta(x)$, but read as a function of the model parameters $\theta$ with the data held fixed. Probability asks "given this model, how likely is this data?"; likelihood flips the viewpoint — "given this data, how good is this $\theta$?" Same formula, different variable in the driver's seat. We write $L(\theta)=p_\theta(\text{data})$.

**Why we maximize likelihood.** To fit a generative model we pick the $\theta$ that maximizes the likelihood of the *real* data — the parameters under which the data we actually observed is most probable (**maximum likelihood estimation**). Intuitively: make the model place as much probability mass as possible on real images, and by conservation of mass, less on everything else. This is not arbitrary — maximizing likelihood is equivalent to **minimizing the KL divergence** (hence the cross-entropy; see `cross_entropy_loss.md`) between the true data distribution and the model, i.e. making the model's distribution match the data's as closely as possible.

**Why the *log*-likelihood.** In practice we maximize $\log p_\theta(\text{data})$, for four reasons: (i) data points are treated as independent, so the likelihood is a giant *product* $\prod_i p_\theta(x_i)$, and $\log$ turns it into a *sum* $\sum_i \log p_\theta(x_i)$ — easier to differentiate and numerically stable (a product of many small numbers underflows to zero); (ii) $\log$ is monotonically increasing, so the $\theta$ that maximizes the log also maximizes the likelihood — nothing is lost; (iii) the densities we use (Gaussians, exponential-family) carry an $\exp$ that $\log$ cancels into something simple; (iv) the average negative log-likelihood *is* the cross-entropy between data and model, tying MLE to information theory.

**Jensen's inequality — the bridge to the ELBO.** Finally, the tool that makes the ELBO possible. For a **concave** function ($\log$ is concave), the function of an average is at least the average of the function:

$$
\log \mathbb{E}[Y] \;\ge\; \mathbb{E}[\log Y]
$$

The picture: for a concave curve the straight chord joining two points lies *below* the curve, so averaging *inside* the $\log$ (staying on the curve) beats averaging *after* the $\log$ (sliding down to the chord).

![The concave curve y = log x in blue with a chord between two points drawn in green below it; at the average input, the point on the curve (log of the mean) sits above the point on the chord (mean of the logs), with a dotted segment showing the gap.](./assets/jensen_inequality.jpg){ width=60% }

*Jensen's inequality for $\log$: at the same input $\mathbb E[Y]$, the curve value $\log\mathbb E[Y]$ (blue dot) sits above the chord value $\mathbb E[\log Y]$ (green dot). The gap is what a lower bound gives up.*

Why we care: the log-likelihood we want is the log of a marginal, $\log p_\theta(x_0)=\log\int p_\theta(x_0,z)\,dz$ — a **log of an integral (an average)**, which is intractable. Introduce *any* distribution $q(z)$, rewrite the integral as an expectation, and apply Jensen:

$$
\log p_\theta(x_0) = \log \int q(z)\,\frac{p_\theta(x_0,z)}{q(z)}\,dz
= \log \mathbb{E}_q\!\left[\frac{p_\theta(x_0,z)}{q(z)}\right]
\;\ge\; \mathbb{E}_q\!\left[\log \frac{p_\theta(x_0,z)}{q(z)}\right]
$$

The right-hand side is a *tractable* lower bound — the **ELBO** (Evidence Lower BOund) — and pushing it up pushes up the true log-likelihood. That single inequality is the move [§1.5](#15-training-from-likelihood-to-elbo-to-predict-the-noise) leaned on to turn the intractable likelihood into DDPM's trainable objective.

### Extra 2 — The Other Root: Score Matching Across Noise Scales (NCSN)

> *Fills in the prequel to [Part 4](#part-4--the-universal-view-the-score-function-ties-it-all-together): the second historical root of diffusion models, from which the "many noise levels" idea and annealed Langevin sampling come.*

Part 4 said DDPM is secretly a score model, and that generation is "follow the score." A natural question: why not just train **one** score network $s_\theta(x)\approx\nabla_x\log p_{\text{data}}(x)$ on clean data and run Langevin (§4.3) to sample? That is precisely what Song & Ermon (2019) tried first — and it fails for two linked reasons. Fixing them produces **NCSN** (Noise-Conditional Score Networks), the sibling of DDPM that Song et al. (2021) later fused with it into the score-SDE framework Part 4 rests on.

#### The pitfall: one score model is not enough

The score $\nabla_x\log p_{\text{data}}(x)$ can only be learned *where there is data*. In the vast **low-density regions** between the modes of real data, there are almost no training samples, so the estimated score there is unreliable — it is fit to noise. But those empty regions are exactly the terrain a sampler must cross to travel from a random start to a mode. Worse, plain Langevin dynamics mixes very slowly across a low-density gap: once inside one mode it rarely musters the pushes needed to cross the desert to another. So a single-scale score model gives you good arrows near the data and useless arrows in between — and gets stuck.

![A two-mode density with score arrows drawn dark where there is data (near the two modes) and faded/orange in the empty vertical band between them, which is shaded and labelled as the low-density gap where the score is barely learned.](./assets/ncsn_pitfall.jpg){ width=78% }

*Near each mode the score is trustworthy (dark arrows); in the low-density gap between modes (shaded band) there is little data, so the learned score is unreliable (faded arrows) — and Langevin started out here has nothing dependable to follow.*

#### The fix: perturb the data at many noise scales

The cure is to **blur the data with a ladder of Gaussian noise levels** $\sigma_1 > \sigma_2 > \cdots > \sigma_L$. At a *large* $\sigma$, the noisy distribution is smeared out so much that its mass spreads across the whole space — the empty gap is filled in, and the score becomes well-defined *everywhere*. At a *small* $\sigma$, the distribution is almost the clean data, preserving fine detail. Train **one noise-conditional network** $s_\theta(x, \sigma)$ to predict the score at every level (this is denoising score matching — the same "predict the noise" regression as DDPM, now indexed by $\sigma$). Note this is exactly the [unified schedule](#47-two-sides-of-the-same-coin) view again: a family of noised distributions indexed by a noise level.

#### Annealed Langevin dynamics: sample coarse-to-fine

With a score for every scale, you generate by **annealed Langevin dynamics**: start at the *largest* noise scale (where the score is reliable everywhere) and run a few Langevin steps; then lower $\sigma$ one rung and continue; repeat down to the smallest. Early on, the big-noise score reliably pulls samples out of the empty regions and toward the right coarse structure; later rungs sharpen them onto the true data modes. Coarse layout first, detail last.

![Top row: the two-mode density blurred at three shrinking noise scales, going from a single filled-in blob at large sigma to two sharp separated modes at small sigma. Bottom row: annealed Langevin samples that start spread across the whole space at the large scale and progressively collapse onto the two modes as the noise scale shrinks.](./assets/ncsn_ladder_anneal.jpg){ width=100% }

*Top: perturbing the data at shrinking noise scales — large $\sigma$ fills the gap (score learnable everywhere), small $\sigma$ keeps detail. Bottom: annealed Langevin — samples begin scattered everywhere and, as we step down the ladder, collapse onto the two data modes. Coarse-to-fine.*

#### How this ties back

This "ladder of noise scales + learn the score at each + anneal from high to low noise" is **NCSN**. Squint and it is DDPM wearing different clothes: DDPM's $\bar\alpha_t$ schedule *is* a ladder of noise scales, its $\epsilon_\theta$ *is* a noise-conditional score model (§4.4), and its reverse sampler *is* a coarse-to-fine walk down that ladder. Song et al. (2021) made this precise — both are discretizations of the same **score-SDE**, with NCSN the "variance-exploding" and DDPM the "variance-preserving" choice of schedule. NCSN is the root Part 4 was quietly standing on; now the whole family tree is visible: **score matching (NCSN) and denoising diffusion (DDPM) are one framework, unified by the score.**

---

## Sources

- DDPM: [Ho, Jain, Abbeel — *Denoising Diffusion Probabilistic Models* (arXiv:2006.11239)](https://arxiv.org/abs/2006.11239)
- Rectified Flow: [Liu, Gong, Liu — *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* (arXiv:2209.03003)](https://arxiv.org/abs/2209.03003); [the authors' Rectified Flow project page](https://www.cs.utexas.edu/~lqiang/rectflow/html/intro.html) (crossings, reflow, straightening intuition)
- DDIM: [Song, Meng, Ermon — *Denoising Diffusion Implicit Models* (arXiv:2010.02502)](https://arxiv.org/abs/2010.02502)
- Flow Matching: [Lipman et al. (Meta) — *Flow Matching for Generative Modeling* (arXiv:2210.02747)](https://arxiv.org/abs/2210.02747)
- Score-SDE (SDE/ODE + probability-flow ODE + score unification): [Song et al. — *Score-Based Generative Modeling through SDEs* (arXiv:2011.13456)](https://arxiv.org/abs/2011.13456)
- "Same model" equivalence (Part 4.7): [Dieleman et al. (Google DeepMind) — *Diffusion Meets Flow Matching: Two Sides of the Same Coin*](https://diffusionflow.github.io/)
- Pedagogy the unifying section follows: [MIT — *Introduction to Flow Matching and Diffusion Models* course notes](https://diffusion.csail.mit.edu/); [Lipman et al. — *Flow Matching Guide and Code* (arXiv:2412.06264)](https://arxiv.org/abs/2412.06264)
- Blog pedagogy (score field, Langevin, forward/reverse figures — inspiration for several figures here): [Yang Song — *Generative Modeling by Estimating Gradients of the Data Distribution*](https://yang-song.net/blog/2021/score/); [Lilian Weng — *What are Diffusion Models?*](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/)
- Companion note in this repo: `classifier-guidance-diffusion.md` (score view + guidance for flow-based models).
