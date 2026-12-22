# Deep Learning for PDEs in Engineering Physics

Physics-informed neural networks and neural operators applied to four PDE problems from solid mechanics, porous-media flow, heat conduction and traffic flow, implemented from scratch in PyTorch.

![FNO surrogate for steady-state heat conduction: input conductivity, predicted and true temperature, absolute error](docs/figures/fno_heat_conduction_prediction.png)
*Fourier Neural Operator (Problem C) on the first test sample: conductivity field $a(x,y)$, predicted temperature, reference temperature, pointwise absolute error. Mean relative $L^2$ test error over 200 test samples: 0.0063.*

## Results

| | Problem | PDE | Method | Test metric (relative $L^2$ error) |
|---|---|---|---|---|
| A | Inverse: recover Young's modulus $k(x)$ from 500 noisy displacement sensors | 1D elastostatics | Inverse PINN | displacement $u$: **0.048**, modulus $k$: **0.208** |
| B | Forward: pressure field in a two-phase porous medium | 2D Darcy flow | PINN | **0.089** (final epoch) |
| C | Operator learning: conductivity field to temperature field | 2D steady-state heat conduction | Fourier Neural Operator (1.19 M parameters) | **0.0063** (mean over 200 test samples) |
| D | Operator learning: initial velocity profile to full $u(x,t)$ | 1D viscous Burgers (traffic flow) | CNN encoder-decoder surrogate | **0.050** (mean over 200 test samples) |

All numbers are single training runs, taken from the stored outputs of the notebooks. Results vary slightly between runs because of random initialisation and sampling.

---

## A. Inverse PINN: Young's modulus in 1D elastostatics

**Notebook:** [`notebooks/01_inverse_pinn_elastostatics_1d.ipynb`](notebooks/01_inverse_pinn_elastostatics_1d.ipynb)

A rod fixed at both ends deforms under its own weight:

$$
-\frac{d}{dx}\left(k(x)\,\frac{du}{dx}\right) = f, \quad x \in (0, 1), \qquad u(0) = u(1) = 0, \quad f = 9.81
$$

The modulus $k(x) > 0$ is unknown. Only the displacement $u$ is observed at $N_{obs} = 500$ random sensor locations, with about 5 % noise. Goal: recover $k(x)$ (and $u(x)$).

**Method**
- One MLP $x \mapsto (u, k)$: 4 hidden layers of 64 units, tanh. Positivity of $k$ is enforced with $k = \mathrm{softplus}(\cdot) + 10^{-3}$.
- Loss = $50\,L_{data} + 5\,L_{PDE} + 10\,L_{BC}$. The PDE residual uses automatic differentiation of $k\,u'$; collocation points are resampled uniformly every step.
- Adam (lr $10^{-3}$), 5000 epochs, mini-batches of 128 sensor points and 128 collocation points.

**Result:** final relative $L^2$ error 0.048 for $u$ and 0.208 for $k$.

![Inverse PINN: displacement and recovered modulus](docs/figures/inverse_pinn_displacement_and_modulus.png)

The displacement is reproduced well. The recovered modulus follows the mean level of $k(x)$ but smooths out its two-peak structure: from noisy displacement data alone the inverse problem is poorly conditioned. A physics-informed neural operator (PINO) or explicit regularisation of $k$ would be the next step.

<details><summary>Error vs. epoch</summary>

![Inverse PINN error vs epoch](docs/figures/inverse_pinn_error_vs_epoch.png)
</details>

## B. Forward PINN: pressure in 2D heterogeneous porous media

**Notebook:** [`notebooks/02_forward_pinn_darcy_flow_2d.ipynb`](notebooks/02_forward_pinn_darcy_flow_2d.ipynb)

Darcy flow through a two-phase medium on $\Omega = [0,1]^2$. The permeability field $\mu(x)$ is given as a $128 \times 128$ pixel map ($\mu_1 = 10$ in inclusions, $\mu_2 = 2$ in the matrix):

$$
-\nabla \cdot \big(\mu(x)\,\nabla u\big) = 0 \ \text{ in } \Omega, \qquad u = 1 \text{ at } x_1 = 0, \quad u = 0 \text{ at } x_1 = 1, \quad u = 1 - x_1 \text{ at } x_2 \in \{0, 1\}
$$

**Method**
- MLP $(x_1, x_2) \mapsto u$: 3 hidden layers of 128 units, tanh.
- Loss = $L_{PDE} + 10\,L_{BC}$, with 3000 random collocation points and 800 boundary points resampled every step. Because $\mu$ is piecewise constant, the residual is computed as $-\mu\,\Delta u$.
- Adam (lr $10^{-3}$), 5000 epochs.

**What was fixed.** The notebook marks two corrections to the boundary-condition handling:
1. Boundary points are sampled uniformly on all four edges.
2. The top and bottom edges use the prescribed linear profile $u = 1 - x_1$.

**Result:** relative $L^2$ error 0.089 at the final epoch (lowest value at the logged checkpoints: 0.076).

![Darcy PINN: true pressure, predicted pressure, absolute error](docs/figures/darcy_pinn_true_pred_error.png)

The PINN gets the global left-to-right pressure drop but returns an almost linear field. The error is concentrated at the inclusions, where the reference solution bends. The residual $-\mu\,\Delta u$ does not enforce flux continuity across material interfaces, which is the likely cause. Interface terms or a domain-decomposition PINN would address this.

<details><summary>Error vs. epoch</summary>

![Darcy PINN error vs epoch](docs/figures/darcy_pinn_error_vs_epoch.png)
</details>

## C. Fourier Neural Operator: steady-state heat conduction

**Notebook:** [`notebooks/03_fno_heat_conduction_2d.ipynb`](notebooks/03_fno_heat_conduction_2d.ipynb)

Learn the solution operator $a(x,y) \mapsto u(x,y)$ that maps a heterogeneous conductivity field to the steady-state temperature field of

$$
-\nabla \cdot \big(a(x,y)\,\nabla u\big) = f \quad \text{in } [0,1]^2 .
$$

The source term and boundary conditions are fixed by the dataset: 1000 training and 200 test pairs on a $128 \times 128$ grid.

**Method**
- 2D FNO written directly with `torch.fft` (no FNO library): lifting layer with input channels $(a, x, y)$, 4 Fourier layers (12 retained modes per dimension, width 32, GELU), each combining a spectral convolution with a pointwise $1\times1$ convolution, followed by a two-layer projection. Total: 1,188,353 trainable parameters.
- Input normalisation, relative $L^2$ training loss.
- Adam (lr $10^{-3}$, weight decay $10^{-4}$), cosine learning-rate schedule, 100 epochs, batch size 20.

**Result:** mean relative $L^2$ test error 0.0063 over 200 unseen conductivity fields (hero figure above). The remaining error follows the high-frequency bands of the conductivity field, which the 12-mode truncation cannot fully resolve.

![FNO error vs epoch](docs/figures/fno_heat_conduction_error_vs_epoch.png)

## D. CNN surrogate: traffic flow with Burgers' equation

**Notebook:** [`notebooks/04_cnn_surrogate_burgers_traffic.ipynb`](notebooks/04_cnn_surrogate_burgers_traffic.ipynb)

Vehicle velocity on a road segment modelled by the viscous Burgers equation:

$$
u_t + u\,u_x = \nu\,u_{xx}, \quad x \in (-1, 1),\ t \in (0, 1], \qquad u(\pm 1, t) = 0, \quad u(x, 0) = a(x), \quad \nu = 0.1/\pi
$$

Goal: a fast surrogate for $a(x) \mapsto u(x,t)$ on a $200 \times 256$ space-time grid. Only 200 labelled training pairs (finite-difference solutions) are available.

**Method**
- Encoder-decoder: three strided 1D convolutions encode $a(x)$ (256 to 32 points, 128 channels), a fully connected bottleneck maps this to a $128 \times 25 \times 32$ latent grid, and three 2D transposed convolutions decode it to the full $200 \times 256$ field.
- This is the second iteration of the model (`BurgersSurrogate2`). As the code comment notes, mean pooling was removed so that spatial information is kept through the encoder.
- MSE loss, Adam (lr $10^{-3}$, step decay ×0.5 every 25 epochs), 60 epochs, batch size 20. The 1800 unlabelled initial conditions in the dataset are not used.

**Result:** the mean relative $L^2$ test error falls from 0.971 after the first epoch to 0.050 after epoch 60, and is still decreasing.

![Burgers CNN error vs epoch](docs/figures/burgers_cnn_error_vs_epoch.png)

*This curve is re-plotted from the per-epoch errors logged in the notebook. The field plots are written to disk by the notebook and are not stored in its outputs.*

---

## Repository structure

```
.
├── notebooks/
│   ├── 01_inverse_pinn_elastostatics_1d.ipynb    # Problem A: inverse PINN
│   ├── 02_forward_pinn_darcy_flow_2d.ipynb       # Problem B: forward PINN
│   ├── 03_fno_heat_conduction_2d.ipynb           # Problem C: Fourier Neural Operator
│   └── 04_cnn_surrogate_burgers_traffic.ipynb    # Problem D: CNN surrogate
├── data/
│   └── README.md                                 # how to download the .h5 datasets
├── docs/
│   └── figures/                                  # result figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

1. **Environment** (the notebooks were last run with Python 3.11):
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   For GPU support, install the PyTorch build that matches your CUDA version (see pytorch.org).
2. **Data:** download the datasets from [Kaggle](https://www.kaggle.com/datasets/yhzang32/dno4pdes) and put the four `Problem*_dataset.h5` files in `data/` (see [`data/README.md`](data/README.md)).
3. **Run** the notebooks from inside `notebooks/`, in any order (they are independent):
   ```bash
   cd notebooks
   jupyter lab
   ```
   Approximate training times from the stored logs: B about 45 s, C about 4 min, D about 4 min. Notebook A runs on CPU by design.

If the Jupyter kernel dies on import (duplicate OpenMP runtime, common on Windows/conda), set `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` at the top of the notebook, as notebooks B to D already do, or run on CPU.

## Limitations

- Results are from single runs. Errors and figures change slightly with random initialisation and sampling.
- Problem A: a plain PINN recovers the displacement well but only a smoothed version of $k(x)$. A PINO or a regularised inverse formulation is likely to do better.
- Problem B: the residual formulation ignores interface flux conditions, so the solution is close to linear inside the inclusions.
- Problem D: the unlabelled initial conditions are not used (no semi-supervised or physics-informed loss yet), and the error was still decreasing at epoch 60.
- There are no automated tests yet. Code lives in notebooks rather than in a reusable package.

## Context

These are solutions to four exercise problems on deep learning for PDEs. The problem statements and datasets were provided with the exercises; the problem descriptions at the top of notebooks A, B and D are taken from them. Model design, implementation and analysis are my own.

## License

[MIT](LICENSE) © 2026 Abhishek Tripathi
