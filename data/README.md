# Data

The datasets are not stored in this repository. They are published on Kaggle:
<https://www.kaggle.com/datasets/yhzang32/dno4pdes>

Download the dataset (via the Kaggle web page, or with the Kaggle CLI:
`kaggle datasets download -d yhzang32/dno4pdes`), unzip it and place the four
HDF5 files in this folder:

```
data/
├── ProblemA_dataset.h5   # notebooks/01_inverse_pinn_elastostatics_1d.ipynb
├── ProblemB_dataset.h5   # notebooks/02_forward_pinn_darcy_flow_2d.ipynb
├── ProblemC_dataset.h5   # notebooks/03_fno_heat_conduction_2d.ipynb
└── ProblemD_dataset.h5   # notebooks/04_cnn_surrogate_burgers_traffic.ipynb
```

The notebooks open the files as `../data/Problem<X>_dataset.h5`, so run them
from inside `notebooks/`. `*.h5` files are git-ignored.

Contents (keys) per file, as read by the notebooks:

| File | Keys |
|---|---|
| `ProblemA_dataset.h5` | `x_obs`, `u_obs`, `x_test`, `u_test`, `k_test` |
| `ProblemB_dataset.h5` | `mu_field`, `x_test`, `u_test` |
| `ProblemC_dataset.h5` | `a_train`, `u_train`, `a_test`, `u_test`, `X`, `Y` |
| `ProblemD_dataset.h5` | `a_train_labeled`, `u_train_labeled`, `a_train_unlabeled`, `a_test`, `u_test`, `x_mesh`, `t_mesh` |
