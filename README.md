# Linear Regression Analysis

Linear regression on nine synthetic datasets (1, 2 or 3 inputs × low,
moderate or high noise). The project looks at how the number of inputs and
the amount of noise affect fit quality. This was Project 2 for CS 4033
Machine Learning at the University of Oklahoma, Fall 2026.

## Two notebooks, two approaches

| Notebook | Author | Approach |
|---|---|---|
| [`notebooks/project2.ipynb`](notebooks/project2.ipynb) | Ryan Guerrero | scikit-learn `LinearRegression`, 10 random 80/20 train/test splits per dataset, regression lines/planes and diagnostic plots saved to `results/` |
| [`notebooks/project2_jayce.ipynb`](notebooks/project2_jayce.ipynb) | Jayce Easter | Regression **written from scratch** with the normal equation, b = (AᵀA)⁻¹Aᵀy, checked against scikit-learn on all 9 datasets; 5-fold cross-validation; R², adjusted R², RMSE, MAE; coefficient standard errors; residual analysis |

The joint write-up is [`ML-Project2-WriteUp.pdf`](ML-Project2-WriteUp.pdf).

## Main finding

RMSE matches the noise level, about **0.05 / 0.11 / 0.135** for low /
moderate / high noise, no matter how many inputs there are. Adding inputs
raises R² a little, but noise sets the floor on error. Residuals are random,
centered on zero and roughly normal for every dataset, which confirms that a
linear model is the right choice.

| Dataset | Fitted equation (from scratch) | R² | RMSE | 5-fold CV R² |
|---|---|---|---|---|
| 1D L | y = 0.198 + 0.549x₁ | 0.901 | 0.052 | 0.896 |
| 1D M | y = 0.401 + 0.332x₁ | 0.408 | 0.114 | 0.381 |
| 1D H | y = 0.308 + 0.313x₁ | 0.301 | 0.136 | 0.276 |
| 2D L | y = 0.198 + 0.549x₁ − 0.166x₂ | 0.906 | 0.052 | 0.897 |
| 2D M | y = 0.327 + 0.335x₁ + 0.111x₂ | 0.452 | 0.112 | 0.423 |
| 2D H | y = 0.323 + 0.315x₁ + 0.134x₂ | 0.352 | 0.135 | 0.325 |
| 3D L | y = 0.214 + 0.553x₁ − 0.165x₂ + 0.214x₃ | 0.924 | 0.051 | 0.915 |
| 3D M | y = 0.436 + 0.337x₁ + 0.112x₂ − 0.269x₃ | 0.535 | 0.112 | 0.509 |
| 3D H | y = 0.327 + 0.316x₁ + 0.135x₂ + 0.232x₃ | 0.463 | 0.135 | 0.403 |

## Running it

```sh
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Both notebooks read the CSVs from `../data/`.

## Team

Team project by **Ryan Guerrero** and **Jayce Easter**.
