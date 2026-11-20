"""Hierarchical Multi-Domain Regression (HMDR).

For each domain d with data X^(d) and binary labels y^(d), the logistic
regression weights decompose as

    beta^(d) = b + s^(d)

with b a weight vector shared by all domains and s^(d) a sparse per-domain
deviation. The fitted objective is

    sum_d sum_i l(y_i, (b + s^(d))' x_i)        domain loss
  + alpha * sum_d sum_i l(y_i, b' x_i)          shared loss
  + lambda_b * |b|_1 + lambda_s * sum_d |s^(d)|_1

with l the logistic loss, solved by FISTA with an L1 proximal step on b and on
every s^(d). A domain unseen in training is predicted with b alone.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# np.where evaluates both branches; the overflow in the unused one is harmless.
def _softplus(x):
    """Numerically stable log(1 + exp(x))."""
    with np.errstate(over="ignore"):
        return np.where(x > 0, x + np.log1p(np.exp(-x)), np.log1p(np.exp(x)))


def _sigmoid(x):
    """Numerically stable sigmoid."""
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)),
                        np.exp(x) / (1.0 + np.exp(x)))


def _logistic_loss(eta, y):
    """Per-sample logistic loss log(1 + exp(-y * eta)), y in {-1, 1}."""
    return _softplus(-y * eta)


def _logistic_grad(eta, y):
    """Per-sample gradient of the logistic loss with respect to eta."""
    return -y * _sigmoid(-y * eta)


def _soft_threshold(v, threshold):
    """Proximal operator of the L1 norm."""
    return np.sign(v) * np.maximum(np.abs(v) - threshold, 0.0)


class HMDRModel:
    """HMDR logistic model fit by FISTA.

    Features are standardised on all training rows, and an intercept column is
    prepended (the intercept is part of b and s^(d)).
    """

    def __init__(self, alpha=0.5, lambda_b=0.01, lambda_s=0.01, max_iter=2000, tol=1e-6):
        self.alpha = alpha
        self.lambda_b = lambda_b
        self.lambda_s = lambda_s
        self.max_iter = max_iter
        self.tol = tol
        self.b_ = None            # shared weights, shape (c,)
        self.S_ = None            # domain deviations, shape (D, c)
        self.domain_index_ = {}   # domain label -> row of S_
        self.classes_ = None
        self.scaler_ = None

    def _prepare_X(self, X):
        Xs = self.scaler_.transform(X)
        return np.column_stack([np.ones(len(Xs)), Xs])

    def _encode_labels(self, y):
        return np.where(y == self.classes_[1], 1.0, -1.0)

    def _grad(self, b, S, domain_Xs, domain_ys):
        """Gradients of the smooth part of the objective."""
        grad_b = np.zeros(len(b))
        grad_S = np.zeros_like(S)
        for d, (Xd, yd) in enumerate(zip(domain_Xs, domain_ys)):
            g_d = _logistic_grad(Xd @ (b + S[d]), yd)
            grad_b += Xd.T @ g_d
            grad_S[d] += Xd.T @ g_d
            if self.alpha > 0:
                grad_b += self.alpha * (Xd.T @ _logistic_grad(Xd @ b, yd))
        return grad_b, grad_S

    def _lipschitz_constant(self, domain_Xs):
        """Upper bound on the gradient's Lipschitz constant (logistic curvature <= 1/4)."""
        def _spectral_norm(A):
            try:
                return float(np.linalg.eigvalsh(A)[-1])
            except np.linalg.LinAlgError:
                return float(np.linalg.norm(A, "fro"))

        XtX_sum = sum(Xd.T @ Xd for Xd in domain_Xs)
        L_b = (1.0 + self.alpha) * 0.25 * _spectral_norm(XtX_sum)
        L_s = max(0.25 * _spectral_norm(Xd.T @ Xd) for Xd in domain_Xs)
        return max(L_b, L_s) + 1e-8

    def fit(self, X_list, y_list, domain_labels):
        """Fit on per-domain feature matrices and binary labels."""
        all_y = np.concatenate([np.asarray(y) for y in y_list])
        classes = np.unique(all_y)
        if len(classes) != 2:
            raise ValueError(f"HMDR supports binary classification only; got classes {classes}")
        self.classes_ = classes
        domain_ys = [self._encode_labels(np.asarray(y)) for y in y_list]

        self.scaler_ = StandardScaler().fit(np.vstack([np.asarray(X) for X in X_list]))
        domain_Xs = [self._prepare_X(np.asarray(X)) for X in X_list]
        self.domain_index_ = {label: d for d, label in enumerate(domain_labels)}

        D, c = len(domain_Xs), domain_Xs[0].shape[1]
        step = 1.0 / self._lipschitz_constant(domain_Xs)

        b_prev, S_prev = np.zeros(c), np.zeros((D, c))
        y_b, y_S = b_prev.copy(), S_prev.copy()
        t_prev = 1.0
        for _ in range(self.max_iter):
            grad_b, grad_S = self._grad(y_b, y_S, domain_Xs, domain_ys)
            b_new = _soft_threshold(y_b - step * grad_b, step * self.lambda_b)
            S_new = _soft_threshold(y_S - step * grad_S, step * self.lambda_s)

            t_new = (1.0 + np.sqrt(1.0 + 4.0 * t_prev ** 2)) / 2.0
            momentum = (t_prev - 1.0) / t_new
            y_b = b_new + momentum * (b_new - b_prev)
            y_S = S_new + momentum * (S_new - S_prev)

            delta = max(np.max(np.abs(b_new - b_prev)), np.max(np.abs(S_new - S_prev)))
            b_prev, S_prev, t_prev = b_new, S_new, t_new
            if delta < self.tol:
                break

        self.b_, self.S_ = b_new, S_new
        return self

    def _beta(self, domain_label=None):
        """beta^(d) = b + s^(d), or b alone for an unknown domain."""
        if domain_label is None or domain_label not in self.domain_index_:
            return self.b_
        return self.b_ + self.S_[self.domain_index_[domain_label]]

    def predict_proba(self, X, domain_label=None):
        """Columns [P(class 0), P(class 1)]."""
        p1 = _sigmoid(self._prepare_X(np.asarray(X)) @ self._beta(domain_label))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, domain_label=None):
        proba = self.predict_proba(X, domain_label)
        return self.classes_[np.argmax(proba, axis=1)]


def prepare_domain_data(df, target_col, feature_cols, domain_col):
    """Split a flat frame into per-domain (X, y) lists for ``HMDRModel.fit``.

    Missing feature values are filled with the column median (mode for
    non-numeric columns); domains with fewer than 2 rows are left out.
    """
    df = df.dropna(subset=[target_col]).copy()
    for col in feature_cols:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode().iloc[0])

    X_list, y_list, domain_labels = [], [], []
    for domain, group in df.groupby(domain_col):
        if len(group) < 2:
            continue
        X_list.append(group[feature_cols].values.astype(float))
        y_list.append(group[target_col].values)
        domain_labels.append(domain)
    return X_list, y_list, domain_labels
