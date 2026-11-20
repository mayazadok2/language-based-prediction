"""Dimensionality reduction of embeddings, fit on training rows only."""
import numpy as np

RANDOM_SEED = 42
#: Screening order (which breaks ties between equal scores).
METHODS = ["pca", "umap"]


def reduce_train_test(emb_train, emb_test, method, n_components):
    """Fit PCA or UMAP on *emb_train*, transform both; float32, zero-padded to n_components."""
    if method == "pca":
        from sklearn.decomposition import PCA
        nc = min(n_components, emb_train.shape[1], emb_train.shape[0] - 1)
        reducer = PCA(n_components=nc, random_state=RANDOM_SEED)
    elif method == "umap":
        import umap
        np.random.seed(RANDOM_SEED)
        reducer = umap.UMAP(n_components=n_components, random_state=RANDOM_SEED,
                            n_neighbors=min(15, emb_train.shape[0] - 1))
    else:
        raise ValueError(f"Unknown reduction method '{method}'.")
    X_tr = reducer.fit_transform(emb_train).astype(np.float32)
    X_te = reducer.transform(emb_test).astype(np.float32)

    def _pad(arr):
        if arr.shape[1] >= n_components:
            return arr
        return np.hstack([arr, np.zeros((arr.shape[0], n_components - arr.shape[1]),
                                        dtype=np.float32)])
    return _pad(X_tr), _pad(X_te)
