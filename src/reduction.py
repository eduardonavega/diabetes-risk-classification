"""Dimensionality reduction with scikit-learn: PCA (Kaiser criterion) and LDA."""

from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# ==== Principal Component Analysis ====


def fit_pca(X):
    """Fit a PCA keeping every component (eigenvalues = explained_variance_)."""
    return PCA().fit(X)


def kaiser_components(pca):
    """Number of components retained by the Kaiser criterion (eigenvalue above one)."""
    return max(1, int((pca.explained_variance_ > 1.0).sum()))


def pca_transform(pca, X, n_components):
    """Project data onto the first principal components."""
    return pca.transform(X)[:, :n_components]


# ==== Linear Discriminant Analysis ====


def fit_lda(X, y):
    """Fit an LDA projection onto the C-1 discriminant directions (eigen solver)."""
    return LinearDiscriminantAnalysis(solver="eigen").fit(X, y)
