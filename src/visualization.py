from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

def plot_embeddings(features, labels, class_names, condition, out_dir, seed=42):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    # Standardize for the distance-based methods; each reducer is fitted separately.
    x = StandardScaler().fit_transform(features)
    reducers = {
        "PCA": PCA(n_components=2, random_state=seed),
        "tSNE": TSNE(n_components=2, init="pca", learning_rate="auto",
                     perplexity=min(30, max(2, (len(x)-1)//3)),
                     random_state=seed)
    }
    for name, reducer in reducers.items():
        emb = reducer.fit_transform(x)
        _scatter(emb, labels, class_names, f"{condition} - {name}",
                 out/f"{condition}_{name.lower()}.png")
    try:
        import umap
        emb = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                        random_state=seed).fit_transform(x)
        _scatter(emb, labels, class_names, f"{condition} - UMAP",
                 out/f"{condition}_umap.png")
    except ImportError:
        print("UMAP unavailable; install umap-learn to generate UMAP plots.")

def _scatter(emb, labels, class_names, title, path):
    plt.figure(figsize=(8,6))
    for idx, name in enumerate(class_names):
        mask = labels == idx
        plt.scatter(emb[mask,0], emb[mask,1], s=18, alpha=.7, label=name)
    plt.title(title); plt.xlabel("Dimension 1"); plt.ylabel("Dimension 2")
    plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(path,dpi=220); plt.close()
