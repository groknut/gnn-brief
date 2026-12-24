import os
import glob
import tarfile
import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, adjusted_rand_score, silhouette_score

random.seed(42)
np.random.seed(42)

base_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(base_dir, "graphstar")
if not os.path.exists(os.path.join(data_dir, "1")):
    with tarfile.open(os.path.join(base_dir, "..", "graphstar.bz2"), "r:bz2") as tf:
        tf.extractall(data_dir)

graphs, y = [], []
for cls_idx, cls_name in enumerate(["1", "2", "3"]):
    for f in sorted(glob.glob(os.path.join(data_dir, cls_name, "*.gml"))):
        graphs.append(nx.read_gml(f, label="id"))
        y.append(cls_idx)
y = np.array(y)
baseline = 1.0 / len(np.unique(y))
print(f"Graphs: {len(graphs)}, N={graphs[0].number_of_nodes()}, C={len(np.unique(y))}, support={np.bincount(y).tolist()}, baseline={baseline:.4f}")

def emb_node_sum(G):
    deg = [d for _, d in G.degree()]
    clust = list(nx.clustering(G).values())
    betw = list(nx.betweenness_centrality(G).values())
    close = list(nx.closeness_centrality(G).values())
    return np.column_stack([deg, clust, betw, close]).sum(axis=0)

def spectral_emb(A, dim=8):
    eigvals, eigvecs = eigh(A)
    eigvals = np.maximum(eigvals, 0)
    L = eigvecs @ np.diag(np.sqrt(eigvals))
    return L[:, -dim:]

def emb_spectral_sum(G, dim=8):
    A = nx.to_numpy_array(G)
    return spectral_emb(A, dim=dim).sum(axis=0)

def emb_virtual_node(G, dim=8):
    G1 = G.copy()
    v_virt = G.number_of_nodes()
    G1.add_node(v_virt)
    for u in G.nodes():
        G1.add_edge(v_virt, u)
    A = nx.to_numpy_array(G1, nodelist=list(G.nodes()) + [v_virt])
    return spectral_emb(A, dim=dim)[-1]

aw_set = set()
def gen_aw_patterns(cur, max_id, length=4):
    if len(cur) == length + 1:
        aw_set.add(tuple(cur))
        return
    for nxt in range(max_id + 2):
        if nxt != cur[-1]:
            gen_aw_patterns(cur + [nxt], max(max_id, nxt), length)

gen_aw_patterns([0], 0, length=4)
aw_patterns = sorted(aw_set)
aw_idx = {p: i for i, p in enumerate(aw_patterns)}

def emb_anonymous_walks(G, length=4, n_walks=80):
    nbrs = {u: list(G.neighbors(u)) for u in G.nodes()}
    cnt = np.zeros(len(aw_patterns))
    for u in G.nodes():
        for _ in range(n_walks):
            walk, cur, enc, enc_max = [0], u, {u: 0}, 0
            for _ in range(length):
                cur = random.choice(nbrs[cur]) if nbrs[cur] else cur
                if cur not in enc:
                    enc_max += 1
                    enc[cur] = enc_max
                walk.append(enc[cur])
            cnt[aw_idx[tuple(walk)]] += 1
    return cnt / cnt.sum()

def wl_hist(G, n_iter=2):
    labels = {u: "1" for u in G.nodes()}
    cnt = {"0:1": G.number_of_nodes()}
    for t in range(1, n_iter + 1):
        new_labels = {}
        for u in G.nodes():
            nbr_l = ",".join(sorted(labels[v] for v in G.neighbors(u)))
            lbl = f"{t}:{labels[u]}({nbr_l})"
            new_labels[u] = lbl
            cnt[lbl] = cnt.get(lbl, 0) + 1
        labels = new_labels
    total = (n_iter + 1) * G.number_of_nodes()
    return {k: v / total for k, v in cnt.items()}

def vectorize_wl(hists, tr_idx, te_idx=None, min_df=2):
    df = {}
    for i in tr_idx:
        for k in hists[i]:
            df[k] = df.get(k, 0) + 1
    vocab = sorted(k for k, c in df.items() if c >= min_df)
    k2j = {k: j for j, k in enumerate(vocab)}
    X_tr = np.zeros((len(tr_idx), len(vocab)))
    for row, i in enumerate(tr_idx):
        for k, v in hists[i].items():
            if k in k2j:
                X_tr[row, k2j[k]] = v
    if te_idx is None:
        return X_tr
    X_te = np.zeros((len(te_idx), len(vocab)))
    for row, i in enumerate(te_idx):
        for k, v in hists[i].items():
            if k in k2j:
                X_te[row, k2j[k]] = v
    return X_tr, X_te

embeddings = {
    "NodeSum (Classic)": np.array([emb_node_sum(g) for g in graphs]),
    "NodeSum (Spectral)": np.array([emb_spectral_sum(g, dim=8) for g in graphs]),
    "VirtualNode (Spectral)": np.array([emb_virtual_node(g, dim=8) for g in graphs]),
    "AnonymousWalks (l=4)": np.array([emb_anonymous_walks(g, length=4, n_walks=80) for g in graphs]),
    "WL Histogram (K=2)": [wl_hist(g, n_iter=2) for g in graphs],
}

classifiers = {
    "LogReg": lambda: LogisticRegression(max_iter=2000, random_state=42),
    "SVC (RBF)": lambda: SVC(kernel="rbf", random_state=42),
    "RandomForest": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    "DecisionTree": lambda: DecisionTreeClassifier(random_state=42),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}
best_key, best_pair = (-1.0, -1.0, -1.0), None

for emb_name, data_emb in embeddings.items():
    X_full = vectorize_wl(data_emb, np.arange(len(graphs))) if isinstance(data_emb, list) else data_emb
    X_full_sc = X_full if isinstance(data_emb, list) else StandardScaler().fit_transform(X_full)
    gmm_c = GaussianMixture(n_components=3, random_state=42).fit_predict(X_full_sc)
    ari = adjusted_rand_score(y, gmm_c)
    sil = silhouette_score(X_full_sc, y)
    results[emb_name] = {}
    print(f"\n[{emb_name}] dim={X_full.shape[1]}, GMM ARI={ari:.4f}, Sil={sil:.4f}")
    for clf_name, clf_fn in classifiers.items():
        accs, f1s = [], []
        for tr_idx, va_idx in skf.split(np.zeros(len(y)), y):
            if isinstance(data_emb, list):
                X_tr, X_va = vectorize_wl(data_emb, tr_idx, va_idx)
            else:
                sc = StandardScaler()
                X_tr = sc.fit_transform(data_emb[tr_idx])
                X_va = sc.transform(data_emb[va_idx])
            clf = clf_fn()
            clf.fit(X_tr, y[tr_idx])
            yp = clf.predict(X_va)
            accs.append(accuracy_score(y[va_idx], yp))
            f1s.append(f1_score(y[va_idx], yp, average="macro"))
        m_acc, s_acc, m_f1 = np.mean(accs), np.std(accs), np.mean(f1s)
        results[emb_name][clf_name] = m_acc
        err_red = "inf (0 errors)" if m_acc == 1.0 else f"{(1.0 - baseline) / (1.0 - m_acc):.1f}x"
        print(f"  {clf_name:14s} | CV Acc: {m_acc:.4f} +/- {s_acc:.4f} | Macro-F1: {m_f1:.4f} | ErrRed: {err_red}")
        key = (round(m_acc, 6), round(m_f1, 6), -round(s_acc, 6))
        if key > best_key:
            best_key, best_pair = key, (emb_name, clf_name)

best_emb, best_clf_name = best_pair
print(f"\nBest pair: {best_emb} + {best_clf_name} (CV Acc={best_key[0]:.4f}, Macro-F1={best_key[1]:.4f})")

tr_idx, te_idx = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=42)
best_data = embeddings[best_emb]
if isinstance(best_data, list):
    X_tr, X_te = vectorize_wl(best_data, tr_idx, te_idx)
    X_vis = StandardScaler().fit_transform(vectorize_wl(best_data, np.arange(len(graphs))))
else:
    sc = StandardScaler()
    X_tr = sc.fit_transform(best_data[tr_idx])
    X_te = sc.transform(best_data[te_idx])
    X_vis = StandardScaler().fit_transform(best_data)

best_clf = classifiers[best_clf_name]()
best_clf.fit(X_tr, y[tr_idx])
yp = best_clf.predict(X_te)
test_acc = accuracy_score(y[te_idx], yp)
test_f1 = f1_score(y[te_idx], yp, average="macro")
test_err_red = "inf (0 errors)" if test_acc == 1.0 else f"{(1.0 - baseline) / (1.0 - test_acc):.1f}x"
print(f"Test Acc: {test_acc:.4f}, Macro-F1: {test_f1:.4f}, ErrRed: {test_err_red}")
print(classification_report(y[te_idx], yp, target_names=["Class 1", "Class 2", "Class 3"]))
cm = confusion_matrix(y[te_idx], yp)
print("Confusion matrix:\n", cm)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
emb_names = list(results.keys())
clf_names = list(classifiers.keys())
x_pos = np.arange(len(emb_names))
w = 0.2
for i, cname in enumerate(clf_names):
    axes[0, 0].bar(x_pos + i * w, [results[e][cname] for e in emb_names], width=w, label=cname)
axes[0, 0].axhline(baseline, color="r", linestyle="--", label="Baseline (0.333)")
axes[0, 0].set_xticks(x_pos + w * 1.5)
axes[0, 0].set_xticklabels(emb_names, rotation=18, ha="right", fontsize=8)
axes[0, 0].set_ylabel("5-fold CV Accuracy")
axes[0, 0].set_ylim(0, 1.24)
axes[0, 0].set_title("Embedding & Classifier Comparison")
axes[0, 0].legend(fontsize=8, loc="upper right", ncol=2)

X_virt_vis = PCA(2, random_state=42).fit_transform(StandardScaler().fit_transform(embeddings["VirtualNode (Spectral)"]))
X_best_vis = PCA(2, random_state=42).fit_transform(X_vis)
for ax, ne, title in [(axes[0, 1], X_virt_vis, "PCA 2D: VirtualNode (Spectral)"), (axes[1, 0], X_best_vis, f"PCA 2D: {best_emb}")]:
    for cls_idx, label in enumerate(["Class 1", "Class 2", "Class 3"]):
        mask = y == cls_idx
        ax.scatter(ne[mask, 0], ne[mask, 1], label=label, s=22, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(fontsize=8)

axes[1, 1].imshow(cm, cmap="Blues")
axes[1, 1].set_xticks([0, 1, 2])
axes[1, 1].set_yticks([0, 1, 2])
axes[1, 1].set_xticklabels(["Class 1", "Class 2", "Class 3"])
axes[1, 1].set_yticklabels(["Class 1", "Class 2", "Class 3"])
axes[1, 1].set_xlabel("Predicted")
axes[1, 1].set_ylabel("True")
axes[1, 1].set_title(f"Test Confusion Matrix ({best_emb} + {best_clf_name})")
for i in range(3):
    for j in range(3):
        axes[1, 1].text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")

plt.tight_layout()
out_img = os.path.join(base_dir, "hw2_graph_classification.png")
plt.savefig(out_img, dpi=150)
print(f"Saved plot to {out_img}")
