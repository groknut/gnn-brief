import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

G = nx.karate_club_graph()
edges = list(G.edges())

deg = dict(G.degree())
betw = nx.betweenness_centrality(G)
clust = nx.clustering(G)
tri = nx.triangles(G)
Z = {u: np.array([deg[u], betw[u], clust[u], tri[u]], dtype=float) for u in G.nodes()}

jacc = {(u, v): p for u, v, p in nx.jaccard_coefficient(G, edges)}
aa = {(u, v): p for u, v, p in nx.adamic_adar_index(G, edges)}

A = nx.to_numpy_array(G)
lam_max = np.linalg.eigvalsh(A).max()
beta = 0.5 / lam_max
S = np.linalg.inv(np.eye(len(G)) - beta * A) - np.eye(len(G))

edge_f = []
y_bridge = []
for u, v in edges:
    nu = set(G.neighbors(u)) - {v}
    nv = set(G.neighbors(v)) - {u}
    ov = len(nu & nv) / len(nu | nv) if (nu | nv) else 0.0
    z_uv = Z[u] + Z[v]
    edge_f.append([z_uv[0], z_uv[1], z_uv[2], z_uv[3], jacc[(u, v)], aa[(u, v)], ov, S[u, v]])
    y_bridge.append(1 if G.nodes[u]['club'] == G.nodes[v]['club'] else 0)

edge_f = np.array(edge_f)
y_bridge = np.array(y_bridge)
edge_f_s = StandardScaler().fit_transform(edge_f)

pca = PCA(n_components=2, random_state=42)
X = pca.fit_transform(edge_f_s)

c_gmm2 = GaussianMixture(n_components=2, random_state=42).fit_predict(edge_f_s)

gm_opt_bic, gm_opt_n, c_bic = 1e100, -1, None
for n in range(2, 8):
    clf = GaussianMixture(n_components=n, random_state=42)
    c = clf.fit_predict(edge_f_s)
    bic = clf.bic(edge_f_s)
    if bic < gm_opt_bic:
        gm_opt_bic, gm_opt_n, c_bic = bic, n, c

c_db = DBSCAN(eps=0.7, min_samples=4).fit_predict(X)

print(f"Nodes: {G.number_of_nodes()} | Edges: {len(edges)} | Intra-club: {y_bridge.sum()} | Bridges: {(y_bridge == 0).sum()}")
print(f"Katz: lam_max={lam_max:.4f}, beta={beta:.4f} (< 1/lam_max={1/lam_max:.4f})")
print(f"PCA(2) explained variance: {pca.explained_variance_ratio_.sum():.4f}")
print(f"GMM (k=2) | Silhouette: {silhouette_score(edge_f_s, c_gmm2):.4f} | ARI(bridge): {adjusted_rand_score(y_bridge, c_gmm2):.4f} | NMI(bridge): {normalized_mutual_info_score(y_bridge, c_gmm2):.4f}")
print(f"GMM (BIC k={gm_opt_n}, BIC={gm_opt_bic:.1f}) | Silhouette: {silhouette_score(edge_f_s, c_bic):.4f} | ARI(bridge): {adjusted_rand_score(y_bridge, c_bic):.4f} | NMI(bridge): {normalized_mutual_info_score(y_bridge, c_bic):.4f}")

db_mask = c_db != -1
db_clusters = len(set(c_db[db_mask]))
if db_clusters >= 2:
    db_sil = silhouette_score(X[db_mask], c_db[db_mask])
    print(f"DBSCAN (clusters={db_clusters}, noise={(~db_mask).sum()}) | Silhouette(PCA): {db_sil:.4f} | ARI(bridge): {adjusted_rand_score(y_bridge[db_mask], c_db[db_mask]):.4f} | NMI(bridge): {normalized_mutual_info_score(y_bridge[db_mask], c_db[db_mask]):.4f}")
else:
    print(f"DBSCAN (clusters={db_clusters}, noise={(~db_mask).sum()})")

print("\nGMM (k=2) cluster profiles:")
for k in sorted(np.unique(c_gmm2)):
    m = c_gmm2 == k
    intra = y_bridge[m].sum()
    br = m.sum() - intra
    print(f"  Cluster {k}: size={m.sum():2d} (intra={intra:2d}, bridges={br:2d}) | deg_sum={edge_f[m, 0].mean():.2f} | jacc={edge_f[m, 4].mean():.3f} | overlap={edge_f[m, 6].mean():.3f} | katz={edge_f[m, 7].mean():.4f}")

pos = nx.kamada_kawai_layout(G)
plt.figure(figsize=(13, 10))

plt.subplot(2, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=c_gmm2, cmap=plt.cm.coolwarm, s=35)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title(f"PCA(2) of Edge Features (var={pca.explained_variance_ratio_.sum():.2%})")

plt.subplot(2, 2, 2)
nx.draw(G, pos, with_labels=True, node_color="lightgray", node_size=260, font_size=8, edge_color=c_gmm2, edge_cmap=plt.cm.coolwarm, width=2.2)
plt.title("Edges: GMM (k=2)")

plt.subplot(2, 2, 3)
nx.draw(G, pos, with_labels=True, node_color="lightgray", node_size=260, font_size=8, edge_color=c_bic, edge_cmap=plt.cm.Set1, width=2.2)
plt.title(f"Edges: GMM (BIC k={gm_opt_n})")

plt.subplot(2, 2, 4)
nx.draw(G, pos, with_labels=True, node_color="lightgray", node_size=260, font_size=8, edge_color=c_db, edge_cmap=plt.cm.Set1, width=2.2)
plt.title(f"Edges: DBSCAN on PCA(2) (clusters={db_clusters})")

plt.tight_layout()
out_img = os.path.join(os.path.dirname(__file__), "hw4_karate_edge_clustering.png")
plt.savefig(out_img, dpi=150)
print(f"\nSaved plot to {out_img}")
