import random
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch_geometric
from torch_geometric.datasets import Planetoid
from sklearn.manifold import TSNE
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, rand_score

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

dataset = Planetoid(root=".", name="Cora")
data = dataset[0]
g = torch_geometric.utils.to_networkx(data, to_undirected=True)
num_nodes = g.number_of_nodes()
y = data.y.cpu().numpy()

def generate_random_walks(G, num_walks=10, walk_length=20):
    walks = []
    nodes = list(G.nodes())
    nbrs = {u: list(G.neighbors(u)) for u in nodes}
    for _ in range(num_walks):
        random.shuffle(nodes)
        for node in nodes:
            walk = [node]
            for _ in range(walk_length - 1):
                curr = walk[-1]
                if nbrs[curr]:
                    walk.append(random.choice(nbrs[curr]))
                else:
                    walk.append(curr)
            walks.append(walk)
    return walks

def generate_pos_pairs(walks, window_size=3):
    pairs = []
    for walk in walks:
        for i, center in enumerate(walk):
            start = max(0, i - window_size)
            end = min(len(walk), i + window_size + 1)
            for j in range(start, end):
                if i != j:
                    pairs.append((center, walk[j]))
    return np.array(pairs, dtype=np.int64)

class GraphEmbedder(nn.Module):
    def __init__(self, num_nodes, embedding_dim):
        super().__init__()
        self.embeddings = nn.Embedding(num_nodes, embedding_dim)

    def forward(self, node_ids):
        return self.embeddings(node_ids)

def contrastive_loss(pos_scores, neg_scores):
    return -F.logsigmoid(pos_scores).mean() - F.logsigmoid(-neg_scores).mean()

walks = generate_random_walks(g, num_walks=10, walk_length=20)
pairs = generate_pos_pairs(walks, window_size=3)
centers = torch.tensor(pairs[:, 0], dtype=torch.long, device=device)
contexts = torch.tensor(pairs[:, 1], dtype=torch.long, device=device)

embedding_dim, lr = 16, 1e-2
model = GraphEmbedder(num_nodes, embedding_dim).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)

model.train()
num_epochs, batch_size, num_neg = 20, 4096, 5
for epoch in range(num_epochs):
    perm = torch.randperm(len(centers), device=device)
    total_loss, steps = 0.0, 0
    for i in range(0, len(centers), batch_size):
        idx = perm[i:i+batch_size]
        bc, bctx = centers[idx], contexts[idx]
        neg = torch.randint(0, num_nodes, (len(bc), num_neg), device=device)
        optimizer.zero_grad()
        c_emb = model(bc)
        pos_scores = torch.sum(c_emb * model(bctx), dim=1)
        neg_scores = torch.sum(c_emb.unsqueeze(1) * model(neg), dim=-1)
        loss = contrastive_loss(pos_scores, neg_scores)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        steps += 1
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss / steps:.4f}")

model.eval()
with torch.no_grad():
    embeddings = model.embeddings.weight.cpu().data.numpy()

embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
tr = TSNE(n_components=2, random_state=42)
ne = tr.fit_transform(embeddings)

gm_opt_bic, gm_opt_c, gm_opt_n = 1e100, None, -1
for n in range(2, 20):
    clf = GaussianMixture(n_components=n, random_state=42)
    c = clf.fit_predict(ne)
    bic = clf.bic(ne)
    if bic < gm_opt_bic:
        gm_opt_bic, gm_opt_c, gm_opt_n = bic, c, n

c7 = GaussianMixture(n_components=dataset.num_classes, random_state=42).fit_predict(ne)
c7_emb = GaussianMixture(n_components=dataset.num_classes, random_state=42).fit_predict(embeddings)

print("Class support:", np.bincount(y).tolist())
print(f"Optimal clusters (BIC): {gm_opt_n}, BIC: {gm_opt_bic:.1f}")
for name, c in [(f"k={gm_opt_n}", gm_opt_c), (f"k={dataset.num_classes}, TSNE", c7), (f"k={dataset.num_classes}, Emb", c7_emb)]:
    ari = adjusted_rand_score(y, c)
    nmi = normalized_mutual_info_score(y, c)
    ri = rand_score(y, c)
    print(f"GMM ({name}) | ARI: {ari:.4f} | NMI: {nmi:.4f} | Rand: {ri:.4f}")

plt.figure(figsize=(12, 10))
plt.subplot(2, 2, 1)
plt.scatter(ne[:, 0], ne[:, 1], c=gm_opt_c, s=3)
plt.title(f"TSNE + GMM (BIC k={gm_opt_n})")
plt.subplot(2, 2, 2)
plt.scatter(ne[:, 0], ne[:, 1], c=y, s=3)
plt.title("TSNE + Cora y")
plt.subplot(2, 2, 3)
nx.draw(g, pos=ne, node_color=c7, node_size=3, width=0.1)
plt.title(f"Cora graph (GMM k={dataset.num_classes})")
plt.subplot(2, 2, 4)
nx.draw(g, pos=ne, node_color=y, node_size=3, width=0.1)
plt.title("Cora graph (True classes)")
plt.tight_layout()
plt.savefig("hw1_cora_clustering.png", dpi=150)
