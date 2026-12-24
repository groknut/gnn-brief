import os
import random
from itertools import combinations
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.utils import subgraph
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def get_subgraph(data, node_idx):
    node_idx = torch.tensor(node_idx, dtype=torch.long) if not isinstance(node_idx, torch.Tensor) else node_idx
    edge_index, _ = subgraph(node_idx, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    x = data.x[node_idx] if data.x is not None else None
    return Data(x=x, edge_index=edge_index)


def make_er_graphs(n_graphs, min_nodes=5, max_nodes=10, node_dim=4, edge_prob=0.4):
    graphs = []
    for _ in range(n_graphs):
        num_nodes = random.randint(min_nodes, max_nodes)
        x = torch.randn(num_nodes, node_dim)
        edges = []
        for u, v in combinations(range(num_nodes), 2):
            if random.random() < edge_prob:
                edges.append([u, v])
                edges.append([v, u])
        edge_index = torch.tensor(edges, dtype=torch.long).t() if edges else torch.empty(2, 0, dtype=torch.long)
        graphs.append(Data(x=x, edge_index=edge_index))
    return graphs


def generate_pairs(graphs, num_pairs=1000):
    pairs, labels = [], []
    half = num_pairs // 2
    for _ in range(half):
        g = random.choice(graphs)
        k = random.randint(3, min(5, g.num_nodes - 1))
        nodes = random.sample(range(g.num_nodes), k)
        g_sub = get_subgraph(g, nodes)
        pairs.append((g_sub, g))
        labels.append(1)

        g_a, g_b = random.sample(graphs, 2)
        pairs.append((g_a, g_b))
        labels.append(0)
    return pairs, torch.tensor(labels, dtype=torch.long)


class GINOrderEmbedding(nn.Module):
    def __init__(self, node_dim, dim_h, embed_dim):
        super().__init__()
        self.conv1 = GINConv(nn.Sequential(
            nn.Linear(node_dim, dim_h), nn.BatchNorm1d(dim_h), nn.ReLU(),
            nn.Linear(dim_h, dim_h), nn.ReLU()
        ))
        self.conv2 = GINConv(nn.Sequential(
            nn.Linear(dim_h, dim_h), nn.BatchNorm1d(dim_h), nn.ReLU(),
            nn.Linear(dim_h, dim_h), nn.ReLU()
        ))
        self.conv3 = GINConv(nn.Sequential(
            nn.Linear(dim_h, dim_h), nn.BatchNorm1d(dim_h), nn.ReLU(),
            nn.Linear(dim_h, dim_h), nn.ReLU()
        ))
        self.projection = nn.Sequential(
            nn.Linear(dim_h * 3, dim_h),
            nn.ReLU(),
            nn.Linear(dim_h, embed_dim),
            nn.ReLU()
        )

    def forward(self, x, edge_index, batch):
        h1 = self.conv1(x, edge_index)
        h2 = self.conv2(h1, edge_index)
        h3 = self.conv3(h2, edge_index)
        h1 = global_add_pool(h1, batch)
        h2 = global_add_pool(h2, batch)
        h3 = global_add_pool(h3, batch)
        h = torch.cat((h1, h2, h3), dim=1)
        return self.projection(h)


def order_loss(sub_embed, super_embed):
    diff = F.relu(sub_embed - super_embed)
    return torch.sum(diff ** 2, dim=1)


def contrastive_loss(sub_embed, super_embed, labels, margin=1.1):
    pos_mask = labels == 1
    neg_mask = labels == 0
    loss = sub_embed.sum() * 0.0
    if pos_mask.any():
        loss = loss + order_loss(sub_embed[pos_mask], super_embed[pos_mask]).mean()
    if neg_mask.any():
        neg_ord = order_loss(sub_embed[neg_mask], super_embed[neg_mask])
        loss = loss + (F.relu(margin - neg_ord) ** 2).mean()
    return loss


train_graphs = make_er_graphs(120, min_nodes=6, max_nodes=12, node_dim=4, edge_prob=0.4)
test_graphs = make_er_graphs(40, min_nodes=6, max_nodes=12, node_dim=4, edge_prob=0.4)

train_pairs, train_labels = generate_pairs(train_graphs, num_pairs=1000)
test_pairs, test_labels = generate_pairs(test_graphs, num_pairs=400)

margin = 1.1
model = GINOrderEmbedding(node_dim=4, dim_h=32, embed_dim=8).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
print(model)

epochs = 150
batch_size = 32
loss_hist = []

for epoch in range(epochs + 1):
    model.train()
    idx = list(range(len(train_pairs)))
    random.shuffle(idx)
    total_loss, n_batches = 0.0, 0
    for i in range(0, len(idx), batch_size):
        b_idx = idx[i:i + batch_size]
        sub_batch = Batch.from_data_list([train_pairs[j][0] for j in b_idx]).to(device)
        super_batch = Batch.from_data_list([train_pairs[j][1] for j in b_idx]).to(device)
        b_labels = train_labels[b_idx].to(device)

        sub_embed = model(sub_batch.x, sub_batch.edge_index, sub_batch.batch)
        super_embed = model(super_batch.x, super_batch.edge_index, super_batch.batch)
        loss = contrastive_loss(sub_embed, super_embed, b_labels, margin=margin)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1

    avg_loss = total_loss / n_batches
    loss_hist.append(avg_loss)
    if epoch % 20 == 0:
        print(f"Epoch {epoch:>3} | Loss: {avg_loss:.4f}")

model.eval()
with torch.no_grad():
    sub_test = Batch.from_data_list([p[0] for p in test_pairs]).to(device)
    super_test = Batch.from_data_list([p[1] for p in test_pairs]).to(device)
    z_sub = model(sub_test.x, sub_test.edge_index, sub_test.batch)
    z_super = model(super_test.x, super_test.edge_index, super_test.batch)
    scores = order_loss(z_sub, z_super).cpu().numpy()
    min_z = min(z_sub.min().item(), z_super.min().item())

y_true = test_labels.numpy()
thr = margin / 2.0
y_pred = (scores < thr).astype(int)
auc = roc_auc_score(y_true, -scores)
acc = accuracy_score(y_true, y_pred)
baseline = 0.5
err_red = (1.0 - baseline) / (1.0 - acc) if acc < 1.0 else float('inf')

print(f"\nMin embedding value: {min_z:.6f}")
print(f"Mean order_loss | Pos: {scores[y_true == 1].mean():.4f} | Neg: {scores[y_true == 0].mean():.4f}")
print(f"Baseline: {baseline:.4f} | Test Acc: {acc:.4f} | ROC-AUC: {auc:.4f} | Error reduction: {err_red:.2f}x")
print(classification_report(y_true, y_pred, digits=4))

chain_candidates = [g for g in test_graphs if g.num_nodes >= 7]
g0 = chain_candidates[0]
n1 = random.sample(range(g0.num_nodes), 5)
g1 = get_subgraph(g0, n1)
n2 = random.sample(range(g1.num_nodes), 3)
g2 = get_subgraph(g1, n2)
with torch.no_grad():
    b_chain = Batch.from_data_list([g2, g1, g0]).to(device)
    z_chain = model(b_chain.x, b_chain.edge_index, b_chain.batch)
    e21 = order_loss(z_chain[0:1], z_chain[1:2]).item()
    e10 = order_loss(z_chain[1:2], z_chain[2:3]).item()
    e20 = order_loss(z_chain[0:1], z_chain[2:3]).item()
print(f"Transitivity check (G2 <= G1 <= G0): E(G2,G1)={e21:.4f}, E(G1,G0)={e10:.4f}, E(G2,G0)={e20:.4f}")

g_vis, g_other = random.sample([g for g in test_graphs if g.num_nodes >= 6], 2)
g_sub_vis = get_subgraph(g_vis, random.sample(range(g_vis.num_nodes), 4))
with torch.no_grad():
    b_vis = Batch.from_data_list([g_vis, g_sub_vis, g_other]).to(device)
    z_vis = model(b_vis.x, b_vis.edge_index, b_vis.batch)
    e_sub = order_loss(z_vis[1:2], z_vis[0:1]).item()
    e_neg = order_loss(z_vis[2:3], z_vis[0:1]).item()
print(f"Triplet check | True subgraph E={e_sub:.4f} | Not subgraph E={e_neg:.4f}")


def to_nx_full(data):
    gr = nx.Graph()
    gr.add_nodes_from(range(data.num_nodes))
    gr.add_edges_from(data.edge_index.t().numpy())
    return gr


fig = plt.figure(figsize=(14, 8))

ax1 = fig.add_subplot(2, 6, (1, 3))
ax1.plot(loss_hist)
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Contrastive Loss')
ax1.set_title('GIN Order Embedding Training')

ax2 = fig.add_subplot(2, 6, (4, 6))
ax2.hist(scores[y_true == 1], bins=25, alpha=0.65, label='Subgraph (pos)')
ax2.hist(scores[y_true == 0], bins=25, alpha=0.65, label='Not subgraph (neg)')
ax2.axvline(thr, color='black', linestyle='--', label=f'thr={thr:.2f}')
ax2.set_xlabel('order_loss')
ax2.set_ylabel('Count')
ax2.set_title(f'Test order_loss (AUC={auc:.3f}, Acc={acc:.3f})')
ax2.legend()

ax3 = fig.add_subplot(2, 6, (7, 8))
nx.draw(to_nx_full(g_vis), with_labels=True, node_color='lightblue', node_size=260, font_size=8, ax=ax3)
ax3.set_title(f'Graph G (n={g_vis.num_nodes})')

ax4 = fig.add_subplot(2, 6, (9, 10))
nx.draw(to_nx_full(g_sub_vis), with_labels=True, node_color='lightgreen', node_size=260, font_size=8, ax=ax4)
ax4.set_title(f'True subgraph (E={e_sub:.4f})')

ax5 = fig.add_subplot(2, 6, (11, 12))
nx.draw(to_nx_full(g_other), with_labels=True, node_color='salmon', node_size=260, font_size=8, ax=ax5)
ax5.set_title(f'Not subgraph (E={e_neg:.4f})')

plt.tight_layout()
out_img = os.path.join(os.path.dirname(__file__), "hw5_gin_order_embedding.png")
plt.savefig(out_img, dpi=150)
print(f"Saved plot to {out_img}")
