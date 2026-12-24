import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.datasets import make_blobs
from sklearn.neighbors import kneighbors_graph
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score

np.random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

X, y = make_blobs(n_samples=1000, n_features=2, centers=3, random_state=0)

k = 8
A = kneighbors_graph(X, n_neighbors=k, mode='connectivity', include_self=False)
A = A.maximum(A.T)
coo = A.tocoo()
edge_index = torch.tensor(np.vstack((coo.row, coo.col)), dtype=torch.long)

idx = np.arange(len(y))
idx_tr, idx_tmp = train_test_split(idx, test_size=0.4, random_state=42, stratify=y)
idx_val, idx_te = train_test_split(idx_tmp, test_size=0.5, random_state=42, stratify=y[idx_tmp])

train_mask = torch.zeros(len(y), dtype=torch.bool)
val_mask = torch.zeros(len(y), dtype=torch.bool)
test_mask = torch.zeros(len(y), dtype=torch.bool)
train_mask[idx_tr] = True
val_mask[idx_val] = True
test_mask[idx_te] = True

data = Data(
    x=torch.tensor(X, dtype=torch.float),
    edge_index=edge_index,
    y=torch.tensor(y, dtype=torch.long),
    train_mask=train_mask,
    val_mask=val_mask,
    test_mask=test_mask,
)

g = torch_geometric.utils.to_networkx(data, to_undirected=True)
num_nodes = g.number_of_nodes()
num_edges = g.number_of_edges()
avg_degree = sum(dict(g.degree()).values()) / num_nodes
connected = nx.is_connected(g)
print(f"Nodes: {num_nodes} | Edges: {num_edges} | Avg Degree: {avg_degree:.2f} | Density: {nx.density(g):.4f}")
if connected:
    print(f"Connected: {connected} | Diameter: {nx.diameter(g)} | Radius: {nx.radius(g)} | Clustering: {nx.average_clustering(g):.4f}")
else:
    print(f"Connected: {connected} | Components: {nx.number_connected_components(g)} | Clustering: {nx.average_clustering(g):.4f}")
print("Class support:", np.bincount(y).tolist())

def accuracy(pred_y, y):
    return ((pred_y == y).sum() / len(y)).item()

class GCN(torch.nn.Module):
    def __init__(self, dim_in, dim_h, dim_out):
        super().__init__()
        self.gcn1 = GCNConv(dim_in, dim_h)
        self.gcn2 = GCNConv(dim_h, dim_out)

    def forward(self, x, edge_index):
        h = self.gcn1(x, edge_index)
        h = torch.relu(h)
        h = self.gcn2(h, edge_index)
        return F.log_softmax(h, dim=1)

    def fit(self, data, epochs):
        criterion = torch.nn.NLLLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=0.01, weight_decay=5e-4)
        old_val_loss = 1e100
        old_best_epoch = -1
        patience = 50
        self.val_arr = []
        for epoch in range(epochs + 1):
            self.train()
            optimizer.zero_grad()
            out = self(data.x, data.edge_index)
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            acc = accuracy(out[data.train_mask].argmax(dim=1), data.y[data.train_mask])
            loss.backward()
            optimizer.step()

            self.eval()
            with torch.no_grad():
                val_out = self(data.x, data.edge_index)
                val_loss = criterion(val_out[data.val_mask], data.y[data.val_mask])
                val_acc = accuracy(val_out[data.val_mask].argmax(dim=1), data.y[data.val_mask])
            self.val_arr.append([epoch, loss.item(), acc, val_loss.item(), val_acc])
            if val_loss < old_val_loss:
                old_val_loss = val_loss
                old_best_epoch = epoch
            if epoch % 20 == 0:
                print(f"Epoch {epoch:>3} | Train Loss: {loss:.3f} | Train Acc: {acc*100:>5.2f}% | Val Loss: {val_loss:.3f} | Val Acc: {val_acc*100:>5.2f}%")
            if epoch > old_best_epoch + patience:
                break

    @torch.no_grad()
    def test(self, data):
        self.eval()
        out = self(data.x, data.edge_index)
        acc = accuracy(out.argmax(dim=1)[data.test_mask], data.y[data.test_mask])
        return acc

data = data.to(device)
num_classes = len(np.unique(y))
gcn = GCN(data.num_features, 16, num_classes).to(device)
print(gcn)
gcn.fit(data, epochs=200)

test_acc = gcn.test(data)
gcn.eval()
with torch.no_grad():
    yp = gcn(data.x, data.edge_index).argmax(dim=1).cpu().numpy()

y_te = data.y[data.test_mask].cpu().numpy()
yp_te = yp[data.test_mask.cpu().numpy()]
f1_macro = f1_score(y_te, yp_te, average='macro')
baseline = 1.0 / num_classes
err_red = (1.0 - baseline) / (1.0 - test_acc) if test_acc < 1.0 else float('inf')

print(f"\nBaseline accuracy: {baseline:.4f}")
print(f"Test Accuracy: {test_acc:.4f} | Test F1 (macro): {f1_macro:.4f} | Error reduction: {err_red:.2f}x")
print(classification_report(y_te, yp_te, digits=4))
print("Confusion matrix:\n", confusion_matrix(y_te, yp_te))

val_arr = np.array(gcn.val_arr)
plt.figure(figsize=(15, 4.8))

plt.subplot(1, 3, 1)
plt.plot(val_arr[:, 0], val_arr[:, 2], label='acc@train')
plt.plot(val_arr[:, 0], val_arr[:, 4], label='acc@val')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('GCN Training')
plt.legend()

plt.subplot(1, 3, 2)
nx.draw(g, pos=X, node_color=y, node_size=12, width=0.2)
plt.title('True classes (make_blobs)')

plt.subplot(1, 3, 3)
nx.draw(g, pos=X, node_color=yp, node_size=12, width=0.2)
plt.title(f'GCN predictions (Test Acc={test_acc:.3f})')

plt.tight_layout()
out_img = os.path.join(os.path.dirname(__file__), "hw3_blobs_gcn.png")
plt.savefig(out_img, dpi=150)
print(f"Saved plot to {out_img}")
