"""Model and strategy checks on synthetic graphs (shape, gradients, freezing, teacher isolation)."""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    import torch
    from torch_geometric.loader import DataLoader
    from epigraph.models.gnn import GlobalGAT, StudentGCN, n_params
    from epigraph.models.strategies import (prepare_s1, prepare_s2, prepare_s3, prepare_s4, kd_loss,
                                            node_salience, top_k_nodes)
    from epigraph.models.data import to_graphs
except ImportError:  # pragma: no cover
    torch = None


def synthetic(n=32, k=23, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k, 12)).astype(np.float32)
    A = rng.random((n, k, k)) < 0.1
    A = np.triu(A, 1); A = A | A.transpose(0, 2, 1)
    y = rng.integers(0, 2, n)
    return to_graphs(X, A, y)


@unittest.skipIf(torch is None, "torch / torch_geometric not installed")
class TestModels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.g = GlobalGAT()
        self.batch = next(iter(DataLoader(synthetic(), batch_size=32)))

    def test_shapes_and_backward(self):
        out = self.g(self.batch.x, self.batch.edge_index, self.batch.batch)
        self.assertEqual(tuple(out.shape), (32, 2))
        torch.nn.functional.cross_entropy(out, self.batch.y).backward()
        self.assertTrue(all(p.grad is not None for p in self.g.parameters()))
        s = StudentGCN()(self.batch.x, self.batch.edge_index, self.batch.batch)
        self.assertEqual(tuple(s.shape), (32, 2))
        self.assertLess(n_params(StudentGCN()), n_params(self.g))

    def test_layer_dims(self):
        self.assertEqual(self.g.conv1.heads, 4); self.assertEqual(self.g.conv1.out_channels, 64)
        self.assertEqual(self.g.conv2.in_channels, 256); self.assertEqual(self.g.conv2.heads, 1)

    def _step(self, m):
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-3)
        m.train(); opt.zero_grad()
        torch.nn.functional.cross_entropy(m(self.batch.x, self.batch.edge_index, self.batch.batch), self.batch.y).backward()
        opt.step()

    def _snapshot(self, m):
        return {k: v.detach().clone() for k, v in m.state_dict().items()}

    def test_s1_trains_head_only_and_teacher_unchanged(self):
        t0 = self._snapshot(self.g)
        m = prepare_s1(self.g); before = self._snapshot(m)
        self._step(m); after = self._snapshot(m)
        for k in before:
            changed = not torch.equal(before[k], after[k])
            self.assertEqual(changed, k.startswith("head."), k)
        for k, v in self.g.state_dict().items():
            self.assertTrue(torch.equal(v, t0[k]))

    def test_s3_s4_train_all_and_teacher_unchanged(self):
        t0 = self._snapshot(self.g)
        for prep in (prepare_s3, prepare_s4):
            m = prep(self.g); before = self._snapshot(m)
            self._step(m); after = self._snapshot(m)
            self.assertTrue(any(not torch.equal(before[k], after[k]) for k in before if k.startswith("conv")))
            self.assertTrue(any(not torch.equal(before[k], after[k]) for k in before if k.startswith("head")))
        for k, v in self.g.state_dict().items():
            self.assertTrue(torch.equal(v, t0[k]))

    def test_s2_teacher_frozen(self):
        t0 = self._snapshot(self.g)
        teacher, student = prepare_s2(self.g)
        self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
        opt = torch.optim.Adam(student.parameters(), lr=1e-3)
        with torch.no_grad():
            tl = teacher(self.batch.x, self.batch.edge_index, self.batch.batch)
        loss = kd_loss(student(self.batch.x, self.batch.edge_index, self.batch.batch), tl, self.batch.y)
        loss.backward(); opt.step()
        self.assertTrue(torch.isfinite(loss))
        for k, v in self.g.state_dict().items():
            self.assertTrue(torch.equal(v, t0[k]))

    def test_salience_and_subgraph(self):
        sal = node_salience(self.g, DataLoader(synthetic(), batch_size=8))
        self.assertEqual(sal.shape[0], 23)
        top = top_k_nodes(sal, 5)
        self.assertEqual(len(set(top.tolist())), 5)
        sub = to_graphs(np.zeros((1, 23, 12), np.float32), np.ones((1, 23, 23), bool) & ~np.eye(23, dtype=bool),
                        np.array([1]), nodes=top.numpy())
        self.assertEqual(sub[0].x.shape, (5, 12)); self.assertEqual(sub[0].edge_index.shape[1], 20)
        out = prepare_s3(self.g)(sub[0].x, sub[0].edge_index, torch.zeros(5, dtype=torch.long))
        self.assertEqual(tuple(out.shape), (1, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
