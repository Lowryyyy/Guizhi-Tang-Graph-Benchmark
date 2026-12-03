"""Transfer benchmark of the evaluation protocol on Hetionet v1.0 (public drug-disease network).

Downloads Hetionet v1.0 (CC0, https://het.io) if not present, builds a
Compound-Gene-Disease subgraph (Compound-binds-Gene; Disease-associates-Gene;
Compound-treats-Disease labels) and runs the same evaluation protocol used in
the Guizhi Tang case study: leakage-free splits with validation-selected
thresholds, degree and shared-gene baselines, label permutation, edge ablations,
cold-start, bootstrap 95% CIs and degree-weighted negative-sampling sensitivity,
for four models (MLP, homogeneous GCN, R-GCN, HetGNN).
"""
from __future__ import annotations

import bz2
import json
import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score, roc_curve)

from torch_geometric.nn import GATConv, GCNConv, RGCNConv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "hetionet")
RES = os.path.join(ROOT, "results")
PROC = os.path.join(ROOT, "data", "processed")
os.makedirs(RAW, exist_ok=True)
os.makedirs(RES, exist_ok=True)

RAW_FILE = os.path.join(RAW, "hetionet-v1.0.json.bz2")
URL = "https://media.githubusercontent.com/media/hetio/hetionet/main/hetnet/json/hetionet-v1.0.json.bz2"
SEEDS = [42, 7, 2024, 13, 99]
CTRL_SEEDS = [42, 7, 2024]
HIDDEN = 32
EPOCHS = 120
PATIENCE = 25
LR = 1e-3
DEVICE = torch.device("cpu")


def download():
    if os.path.exists(RAW_FILE) and os.path.getsize(RAW_FILE) > 1_000_000:
        return
    print("downloading Hetionet v1.0 ...", flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=900) as r, open(RAW_FILE, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print("downloaded", os.path.getsize(RAW_FILE), flush=True)


def build_graph():
    g = json.loads(bz2.decompress(open(RAW_FILE, "rb").read()))
    binds = [(tuple(e["source_id"]), tuple(e["target_id"])) for e in g["edges"] if e["kind"] == "binds"]
    assoc = [(tuple(e["source_id"]), tuple(e["target_id"])) for e in g["edges"] if e["kind"] == "associates"]
    treats = [(tuple(e["source_id"]), tuple(e["target_id"])) for e in g["edges"] if e["kind"] == "treats"]
    cmp_ids = sorted({s[1] for s, t in binds})
    gene_from_binds = {t[1] for s, t in binds}
    gene_from_assoc = {t[1] for s, t in assoc}
    dis_ids = sorted({s[1] for s, t in assoc} | {t[1] for s, t in treats})
    keep_genes = sorted(gene_from_binds & gene_from_assoc)
    keep_cmp = sorted(cmp_ids)
    keep_dis = sorted(dis_ids)
    cids = {x: i for i, x in enumerate(keep_cmp)}
    gids = {x: i for i, x in enumerate(keep_genes)}
    dids = {x: i for i, x in enumerate(keep_dis)}
    C, G, D = len(keep_cmp), len(keep_genes), len(keep_dis)
    rel_binds = [(cids[s[1]], G + gids[t[1]]) for s, t in binds if s[1] in cids and t[1] in gids]
    rel_assoc = [(C + G + dids[s[1]], G + gids[t[1]]) for s, t in assoc if s[1] in dids and t[1] in gids]
    labels = [(cids[s[1]], dids[t[1]]) for s, t in treats if s[1] in cids and t[1] in dids]
    deg_b = np.zeros(C + G + D)
    deg_a = np.zeros(C + G + D)
    for c, gg in rel_binds:
        deg_b[c] += 1
        deg_b[gg] += 1
    for d, gg in rel_assoc:
        deg_a[d] += 1
        deg_a[gg] += 1
    X = np.zeros((C + G + D, 6), dtype=np.float32)
    X[:C, 0] = 1.0
    X[C:C + G, 1] = 1.0
    X[C + G:, 2] = 1.0
    X[:, 3] = np.log1p(deg_b)
    X[:, 4] = np.log1p(deg_a)
    X[:, 5] = np.log1p(deg_b + deg_a)
    graph = {"compounds": keep_cmp, "genes": keep_genes, "diseases": keep_dis,
             "C": C, "G": G, "D": D,
             "binds_edges": rel_binds, "associates_edges": rel_assoc, "labels": labels,
             "X": X.tolist(),
             "n_binds": len(rel_binds), "n_assoc": len(rel_assoc), "n_labels": len(labels)}
    with open(os.path.join(PROC, "hetionet_graph.json"), "w", encoding="utf-8") as f:
        json.dump(graph, f, ensure_ascii=False)
    print("graph:", C, "compounds,", G, "genes,", D, "diseases,", len(rel_binds),
          "binds,", len(rel_assoc), "assoc,", len(labels), "labels", flush=True)
    return graph


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * d, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, pairs):
        return self.net(torch.cat([x[pairs[0]], x[pairs[1]]], dim=1)).squeeze(-1)


class GCN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c1 = GCNConv(d, HIDDEN)
        self.c2 = GCNConv(HIDDEN, HIDDEN)
        self.pred = nn.Sequential(nn.Linear(2 * HIDDEN, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, ei, pairs):
        h = F.relu(self.c1(x, ei))
        h = F.relu(self.c2(h, ei))
        return self.pred(torch.cat([h[pairs[0]], h[pairs[1]]], dim=1)).squeeze(-1)


class RGCN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.c1 = RGCNConv(d, HIDDEN, num_relations=2)
        self.c2 = RGCNConv(HIDDEN, HIDDEN, num_relations=2)
        self.pred = nn.Sequential(nn.Linear(2 * HIDDEN, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, rels, pairs):
        ei = torch.cat(rels, dim=1)
        et = torch.cat([torch.full((rels[0].size(1),), 0, dtype=torch.long),
                        torch.full((rels[1].size(1),), 1, dtype=torch.long)])
        h = F.relu(self.c1(x, ei, et))
        h = F.relu(self.c2(h, ei, et))
        return self.pred(torch.cat([h[pairs[0]], h[pairs[1]]], dim=1)).squeeze(-1)


class HetGNN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g1 = nn.ModuleList([GATConv(d, HIDDEN), GATConv(d, HIDDEN)])
        self.g2 = nn.ModuleList([GATConv(HIDDEN, HIDDEN), GATConv(HIDDEN, HIDDEN)])
        self.pred = nn.Sequential(nn.Linear(2 * HIDDEN, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, rels, pairs):
        outs = [F.relu(conv(x, rels[i])) for i, conv in enumerate(self.g1)]
        h = torch.stack(outs).mean(0)
        outs2 = [F.relu(conv(h, rels[i])) for i, conv in enumerate(self.g2)]
        h = torch.stack(outs2).mean(0)
        return self.pred(torch.cat([h[pairs[0]], h[pairs[1]]], dim=1)).squeeze(-1)


def build_rels(graph, drop_binds=False, drop_assoc=False, cold=None, held=None):
    eb = graph["binds_edges"]
    ea = graph["associates_edges"]
    C, G, D = graph["C"], graph["G"], graph["D"]
    if cold == "compound" and held:
        eb = [(c, g_) for c, g_ in eb if c not in held]
    if cold == "disease" and held:
        ea = [(d, g_) for d, g_ in ea if (d - (C + G)) not in held]
    if drop_binds:
        eb = []
    if drop_assoc:
        ea = []
    rels = []
    for arr in (eb, ea):
        if arr:
            e = torch.tensor(arr, dtype=torch.long).t().contiguous()
            rels.append(torch.cat([e, e.flip(0)], dim=1))
        else:
            rels.append(torch.empty((2, 0), dtype=torch.long))
    ei_hom = torch.cat([r for r in rels if r.numel()], dim=1) if any(r.numel() for r in rels) \
        else torch.empty((2, 0), dtype=torch.long)
    return rels, ei_hom


def make_model(name, d):
    if name == "MLP":
        return MLP(d)
    if name == "GCN":
        return GCN(d)
    if name == "RGCN":
        return RGCN(d)
    return HetGNN(d)


def forward(model, name, x, rels, ei, pairs):
    if name == "MLP":
        return model(x, pairs)
    if name == "GCN":
        return model(x, ei, pairs)
    return model(x, rels, pairs)


def train_model(name, graph, X, pos_tr, neg_tr, pos_va, neg_va, seed, drop_binds=False,
                drop_assoc=False, cold=None, held=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    C, G, D = graph["C"], graph["G"], graph["D"]
    x = torch.tensor(X, dtype=torch.float32)
    if cold == "compound":
        x[:C] = 0.0
    if cold == "disease":
        x[C + G:] = 0.0
    rels, ei = build_rels(graph, drop_binds, drop_assoc, cold, held)
    rels = [r.to(DEVICE) for r in rels]
    ei = ei.to(DEVICE)
    model = make_model(name, x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_state, wait = -1, None, 0
    for epoch in range(EPOCHS):
        model.train()
        opt.zero_grad()
        out_p = forward(model, name, x, rels, ei, pos_tr)
        out_n = forward(model, name, x, rels, ei, neg_tr)
        loss = F.binary_cross_entropy_with_logits(
            torch.cat([out_p, out_n]), torch.cat([torch.ones_like(out_p), torch.zeros_like(out_n)]))
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vp = forward(model, name, x, rels, ei, pos_va)
            vn = forward(model, name, x, rels, ei, neg_va)
            val_auc = roc_auc_score(torch.cat([torch.ones(len(vp)), torch.zeros(len(vn))]).numpy(),
                                    torch.cat([vp, vn]).numpy())
        if val_auc > best:
            best, wait = val_auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tp = forward(model, name, x, rels, ei, pos_tr)
        tn = forward(model, name, x, rels, ei, neg_tr)
        vp = forward(model, name, x, rels, ei, pos_va)
        vn = forward(model, name, x, rels, ei, neg_va)
    return model, tp, tn, vp, vn, (x, rels, ei)


def evaluate(tp, tn, vp, vn):
    yv = np.concatenate([np.ones(len(vp)), np.zeros(len(vn))])
    sv = np.concatenate([vp.numpy(), vn.numpy()])
    fpr, tpr, thr = roc_curve(yv, sv)
    j = int(np.argmax(tpr - fpr))
    th = thr[j]
    yt = np.concatenate([np.ones(len(tp)), np.zeros(len(tn))])
    st = np.concatenate([tp.numpy(), tn.numpy()])
    pred = (st >= th).astype(int)
    return {"auc": roc_auc_score(yt, st), "auprc": average_precision_score(yt, st),
            "f1": f1_score(yt, pred), "acc": accuracy_score(yt, pred), "scores": st, "y": yt}




def test_metrics(model, name, ctx, pos_te, neg_te, pos_va, neg_va):
    x, rels, ei = ctx
    with torch.no_grad():
        tp = forward(model, name, x, rels, ei, pos_te)
        tn = forward(model, name, x, rels, ei, neg_te)
        vp = forward(model, name, x, rels, ei, pos_va)
        vn = forward(model, name, x, rels, ei, neg_va)
    return evaluate(tp, tn, vp, vn)


def run():
    download()
    graph = build_graph()
    C, G, D = graph["C"], graph["G"], graph["D"]
    X = np.array(graph["X"], dtype=np.float32)
    labels = graph["labels"]
    rng = np.random.default_rng(1234)
    idx = rng.permutation(len(labels))
    n_val = max(1, int(0.15 * len(labels)))
    n_test = max(1, int(0.15 * len(labels)))
    tr = idx[:len(labels) - n_val - n_test]
    va = idx[-n_val - n_test:-n_test]
    te = idx[-n_test:]
    pos_tr = torch.tensor(labels, dtype=torch.long)[tr].t().contiguous()
    pos_va = torch.tensor(labels, dtype=torch.long)[va].t().contiguous()
    pos_te = torch.tensor(labels, dtype=torch.long)[te].t().contiguous()
    label_set = set(labels)
    deg = np.array(graph["X"])[:, 5] + 1.0

    def sample_neg(n, seed, weighted=False):
        r = np.random.default_rng(seed)
        pool, tries = [], 0
        while len(pool) < n and tries < 200:
            tries += 1
            if weighted:
                c = r.choice(C, size=n * 2, p=deg[:C] / deg[:C].sum())
                d = r.choice(D, size=n * 2, p=deg[C + G:] / deg[C + G:].sum())
            else:
                c = r.integers(0, C, n * 2)
                d = r.integers(0, D, n * 2)
            for i in range(len(c)):
                if (int(c[i]), int(d[i])) not in label_set:
                    pool.append((int(c[i]), int(d[i])))
                if len(pool) >= n:
                    break
        return torch.tensor(pool[:n], dtype=torch.long).t().contiguous()

    neg_tr = sample_neg(5 * len(tr), 1)
    neg_va = sample_neg(5 * len(va), 2)
    neg_te = sample_neg(5 * len(te), 3)
    neg_tr_w = sample_neg(5 * len(tr), 1, weighted=True)
    neg_va_w = sample_neg(5 * len(va), 2, weighted=True)

    out = {"graph": {"C": C, "G": G, "D": D, "binds": graph["n_binds"],
                     "assoc": graph["n_assoc"], "labels": graph["n_labels"],
                     "n_train": len(tr), "n_val": len(va), "n_test": len(te)},
           "models": {}, "controls": {}}

    for name in ["MLP", "GCN", "RGCN", "HetGNN"]:
        aucs, auprcs, f1s, accs = [], [], [], []
        for s in SEEDS:
            model, _, _, _, _, ctx = train_model(name, graph, X, pos_tr, neg_tr, pos_va, neg_va, s)
            r = test_metrics(model, name, ctx, pos_te, neg_te, pos_va, neg_va)
            aucs.append(r["auc"]); auprcs.append(r["auprc"]); f1s.append(r["f1"]); accs.append(r["acc"])
        out["models"][name] = {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                               "auprc_mean": float(np.mean(auprcs)), "auprc_std": float(np.std(auprcs)),
                               "f1_mean": float(np.mean(f1s)), "acc_mean": float(np.mean(accs))}
        print(name, out["models"][name], flush=True)

    # baselines
    def feats(pairs):
        return np.stack([deg[pairs[0].numpy()], deg[C + G + pairs[1].numpy()]], axis=1)
    lr = LogisticRegression(max_iter=2000)
    lr.fit(np.concatenate([feats(pos_tr), feats(neg_tr)]),
           np.concatenate([np.ones(pos_tr.shape[1]), np.zeros(neg_tr.shape[1])]))
    s_te = lr.predict_proba(np.concatenate([feats(pos_te), feats(neg_te)]))[:, 1]
    y_te = np.concatenate([np.ones(pos_te.shape[1]), np.zeros(neg_te.shape[1])])
    out["controls"]["degree_logistic_auc"] = float(roc_auc_score(y_te, s_te))
    cgenes, dgenes = {}, {}
    for c, gg in graph["binds_edges"]:
        cgenes.setdefault(c, set()).add(gg)
    for d, gg in graph["associates_edges"]:
        dgenes.setdefault(d, set()).add(gg)

    def shared(pairs):
        return np.array([len(cgenes.get(int(c), set()) & dgenes.get(int(d), set()))
                         for c, d in zip(pairs[0].numpy(), pairs[1].numpy())])
    s_all = np.concatenate([shared(pos_te), shared(neg_te)])
    out["controls"]["shared_gene_rule_auc"] = float(roc_auc_score(y_te, s_all))
    print("baselines:", out["controls"], flush=True)

    # label permutation
    perm_aucs = []
    for s in CTRL_SEEDS:
        r = np.random.default_rng(s + 100)
        lab_perm = torch.tensor([(int(c), int(r.integers(0, D))) for c, _ in labels],
                                dtype=torch.long)[tr].t().contiguous()
        model, _, _, _, _, ctx = train_model("HetGNN", graph, X, lab_perm, neg_tr, pos_va, neg_va, s)
        perm_aucs.append(test_metrics(model, "HetGNN", ctx, pos_te, neg_te, pos_va, neg_va)["auc"])
    out["controls"]["label_permutation_auc"] = float(np.mean(perm_aucs))
    print("permutation:", out["controls"]["label_permutation_auc"], flush=True)

    # edge ablations
    for drop_b, drop_a, key in [(True, False, "ablation_no_binds"), (False, True, "ablation_no_assoc")]:
        aucs = []
        for s in CTRL_SEEDS:
            model, _, _, _, _, ctx = train_model("HetGNN", graph, X, pos_tr, neg_tr, pos_va, neg_va, s,
                                               drop_binds=drop_b, drop_assoc=drop_a)
            aucs.append(test_metrics(model, "HetGNN", ctx, pos_te, neg_te, pos_va, neg_va)["auc"])
        out["controls"][key] = float(np.mean(aucs))
        print(key, out["controls"][key], flush=True)

    # cold-start: held-out 20% of compounds / diseases (edges removed, features zeroed)
    for kind, key in [("compound", "cold_start_compounds"), ("disease", "cold_start_diseases")]:
        aucs, auprcs = [], []
        for s in CTRL_SEEDS:
            r = np.random.default_rng(s + 200)
            n_h = max(1, int(0.2 * (C if kind == "compound" else D)))
            held = set(r.choice(C if kind == "compound" else D, n_h, replace=False))
            tr_mask = [i for i in range(len(labels)) if
                       ((labels[i][0] not in held) if kind == "compound" else (labels[i][1] not in held))]
            te_mask = [i for i in range(len(labels)) if
                       ((labels[i][0] in held) if kind == "compound" else (labels[i][1] in held))]
            p_tr = torch.tensor(labels, dtype=torch.long)[tr_mask].t().contiguous()
            p_te = torch.tensor(labels, dtype=torch.long)[te_mask].t().contiguous()
            p_va = torch.tensor(labels, dtype=torch.long)[tr_mask][:max(1, len(tr_mask) // 2)].t().contiguous()
            n_tr = sample_neg(5 * len(tr_mask), s)
            n_va = sample_neg(5 * len(p_va[0]), s + 1)
            n_te = sample_neg(5 * len(te_mask), s + 2)
            model, _, _, _, _, ctx = train_model("HetGNN", graph, X, p_tr, n_tr, p_va, n_va, s,
                                                 cold=kind, held=held)
            x, rels, ei = ctx
            with torch.no_grad():
                hp = forward(model, "HetGNN", x, rels, ei, p_te)
                hn = forward(model, "HetGNN", x, rels, ei, n_te)
            yh = np.concatenate([np.ones(len(hp)), np.zeros(len(hn))])
            sh = np.concatenate([hp.numpy(), hn.numpy()])
            aucs.append(roc_auc_score(yh, sh))
            auprcs.append(average_precision_score(yh, sh))
        out["controls"][key] = {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
                                "auprc_mean": float(np.mean(auprcs))}
        print(key, out["controls"][key], flush=True)

    # degree-weighted negative-sampling sensitivity
    aucs = []
    for s in CTRL_SEEDS:
        model, _, _, _, _, ctx = train_model("HetGNN", graph, X, pos_tr, neg_tr_w, pos_va, neg_va_w, s)
        aucs.append(test_metrics(model, "HetGNN", ctx, pos_te, neg_te, pos_va, neg_va_w)["auc"])
    out["controls"]["degree_weighted_negatives_auc"] = float(np.mean(aucs))
    print("weighted negatives:", out["controls"]["degree_weighted_negatives_auc"], flush=True)

    # bootstrap 95% CI for HetGNN test AUC (seed 42, test predictions)
    torch.manual_seed(42)
    np.random.seed(42)
    x = torch.tensor(X, dtype=torch.float32)
    rels, ei = build_rels(graph)
    rels = [r.to(DEVICE) for r in rels]
    ei = ei.to(DEVICE)
    model = make_model("HetGNN", x.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, wait = -1, 0
    for epoch in range(EPOCHS):
        model.train(); opt.zero_grad()
        op = forward(model, "HetGNN", x, rels, ei, pos_tr)
        on = forward(model, "HetGNN", x, rels, ei, neg_tr)
        loss = F.binary_cross_entropy_with_logits(torch.cat([op, on]),
                                                  torch.cat([torch.ones_like(op), torch.zeros_like(on)]))
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp = forward(model, "HetGNN", x, rels, ei, pos_va)
            vn = forward(model, "HetGNN", x, rels, ei, neg_va)
            vauc = roc_auc_score(torch.cat([torch.ones(len(vp)), torch.zeros(len(vn))]).numpy(),
                                 torch.cat([vp, vn]).numpy())
        if vauc > best:
            best, wait = vauc, 0
            st = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(st)
    model.eval()
    with torch.no_grad():
        tp = forward(model, "HetGNN", x, rels, ei, pos_te)
        tn = forward(model, "HetGNN", x, rels, ei, neg_te)
    yt = np.concatenate([np.ones(len(tp)), np.zeros(len(tn))])
    st_scores = np.concatenate([tp.numpy(), tn.numpy()])
    aucs = []
    r = np.random.default_rng(42)
    for _ in range(2000):
        ii = r.integers(0, len(yt), len(yt))
        if yt[ii].sum() == 0 or yt[ii].sum() == len(ii):
            continue
        aucs.append(roc_auc_score(yt[ii], st_scores[ii]))
    out["controls"]["hetgnn_test_auc_seed42"] = float(roc_auc_score(yt, st_scores))
    out["controls"]["bootstrap_auc_ci95"] = [round(float(np.percentile(aucs, 2.5)), 3),
                                             round(float(np.percentile(aucs, 97.5)), 3)]
    print("bootstrap:", out["controls"]["bootstrap_auc_ci95"], flush=True)

    with open(os.path.join(RES, "hetionet_benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("saved hetionet_benchmark.json", flush=True)


if __name__ == "__main__":
    run()
