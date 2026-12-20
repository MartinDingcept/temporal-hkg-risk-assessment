#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import os
import random
from typing import Dict, List, Sequence, Tuple

import torch

from project_paths import RESULTS_DIR, SYNTHETIC_DIR, WORK_DIR

from models.waybill_encoder import (
    FactLabel,
    WaybillEncoder,
    build_facts_and_features,
    compute_fact_loss,
    eval_fact_metrics,
    load_outlet_risk,
    load_people_labels_from_nodes,
)


def _split_fact_indices(n: int, seed: int, val_ratio: float) -> Tuple[List[int], List[int]]:
    idxs = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    n_val = int(n * val_ratio)
    val = idxs[:n_val]
    train = idxs[n_val:]
    return train, val


def _subset(seq: Sequence, idxs: List[int]):
    return [seq[i] for i in idxs]


def _write_person_scores_from_facts(
    out_path: str,
    idx_to_pid: Dict[int, str],
    facts,
    adjacency,
    fact_order_logits: torch.Tensor,
    fact_type_logits: torch.Tensor,
):
    # per-fact probabilities
    p_order = torch.softmax(fact_order_logits, dim=-1)[:, 1].cpu()  # P(risk)
    p_type = torch.softmax(fact_type_logits, dim=-1).cpu()  # P(type)

    # accumulate per person using max over incident facts
    num_people = len(idx_to_pid)
    drug = torch.zeros(num_people, dtype=torch.float32)
    explosive = torch.zeros(num_people, dtype=torch.float32)
    terror = torch.zeros(num_people, dtype=torch.float32)

    for pidx, inc in adjacency.items():
        if not inc:
            continue
        best_d = 0.0
        best_e = 0.0
        best_t = 0.0
        for fact_idx, _role in inc:
            po = float(p_order[fact_idx].item())
            pt = p_type[fact_idx]
            best_d = max(best_d, po * float(pt[1].item()))
            best_e = max(best_e, po * float(pt[2].item()))
            best_t = max(best_t, po * float(pt[3].item()))
        drug[pidx] = best_d
        explosive[pidx] = best_e
        terror[pidx] = best_t

    overall = torch.maximum(drug, torch.maximum(explosive, terror))

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "person_id",
                "drug_score",
                "explosive_score",
                "terror_score",
                "overall_score",
            ],
        )
        w.writeheader()
        for idx, pid in idx_to_pid.items():
            w.writerow(
                {
                    "person_id": pid,
                    "drug_score": f"{float(drug[idx].item()):.6f}",
                    "explosive_score": f"{float(explosive[idx].item()):.6f}",
                    "terror_score": f"{float(terror[idx].item()):.6f}",
                    "overall_score": f"{float(overall[idx].item()):.6f}",
                }
            )


def _write_topk_md(scores_csv: str, out_path: str, topk: int):
    rows: List[Dict[str, str]] = []
    with open(scores_csv, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)

    def key(row: Dict[str, str]) -> float:
        try:
            return float(row.get("overall_score", "0") or 0)
        except Exception:
            return 0.0

    rows.sort(key=key, reverse=True)
    rows = rows[:topk]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# 基础图模型 弱监督 (运单风险标签) TopK 人员风险\n\n")
        f.write("人员分数由其关联运单的预测风险聚合得到：对每个人取 incident facts 上的 max。\n\n")
        f.write("| rank | person_id | overall | drug | explosive | terror |\n")
        f.write("|---:|---:|---:|---:|---:|---:|\n")
        for i, row in enumerate(rows, start=1):
            f.write(
                f"| {i} | {row['person_id']} | {row['overall_score']} | {row['drug_score']} | {row['explosive_score']} | {row['terror_score']} |\n"
            )


def main():
    ap = argparse.ArgumentParser(description="Weak-supervised training using waybill (fact) risk labels; outputs to demo_v2.")
    ap.add_argument("--src-demo", default=str(WORK_DIR / "demo_v1"))
    ap.add_argument("--dst-demo", default=str(RESULTS_DIR / "demo_v2"))
    ap.add_argument("--outlet-risk", default=str(SYNTHETIC_DIR / "outlets.csv"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--pos-weight", type=float, default=4.0)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    os.makedirs(args.dst_demo, exist_ok=True)

    nodes_csv = os.path.join(args.src_demo, "demo_nodes.csv")
    facts_jsonl = os.path.join(args.src_demo, "waybill_facts.jsonl")

    pid_to_idx, _labels_by_idx = load_people_labels_from_nodes(nodes_csv)
    idx_to_pid = {idx: pid for pid, idx in pid_to_idx.items()}

    outlet_risk = None
    if args.outlet_risk and os.path.exists(args.outlet_risk):
        outlet_risk = load_outlet_risk(args.outlet_risk)

    facts, vocab, adjacency, struct_feats, fact_labels = build_facts_and_features(
        facts_jsonl=facts_jsonl,
        pid_to_idx=pid_to_idx,
        outlet_risk=outlet_risk,
        hide_order_labels=True,
        seed=args.seed,
    )

    device = torch.device("cpu")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")

    numeric_dim = len(facts[0].numeric_feats) if facts else 5

    model = WaybillEncoder(
        num_people=len(pid_to_idx),
        qualifier_vocab_size=len(vocab),
        struct_feat_dim=struct_feats.shape[1],
        numeric_feat_dim=numeric_dim,
        d_model=args.d_model,
        num_layers=args.layers,
        dropout=0.1,
    ).to(device)

    train_idx, val_idx = _split_fact_indices(len(facts), seed=args.seed, val_ratio=args.val_ratio)
    train_labels = _subset(fact_labels, train_idx)
    val_labels = _subset(fact_labels, val_idx)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Run message passing on the full hyper-relational graph, but compute loss on a subset of facts.
        _ps, _dl, _el, _tl, fo_all, ft_all = model(facts, adjacency, struct_feats, device)
        train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
        fo = fo_all.index_select(0, train_idx_t)
        ft = ft_all.index_select(0, train_idx_t)
        loss, metrics = compute_fact_loss(fo, ft, train_labels, device, pos_weight=args.pos_weight)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optim.step()

        model.eval()
        with torch.no_grad():
            _ps, _dl, _el, _tl, fo_all_v, ft_all_v = model(facts, adjacency, struct_feats, device)
            val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
            fo_v = fo_all_v.index_select(0, val_idx_t)
            ft_v = ft_all_v.index_select(0, val_idx_t)
            m = eval_fact_metrics(fo_v, ft_v, val_labels)
            # simple combined score
            score = 0.7 * m["order_acc"] + 0.3 * m["type_acc"]

        if score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"epoch {epoch:03d} loss={metrics['loss']:.4f} order_acc={m['order_acc']:.4f} type_acc={m['type_acc']:.4f} "
            f"best={best:.4f} vocab={len(vocab)} facts={len(facts)} people={len(pid_to_idx)}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
        model.eval()

    with torch.no_grad():
        # Run on all facts to compute person scores
        _ps, _dl, _el, _tl, fo_all, ft_all = model(facts, adjacency, struct_feats, device)

    out_scores = os.path.join(args.dst_demo, "graph_scores.csv")
    out_topk = os.path.join(args.dst_demo, "graph_topk.md")
    out_model = os.path.join(args.dst_demo, "waybill_encoder_weak.pt")

    _write_person_scores_from_facts(out_scores, idx_to_pid, facts, adjacency, fo_all, ft_all)
    _write_topk_md(out_scores, out_topk, args.topk)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "d_model": args.d_model,
                "layers": args.layers,
                "numeric_dim": numeric_dim,
                "struct_feat_dim": int(struct_feats.shape[1]),
                "weak_supervision": "waybill_risk_labels",
            },
        },
        out_model,
    )

    print("\nOutputs (demo_v2):")
    print(f"- {out_scores}")
    print(f"- {out_topk}")
    print(f"- {out_model}")


if __name__ == "__main__":
    main()
