#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import asdict
from typing import Dict, List, Tuple

import torch

from project_paths import RESULTS_DIR, SYNTHETIC_DIR, WORK_DIR

from models.waybill_encoder import (
    WaybillEncoder,
    PersonLabel,
    build_facts_and_features,
    compute_loss,
    eval_accuracy,
    load_outlet_risk,
    load_people_labels_from_nodes,
    split_labels,
)


def _write_scores_csv(
    out_path: str,
    idx_to_pid: Dict[int, str],
    drug_logits: torch.Tensor,
    explosive_logits: torch.Tensor,
    terror_logits: torch.Tensor,
):
    # score = P(high) + 0.5*P(mid)
    drug_p = torch.softmax(drug_logits, dim=-1).cpu()
    explosive_p = torch.softmax(explosive_logits, dim=-1).cpu()
    terror_p = torch.softmax(terror_logits, dim=-1).cpu()

    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "person_id",
                "drug_score",
                "explosive_score",
                "terror_score",
                "overall_score",
                "drug_pred_class",
                "explosive_pred_class",
                "terror_pred_class",
            ],
        )
        w.writeheader()
        for idx, pid in idx_to_pid.items():
            ds = float(drug_p[idx, 2].item() + 0.5 * drug_p[idx, 1].item())
            es = float(explosive_p[idx, 2].item() + 0.5 * explosive_p[idx, 1].item())
            ts = float(terror_p[idx, 2].item() + 0.5 * terror_p[idx, 1].item())
            overall = max(ds, es, ts)
            w.writerow(
                {
                    "person_id": pid,
                    "drug_score": f"{ds:.6f}",
                    "explosive_score": f"{es:.6f}",
                    "terror_score": f"{ts:.6f}",
                    "overall_score": f"{overall:.6f}",
                    "drug_pred_class": int(torch.argmax(drug_p[idx]).item()),
                    "explosive_pred_class": int(torch.argmax(explosive_p[idx]).item()),
                    "terror_pred_class": int(torch.argmax(terror_p[idx]).item()),
                }
            )


def _write_topk_md(
    out_path: str,
    idx_to_pid: Dict[int, str],
    scores_csv_path: str,
    topk: int,
):
    # Read scores and sort by overall
    rows: List[Dict[str, str]] = []
    with open(scores_csv_path, "r", encoding="utf-8-sig", newline="") as f:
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
        f.write("# 基础图模型 TopK 人员风险\n\n")
        f.write("score = max(涉毒, 涉爆, 涉恐)，其中每类 score = P(高风险)+0.5*P(中风险)\n\n")
        f.write("| rank | person_id | overall | drug | explosive | terror |\n")
        f.write("|---:|---:|---:|---:|---:|---:|\n")
        for i, row in enumerate(rows, start=1):
            f.write(
                f"| {i} | {row['person_id']} | {row['overall_score']} | {row['drug_score']} | {row['explosive_score']} | {row['terror_score']} |\n"
            )


def main():
    ap = argparse.ArgumentParser(description="Train and run 基础图模型 on demo hyper-relational facts.")
    ap.add_argument("--demo-dir", default=str(WORK_DIR / "demo_v1"), help="Demo folder containing demo_nodes.csv and waybill_facts.jsonl")
    ap.add_argument("--out-dir", default=str(RESULTS_DIR / "demo_v1"))
    ap.add_argument("--outlet-risk", default=str(SYNTHETIC_DIR / "outlets.csv"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    demo_dir = args.demo_dir
    os.makedirs(args.out_dir, exist_ok=True)
    nodes_csv = os.path.join(demo_dir, "demo_nodes.csv")
    facts_jsonl = os.path.join(demo_dir, "waybill_facts.jsonl")

    pid_to_idx, labels_by_idx = load_people_labels_from_nodes(nodes_csv)
    idx_to_pid = {idx: pid for pid, idx in pid_to_idx.items()}

    outlet_risk = None
    if args.outlet_risk and os.path.exists(args.outlet_risk):
        outlet_risk = load_outlet_risk(args.outlet_risk)

    facts, vocab, adjacency, struct_feats, _fact_labels = build_facts_and_features(
        facts_jsonl=facts_jsonl,
        pid_to_idx=pid_to_idx,
        outlet_risk=outlet_risk,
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

    train_labels, val_labels = split_labels(labels_by_idx, seed=args.seed, val_ratio=0.2)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        _, drug_logits, explosive_logits, terror_logits, _fo, _ft = model(facts, adjacency, struct_feats, device)
        loss, metrics = compute_loss(drug_logits, explosive_logits, terror_logits, train_labels, device)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optim.step()

        model.eval()
        with torch.no_grad():
            _, drug_logits, explosive_logits, terror_logits, _fo, _ft = model(facts, adjacency, struct_feats, device)
            val_acc = (
                eval_accuracy(drug_logits, val_labels, "drug")
                + eval_accuracy(explosive_logits, val_labels, "explosive")
                + eval_accuracy(terror_logits, val_labels, "terror")
            ) / 3.0

        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"epoch {epoch:03d} loss={metrics['loss']:.4f} "
            f"val_acc(avg)={val_acc:.4f} best={best_val:.4f} "
            f"vocab={len(vocab)} facts={len(facts)} people={len(pid_to_idx)}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
        model.eval()

    with torch.no_grad():
        _, drug_logits, explosive_logits, terror_logits, _fo, _ft = model(facts, adjacency, struct_feats, device)

    out_scores = os.path.join(args.out_dir, "graph_scores.csv")
    out_topk = os.path.join(args.out_dir, "graph_topk.md")
    out_model = os.path.join(args.out_dir, "waybill_encoder.pt")

    _write_scores_csv(out_scores, idx_to_pid, drug_logits, explosive_logits, terror_logits)
    _write_topk_md(out_topk, idx_to_pid, out_scores, args.topk)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "d_model": args.d_model,
                "layers": args.layers,
                "numeric_dim": numeric_dim,
                "struct_feat_dim": int(struct_feats.shape[1]),
            },
        },
        out_model,
    )

    print("\nOutputs:")
    print(f"- {out_scores}")
    print(f"- {out_topk}")
    print(f"- {out_model}")


if __name__ == "__main__":
    main()
