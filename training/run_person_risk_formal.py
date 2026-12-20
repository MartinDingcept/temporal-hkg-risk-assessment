#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import torch

from project_paths import RESULTS_DIR, SYNTHETIC_DIR, WORK_DIR
from training.partitions import export_partitions, split_entities

from models.person_risk_model import (
    PersonLabel,
    PersonRiskModel,
    build_person_facts,
    compute_person_loss,
    eval_person_acc,
    load_outlet_info,
    load_people_with_labels,
)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _device_from_arg(device: str) -> torch.device:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    return torch.device("cpu")


def train(
    model: PersonRiskModel,
    facts,
    adjacency,
    person_struct,
    labels_by_idx: Dict[int, PersonLabel],
    train_idxs: List[int],
    val_idxs: List[int],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Tuple[PersonRiskModel, Dict[str, float]]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_tensor = torch.tensor(train_idxs, dtype=torch.long, device=device)
    val_tensor = torch.tensor(val_idxs, dtype=torch.long, device=device)

    best = {"val_loss": 1e9}
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        _, drug_logits, explosive_logits, terror_logits = model(facts, adjacency, person_struct, device=device)

        loss, _metrics = compute_person_loss(drug_logits, explosive_logits, terror_logits, labels_by_idx, train_tensor, device=device)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        train_loss = float(loss.detach().cpu().item())

        model.eval()
        with torch.no_grad():
            _, drug_logits, explosive_logits, terror_logits = model(facts, adjacency, person_struct, device=device)
            val_loss, val_metrics = compute_person_loss(drug_logits, explosive_logits, terror_logits, labels_by_idx, val_tensor, device=device)
            acc_d = eval_person_acc(drug_logits, labels_by_idx, val_tensor, which="drug")
            acc_e = eval_person_acc(explosive_logits, labels_by_idx, val_tensor, which="explosive")
            acc_t = eval_person_acc(terror_logits, labels_by_idx, val_tensor, which="terror")

        print(
            f"Epoch {epoch:02d}/{epochs} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"acc(drug/expl/terr)={acc_d:.3f}/{acc_e:.3f}/{acc_t:.3f}"
        )

        if float(val_loss.detach().cpu().item()) < best["val_loss"]:
            best["val_loss"] = float(val_loss.detach().cpu().item())
            best["acc_drug"] = float(acc_d)
            best["acc_explosive"] = float(acc_e)
            best["acc_terror"] = float(acc_t)
            best_state = {k: v.detach().cpu().clone() if hasattr(v, "detach") else v for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best


@torch.no_grad()
def export_scores(
    out_dir: str,
    person_infos,
    model: PersonRiskModel,
    facts,
    adjacency,
    person_struct,
    device: torch.device,
    outlet_info_by_id,
    *,
    evidence_topk: int = 20,
):
    model.eval()

    _, drug_logits, explosive_logits, terror_logits = model(facts, adjacency, person_struct, device=device)

    drug_prob = torch.softmax(drug_logits, dim=-1)[:, 2].detach().cpu().tolist()  # P(high)
    expl_prob = torch.softmax(explosive_logits, dim=-1)[:, 2].detach().cpu().tolist()
    terr_prob = torch.softmax(terror_logits, dim=-1)[:, 2].detach().cpu().tolist()

    score = [max(drug_prob[i], expl_prob[i], terr_prob[i]) for i in range(len(drug_prob))]

    scores_path = os.path.join(out_dir, "person_scores.csv")
    with open(scores_path, "w", encoding="utf-8", newline="") as f:
        import csv

        w = csv.writer(f)
        w.writerow(
            [
                "person_id",
                "person_name",
                "score",
                "p_high_drug",
                "p_high_explosive",
                "p_high_terror",
                "pred_drug_level",
                "pred_explosive_level",
                "pred_terror_level",
            ]
        )
        for i, info in enumerate(person_infos):
            w.writerow(
                [
                    info.person_id,
                    info.name,
                    f"{score[i]:.6f}",
                    f"{drug_prob[i]:.6f}",
                    f"{expl_prob[i]:.6f}",
                    f"{terr_prob[i]:.6f}",
                    int(torch.argmax(drug_logits[i]).item()),
                    int(torch.argmax(explosive_logits[i]).item()),
                    int(torch.argmax(terror_logits[i]).item()),
                ]
            )

    top_people = sorted(range(len(score)), key=lambda i: score[i], reverse=True)[:200]

    # evidence only for top20 (as requested)
    top20 = top_people[:20]
    _, drug_logits, explosive_logits, terror_logits, evidence = model(
        facts,
        adjacency,
        person_struct,
        device=device,
        return_evidence=True,
        explain_people=top20,
        evidence_topk=evidence_topk,
    )

    topk_path = os.path.join(out_dir, "person_topk.md")
    with open(topk_path, "w", encoding="utf-8") as f:
        f.write("# Person Risk TopK\n\n")
        f.write("| rank | person_id | name | score | p_high_drug | p_high_explosive | p_high_terror |\n")
        f.write("|---:|---|---|---:|---:|---:|---:|\n")
        for r, i in enumerate(top_people, 1):
            info = person_infos[i]
            f.write(
                f"| {r} | {info.person_id} | {info.name} | {score[i]:.6f} | {drug_prob[i]:.6f} | {expl_prob[i]:.6f} | {terr_prob[i]:.6f} |\n"
            )

        f.write("\n---\n\n")
        f.write(f"## Evidence for Top20 (Top {evidence_topk} orders by attention)\n\n")
        f.write("说明：证据基于模型最后一层对 incident 订单(facts) 的注意力权重。\n\n")

        for r, pidx in enumerate(top20, 1):
            info = person_infos[pidx]
            pred_d = int(torch.argmax(drug_logits[pidx]).item())
            pred_e = int(torch.argmax(explosive_logits[pidx]).item())
            pred_t = int(torch.argmax(terror_logits[pidx]).item())

            f.write(f"### {r}. P:{info.person_id} {info.name}\n\n")
            f.write(
                f"- score={score[pidx]:.6f} p_high(drug/expl/terr)={drug_prob[pidx]:.6f}/{expl_prob[pidx]:.6f}/{terr_prob[pidx]:.6f} "
                f"pred_level(drug/expl/terr)={pred_d}/{pred_e}/{pred_t}\n"
            )

            ev = evidence.get(int(pidx))
            if not ev:
                f.write("- evidence_orders: (no incident facts)\n\n")
                continue
            fact_idxs, weights = ev

            outlets: Dict[str, int] = {}
            f.write("- evidence_orders:\n")
            for fi, w in zip(fact_idxs.tolist(), weights.tolist()):
                fact = facts[int(fi)]

                role = "head" if fact.head_person == pidx else ("tail" if fact.tail_person == pidx else "-")

                fo = fact.from_outlet or "(missing)"
                to = fact.to_outlet or "(missing)"
                outlets[fo] = outlets.get(fo, 0) + 1
                outlets[to] = outlets.get(to, 0) + 1

                fo_info = outlet_info_by_id.get(fo)
                to_info = outlet_info_by_id.get(to)
                fo_s = f"{fo}({fo_info.city}/{fo_info.name})" if fo_info else fo
                to_s = f"{to}({to_info.city}/{to_info.name})" if to_info else to

                meta = []
                if fact.is_risk_order:
                    meta.append("risk_order=1")
                if fact.risk_type:
                    meta.append(f"risk_type={fact.risk_type}")
                if fact.item_name:
                    meta.append(f"item={fact.item_name}")
                if fact.item_type:
                    meta.append(f"item_type={fact.item_type}")
                if fact.send_time:
                    meta.append(f"send_time={fact.send_time}")
                if fact.from_city and fact.to_city:
                    meta.append(f"route={fact.from_city}->{fact.to_city}")
                meta_s = ("; ".join(meta)) if meta else ""

                wb = fact.waybill_id or "(missing)"
                f.write(f"  - attn={w:.6f} waybill={wb} role={role} outlets=({fo_s} -> {to_s}) {meta_s}\n")

            top_outlets = sorted(outlets.items(), key=lambda kv: kv[1], reverse=True)[:20]
            if top_outlets:
                f.write("- evidence_outlet_nodes (by freq in evidence orders):\n")
                for oid, c in top_outlets:
                    oi = outlet_info_by_id.get(oid)
                    if oi:
                        f.write(f"  - O:{oid} {oi.city}/{oi.name} x{c}\n")
                    else:
                        f.write(f"  - O:{oid} x{c}\n")
            f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formal_v1_dir", type=str, default=str(WORK_DIR / "formal_v1"))
    ap.add_argument("--people_csv1", type=str, default=str(SYNTHETIC_DIR / "common_personnel.csv"))
    ap.add_argument("--people_csv2", type=str, default=str(SYNTHETIC_DIR / "risk_personnel.csv"))
    ap.add_argument("--outlet_csv", type=str, default=str(SYNTHETIC_DIR / "outlets.csv"))
    ap.add_argument("--out_dir", type=str, default=str(RESULTS_DIR / "person"))

    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--test_ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--evidence_topk", type=int, default=20)
    ap.add_argument("--checkpoint", type=str, default="")

    args = ap.parse_args()
    _ensure_dir(args.out_dir)
    torch.manual_seed(args.seed)

    facts_jsonl = os.path.join(args.formal_v1_dir, "waybill_facts.jsonl")

    pid_to_idx, person_infos, labels_by_idx = load_people_with_labels(args.people_csv1, args.people_csv2)
    facts, vocab, adjacency, person_struct = build_person_facts(facts_jsonl, pid_to_idx, seed=args.seed)

    labels = {
        idx: (label.drug, label.explosive, label.terror)
        for idx, label in labels_by_idx.items() if adjacency.get(idx)
    }
    entity_ids = [info.person_id for info in person_infos]

    partitions = split_entities(labels, seed=args.seed, val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    train_idxs, val_idxs = partitions["train"], partitions["validation"]
    export_partitions(args.out_dir, partitions, labels, entity_ids, ("drug", "explosive", "terror"))

    device = _device_from_arg(args.device)
    model = PersonRiskModel(
        num_people=len(pid_to_idx),
        qualifier_vocab_size=len(vocab),
        person_struct_dim=int(person_struct.shape[1]),
        numeric_dim=4,
        d_model=args.d_model,
        num_layers=args.layers,
        dropout=args.dropout,
    )

    print(f"People={len(pid_to_idx)} facts={len(facts)} vocab={len(vocab)}")
    print(f"Train people={len(train_idxs)} Val people={len(val_idxs)} device={device}")

    best: Dict[str, float] = {}
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        print(f"Loaded checkpoint: {args.checkpoint}")
        model.to(device)
    else:
        model, best = train(
            model,
            facts,
            adjacency,
            person_struct,
            labels_by_idx,
            train_idxs,
            val_idxs,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        ckpt = {
            "args": vars(args),
            "best": best,
            "state_dict": model.state_dict(),
            "vocab_size": len(vocab),
            "num_people": len(pid_to_idx),
        }
        torch.save(ckpt, os.path.join(args.out_dir, "person_risk_model.pt"))

    outlet_info_by_id = load_outlet_info(args.outlet_csv)
    export_scores(
        args.out_dir,
        person_infos,
        model,
        facts,
        adjacency,
        person_struct,
        device=device,
        outlet_info_by_id=outlet_info_by_id,
        evidence_topk=args.evidence_topk,
    )

    import json

    summary = {
        "people": len(pid_to_idx),
        "facts": len(facts),
        "vocab_size": len(vocab),
        "best": best,
        "split_counts": {name: len(indices) for name, indices in partitions.items()},
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
