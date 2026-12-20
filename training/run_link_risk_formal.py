#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from typing import Dict, List, Tuple

import torch

from project_paths import RESULTS_DIR, SYNTHETIC_DIR
from training.partitions import export_partitions, split_entities

from models.link_risk_model import (
    LinkRiskModel,
    build_link_dataset,
    compute_link_loss,
    eval_link_acc,
    load_outlet_info,
    load_people,
)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _device_from_arg(device: str) -> torch.device:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device)
    return torch.device("cpu")


def train(
    model: LinkRiskModel,
    *,
    link_order_idx,
    link_mask,
    order_token_ids,
    order_numeric,
    link_labels,
    train_idxs: List[int],
    val_idxs: List[int],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
) -> Tuple[LinkRiskModel, Dict[str, float]]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_tensor = torch.tensor(train_idxs, dtype=torch.long, device=device)
    val_tensor = torch.tensor(val_idxs, dtype=torch.long, device=device)

    best = {"val_loss": 1e9}
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        logits, _ = model(
            link_order_idx=link_order_idx,
            link_mask=link_mask,
            order_token_ids=order_token_ids,
            order_numeric=order_numeric,
            device=device,
        )
        loss = compute_link_loss(logits, link_labels, train_tensor, device=device)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        train_loss = float(loss.detach().cpu().item())

        model.eval()
        with torch.no_grad():
            logits, _ = model(
                link_order_idx=link_order_idx,
                link_mask=link_mask,
                order_token_ids=order_token_ids,
                order_numeric=order_numeric,
                device=device,
            )
            val_loss = compute_link_loss(logits, link_labels, val_tensor, device=device)
            acc = eval_link_acc(logits, link_labels, val_tensor, device=device)

        print(f"Epoch {epoch:02d}/{epochs} train_loss={train_loss:.4f} val_loss={float(val_loss):.4f} acc={acc:.3f}")

        if float(val_loss.detach().cpu().item()) < best["val_loss"]:
            best["val_loss"] = float(val_loss.detach().cpu().item())
            best["acc"] = float(acc)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best


@torch.no_grad()
def export_outputs(
    out_dir: str,
    *,
    model: LinkRiskModel,
    idx_to_link,
    orders,
    link_order_idx,
    link_mask,
    order_token_ids,
    order_numeric,
    device: torch.device,
    outlet_info_by_id,
    people_by_id,
    evidence_topk: int = 20,
) -> None:
    model.eval()
    logits, _ = model(
        link_order_idx=link_order_idx,
        link_mask=link_mask,
        order_token_ids=order_token_ids,
        order_numeric=order_numeric,
        device=device,
    )

    prob = torch.softmax(logits, dim=-1)[:, 2].detach().cpu().tolist()  # p(high)
    pred = torch.argmax(logits, dim=-1).detach().cpu().tolist()

    scores_path = os.path.join(out_dir, "link_scores.csv")
    with open(scores_path, "w", encoding="utf-8", newline="") as f:
        import csv

        w = csv.writer(f)
        w.writerow(["rank", "link_id", "from_outlet_id", "to_outlet_id", "score", "p_high", "pred_level"])
        order = sorted(range(len(prob)), key=lambda i: prob[i], reverse=True)
        for r, li in enumerate(order, 1):
            fo, to = idx_to_link[li]
            w.writerow([r, li + 1, fo, to, f"{prob[li]:.6f}", f"{prob[li]:.6f}", int(pred[li])])

    top_links = sorted(range(len(prob)), key=lambda i: prob[i], reverse=True)[:200]
    top20 = top_links[:20]

    logits2, evidence = model(
        link_order_idx=link_order_idx,
        link_mask=link_mask,
        order_token_ids=order_token_ids,
        order_numeric=order_numeric,
        device=device,
        return_evidence=True,
        explain_links=top20,
        evidence_topk=evidence_topk,
    )
    prob2 = torch.softmax(logits2, dim=-1)[:, 2].detach().cpu().tolist()
    pred2 = torch.argmax(logits2, dim=-1).detach().cpu().tolist()

    topk_path = os.path.join(out_dir, "link_topk.md")
    with open(topk_path, "w", encoding="utf-8") as f:
        f.write("# Link Risk TopK\n\n")
        f.write("| rank | link_id | from_outlet_id | to_outlet_id | score | p_high | pred_level |\n")
        f.write("|---:|---:|---:|---:|---:|---:|---:|\n")
        for r, li in enumerate(top_links, 1):
            fo, to = idx_to_link[li]
            f.write(f"| {r} | {li+1} | {fo} | {to} | {prob2[li]:.6f} | {prob2[li]:.6f} | {int(pred2[li])} |\n")

        f.write("\n---\n\n")
        f.write(f"## Evidence for Top20 (Top {evidence_topk} orders by attention)\n\n")
        f.write("说明：证据基于模型对链路上的订单(order facts)注意力权重。\n\n")

        for r, li in enumerate(top20, 1):
            fo, to = idx_to_link[li]
            fo_info = outlet_info_by_id.get(fo)
            to_info = outlet_info_by_id.get(to)
            fo_s = f"{fo}({fo_info.city}/{fo_info.name})" if fo_info else fo
            to_s = f"{to}({to_info.city}/{to_info.name})" if to_info else to

            f.write(f"### {r}. L:{li+1} outlets=({fo_s} -> {to_s})\n\n")
            f.write(f"- score={prob2[li]:.6f} p_high={prob2[li]:.6f} pred_level={int(pred2[li])}\n")

            ev = (evidence or {}).get(int(li))
            if not ev:
                f.write("- evidence_orders: (no orders)\n\n")
                continue

            fact_idxs, weights = ev
            f.write("- evidence_orders:\n")

            people_counter = Counter()
            for oi, wgt in zip(fact_idxs.tolist(), weights.tolist()):
                o = orders[int(oi)]
                sender = o.sender_person_id
                receiver = o.receiver_person_id
                if sender:
                    people_counter[(sender, "sender")] += 1
                if receiver:
                    people_counter[(receiver, "receiver")] += 1

                meta = []
                if o.is_risk_order == "True":
                    meta.append("risk_order=1")
                if o.risk_type:
                    meta.append(f"risk_type={o.risk_type}")
                if o.risk_level:
                    meta.append(f"risk_level={o.risk_level}")
                if o.item_name:
                    meta.append(f"item={o.item_name}")
                if o.item_type:
                    meta.append(f"item_type={o.item_type}")
                if o.send_time:
                    meta.append(f"send_time={o.send_time}")
                if o.from_city and o.to_city:
                    meta.append(f"route={o.from_city}->{o.to_city}")
                if o.weight:
                    meta.append(f"weight={o.weight}")
                if o.insured_amount:
                    meta.append(f"insured={o.insured_amount}")
                meta_s = "; ".join(meta)

                sname = people_by_id.get(sender, "")
                rname = people_by_id.get(receiver, "")

                f.write(
                    f"  - attn={wgt:.6f} waybill=W:{o.waybill_id} "
                    f"persons=({sender}{'('+sname+')' if sname else ''} -> {receiver}{'('+rname+')' if rname else ''}) "
                    f"{meta_s}\n"
                )

            # evidence outlet nodes
            f.write("- evidence_outlet_nodes:\n")
            f.write(f"  - O:{fo_s}\n")
            f.write(f"  - O:{to_s}\n")

            # evidence person nodes (top by frequency in evidence orders)
            top_people = people_counter.most_common(20)
            if top_people:
                f.write("- evidence_person_nodes (by freq in evidence orders):\n")
                for (pid, role), c in top_people:
                    nm = people_by_id.get(pid, "")
                    if nm:
                        f.write(f"  - P:{pid} {nm} role={role} x{c}\n")
                    else:
                        f.write(f"  - P:{pid} role={role} x{c}\n")

            f.write("\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default=str(SYNTHETIC_DIR))
    ap.add_argument("--out_dir", type=str, default=str(RESULTS_DIR / "link"))

    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--val_ratio", type=float, default=0.15)
    ap.add_argument("--test_ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--evidence_topk", type=int, default=20)
    ap.add_argument("--checkpoint", type=str, default="")

    args = ap.parse_args()
    _ensure_dir(args.out_dir)
    torch.manual_seed(args.seed)

    waybill_csv = os.path.join(args.data_dir, "waybills.csv")
    outlet_csv = os.path.join(args.data_dir, "outlets.csv")
    common_people_csv = os.path.join(args.data_dir, "common_personnel.csv")
    risk_people_csv = os.path.join(args.data_dir, "risk_personnel.csv")

    (
        orders,
        vocab,
        _link_to_idx,
        idx_to_link,
        link_order_idx,
        link_mask,
        link_labels,
        order_token_ids,
        order_numeric,
    ) = build_link_dataset(waybill_csv, max_orders_per_link=None)

    labels = {idx: (level,) for idx, level in enumerate(link_labels.tolist())}
    entity_ids = [str(idx + 1) for idx in range(len(idx_to_link))]

    partitions = split_entities(labels, seed=args.seed, val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    train_idxs, val_idxs = partitions["train"], partitions["validation"]
    export_partitions(args.out_dir, partitions, labels, entity_ids, ("overall",))

    device = _device_from_arg(args.device)
    model = LinkRiskModel(num_links=len(idx_to_link), vocab_size=len(vocab), d_model=args.d_model, dropout=args.dropout)

    print(f"Links={len(idx_to_link)} Orders={len(orders)} Vocab={len(vocab)} maxK={int(link_order_idx.shape[1])} device={device}")
    print(f"Train links={len(train_idxs)} Val links={len(val_idxs)}")

    best: Dict[str, float] = {}
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        print(f"Loaded checkpoint: {args.checkpoint}")
        model.to(device)
    else:
        model, best = train(
            model,
            link_order_idx=link_order_idx,
            link_mask=link_mask,
            order_token_ids=order_token_ids,
            order_numeric=order_numeric,
            link_labels=link_labels,
            train_idxs=train_idxs,
            val_idxs=val_idxs,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )

        ckpt = {
            "args": vars(args),
            "best": best,
            "state_dict": model.state_dict(),
            "num_links": len(idx_to_link),
            "num_orders": len(orders),
            "vocab_size": len(vocab),
        }
        torch.save(ckpt, os.path.join(args.out_dir, "link_risk_model.pt"))

    outlet_info_by_id = load_outlet_info(outlet_csv)
    people_by_id = load_people(common_people_csv, risk_people_csv)

    export_outputs(
        args.out_dir,
        model=model,
        idx_to_link=idx_to_link,
        orders=orders,
        link_order_idx=link_order_idx,
        link_mask=link_mask,
        order_token_ids=order_token_ids,
        order_numeric=order_numeric,
        device=device,
        outlet_info_by_id=outlet_info_by_id,
        people_by_id=people_by_id,
        evidence_topk=args.evidence_topk,
    )

    summary = {
        "links": len(idx_to_link),
        "orders": len(orders),
        "vocab_size": len(vocab),
        "best": best,
        "split_counts": {name: len(indices) for name, indices in partitions.items()},
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Wrote: {args.out_dir}")


if __name__ == "__main__":
    main()
