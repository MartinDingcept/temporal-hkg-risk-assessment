#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm_key(key: str) -> str:
    return "".join((key or "").replace("\ufeff", "").split())


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    s = str(value)
    s = s.replace("\u00a0", " ")
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    return " ".join(s.split()).strip()


def _to_bool_str(value: object) -> str:
    s = _clean_text(value)
    if s.lower() in {"true", "1", "yes", "是"}:
        return "True"
    return "False"


def risk_level_to_class(level: str) -> int:
    s = _clean_text(level)
    if not s or s == "无":
        return 0
    if "高" in s:
        return 2
    if "中" in s:
        return 1
    if "低" in s:
        return 0
    return 0


@dataclass(frozen=True)
class OutletInfo:
    outlet_id: str
    name: str
    city: str


def load_outlet_info(outlet_csv: str) -> Dict[str, OutletInfo]:
    out: Dict[str, OutletInfo] = {}
    with open(outlet_csv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rown = {_norm_key(k): _clean_text(v) for k, v in row.items()}
            oid = rown.get("网点ID", "")
            if not oid:
                continue
            out[oid] = OutletInfo(outlet_id=oid, name=rown.get("网点名称", ""), city=rown.get("城市", ""))
    return out


def load_people(common_people_csv: str, risk_people_csv: str) -> Dict[str, str]:
    people: Dict[str, str] = {}
    for path in [common_people_csv, risk_people_csv]:
        with open(path, "r", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                rown = {_norm_key(k): _clean_text(v) for k, v in row.items()}
                pid = rown.get("ID", "")
                name = rown.get("姓名", "")
                if pid and name:
                    people[pid] = name
    return people


@dataclass(frozen=True)
class OrderFact:
    waybill_id: str
    from_outlet_id: str
    to_outlet_id: str
    sender_person_id: str
    receiver_person_id: str
    from_city: str
    to_city: str
    item_name: str
    item_type: str
    weight: float
    insured_amount: float
    send_time: str
    is_risk_order: str
    risk_type: str
    risk_level: str
    label: int


class Vocab:
    def __init__(self):
        self.stoi: Dict[str, int] = {"<pad>": 0}
        self.itos: List[str] = ["<pad>"]

    def add(self, token: str) -> int:
        t = token
        if t not in self.stoi:
            self.stoi[t] = len(self.itos)
            self.itos.append(t)
        return self.stoi[t]

    def __len__(self) -> int:
        return len(self.itos)


def _safe_float(x: object) -> float:
    s = _clean_text(x)
    if not s:
        return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


def iter_waybills(waybill_csv: str) -> Iterable[OrderFact]:
    with open(waybill_csv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rown = {_norm_key(k): _clean_text(v) for k, v in row.items()}

            waybill_id = rown.get("运单ID", "")
            sender_id = rown.get("寄件人ID", "")
            receiver_id = rown.get("收件人ID", "")
            from_outlet_id = rown.get("出发网点ID", "")
            to_outlet_id = rown.get("目的网点ID", "")

            if not waybill_id or not from_outlet_id or not to_outlet_id:
                continue

            from_city = rown.get("出发站市", "")
            to_city = rown.get("目的站市", "")

            item_name = rown.get("物品名称", "")
            item_type = rown.get("物品类型", "")

            weight = _safe_float(rown.get("物品重量", ""))
            insured_amount = _safe_float(rown.get("保价金额", ""))

            send_time = rown.get("寄出时间", "")
            is_risk_order = _to_bool_str(rown.get("是否风险订单", ""))
            risk_type = rown.get("风险类型", "")
            risk_level = rown.get("风险等级", "")
            label = risk_level_to_class(risk_level)

            yield OrderFact(
                waybill_id=waybill_id,
                from_outlet_id=from_outlet_id,
                to_outlet_id=to_outlet_id,
                sender_person_id=sender_id,
                receiver_person_id=receiver_id,
                from_city=from_city,
                to_city=to_city,
                item_name=item_name,
                item_type=item_type,
                weight=weight,
                insured_amount=insured_amount,
                send_time=send_time,
                is_risk_order=is_risk_order,
                risk_type=risk_type,
                risk_level=risk_level,
                label=label,
            )


def build_link_dataset(
    waybill_csv: str,
    *,
    max_orders_per_link: Optional[int] = None,
) -> Tuple[
    List[OrderFact],
    Vocab,
    Dict[Tuple[str, str], int],
    List[Tuple[str, str]],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build tensors for link modeling.

    Returns:
      facts: list[OrderFact] (len = num_orders)
      vocab: Vocab for categorical tokens
      link_to_idx: map (from_outlet,to_outlet) -> link_idx
      idx_to_link: list of (from,to)
      link_order_idx: LongTensor [num_links, max_k] with order indices, -1 padded
      link_mask: BoolTensor [num_links, max_k]
      link_labels: LongTensor [num_links] aggregated label per link (max over orders)
    """

    orders = list(iter_waybills(waybill_csv))

    # Build stable link ids based on sorted (from,to) pairs.
    pair_to_orders: Dict[Tuple[str, str], List[int]] = {}
    for oi, o in enumerate(orders):
        key = (o.from_outlet_id, o.to_outlet_id)
        pair_to_orders.setdefault(key, []).append(oi)

    def _pair_sort_key(pair: Tuple[str, str]):
        a, b = pair
        try:
            return (0, int(a), int(b))
        except Exception:
            return (1, a, b)

    idx_to_link: List[Tuple[str, str]] = sorted(pair_to_orders.keys(), key=_pair_sort_key)
    link_to_idx: Dict[Tuple[str, str], int] = {pair: i for i, pair in enumerate(idx_to_link)}
    link_orders: List[List[int]] = [pair_to_orders[pair] for pair in idx_to_link]

    max_k = max(len(lst) for lst in link_orders) if link_orders else 0
    if max_orders_per_link is not None:
        max_k = min(max_k, int(max_orders_per_link))

    # vocab over categorical tokens
    vocab = Vocab()
    for o in orders:
        for t in [
            f"from_city={o.from_city}",
            f"to_city={o.to_city}",
            f"item_type={o.item_type}",
            f"risk_type={o.risk_type}",
            f"is_risk={o.is_risk_order}",
        ]:
            if t and not t.endswith("="):
                vocab.add(t)

    link_order_idx = torch.full((len(idx_to_link), max_k), -1, dtype=torch.long)
    link_mask = torch.zeros((len(idx_to_link), max_k), dtype=torch.bool)

    for li, lst in enumerate(link_orders):
        take = lst[:max_k]
        if not take:
            continue
        link_order_idx[li, : len(take)] = torch.tensor(take, dtype=torch.long)
        link_mask[li, : len(take)] = True

    # aggregate link label: max risk class across orders on that link
    link_labels = torch.zeros((len(idx_to_link),), dtype=torch.long)
    for li, lst in enumerate(link_orders):
        if not lst:
            link_labels[li] = 0
        else:
            link_labels[li] = max(orders[oi].label for oi in lst)

    # build order token ids + numeric feats
    order_token_ids = torch.zeros((len(orders), 5), dtype=torch.long)
    order_numeric = torch.zeros((len(orders), 2), dtype=torch.float32)

    for i, o in enumerate(orders):
        tokens = [
            f"from_city={o.from_city}",
            f"to_city={o.to_city}",
            f"item_type={o.item_type}",
            f"risk_type={o.risk_type}",
            f"is_risk={o.is_risk_order}",
        ]
        ids = [vocab.stoi.get(t, 0) for t in tokens]
        order_token_ids[i] = torch.tensor(ids, dtype=torch.long)
        order_numeric[i, 0] = float(o.weight)
        order_numeric[i, 1] = float(o.insured_amount)

    return orders, vocab, link_to_idx, idx_to_link, link_order_idx, link_mask, link_labels, order_token_ids, order_numeric


class LinkRiskModel(nn.Module):
    def __init__(
        self,
        *,
        num_links: int,
        vocab_size: int,
        d_model: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_links = num_links
        self.vocab_size = vocab_size
        self.d_model = d_model

        self.link_emb = nn.Embedding(num_links, d_model)
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)

        self.numeric_mlp = nn.Sequential(
            nn.Linear(2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.order_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.query_proj = nn.Linear(d_model, d_model)
        self.out_mlp = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

    def encode_orders(self, order_token_ids: torch.Tensor, order_numeric: torch.Tensor) -> torch.Tensor:
        # order_token_ids: [num_orders, 5]
        tok = self.token_emb(order_token_ids)  # [N,5,D]
        tok = tok.mean(dim=1)  # [N,D]
        num = self.numeric_mlp(order_numeric)  # [N,D]
        o = tok + num
        return self.order_proj(o)

    def forward(
        self,
        *,
        link_order_idx: torch.Tensor,
        link_mask: torch.Tensor,
        order_token_ids: torch.Tensor,
        order_numeric: torch.Tensor,
        device: torch.device,
        return_evidence: bool = False,
        explain_links: Optional[List[int]] = None,
        evidence_topk: int = 20,
    ):
        link_order_idx = link_order_idx.to(device)
        link_mask = link_mask.to(device)
        order_token_ids = order_token_ids.to(device)
        order_numeric = order_numeric.to(device)

        order_emb = self.encode_orders(order_token_ids, order_numeric)  # [O,D]

        link_idx = torch.arange(link_order_idx.shape[0], device=device, dtype=torch.long)
        link_state = self.link_emb(link_idx)  # [L,D]

        # gather orders per link
        safe_idx = link_order_idx.clamp(min=0)
        gathered = order_emb[safe_idx]  # [L,K,D] (padding uses order 0 but masked)

        q = self.query_proj(link_state).unsqueeze(1)  # [L,1,D]
        attn_logits = (gathered * q).sum(dim=-1) / math.sqrt(self.d_model)  # [L,K]
        attn_logits = attn_logits.masked_fill(~link_mask, float("-inf"))
        attn = torch.softmax(attn_logits, dim=-1)  # [L,K]
        pooled = (attn.unsqueeze(-1) * gathered).sum(dim=1)  # [L,D]

        logits = self.out_mlp(torch.cat([link_state, pooled], dim=-1))  # [L,3]

        evidence = None
        if return_evidence:
            evidence = {}
            if explain_links is None:
                explain_links = []
            for li in explain_links:
                li_int = int(li)
                if li_int < 0 or li_int >= link_order_idx.shape[0]:
                    continue
                w = attn[li_int]  # [K]
                idxs = link_order_idx[li_int]  # [K]
                m = link_mask[li_int]
                if m.sum().item() == 0:
                    continue
                valid_w = w[m]
                valid_idxs = idxs[m]
                k = min(int(evidence_topk), int(valid_w.shape[0]))
                topw, topi = torch.topk(valid_w, k=k)
                evidence[li_int] = (valid_idxs[topi].detach().cpu(), topw.detach().cpu())

        return logits, evidence


def compute_link_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    train_idx: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    labels = labels.to(device)
    y = labels[train_idx]
    x = logits[train_idx]
    return F.cross_entropy(x, y)


@torch.no_grad()
def eval_link_acc(logits: torch.Tensor, labels: torch.Tensor, idx: torch.Tensor, device: torch.device) -> float:
    labels = labels.to(device)
    pred = torch.argmax(logits[idx], dim=-1)
    return float((pred == labels[idx]).float().mean().detach().cpu().item())


def split_links(num_links: int, *, seed: int = 42, val_ratio: float = 0.2) -> Tuple[List[int], List[int]]:
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(num_links, generator=g).tolist()
    n_val = int(num_links * val_ratio)
    val = perm[:n_val]
    train = perm[n_val:]
    return train, val
