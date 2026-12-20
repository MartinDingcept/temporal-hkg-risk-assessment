#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import json
import math
import random
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _read_csv(path: str) -> Iterable[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield {k: (v if v is not None else "") for k, v in row.items()}


def _read_jsonl(path: str) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _norm(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _to_float(s: str, default: float = 0.0) -> float:
    s = _norm(s)
    if s == "":
        return default
    try:
        return float(s)
    except Exception:
        return default


def _to_bool_zh(s: str) -> int:
    s = _norm(s)
    if s in {"是", "true", "True", "1", "yes", "Y", "y"}:
        return 1
    return 0


RISK_LEVEL_TO_CLASS = {
    "低风险": 0,
    "中风险": 1,
    "高风险": 2,
    "无": 0,
    "": -1,
}


RISK_TYPE_TO_CLASS = {
    "无": 0,
    "涉毒": 1,
    "涉爆": 2,
    "涉恐": 3,
    "": 0,
}


@dataclass
class Fact:
    head_pid: int
    tail_pid: int
    qualifier_token_ids: List[int]
    numeric_feats: List[float]


@dataclass
class PersonLabel:
    drug: int
    explosive: int
    terror: int


@dataclass
class FactLabel:
    is_risk_order: int  # 0/1
    risk_type: int  # 0..3 (无/涉毒/涉爆/涉恐)
    type_mask: int  # 1 if type label should be supervised


class Vocab:
    def __init__(self):
        self._stoi: Dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        self._itos: List[str] = ["<PAD>", "<UNK>"]

    def add(self, token: str) -> int:
        token = _norm(token)
        if not token:
            token = "<UNK>"
        if token in self._stoi:
            return self._stoi[token]
        idx = len(self._itos)
        self._stoi[token] = idx
        self._itos.append(token)
        return idx

    def get(self, token: str) -> int:
        token = _norm(token)
        return self._stoi.get(token, 1)

    def __len__(self) -> int:
        return len(self._itos)


def load_outlet_risk(path: str) -> Dict[str, Dict[str, float]]:
    """Return outlet_id -> {drug_score, explosive_score, terror_score, drug_level, explosive_level, terror_level}."""
    out: Dict[str, Dict[str, float]] = {}
    for row in _read_csv(path):
        oid = _norm(row.get("网点ID", ""))
        if not oid:
            continue
        out[oid] = {
            "drug_raw": _to_float(row.get("涉毒_风险原始得分", "")),
            "explosive_raw": _to_float(row.get("涉爆_风险原始得分", "")),
            "terror_raw": _to_float(row.get("涉恐_风险原始得分", "")),
            "drug_level": float(RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉毒_风险等级", "")), 0)),
            "explosive_level": float(RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉爆_风险等级", "")), 0)),
            "terror_level": float(RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉恐_风险等级", "")), 0)),
        }
    return out


def load_people_labels_from_nodes(nodes_csv: str) -> Tuple[Dict[str, int], Dict[int, PersonLabel]]:
    """Read demo_nodes.csv and return (person_id_str -> person_index, labels_by_index)."""
    pid_to_idx: Dict[str, int] = {}
    labels_by_idx: Dict[int, PersonLabel] = {}

    for row in _read_csv(nodes_csv):
        if _norm(row.get("label", "")) != "Person":
            continue
        raw_pid = _norm(row.get("person_id", ""))
        if not raw_pid:
            continue
        if raw_pid not in pid_to_idx:
            pid_to_idx[raw_pid] = len(pid_to_idx)
        pidx = pid_to_idx[raw_pid]

        drug = RISK_LEVEL_TO_CLASS.get(_norm(row.get("drug_risk", "")), -1)
        explosive = RISK_LEVEL_TO_CLASS.get(_norm(row.get("explosive_risk", "")), -1)
        terror = RISK_LEVEL_TO_CLASS.get(_norm(row.get("terror_risk", "")), -1)
        labels_by_idx[pidx] = PersonLabel(drug=drug, explosive=explosive, terror=terror)

    return pid_to_idx, labels_by_idx


def build_facts_and_features(
    facts_jsonl: str,
    pid_to_idx: Dict[str, int],
    outlet_risk: Optional[Dict[str, Dict[str, float]]] = None,
    seed: int = 42,
    hide_order_labels: bool = False,
) -> Tuple[List[Fact], Vocab, Dict[int, List[Tuple[int, int]]], torch.Tensor, List[FactLabel]]:
    """Build facts and per-person structural feature matrix.

    Returns:
      - facts
      - qualifier vocab
      - adjacency: person_idx -> list of (fact_idx, role) where role 0=head(sender), 1=tail(receiver)
      - person_struct_feats: [num_person, F]
    """

    rng = random.Random(seed)
    vocab = Vocab()

    facts: List[Fact] = []
    fact_labels: List[FactLabel] = []
    adjacency: Dict[int, List[Tuple[int, int]]] = {}

    # Structural aggregates for initializer
    num_people = len(pid_to_idx)
    sender_cnt = [0] * num_people
    receiver_cnt = [0] * num_people
    risk_order_sender_cnt = [0] * num_people
    risk_order_receiver_cnt = [0] * num_people

    # outlet risk aggregates
    drug_outlet_sum = [0.0] * num_people
    explosive_outlet_sum = [0.0] * num_people
    terror_outlet_sum = [0.0] * num_people
    outlet_seen = [0] * num_people

    def add_adj(p: int, fact_idx: int, role: int):
        adjacency.setdefault(p, []).append((fact_idx, role))

    for rec in _read_jsonl(facts_jsonl):
        head = _norm(rec.get("head", ""))
        tail = _norm(rec.get("tail", ""))
        if not head.startswith("P:") or not tail.startswith("P:"):
            continue
        head_pid = head.split(":", 1)[1]
        tail_pid = tail.split(":", 1)[1]
        if head_pid not in pid_to_idx or tail_pid not in pid_to_idx:
            # demo should already include them, but be safe
            continue
        head_idx = pid_to_idx[head_pid]
        tail_idx = pid_to_idx[tail_pid]

        qualifiers = rec.get("qualifiers", []) or []

        # Numeric features from qualifiers
        q: Dict[str, str] = {}
        for k, v in qualifiers:
            q[_norm(k)] = _norm(v)

        weight = _to_float(q.get("weight", ""), 0.0)
        insured_amount = _to_float(q.get("insured_amount", ""), 0.0)
        is_cross_city = float(_to_bool_zh(q.get("is_cross_city", "")))
        is_pickup = float(_to_bool_zh(q.get("is_pickup", "")))
        is_risk_order = float(_to_bool_zh(q.get("is_risk_order", "")))

        risk_type_str = _norm(q.get("risk_type", ""))
        # Some rows store '无' for normal orders
        risk_type_class = int(RISK_TYPE_TO_CLASS.get(risk_type_str, 0))
        # Only supervise type if it is a risk order and the type is known (non-zero)
        type_mask = 1 if (is_risk_order >= 0.5 and risk_type_class != 0) else 0

        # Outlet risk features (use from_outlet / to_outlet if available)
        outlet_feats = [0.0] * 6
        if outlet_risk is not None:
            for outlet_key in ("from_outlet", "to_outlet"):
                ov = q.get(outlet_key, "")
                if ov.startswith("O:"):
                    oid = ov.split(":", 1)[1]
                    oinfo = outlet_risk.get(oid)
                    if oinfo:
                        outlet_feats[0] += oinfo["drug_raw"]
                        outlet_feats[1] += oinfo["explosive_raw"]
                        outlet_feats[2] += oinfo["terror_raw"]
                        outlet_feats[3] += oinfo["drug_level"]
                        outlet_feats[4] += oinfo["explosive_level"]
                        outlet_feats[5] += oinfo["terror_level"]
            # average if both present
            outlet_feats = [x / 2.0 for x in outlet_feats]

        numeric_feats = [
            math.log1p(max(weight, 0.0)),
            math.log1p(max(insured_amount, 0.0)),
            is_cross_city,
            is_pickup,
            0.0 if hide_order_labels else is_risk_order,
            *outlet_feats,
        ]

        # Tokenize qualifiers
        token_ids: List[int] = []
        for k, v in qualifiers:
            k = _norm(k)
            v = _norm(v)
            if v == "":
                continue
            if hide_order_labels and k in {"is_risk_order", "risk_level", "risk_type"}:
                continue
            token_ids.append(vocab.add(f"{k}={v}"))
            # also add value-only token (helps generalization)
            token_ids.append(vocab.add(f"VAL={v}"))

        # Ensure at least one token
        if not token_ids:
            token_ids = [vocab.get("<UNK>")]

        fact_idx = len(facts)
        facts.append(Fact(head_pid=head_idx, tail_pid=tail_idx, qualifier_token_ids=token_ids, numeric_feats=numeric_feats))
        fact_labels.append(
            FactLabel(
                is_risk_order=int(is_risk_order >= 0.5),
                risk_type=risk_type_class,
                type_mask=type_mask,
            )
        )

        add_adj(head_idx, fact_idx, 0)
        add_adj(tail_idx, fact_idx, 1)

        sender_cnt[head_idx] += 1
        receiver_cnt[tail_idx] += 1
        if not hide_order_labels and is_risk_order >= 0.5:
            risk_order_sender_cnt[head_idx] += 1
            risk_order_receiver_cnt[tail_idx] += 1

        if outlet_risk is not None:
            # attribute both endpoints with (avg) outlet risk
            drug_outlet_sum[head_idx] += outlet_feats[0]
            explosive_outlet_sum[head_idx] += outlet_feats[1]
            terror_outlet_sum[head_idx] += outlet_feats[2]
            outlet_seen[head_idx] += 1
            drug_outlet_sum[tail_idx] += outlet_feats[0]
            explosive_outlet_sum[tail_idx] += outlet_feats[1]
            terror_outlet_sum[tail_idx] += outlet_feats[2]
            outlet_seen[tail_idx] += 1

    # Build structural feature matrix
    feats: List[List[float]] = []
    for i in range(num_people):
        s = sender_cnt[i]
        r = receiver_cnt[i]
        total = s + r
        risk_s = risk_order_sender_cnt[i]
        risk_r = risk_order_receiver_cnt[i]
        if outlet_seen[i] > 0:
            drug_avg = drug_outlet_sum[i] / outlet_seen[i]
            explosive_avg = explosive_outlet_sum[i] / outlet_seen[i]
            terror_avg = terror_outlet_sum[i] / outlet_seen[i]
        else:
            drug_avg = 0.0
            explosive_avg = 0.0
            terror_avg = 0.0

        feats.append(
            [
                float(s),
                float(r),
                float(total),
                float(risk_s),
                float(risk_r),
                float(risk_s + risk_r),
                float(risk_s) / float(max(s, 1)),
                float(risk_r) / float(max(r, 1)),
                math.log1p(float(total)),
                math.log1p(float(risk_s + risk_r)),
                drug_avg,
                explosive_avg,
                terror_avg,
            ]
        )

    feat_tensor = torch.tensor(feats, dtype=torch.float32)
    return facts, vocab, adjacency, feat_tensor, fact_labels


class WaybillEncoder(nn.Module):
    """A lightweight attention-based hyper-relational message passing model.

    - Structure-driven initializer: h0 = Emb(person_id) + MLP(struct_feats)
    - Fact encoder: encodes qualifiers + numeric into a context vector
    - Attention aggregation per person over incident facts
    - Multi-task heads for (涉毒/涉爆/涉恐) 3-class classification

    This is intentionally simple and loop-based (no torch_scatter dependency).
    """

    def __init__(
        self,
        num_people: int,
        qualifier_vocab_size: int,
        struct_feat_dim: int,
        numeric_feat_dim: int,
        d_model: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_people = num_people
        self.d_model = d_model
        self.num_layers = num_layers

        self.person_emb = nn.Embedding(num_people, d_model)
        self.qual_emb = nn.Embedding(qualifier_vocab_size, d_model, padding_idx=0)

        self.struct_mlp = nn.Sequential(
            nn.LayerNorm(struct_feat_dim),
            nn.Linear(struct_feat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.numeric_mlp = nn.Sequential(
            nn.LayerNorm(numeric_feat_dim),
            nn.Linear(numeric_feat_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fact_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.msg_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.msg_tail = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))

        self.attn = nn.Linear(d_model * 2, 1)
        self.norm = nn.LayerNorm(d_model)

        self.head_drug = nn.Linear(d_model, 3)
        self.head_explosive = nn.Linear(d_model, 3)
        self.head_terror = nn.Linear(d_model, 3)

        # Weak-supervision heads (fact-level)
        self.fact_head_order = nn.Linear(d_model, 2)  # normal / risk
        self.fact_head_type = nn.Linear(d_model, 4)  # 无 / 涉毒 / 涉爆 / 涉恐

        # Runtime cache for tensorized facts (avoids rebuilding large tensors every epoch)
        self._fact_cache = None

    def _prepare_fact_cache(self, facts: Sequence[Fact], device: torch.device):
        key = (id(facts), len(facts), str(device))
        if self._fact_cache is not None and self._fact_cache.get("key") == key:
            return self._fact_cache

        num_facts = len(facts)
        head_idx = torch.tensor([f.head_pid for f in facts], dtype=torch.long, device=device)
        tail_idx = torch.tensor([f.tail_pid for f in facts], dtype=torch.long, device=device)
        numeric = torch.tensor([f.numeric_feats for f in facts], dtype=torch.float32, device=device)

        # Pack qualifier token ids into a flat tensor for fast segment-mean.
        counts = torch.tensor([len(f.qualifier_token_ids) for f in facts], dtype=torch.long, device=device)
        total_tokens = int(counts.sum().item()) if num_facts > 0 else 0
        if total_tokens > 0:
            flat_ids = torch.empty((total_tokens,), dtype=torch.long, device=device)
            # build on CPU for speed then move
            # (python loop is ok once; avoids many tiny tensors)
            flat_list: List[int] = []
            flat_list_extend = flat_list.extend
            for f in facts:
                flat_list_extend(f.qualifier_token_ids)
            flat_ids = torch.tensor(flat_list, dtype=torch.long, device=device)
            fact_index = torch.repeat_interleave(torch.arange(num_facts, device=device), counts)
        else:
            flat_ids = torch.zeros((0,), dtype=torch.long, device=device)
            fact_index = torch.zeros((0,), dtype=torch.long, device=device)

        self._fact_cache = {
            "key": key,
            "num_facts": num_facts,
            "head_idx": head_idx,
            "tail_idx": tail_idx,
            "numeric": numeric,
            "flat_token_ids": flat_ids,
            "flat_token_fact_index": fact_index,
            "counts": counts,
        }
        return self._fact_cache

    def init_person_states(self, struct_feats: torch.Tensor) -> torch.Tensor:
        base = self.person_emb.weight
        return self.norm(base + self.struct_mlp(struct_feats))

    def encode_fact(
        self,
        person_states: torch.Tensor,
        fact: Fact,
        qualifier_token_ids: torch.Tensor,
        numeric_feats: torch.Tensor,
    ) -> torch.Tensor:
        # qualifier_token_ids: [T]
        qemb = self.qual_emb(qualifier_token_ids)
        qemb = qemb.mean(dim=0)

        head_h = person_states[fact.head_pid]
        tail_h = person_states[fact.tail_pid]
        nemb = self.numeric_mlp(numeric_feats)

        ctx = torch.cat([qemb, nemb, (head_h + tail_h) * 0.5], dim=-1)
        return self.fact_mlp(ctx)

    def forward(
        self,
        facts: Sequence[Fact],
        adjacency: Dict[int, List[Tuple[int, int]]],
        struct_feats: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        person_states = self.init_person_states(struct_feats.to(device))

        cache = self._prepare_fact_cache(facts, device)
        num_facts = cache["num_facts"]
        head_idx = cache["head_idx"]
        tail_idx = cache["tail_idx"]
        numeric = cache["numeric"]
        flat_token_ids = cache["flat_token_ids"]
        flat_token_fact_index = cache["flat_token_fact_index"]

        # Qualifier token mean embedding per fact (segment mean)
        if flat_token_ids.numel() > 0:
            tok_emb = self.qual_emb(flat_token_ids)  # [T, d]
            qsum = torch.zeros((num_facts, self.d_model), dtype=tok_emb.dtype, device=device)
            qsum.index_add_(0, flat_token_fact_index, tok_emb)
            qcnt = torch.zeros((num_facts, 1), dtype=tok_emb.dtype, device=device)
            qcnt.index_add_(0, flat_token_fact_index, torch.ones((tok_emb.shape[0], 1), dtype=tok_emb.dtype, device=device))
            qmean = qsum / qcnt.clamp_min(1.0)
        else:
            qmean = torch.zeros((num_facts, self.d_model), dtype=torch.float32, device=device)

        # Numeric embedding per fact
        nemb = self.numeric_mlp(numeric) if num_facts > 0 else torch.zeros((0, self.d_model), device=device)

        # Compute fact context from current person states
        def compute_fact_ctx(ps: torch.Tensor) -> torch.Tensor:
            if num_facts == 0:
                return torch.zeros((0, self.d_model), device=device)
            pair_avg = (ps.index_select(0, head_idx) + ps.index_select(0, tail_idx)) * 0.5
            ctx_in = torch.cat([qmean, nemb, pair_avg], dim=-1)
            return self.fact_mlp(ctx_in)

        for _ in range(self.num_layers):
            fact_ctx_all = compute_fact_ctx(person_states)
            msg_head_all = self.msg_head(fact_ctx_all) if num_facts > 0 else fact_ctx_all
            msg_tail_all = self.msg_tail(fact_ctx_all) if num_facts > 0 else fact_ctx_all

            new_states = person_states.clone()

            for pidx, inc in adjacency.items():
                if not inc:
                    continue

                p_state = person_states[pidx]

                fact_idxs = torch.tensor([fi for fi, _r in inc], dtype=torch.long, device=device)
                roles = torch.tensor([int(r) for _fi, r in inc], dtype=torch.long, device=device)

                ctx_mat = fact_ctx_all.index_select(0, fact_idxs)
                mh = msg_head_all.index_select(0, fact_idxs)
                mt = msg_tail_all.index_select(0, fact_idxs)
                msg_mat = torch.where(roles.unsqueeze(-1) == 0, mh, mt)

                # attention: score(p, ctx)
                p_expand = p_state.unsqueeze(0).expand(ctx_mat.shape[0], -1)
                a = self.attn(torch.cat([p_expand, ctx_mat], dim=-1)).squeeze(-1)
                w = torch.softmax(a, dim=0).unsqueeze(-1)
                agg = (w * msg_mat).sum(dim=0)

                new_states[pidx] = self.norm(p_state + agg)

            person_states = new_states

        drug_logits = self.head_drug(person_states)
        explosive_logits = self.head_explosive(person_states)
        terror_logits = self.head_terror(person_states)

        # Fact logits computed after message passing (weak supervision)
        fact_ctx = compute_fact_ctx(person_states)
        if num_facts > 0:
            fact_order_logits = self.fact_head_order(fact_ctx)
            fact_type_logits = self.fact_head_type(fact_ctx)
        else:
            fact_order_logits = torch.zeros((0, 2), device=device)
            fact_type_logits = torch.zeros((0, 4), device=device)

        return person_states, drug_logits, explosive_logits, terror_logits, fact_order_logits, fact_type_logits


def compute_loss(
    drug_logits: torch.Tensor,
    explosive_logits: torch.Tensor,
    terror_logits: torch.Tensor,
    labels_by_idx: Dict[int, PersonLabel],
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    idxs: List[int] = []
    drug_y: List[int] = []
    explosive_y: List[int] = []
    terror_y: List[int] = []

    for i, lab in labels_by_idx.items():
        # ignore unknown labels (-1)
        if lab.drug < 0 and lab.explosive < 0 and lab.terror < 0:
            continue
        idxs.append(i)
        drug_y.append(max(lab.drug, 0))
        explosive_y.append(max(lab.explosive, 0))
        terror_y.append(max(lab.terror, 0))

    if not idxs:
        return torch.tensor(0.0, device=device), {"loss": 0.0}

    idx_t = torch.tensor(idxs, dtype=torch.long, device=device)
    drug_t = torch.tensor(drug_y, dtype=torch.long, device=device)
    explosive_t = torch.tensor(explosive_y, dtype=torch.long, device=device)
    terror_t = torch.tensor(terror_y, dtype=torch.long, device=device)

    loss_drug = F.cross_entropy(drug_logits[idx_t], drug_t)
    loss_explosive = F.cross_entropy(explosive_logits[idx_t], explosive_t)
    loss_terror = F.cross_entropy(terror_logits[idx_t], terror_t)

    loss = loss_drug + loss_explosive + loss_terror

    metrics = {
        "loss": float(loss.detach().cpu().item()),
        "loss_drug": float(loss_drug.detach().cpu().item()),
        "loss_explosive": float(loss_explosive.detach().cpu().item()),
        "loss_terror": float(loss_terror.detach().cpu().item()),
    }
    return loss, metrics


def compute_fact_loss(
    fact_order_logits: torch.Tensor,
    fact_type_logits: torch.Tensor,
    fact_labels: Sequence[FactLabel],
    device: torch.device,
    pos_weight: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if fact_order_logits.numel() == 0:
        return torch.tensor(0.0, device=device), {"loss": 0.0}

    y_order = torch.tensor([int(l.is_risk_order) for l in fact_labels], dtype=torch.long, device=device)
    # Weighted CE for risk-order imbalance (approx)
    weights = torch.tensor([1.0, float(pos_weight)], dtype=torch.float32, device=device)
    loss_order = F.cross_entropy(fact_order_logits, y_order, weight=weights)

    type_idxs = [i for i, l in enumerate(fact_labels) if int(l.type_mask) == 1]
    if type_idxs:
        idx_t = torch.tensor(type_idxs, dtype=torch.long, device=device)
        y_type = torch.tensor([int(fact_labels[i].risk_type) for i in type_idxs], dtype=torch.long, device=device)
        loss_type = F.cross_entropy(fact_type_logits[idx_t], y_type)
    else:
        loss_type = torch.tensor(0.0, device=device)

    loss = loss_order + loss_type
    return loss, {
        "loss": float(loss.detach().cpu().item()),
        "loss_order": float(loss_order.detach().cpu().item()),
        "loss_type": float(loss_type.detach().cpu().item()),
        "type_supervised": float(len(type_idxs)),
    }


@torch.no_grad()
def eval_fact_metrics(
    fact_order_logits: torch.Tensor,
    fact_type_logits: torch.Tensor,
    fact_labels: Sequence[FactLabel],
) -> Dict[str, float]:
    if fact_order_logits.numel() == 0:
        return {"order_acc": 0.0, "type_acc": 0.0}

    y_order = torch.tensor([int(l.is_risk_order) for l in fact_labels], dtype=torch.long)
    pred_order = torch.argmax(fact_order_logits.cpu(), dim=-1)
    order_acc = float((pred_order == y_order).float().mean().item())

    type_idxs = [i for i, l in enumerate(fact_labels) if int(l.type_mask) == 1]
    if type_idxs:
        idx_t = torch.tensor(type_idxs, dtype=torch.long)
        y_type = torch.tensor([int(fact_labels[i].risk_type) for i in type_idxs], dtype=torch.long)
        pred_type = torch.argmax(fact_type_logits.cpu()[idx_t], dim=-1)
        type_acc = float((pred_type == y_type).float().mean().item())
    else:
        type_acc = 0.0

    return {"order_acc": order_acc, "type_acc": type_acc}


def split_labels(labels_by_idx: Dict[int, PersonLabel], seed: int = 42, val_ratio: float = 0.2) -> Tuple[Dict[int, PersonLabel], Dict[int, PersonLabel]]:
    keys = list(labels_by_idx.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)
    n_val = int(len(keys) * val_ratio)
    val_keys = set(keys[:n_val])

    train = {k: v for k, v in labels_by_idx.items() if k not in val_keys}
    val = {k: v for k, v in labels_by_idx.items() if k in val_keys}
    return train, val


@torch.no_grad()
def eval_accuracy(logits: torch.Tensor, labels_by_idx: Dict[int, PersonLabel], which: str) -> float:
    correct = 0
    total = 0
    for i, lab in labels_by_idx.items():
        y = getattr(lab, which)
        if y < 0:
            continue
        pred = int(torch.argmax(logits[i]).item())
        correct += int(pred == y)
        total += 1
    return float(correct) / float(max(total, 1))
