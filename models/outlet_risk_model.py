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


@dataclass
class OutletInfo:
    outlet_id: str
    name: str
    city: str
    drug_level: int
    explosive_level: int
    terror_level: int
    drug_raw: float
    explosive_raw: float
    terror_raw: float


@dataclass
class OutletLabel:
    drug: int
    explosive: int
    terror: int


@dataclass
class Fact:
    from_outlet: int
    to_outlet: int
    qualifier_token_ids: List[int]
    numeric_feats: List[float]
    head_person: str
    tail_person: str
    waybill_id: str
    is_risk_order: int
    risk_type: str
    item_name: str
    item_type: str
    send_time: str
    sign_time: str
    from_city: str
    to_city: str


def load_outlets_with_labels(path: str) -> Tuple[Dict[str, int], List[OutletInfo], Dict[int, OutletLabel]]:
    oid_to_idx: Dict[str, int] = {}
    infos: List[OutletInfo] = []
    labels: Dict[int, OutletLabel] = {}

    for row in _read_csv(path):
        oid = _norm(row.get("网点ID", ""))
        if not oid:
            continue
        if oid in oid_to_idx:
            continue
        idx = len(oid_to_idx)
        oid_to_idx[oid] = idx

        drug_level = RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉毒_风险等级", "")), -1)
        explosive_level = RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉爆_风险等级", "")), -1)
        terror_level = RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉恐_风险等级", "")), -1)

        info = OutletInfo(
            outlet_id=oid,
            name=_norm(row.get("网点名称", "")),
            city=_norm(row.get("城市", "")),
            drug_level=drug_level,
            explosive_level=explosive_level,
            terror_level=terror_level,
            drug_raw=_to_float(row.get("涉毒_风险原始得分", ""), 0.0),
            explosive_raw=_to_float(row.get("涉爆_风险原始得分", ""), 0.0),
            terror_raw=_to_float(row.get("涉恐_风险原始得分", ""), 0.0),
        )
        infos.append(info)
        labels[idx] = OutletLabel(drug=max(drug_level, 0), explosive=max(explosive_level, 0), terror=max(terror_level, 0))

    return oid_to_idx, infos, labels


def build_outlet_facts(
    facts_jsonl: str,
    oid_to_idx: Dict[str, int],
    seed: int = 42,
) -> Tuple[List[Fact], Vocab, Dict[int, List[Tuple[int, int]]], torch.Tensor]:
    """Build facts mentioning outlets.

    Returns:
      - facts
      - qualifier vocab
      - adjacency: outlet_idx -> list[(fact_idx, role)] role 0=from,1=to
      - outlet_struct_feats: [num_outlets, F]

    Notes:
      - numeric_feats intentionally exclude outlet-risk-analysis scores to avoid label leakage.
    """
    rng = random.Random(seed)
    vocab = Vocab()

    facts: List[Fact] = []
    adjacency: Dict[int, List[Tuple[int, int]]] = {}

    num_outlets = len(oid_to_idx)
    from_cnt = [0] * num_outlets
    to_cnt = [0] * num_outlets
    risk_from_cnt = [0] * num_outlets
    risk_to_cnt = [0] * num_outlets
    risk_type_cnt = [[0, 0, 0] for _ in range(num_outlets)]  # 毒/爆/恐 counts from waybill labels

    def add_adj(oidx: int, fact_idx: int, role: int):
        adjacency.setdefault(oidx, []).append((fact_idx, role))

    for rec in _read_jsonl(facts_jsonl):
        head_person = _norm(rec.get("head", ""))
        tail_person = _norm(rec.get("tail", ""))
        qualifiers = rec.get("qualifiers", []) or []
        q: Dict[str, str] = {}
        for k, v in qualifiers:
            q[_norm(k)] = _norm(v)

        from_outlet_val = q.get("from_outlet", "")
        to_outlet_val = q.get("to_outlet", "")
        if not (from_outlet_val.startswith("O:") and to_outlet_val.startswith("O:")):
            continue

        from_oid = from_outlet_val.split(":", 1)[1]
        to_oid = to_outlet_val.split(":", 1)[1]
        if from_oid not in oid_to_idx or to_oid not in oid_to_idx:
            continue

        from_idx = oid_to_idx[from_oid]
        to_idx = oid_to_idx[to_oid]

        weight = _to_float(q.get("weight", ""), 0.0)
        insured_amount = _to_float(q.get("insured_amount", ""), 0.0)
        is_cross_city = float(_to_bool_zh(q.get("is_cross_city", "")))
        is_pickup = float(_to_bool_zh(q.get("is_pickup", "")))
        waybill_id = _norm(q.get("waybill", ""))
        item_name = _norm(q.get("item_name", ""))
        item_type = _norm(q.get("item_type", ""))
        send_time = _norm(q.get("send_time", ""))
        sign_time = _norm(q.get("sign_time", ""))
        from_city = _norm(q.get("from_city", ""))
        to_city = _norm(q.get("to_city", ""))

        # DO NOT include is_risk_order/risk_type as numeric features (they are weak labels)
        numeric_feats = [
            math.log1p(max(weight, 0.0)),
            math.log1p(max(insured_amount, 0.0)),
            is_cross_city,
            is_pickup,
        ]

        token_ids: List[int] = []
        for k, v in qualifiers:
            k = _norm(k)
            v = _norm(v)
            if v == "":
                continue
            token_ids.append(vocab.add(f"{k}={v}"))
            token_ids.append(vocab.add(f"VAL={v}"))

        if not token_ids:
            token_ids = [vocab.get("<UNK>")]

        fact_idx = len(facts)
        is_risk = _to_bool_zh(q.get("is_risk_order", ""))
        risk_type = _norm(q.get("risk_type", ""))
        facts.append(
            Fact(
                from_outlet=from_idx,
                to_outlet=to_idx,
                qualifier_token_ids=token_ids,
                numeric_feats=numeric_feats,
                head_person=head_person,
                tail_person=tail_person,
                waybill_id=waybill_id,
                is_risk_order=is_risk,
                risk_type=risk_type,
                item_name=item_name,
                item_type=item_type,
                send_time=send_time,
                sign_time=sign_time,
                from_city=from_city,
                to_city=to_city,
            )
        )

        add_adj(from_idx, fact_idx, 0)
        add_adj(to_idx, fact_idx, 1)

        from_cnt[from_idx] += 1
        to_cnt[to_idx] += 1

        # weak signals for initializer ONLY (counts derived from provided order labels)
        if is_risk:
            risk_from_cnt[from_idx] += 1
            risk_to_cnt[to_idx] += 1
            if risk_type == "涉毒":
                risk_type_cnt[from_idx][0] += 1
                risk_type_cnt[to_idx][0] += 1
            elif risk_type == "涉爆":
                risk_type_cnt[from_idx][1] += 1
                risk_type_cnt[to_idx][1] += 1
            elif risk_type == "涉恐":
                risk_type_cnt[from_idx][2] += 1
                risk_type_cnt[to_idx][2] += 1

    feats: List[List[float]] = []
    for i in range(num_outlets):
        f = from_cnt[i]
        t = to_cnt[i]
        total = f + t
        rf = risk_from_cnt[i]
        rt = risk_to_cnt[i]
        rtotal = rf + rt
        dcnt, ecnt, tcnt = risk_type_cnt[i]
        feats.append(
            [
                float(f),
                float(t),
                float(total),
                float(rf),
                float(rt),
                float(rtotal),
                float(dcnt),
                float(ecnt),
                float(tcnt),
                float(rtotal) / float(max(total, 1)),
                math.log1p(float(total)),
                math.log1p(float(rtotal)),
            ]
        )

    outlet_struct = torch.tensor(feats, dtype=torch.float32)
    return facts, vocab, adjacency, outlet_struct


class OutletRiskModel(nn.Module):
    """Outlet risk prediction with hyper-relational context + attention aggregation.

    - Each waybill becomes a fact with qualifiers/numeric.
    - Fact context depends on qualifier embedding + numeric embedding + (from/to outlet states).
    - Outlets aggregate incident facts with attention; role-specific message transforms.
    - Predict 3-class risk level for drug/explosive/terror per outlet.
    """

    def __init__(
        self,
        num_outlets: int,
        qualifier_vocab_size: int,
        outlet_struct_dim: int,
        numeric_dim: int,
        d_model: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_outlets = num_outlets
        self.d_model = d_model
        self.num_layers = num_layers

        self.outlet_emb = nn.Embedding(num_outlets, d_model)
        self.qual_emb = nn.Embedding(qualifier_vocab_size, d_model, padding_idx=0)

        self.struct_mlp = nn.Sequential(
            nn.LayerNorm(outlet_struct_dim),
            nn.Linear(outlet_struct_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.numeric_mlp = nn.Sequential(
            nn.LayerNorm(numeric_dim),
            nn.Linear(numeric_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.fact_mlp = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.msg_from = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.msg_to = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.attn = nn.Linear(d_model * 2, 1)
        self.norm = nn.LayerNorm(d_model)

        self.head_drug = nn.Linear(d_model, 3)
        self.head_explosive = nn.Linear(d_model, 3)
        self.head_terror = nn.Linear(d_model, 3)

        self._cache = None

    def init_states(self, outlet_struct: torch.Tensor) -> torch.Tensor:
        base = self.outlet_emb.weight
        return self.norm(base + self.struct_mlp(outlet_struct))

    def _prepare_cache(self, facts: Sequence[Fact], device: torch.device):
        key = (id(facts), len(facts), str(device))
        if self._cache is not None and self._cache.get("key") == key:
            return self._cache

        n = len(facts)
        from_idx = torch.tensor([f.from_outlet for f in facts], dtype=torch.long, device=device)
        to_idx = torch.tensor([f.to_outlet for f in facts], dtype=torch.long, device=device)
        numeric = torch.tensor([f.numeric_feats for f in facts], dtype=torch.float32, device=device)

        counts = torch.tensor([len(f.qualifier_token_ids) for f in facts], dtype=torch.long, device=device)
        total = int(counts.sum().item()) if n > 0 else 0
        if total > 0:
            flat: List[int] = []
            flat_extend = flat.extend
            for f in facts:
                flat_extend(f.qualifier_token_ids)
            flat_ids = torch.tensor(flat, dtype=torch.long, device=device)
            fact_index = torch.repeat_interleave(torch.arange(n, device=device), counts)
        else:
            flat_ids = torch.zeros((0,), dtype=torch.long, device=device)
            fact_index = torch.zeros((0,), dtype=torch.long, device=device)

        self._cache = {
            "key": key,
            "n": n,
            "from_idx": from_idx,
            "to_idx": to_idx,
            "numeric": numeric,
            "flat_ids": flat_ids,
            "fact_index": fact_index,
        }
        return self._cache

    def forward(
        self,
        facts: Sequence[Fact],
        adjacency: Dict[int, List[Tuple[int, int]]],
        outlet_struct: torch.Tensor,
        device: torch.device,
        *,
        return_evidence: bool = False,
        explain_outlets: Optional[Sequence[int]] = None,
        evidence_topk: int = 10,
    ):
        outlet_states = self.init_states(outlet_struct.to(device))

        cache = self._prepare_cache(facts, device)
        n = cache["n"]
        from_idx = cache["from_idx"]
        to_idx = cache["to_idx"]
        numeric = cache["numeric"]
        flat_ids = cache["flat_ids"]
        fact_index = cache["fact_index"]

        if flat_ids.numel() > 0:
            tok = self.qual_emb(flat_ids)
            qsum = torch.zeros((n, self.d_model), dtype=tok.dtype, device=device)
            qsum.index_add_(0, fact_index, tok)
            qcnt = torch.zeros((n, 1), dtype=tok.dtype, device=device)
            qcnt.index_add_(0, fact_index, torch.ones((tok.shape[0], 1), dtype=tok.dtype, device=device))
            qmean = qsum / qcnt.clamp_min(1.0)
        else:
            qmean = torch.zeros((n, self.d_model), dtype=torch.float32, device=device)

        nemb = self.numeric_mlp(numeric) if n > 0 else torch.zeros((0, self.d_model), device=device)

        def compute_fact_ctx(os: torch.Tensor) -> torch.Tensor:
            if n == 0:
                return torch.zeros((0, self.d_model), device=device)
            pair_avg = (os.index_select(0, from_idx) + os.index_select(0, to_idx)) * 0.5
            ctx_in = torch.cat([qmean, nemb, pair_avg], dim=-1)
            return self.fact_mlp(ctx_in)

        explain_set = set(int(x) for x in explain_outlets) if explain_outlets is not None else set()
        evidence: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        for _ in range(self.num_layers):
            fact_ctx = compute_fact_ctx(outlet_states)
            msg_from_all = self.msg_from(fact_ctx) if n > 0 else fact_ctx
            msg_to_all = self.msg_to(fact_ctx) if n > 0 else fact_ctx

            new_states = outlet_states.clone()

            layer_idx = _
            for oidx, inc in adjacency.items():
                if not inc:
                    continue
                o_state = outlet_states[oidx]
                fact_idxs = torch.tensor([fi for fi, _r in inc], dtype=torch.long, device=device)
                roles = torch.tensor([int(r) for _fi, r in inc], dtype=torch.long, device=device)

                ctx_mat = fact_ctx.index_select(0, fact_idxs)
                mf = msg_from_all.index_select(0, fact_idxs)
                mt = msg_to_all.index_select(0, fact_idxs)
                msg_mat = torch.where(roles.unsqueeze(-1) == 0, mf, mt)

                o_expand = o_state.unsqueeze(0).expand(ctx_mat.shape[0], -1)
                a = self.attn(torch.cat([o_expand, ctx_mat], dim=-1)).squeeze(-1)
                w = torch.softmax(a, dim=0).unsqueeze(-1)
                agg = (w * msg_mat).sum(dim=0)

                if return_evidence and explain_set and (oidx in explain_set) and (layer_idx == self.num_layers - 1):
                    w1 = w.squeeze(-1)
                    k = int(min(int(evidence_topk), int(w1.numel())))
                    if k > 0:
                        topw, topi = torch.topk(w1, k=k, largest=True)
                        evidence[int(oidx)] = (fact_idxs.index_select(0, topi).detach().cpu(), topw.detach().cpu())

                new_states[oidx] = self.norm(o_state + agg)

            outlet_states = new_states

        drug_logits = self.head_drug(outlet_states)
        explosive_logits = self.head_explosive(outlet_states)
        terror_logits = self.head_terror(outlet_states)
        if return_evidence:
            return outlet_states, drug_logits, explosive_logits, terror_logits, evidence
        return outlet_states, drug_logits, explosive_logits, terror_logits


def compute_outlet_loss(
    drug_logits: torch.Tensor,
    explosive_logits: torch.Tensor,
    terror_logits: torch.Tensor,
    labels_by_idx: Dict[int, OutletLabel],
    idxs: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    y_drug = torch.tensor([labels_by_idx[int(i)].drug for i in idxs.tolist()], dtype=torch.long, device=device)
    y_expl = torch.tensor([labels_by_idx[int(i)].explosive for i in idxs.tolist()], dtype=torch.long, device=device)
    y_terr = torch.tensor([labels_by_idx[int(i)].terror for i in idxs.tolist()], dtype=torch.long, device=device)

    loss_d = F.cross_entropy(drug_logits.index_select(0, idxs), y_drug)
    loss_e = F.cross_entropy(explosive_logits.index_select(0, idxs), y_expl)
    loss_t = F.cross_entropy(terror_logits.index_select(0, idxs), y_terr)

    loss = loss_d + loss_e + loss_t
    return loss, {
        "loss": float(loss.detach().cpu().item()),
        "loss_drug": float(loss_d.detach().cpu().item()),
        "loss_explosive": float(loss_e.detach().cpu().item()),
        "loss_terror": float(loss_t.detach().cpu().item()),
    }


@torch.no_grad()
def eval_outlet_acc(logits: torch.Tensor, labels_by_idx: Dict[int, OutletLabel], idxs: torch.Tensor, which: str) -> float:
    correct = 0
    total = 0
    for i in idxs.tolist():
        lab = labels_by_idx[int(i)]
        y = getattr(lab, which)
        pred = int(torch.argmax(logits[int(i)]).item())
        correct += int(pred == y)
        total += 1
    return float(correct) / float(max(total, 1))


def split_outlets(num_outlets: int, seed: int = 42, val_ratio: float = 0.2, only_with_incidents: Optional[Sequence[bool]] = None) -> Tuple[List[int], List[int]]:
    idxs = list(range(num_outlets))
    if only_with_incidents is not None:
        idxs = [i for i in idxs if bool(only_with_incidents[i])]
    rng = random.Random(seed)
    rng.shuffle(idxs)
    n_val = int(len(idxs) * val_ratio)
    val = idxs[:n_val]
    train = idxs[n_val:]
    return train, val
