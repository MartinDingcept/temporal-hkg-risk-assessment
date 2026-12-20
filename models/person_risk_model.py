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
class PersonInfo:
    person_id: str
    name: str


@dataclass
class PersonLabel:
    drug: int
    explosive: int
    terror: int


@dataclass
class OutletInfo:
    outlet_id: str
    name: str
    city: str


@dataclass
class Fact:
    head_person: int
    tail_person: int
    qualifier_token_ids: List[int]
    numeric_feats: List[float]
    waybill_id: str
    from_outlet: str
    to_outlet: str
    is_risk_order: int
    risk_type: str
    item_name: str
    item_type: str
    send_time: str
    sign_time: str
    from_city: str
    to_city: str


def load_people_with_labels(*csv_paths: str) -> Tuple[Dict[str, int], List[PersonInfo], Dict[int, PersonLabel]]:
    pid_to_idx: Dict[str, int] = {}
    infos: List[PersonInfo] = []
    labels: Dict[int, PersonLabel] = {}

    for path in csv_paths:
        for row in _read_csv(path):
            pid = _norm(row.get("ID", ""))
            if not pid:
                continue
            if pid in pid_to_idx:
                continue
            idx = len(pid_to_idx)
            pid_to_idx[pid] = idx

            drug_level = RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉毒", "")), -1)
            explosive_level = RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉爆", "")), -1)
            terror_level = RISK_LEVEL_TO_CLASS.get(_norm(row.get("涉恐", "")), -1)

            infos.append(PersonInfo(person_id=pid, name=_norm(row.get("姓名", ""))))
            labels[idx] = PersonLabel(drug=max(drug_level, 0), explosive=max(explosive_level, 0), terror=max(terror_level, 0))

    return pid_to_idx, infos, labels


def load_outlet_info(path: str) -> Dict[str, OutletInfo]:
    m: Dict[str, OutletInfo] = {}
    for row in _read_csv(path):
        oid = _norm(row.get("网点ID", ""))
        if not oid:
            continue
        if oid in m:
            continue
        m[oid] = OutletInfo(outlet_id=oid, name=_norm(row.get("网点名称", "")), city=_norm(row.get("城市", "")))
    return m


def build_person_facts(
    facts_jsonl: str,
    pid_to_idx: Dict[str, int],
    seed: int = 42,
) -> Tuple[List[Fact], Vocab, Dict[int, List[Tuple[int, int]]], torch.Tensor]:
    """Build waybill facts for person prediction.

    adjacency: person_idx -> list[(fact_idx, role)] role 0=head(sender), 1=tail(receiver)
    outlet_struct_feats: [num_people, F]

    numeric_feats intentionally exclude is_risk_order/risk_type to avoid label leakage.
    """

    random.Random(seed)
    vocab = Vocab()

    num_people = len(pid_to_idx)
    head_cnt = [0] * num_people
    tail_cnt = [0] * num_people
    risk_head_cnt = [0] * num_people
    risk_tail_cnt = [0] * num_people
    risk_type_cnt = [[0, 0, 0] for _ in range(num_people)]  # 毒/爆/恐 based on provided order labels

    facts: List[Fact] = []
    adjacency: Dict[int, List[Tuple[int, int]]] = {}

    def add_adj(pidx: int, fact_idx: int, role: int):
        adjacency.setdefault(pidx, []).append((fact_idx, role))

    for rec in _read_jsonl(facts_jsonl):
        head = _norm(rec.get("head", ""))
        tail = _norm(rec.get("tail", ""))
        if not (head.startswith("P:") and tail.startswith("P:")):
            continue

        head_id = head.split(":", 1)[1]
        tail_id = tail.split(":", 1)[1]
        if head_id not in pid_to_idx or tail_id not in pid_to_idx:
            continue

        head_idx = pid_to_idx[head_id]
        tail_idx = pid_to_idx[tail_id]

        qualifiers = rec.get("qualifiers", []) or []
        q: Dict[str, str] = {}
        for k, v in qualifiers:
            q[_norm(k)] = _norm(v)

        weight = _to_float(q.get("weight", ""), 0.0)
        insured_amount = _to_float(q.get("insured_amount", ""), 0.0)
        is_cross_city = float(_to_bool_zh(q.get("is_cross_city", "")))
        is_pickup = float(_to_bool_zh(q.get("is_pickup", "")))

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

        from_outlet = _norm(q.get("from_outlet", ""))
        to_outlet = _norm(q.get("to_outlet", ""))
        # strip O:
        if from_outlet.startswith("O:"):
            from_outlet = from_outlet.split(":", 1)[1]
        if to_outlet.startswith("O:"):
            to_outlet = to_outlet.split(":", 1)[1]

        waybill_id = _norm(q.get("waybill", ""))
        item_name = _norm(q.get("item_name", ""))
        item_type = _norm(q.get("item_type", ""))
        send_time = _norm(q.get("send_time", ""))
        sign_time = _norm(q.get("sign_time", ""))
        from_city = _norm(q.get("from_city", ""))
        to_city = _norm(q.get("to_city", ""))

        is_risk = _to_bool_zh(q.get("is_risk_order", ""))
        risk_type = _norm(q.get("risk_type", ""))

        fact_idx = len(facts)
        facts.append(
            Fact(
                head_person=head_idx,
                tail_person=tail_idx,
                qualifier_token_ids=token_ids,
                numeric_feats=numeric_feats,
                waybill_id=waybill_id,
                from_outlet=from_outlet,
                to_outlet=to_outlet,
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

        add_adj(head_idx, fact_idx, 0)
        add_adj(tail_idx, fact_idx, 1)

        head_cnt[head_idx] += 1
        tail_cnt[tail_idx] += 1

        if is_risk:
            risk_head_cnt[head_idx] += 1
            risk_tail_cnt[tail_idx] += 1
            if risk_type == "涉毒":
                risk_type_cnt[head_idx][0] += 1
                risk_type_cnt[tail_idx][0] += 1
            elif risk_type == "涉爆":
                risk_type_cnt[head_idx][1] += 1
                risk_type_cnt[tail_idx][1] += 1
            elif risk_type == "涉恐":
                risk_type_cnt[head_idx][2] += 1
                risk_type_cnt[tail_idx][2] += 1

    feats: List[List[float]] = []
    for i in range(num_people):
        h = head_cnt[i]
        t = tail_cnt[i]
        total = h + t
        rh = risk_head_cnt[i]
        rt = risk_tail_cnt[i]
        rtotal = rh + rt
        dcnt, ecnt, tcnt = risk_type_cnt[i]
        feats.append(
            [
                float(h),
                float(t),
                float(total),
                float(rh),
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

    struct = torch.tensor(feats, dtype=torch.float32)
    return facts, vocab, adjacency, struct


class PersonRiskModel(nn.Module):
    """Person risk level prediction with hyper-relational attention over incident waybills."""

    def __init__(
        self,
        num_people: int,
        qualifier_vocab_size: int,
        person_struct_dim: int,
        numeric_dim: int,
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
            nn.LayerNorm(person_struct_dim),
            nn.Linear(person_struct_dim, d_model),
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

        self.msg_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.msg_tail = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.attn = nn.Linear(d_model * 2, 1)
        self.norm = nn.LayerNorm(d_model)

        self.head_drug = nn.Linear(d_model, 3)
        self.head_explosive = nn.Linear(d_model, 3)
        self.head_terror = nn.Linear(d_model, 3)

        self._cache = None

    def init_states(self, person_struct: torch.Tensor) -> torch.Tensor:
        base = self.person_emb.weight
        return self.norm(base + self.struct_mlp(person_struct))

    def _prepare_cache(self, facts: Sequence[Fact], device: torch.device):
        key = (id(facts), len(facts), str(device))
        if self._cache is not None and self._cache.get("key") == key:
            return self._cache

        n = len(facts)
        head_idx = torch.tensor([f.head_person for f in facts], dtype=torch.long, device=device)
        tail_idx = torch.tensor([f.tail_person for f in facts], dtype=torch.long, device=device)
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
            "head_idx": head_idx,
            "tail_idx": tail_idx,
            "numeric": numeric,
            "flat_ids": flat_ids,
            "fact_index": fact_index,
        }
        return self._cache

    def forward(
        self,
        facts: Sequence[Fact],
        adjacency: Dict[int, List[Tuple[int, int]]],
        person_struct: torch.Tensor,
        device: torch.device,
        *,
        return_evidence: bool = False,
        explain_people: Optional[Sequence[int]] = None,
        evidence_topk: int = 20,
    ):
        person_states = self.init_states(person_struct.to(device))

        cache = self._prepare_cache(facts, device)
        n = cache["n"]
        head_idx = cache["head_idx"]
        tail_idx = cache["tail_idx"]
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

        def compute_fact_ctx(ps: torch.Tensor) -> torch.Tensor:
            if n == 0:
                return torch.zeros((0, self.d_model), device=device)
            pair_avg = (ps.index_select(0, head_idx) + ps.index_select(0, tail_idx)) * 0.5
            ctx_in = torch.cat([qmean, nemb, pair_avg], dim=-1)
            return self.fact_mlp(ctx_in)

        explain_set = set(int(x) for x in explain_people) if explain_people is not None else set()
        evidence: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        for layer_idx in range(self.num_layers):
            fact_ctx = compute_fact_ctx(person_states)
            msg_h_all = self.msg_head(fact_ctx) if n > 0 else fact_ctx
            msg_t_all = self.msg_tail(fact_ctx) if n > 0 else fact_ctx

            new_states = person_states.clone()

            for pidx, inc in adjacency.items():
                if not inc:
                    continue
                p_state = person_states[pidx]
                fact_idxs = torch.tensor([fi for fi, _r in inc], dtype=torch.long, device=device)
                roles = torch.tensor([int(r) for _fi, r in inc], dtype=torch.long, device=device)

                ctx_mat = fact_ctx.index_select(0, fact_idxs)
                mh = msg_h_all.index_select(0, fact_idxs)
                mt = msg_t_all.index_select(0, fact_idxs)
                msg_mat = torch.where(roles.unsqueeze(-1) == 0, mh, mt)

                p_expand = p_state.unsqueeze(0).expand(ctx_mat.shape[0], -1)
                a = self.attn(torch.cat([p_expand, ctx_mat], dim=-1)).squeeze(-1)
                w = torch.softmax(a, dim=0).unsqueeze(-1)
                agg = (w * msg_mat).sum(dim=0)

                if return_evidence and explain_set and (pidx in explain_set) and (layer_idx == self.num_layers - 1):
                    w1 = w.squeeze(-1)
                    k = int(min(int(evidence_topk), int(w1.numel())))
                    if k > 0:
                        topw, topi = torch.topk(w1, k=k, largest=True)
                        evidence[int(pidx)] = (fact_idxs.index_select(0, topi).detach().cpu(), topw.detach().cpu())

                new_states[pidx] = self.norm(p_state + agg)

            person_states = new_states

        drug_logits = self.head_drug(person_states)
        explosive_logits = self.head_explosive(person_states)
        terror_logits = self.head_terror(person_states)

        if return_evidence:
            return person_states, drug_logits, explosive_logits, terror_logits, evidence
        return person_states, drug_logits, explosive_logits, terror_logits


def compute_person_loss(
    drug_logits: torch.Tensor,
    explosive_logits: torch.Tensor,
    terror_logits: torch.Tensor,
    labels_by_idx: Dict[int, PersonLabel],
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
def eval_person_acc(logits: torch.Tensor, labels_by_idx: Dict[int, PersonLabel], idxs: torch.Tensor, which: str) -> float:
    correct = 0
    total = 0
    for i in idxs.tolist():
        lab = labels_by_idx[int(i)]
        y = getattr(lab, which)
        pred = int(torch.argmax(logits[int(i)]).item())
        correct += int(pred == y)
        total += 1
    return float(correct) / float(max(total, 1))


def split_people(num_people: int, seed: int = 42, val_ratio: float = 0.2, only_with_incidents: Optional[Sequence[bool]] = None) -> Tuple[List[int], List[int]]:
    idxs = list(range(num_people))
    if only_with_incidents is not None:
        idxs = [i for i in idxs if bool(only_with_incidents[i])]
    rng = random.Random(seed)
    rng.shuffle(idxs)
    n_val = int(len(idxs) * val_ratio)
    val = idxs[:n_val]
    train = idxs[n_val:]
    return train, val
