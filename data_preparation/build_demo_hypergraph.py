#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os

from project_paths import SYNTHETIC_DIR, WORK_DIR
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Set, Tuple


def _read_csv(path: str) -> Iterable[Dict[str, str]]:
    # utf-8-sig handles BOM if present
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Normalize None to ""
            yield {k: (v if v is not None else "") for k, v in row.items()}


def _to_bool(v: str) -> bool:
    v = (v or "").strip().lower()
    return v in {"true", "1", "yes", "y", "是", "true "}


def _norm_ws(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _safe_id(prefix: str, raw: str) -> str:
    raw = _norm_ws(raw)
    return f"{prefix}:{raw}"


@dataclass(frozen=True)
class Person:
    pid: str
    name: str
    drug_risk: str
    explosive_risk: str
    terror_risk: str


def load_personnel(common_csv: str, risk_csv: str) -> Dict[str, Person]:
    people: Dict[str, Person] = {}

    def ingest(path: str):
        for row in _read_csv(path):
            pid = _norm_ws(row.get("ID", ""))
            if not pid:
                continue
            people[pid] = Person(
                pid=pid,
                name=_norm_ws(row.get("姓名", "")),
                drug_risk=_norm_ws(row.get("涉毒", "")),
                explosive_risk=_norm_ws(row.get("涉爆", "")),
                terror_risk=_norm_ws(row.get("涉恐", "")),
            )

    ingest(common_csv)
    ingest(risk_csv)
    return people


def pick_waybills(
    waybills_csv: str,
    max_waybills: int,
    max_risk_waybills: int,
    seed: int,
) -> List[Dict[str, str]]:
    risk_rows: List[Dict[str, str]] = []
    normal_rows: List[Dict[str, str]] = []

    for row in _read_csv(waybills_csv):
        is_risk = _to_bool(row.get("是否风险订单", ""))
        if is_risk:
            risk_rows.append(row)
        else:
            normal_rows.append(row)

    rng = random.Random(seed)
    rng.shuffle(risk_rows)
    rng.shuffle(normal_rows)

    picked_risk = risk_rows[: min(max_risk_waybills, len(risk_rows))]
    remaining = max(0, max_waybills - len(picked_risk))
    picked_normal = normal_rows[: min(remaining, len(normal_rows))]

    picked = picked_risk + picked_normal
    # keep deterministic ordering (by 运单ID numeric) for nicer diffs
    def _wb_key(r: Dict[str, str]) -> int:
        try:
            return int(_norm_ws(r.get("运单ID", "0")) or 0)
        except Exception:
            return 0

    picked.sort(key=_wb_key)
    return picked


def build_demo(
    out_dir: str,
    common_csv: str,
    risk_csv: str,
    waybills_csv: str,
    max_waybills: int,
    max_risk_waybills: int,
    seed: int,
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)

    people = load_personnel(common_csv, risk_csv)
    waybills = pick_waybills(waybills_csv, max_waybills, max_risk_waybills, seed)

    # Node/edge accumulation
    nodes: Dict[str, Dict[str, str]] = {}
    edges: List[Dict[str, str]] = []

    def upsert_node(node_id: str, label: str, props: Dict[str, str]):
        if node_id in nodes:
            # merge: keep first label, fill blanks
            existing = nodes[node_id]
            if not existing.get("label"):
                existing["label"] = label
            for k, v in props.items():
                if k == "id":
                    continue
                if (existing.get(k, "") == "") and (v != ""):
                    existing[k] = v
            return
        record = {"id": node_id, "label": label}
        record.update(props)
        nodes[node_id] = record

    def add_edge(src: str, dst: str, rel: str, props: Dict[str, str]):
        rec = {"start_id": src, "end_id": dst, "type": rel}
        rec.update(props)
        edges.append(rec)

    # Always create risk-type nodes (small vocabulary)
    for risk_type in ["无", "涉毒", "涉爆", "涉恐"]:
        upsert_node(_safe_id("RISK", risk_type), "RiskType", {"name": risk_type})

    for row in waybills:
        wb_id = _norm_ws(row.get("运单ID", ""))
        if not wb_id:
            continue

        sender_id = _norm_ws(row.get("寄件人ID", ""))
        receiver_id = _norm_ws(row.get("收件人ID", ""))

        sender_name = _norm_ws(row.get("寄件人名称", ""))
        receiver_name = _norm_ws(row.get("收件人名称", ""))

        from_city = _norm_ws(row.get("出发站市", ""))
        to_city = _norm_ws(row.get("目的站市", ""))

        from_outlet_id = _norm_ws(row.get("出发网点ID", ""))
        from_outlet_name = _norm_ws(row.get("出发网点名称", ""))
        to_outlet_id = _norm_ws(row.get("目的网点ID", ""))
        to_outlet_name = _norm_ws(row.get("目的网点名称", ""))

        item_name = _norm_ws(row.get("物品名称", ""))
        item_type = _norm_ws(row.get("物品类型", ""))

        is_cross_city = _norm_ws(row.get("是否跨市", ""))
        is_pickup = _norm_ws(row.get("是否自提件", ""))

        insured_amount = _norm_ws(row.get("保价金额", ""))
        send_time = _norm_ws(row.get("寄出时间", ""))
        sign_time = _norm_ws(row.get("签收时间", ""))

        is_risk_order = _norm_ws(row.get("是否风险订单", ""))
        risk_type = _norm_ws(row.get("风险类型", ""))
        risk_level = _norm_ws(row.get("风险等级", ""))
        order_type = _norm_ws(row.get("订单类型", ""))
        gen_date = _norm_ws(row.get("生成日期", ""))

        weight = _norm_ws(row.get("物品重量", ""))
        size = _norm_ws(row.get("物品尺寸", ""))

        # Nodes
        wb_node = _safe_id("W", wb_id)
        upsert_node(
            wb_node,
            "Waybill",
            {
                "waybill_id": wb_id,
                "is_risk_order": is_risk_order,
                "risk_type": risk_type,
                "risk_level": risk_level,
                "order_type": order_type,
                "is_cross_city": is_cross_city,
                "is_pickup": is_pickup,
                "insured_amount": insured_amount,
                "send_time": send_time,
                "sign_time": sign_time,
                "item_weight": weight,
                "item_size": size,
                "generated_date": gen_date,
            },
        )

        if sender_id:
            p_node = _safe_id("P", sender_id)
            person = people.get(sender_id)
            upsert_node(
                p_node,
                "Person",
                {
                    "person_id": sender_id,
                    "name": (person.name if person else sender_name),
                    "drug_risk": (person.drug_risk if person else ""),
                    "explosive_risk": (person.explosive_risk if person else ""),
                    "terror_risk": (person.terror_risk if person else ""),
                },
            )
            add_edge(p_node, wb_node, "SENT", {"role": "sender"})

        if receiver_id:
            p_node = _safe_id("P", receiver_id)
            person = people.get(receiver_id)
            upsert_node(
                p_node,
                "Person",
                {
                    "person_id": receiver_id,
                    "name": (person.name if person else receiver_name),
                    "drug_risk": (person.drug_risk if person else ""),
                    "explosive_risk": (person.explosive_risk if person else ""),
                    "terror_risk": (person.terror_risk if person else ""),
                },
            )
            add_edge(wb_node, p_node, "TO", {"role": "receiver"})

        if from_outlet_id:
            o_node = _safe_id("O", from_outlet_id)
            upsert_node(o_node, "Outlet", {"outlet_id": from_outlet_id, "name": from_outlet_name, "city": from_city})
            add_edge(wb_node, o_node, "FROM_OUTLET", {"city": from_city})

        if to_outlet_id:
            o_node = _safe_id("O", to_outlet_id)
            upsert_node(o_node, "Outlet", {"outlet_id": to_outlet_id, "name": to_outlet_name, "city": to_city})
            add_edge(wb_node, o_node, "TO_OUTLET", {"city": to_city})

        if item_type or item_name:
            item_key = f"{item_type}|{item_name}".strip("|")
            i_node = _safe_id("I", item_key)
            upsert_node(i_node, "Item", {"item_type": item_type, "name": item_name})
            add_edge(wb_node, i_node, "HAS_ITEM", {})

        if risk_type and risk_type != "无":
            rt_node = _safe_id("RISK", risk_type)
            add_edge(wb_node, rt_node, "HAS_RISK_TYPE", {"risk_level": risk_level})

    # Write nodes/edges CSV (simple, tool-agnostic)
    nodes_path = os.path.join(out_dir, "demo_nodes.csv")
    edges_path = os.path.join(out_dir, "demo_edges.csv")

    # stable header union
    node_fields: List[str] = ["id", "label"]
    edge_fields: List[str] = ["start_id", "end_id", "type"]

    def extend_fields(fields: List[str], record: Dict[str, str]):
        for k in record.keys():
            if k not in fields:
                fields.append(k)

    for n in nodes.values():
        extend_fields(node_fields, n)
    for e in edges:
        extend_fields(edge_fields, e)

    with open(nodes_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=node_fields)
        w.writeheader()
        for node_id in sorted(nodes.keys()):
            w.writerow(nodes[node_id])

    with open(edges_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=edge_fields)
        w.writeheader()
        for e in edges:
            w.writerow(e)

    # Write hyper-relational facts JSONL
    facts_path = os.path.join(out_dir, "waybill_facts.jsonl")
    with open(facts_path, "w", encoding="utf-8") as f:
        for row in waybills:
            wb_id = _norm_ws(row.get("运单ID", ""))
            sender_id = _norm_ws(row.get("寄件人ID", ""))
            receiver_id = _norm_ws(row.get("收件人ID", ""))
            if not (wb_id and sender_id and receiver_id):
                continue

            qualifiers: List[Tuple[str, str]] = []
            qualifiers.append(("waybill", _safe_id("W", wb_id)))
            qualifiers.append(("from_city", _norm_ws(row.get("出发站市", ""))))
            qualifiers.append(("to_city", _norm_ws(row.get("目的站市", ""))))

            from_outlet_id = _norm_ws(row.get("出发网点ID", ""))
            to_outlet_id = _norm_ws(row.get("目的网点ID", ""))
            if from_outlet_id:
                qualifiers.append(("from_outlet", _safe_id("O", from_outlet_id)))
            if to_outlet_id:
                qualifiers.append(("to_outlet", _safe_id("O", to_outlet_id)))

            item_type = _norm_ws(row.get("物品类型", ""))
            item_name = _norm_ws(row.get("物品名称", ""))
            if item_type:
                qualifiers.append(("item_type", item_type))
            if item_name:
                qualifiers.append(("item_name", item_name))

            qualifiers.append(("weight", _norm_ws(row.get("物品重量", ""))))
            qualifiers.append(("insured_amount", _norm_ws(row.get("保价金额", ""))))
            qualifiers.append(("send_time", _norm_ws(row.get("寄出时间", ""))))
            qualifiers.append(("sign_time", _norm_ws(row.get("签收时间", ""))))
            qualifiers.append(("is_cross_city", _norm_ws(row.get("是否跨市", ""))))
            qualifiers.append(("is_pickup", _norm_ws(row.get("是否自提件", ""))))

            risk_type = _norm_ws(row.get("风险类型", ""))
            risk_level = _norm_ws(row.get("风险等级", ""))
            is_risk_order = _norm_ws(row.get("是否风险订单", ""))
            if is_risk_order:
                qualifiers.append(("is_risk_order", is_risk_order))
            if risk_type:
                qualifiers.append(("risk_type", risk_type))
            if risk_level:
                qualifiers.append(("risk_level", risk_level))

            fact = {
                "head": _safe_id("P", sender_id),
                "relation": "SEND_TO",
                "tail": _safe_id("P", receiver_id),
                "qualifiers": [[k, v] for k, v in qualifiers if v != ""],
            }
            f.write(json.dumps(fact, ensure_ascii=False) + "\n")

    # Write summary
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "max_waybills": max_waybills,
        "max_risk_waybills": max_risk_waybills,
        "picked_waybills": len(waybills),
        "nodes": len(nodes),
        "edges": len(edges),
    }

    summary_path = os.path.join(out_dir, "demo_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    readme_path = os.path.join(out_dir, "demo_README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(
            "# 超关系图 Demo 数据\n\n"
            "本目录文件由 `data_preparation/build_demo_hypergraph.py` 自动生成。\n\n"
            "## 文件说明\n"
            "- `demo_nodes.csv`: 节点表（Person/Outlet/Item/Waybill/RiskType）\n"
            "- `demo_edges.csv`: 边表（SENT/TO/FROM_OUTLET/TO_OUTLET/HAS_ITEM/HAS_RISK_TYPE）\n"
            "- `waybill_facts.jsonl`: 运单超关系事实（主三元组 + qualifiers）\n"
            "- `demo_summary.json`: 行数与参数汇总\n\n"
            "## 设计要点\n"
            "- 用 `Waybill` 节点充当‘超边’，把一次运单的多元语义聚合在一个中心节点上。\n"
            "- 模型输入则用 `SEND_TO` 三元组 + qualifiers（网点/城市/物品/时间/风险等）。\n"
        )

    return {
        "nodes": nodes_path,
        "edges": edges_path,
        "facts": facts_path,
        "summary": summary_path,
        "readme": readme_path,
    }


def main():
    ap = argparse.ArgumentParser(description="Generate hyper-relational demo dataset (nodes/edges + waybill facts).")
    ap.add_argument("--data-dir", default=str(SYNTHETIC_DIR), help="Input/output data directory")
    ap.add_argument("--common", default="common_personnel.csv")
    ap.add_argument("--risk", default="risk_personnel.csv")
    ap.add_argument("--waybills", default="waybills.csv")
    ap.add_argument("--out", default=str(WORK_DIR / "demo_v1"), help="Output path or subfolder under data-dir")
    ap.add_argument("--max-waybills", type=int, default=2000)
    ap.add_argument("--max-risk-waybills", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    data_dir = args.data_dir
    out_dir = os.path.join(data_dir, args.out)

    paths = build_demo(
        out_dir=out_dir,
        common_csv=os.path.join(data_dir, args.common),
        risk_csv=os.path.join(data_dir, args.risk),
        waybills_csv=os.path.join(data_dir, args.waybills),
        max_waybills=args.max_waybills,
        max_risk_waybills=args.max_risk_waybills,
        seed=args.seed,
    )

    print("Demo generated:")
    for k, v in paths.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
