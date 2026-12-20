#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import json
import os

from project_paths import SYNTHETIC_DIR, WORK_DIR
import re
from collections import defaultdict
from datetime import datetime
from typing import Dict, Iterable, List, Set, Tuple


def _read_csv(path: str) -> Iterable[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield {k: (v if v is not None else "") for k, v in row.items()}


def _norm(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def load_people(common_csv: str, risk_csv: str) -> Dict[str, Dict[str, str]]:
    people: Dict[str, Dict[str, str]] = {}

    def ingest(path: str):
        for row in _read_csv(path):
            pid = _norm(row.get("ID", ""))
            if not pid:
                continue
            people[pid] = {
                "person_id": pid,
                "name": _norm(row.get("姓名", "")),
                "drug_risk": _norm(row.get("涉毒", "")),
                "explosive_risk": _norm(row.get("涉爆", "")),
                "terror_risk": _norm(row.get("涉恐", "")),
            }

    ingest(common_csv)
    ingest(risk_csv)
    return people


def build_full(
    out_dir: str,
    common_csv: str,
    risk_csv: str,
    waybills_csv: str,
) -> Dict[str, str]:
    os.makedirs(out_dir, exist_ok=True)

    people = load_people(common_csv, risk_csv)

    # 1) Write demo_nodes.csv (Person only; enough for training)
    nodes_path = os.path.join(out_dir, "demo_nodes.csv")
    with open(nodes_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["id", "label", "person_id", "name", "drug_risk", "explosive_risk", "terror_risk"],
        )
        w.writeheader()
        for pid in sorted(people.keys(), key=lambda x: int(x) if x.isdigit() else x):
            p = people[pid]
            w.writerow(
                {
                    "id": f"P:{pid}",
                    "label": "Person",
                    **p,
                }
            )

    # 2) Stream-generate full facts JSONL
    facts_path = os.path.join(out_dir, "waybill_facts.jsonl")

    fact_count = 0
    used_people: Set[str] = set()
    risk_fact_count = 0
    type_counts = defaultdict(int)

    with open(facts_path, "w", encoding="utf-8") as out:
        for row in _read_csv(waybills_csv):
            wb_id = _norm(row.get("运单ID", ""))
            sender_id = _norm(row.get("寄件人ID", ""))
            receiver_id = _norm(row.get("收件人ID", ""))
            if not (wb_id and sender_id and receiver_id):
                continue

            qualifiers: List[Tuple[str, str]] = []

            qualifiers.append(("waybill", f"W:{wb_id}"))
            qualifiers.append(("from_city", _norm(row.get("出发站市", ""))))
            qualifiers.append(("to_city", _norm(row.get("目的站市", ""))))

            from_outlet_id = _norm(row.get("出发网点ID", ""))
            to_outlet_id = _norm(row.get("目的网点ID", ""))
            if from_outlet_id:
                qualifiers.append(("from_outlet", f"O:{from_outlet_id}"))
            if to_outlet_id:
                qualifiers.append(("to_outlet", f"O:{to_outlet_id}"))

            item_type = _norm(row.get("物品类型", ""))
            item_name = _norm(row.get("物品名称", ""))
            if item_type:
                qualifiers.append(("item_type", item_type))
            if item_name:
                qualifiers.append(("item_name", item_name))

            qualifiers.append(("weight", _norm(row.get("物品重量", ""))))
            qualifiers.append(("insured_amount", _norm(row.get("保价金额", ""))))
            qualifiers.append(("send_time", _norm(row.get("寄出时间", ""))))
            qualifiers.append(("sign_time", _norm(row.get("签收时间", ""))))
            qualifiers.append(("is_cross_city", _norm(row.get("是否跨市", ""))))
            qualifiers.append(("is_pickup", _norm(row.get("是否自提件", ""))))

            is_risk_order = _norm(row.get("是否风险订单", ""))
            risk_type = _norm(row.get("风险类型", ""))
            risk_level = _norm(row.get("风险等级", ""))
            if is_risk_order:
                qualifiers.append(("is_risk_order", is_risk_order))
            if risk_type:
                qualifiers.append(("risk_type", risk_type))
            if risk_level:
                qualifiers.append(("risk_level", risk_level))

            fact = {
                "head": f"P:{sender_id}",
                "relation": "SEND_TO",
                "tail": f"P:{receiver_id}",
                "qualifiers": [[k, v] for k, v in qualifiers if v != ""],
            }
            out.write(json.dumps(fact, ensure_ascii=False) + "\n")

            fact_count += 1
            used_people.add(sender_id)
            used_people.add(receiver_id)
            if is_risk_order.strip().lower() in {"true", "1", "yes", "是"}:
                risk_fact_count += 1
                type_counts[risk_type or "无"] += 1

    summary_path = os.path.join(out_dir, "demo_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "facts": fact_count,
                "risk_facts": risk_fact_count,
                "risk_type_counts": dict(sorted(type_counts.items(), key=lambda kv: kv[0])),
                "people_in_personnel_table": len(people),
                "people_appearing_in_facts": len(used_people),
                "source_waybills_csv": os.path.basename(waybills_csv),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {"nodes": nodes_path, "facts": facts_path, "summary": summary_path}


def main():
    ap = argparse.ArgumentParser(description="Build full dataset (Person nodes + waybill facts JSONL) from complete CSVs.")
    ap.add_argument("--data-dir", default=str(SYNTHETIC_DIR))
    ap.add_argument("--out", default=str(WORK_DIR / "formal_v1"))
    ap.add_argument("--common", default="common_personnel.csv")
    ap.add_argument("--risk", default="risk_personnel.csv")
    ap.add_argument("--waybills", default="waybills.csv")
    args = ap.parse_args()

    data_dir = args.data_dir
    out_dir = os.path.join(data_dir, args.out)

    paths = build_full(
        out_dir=out_dir,
        common_csv=os.path.join(data_dir, args.common),
        risk_csv=os.path.join(data_dir, args.risk),
        waybills_csv=os.path.join(data_dir, args.waybills),
    )

    print("Full dataset built:")
    for k, v in paths.items():
        print(f"- {k}: {v}")


if __name__ == "__main__":
    main()
