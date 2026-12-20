#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import os

from project_paths import SYNTHETIC_DIR, RESULTS_DIR
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _norm_key(key: str) -> str:
    # Remove BOM + all whitespace (spaces/newlines/tabs) to make headers stable.
    return "".join((key or "").replace("\ufeff", "").split())


def _norm_id(value: object) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if s.lower() in {"nan", "none"}:
        return ""
    return s


def _clean_text(value: object) -> str:
    """Make a safe single-line CSV cell (no embedded newlines/tabs/nbsp)."""

    if value is None:
        return ""
    s = str(value)
    # Normalize common whitespace issues from upstream CSVs.
    s = s.replace("\u00a0", " ")
    s = s.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    # Collapse repeated whitespace.
    return " ".join(s.split()).strip()


@dataclass(frozen=True)
class OutletInfo:
    outlet_id: str
    name: str
    city: str


def load_outlets(outlet_csv: str) -> Dict[str, OutletInfo]:
    out: Dict[str, OutletInfo] = {}
    with open(outlet_csv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rown = {_norm_key(k): _clean_text(v) for k, v in row.items()}
            oid = _norm_id(rown.get("网点ID"))
            if not oid:
                continue
            out[oid] = OutletInfo(
                outlet_id=oid,
                name=_clean_text(rown.get("网点名称")),
                city=_clean_text(rown.get("城市")),
            )
    return out


def _load_people_one(csv_path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rown = {_norm_key(k): _clean_text(v) for k, v in row.items()}
            pid = _norm_id(rown.get("ID"))
            if not pid:
                continue
            name = _clean_text(rown.get("姓名"))
            if name:
                out[pid] = name
    return out


def load_people(common_csv: str, risk_csv: str) -> Dict[str, str]:
    # risk overrides common if duplicated
    people = _load_people_one(common_csv)
    people.update(_load_people_one(risk_csv))
    return people


@dataclass(frozen=True)
class WaybillRow:
    waybill_id: str
    from_outlet_id: str
    to_outlet_id: str
    sender_person_id: str
    receiver_person_id: str
    sender_name: str
    receiver_name: str
    from_city: str
    to_city: str
    send_time: str
    is_risk_order: str
    risk_type: str
    risk_level: str


def iter_waybills(waybill_csv: str) -> Iterable[WaybillRow]:
    with open(waybill_csv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rown = {_norm_key(k): _clean_text(v) for k, v in row.items()}

            waybill_id = _norm_id(rown.get("运单ID"))
            sender_person_id = _norm_id(rown.get("寄件人ID"))
            receiver_person_id = _norm_id(rown.get("收件人ID"))

            from_outlet_id = _norm_id(rown.get("出发网点ID"))
            to_outlet_id = _norm_id(rown.get("目的网点ID"))

            sender_name = _clean_text(rown.get("寄件人名称"))
            receiver_name = _clean_text(rown.get("收件人名称"))

            from_city = _clean_text(rown.get("出发站市"))
            to_city = _clean_text(rown.get("目的站市"))

            send_time = _clean_text(rown.get("寄出时间"))
            is_risk_order = _clean_text(rown.get("是否风险订单"))
            risk_type = _clean_text(rown.get("风险类型"))
            risk_level = _clean_text(rown.get("风险等级"))

            if not waybill_id or not from_outlet_id or not to_outlet_id:
                continue

            yield WaybillRow(
                waybill_id=waybill_id,
                from_outlet_id=from_outlet_id,
                to_outlet_id=to_outlet_id,
                sender_person_id=sender_person_id,
                receiver_person_id=receiver_person_id,
                sender_name=sender_name,
                receiver_name=receiver_name,
                from_city=from_city,
                to_city=to_city,
                send_time=send_time,
                is_risk_order=is_risk_order,
                risk_type=risk_type,
                risk_level=risk_level,
            )


def build_link_id_map(rows: Iterable[WaybillRow]) -> Dict[Tuple[str, str], int]:
    pairs = set()
    for r in rows:
        pairs.add((r.from_outlet_id, r.to_outlet_id))
    # Stable ordering: numeric if possible else lexicographic.
    def _sort_key(pair: Tuple[str, str]):
        a, b = pair
        try:
            return (0, int(a), int(b))
        except Exception:
            return (1, a, b)

    sorted_pairs = sorted(pairs, key=_sort_key)
    return {pair: i + 1 for i, pair in enumerate(sorted_pairs)}


def export_tables(
    out_dir: str,
    waybill_csv: str,
    outlet_csv: str,
    common_people_csv: str,
    risk_people_csv: str,
) -> Tuple[str, str]:
    _ensure_dir(out_dir)

    outlets = load_outlets(outlet_csv)
    people = load_people(common_people_csv, risk_people_csv)

    # First pass to get stable link ids.
    rows1 = list(iter_waybills(waybill_csv))
    link_id_by_pair = build_link_id_map(rows1)

    # Table 1: one row per waybill (includes both people ids)
    path_orders = os.path.join(out_dir, "link_orders.csv")
    with open(path_orders, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "link_id",
                "from_outlet_id",
                "to_outlet_id",
                "waybill_id",
                "sender_person_id",
                "receiver_person_id",
                "from_outlet_name",
                "to_outlet_name",
                "from_city",
                "to_city",
                "sender_name",
                "receiver_name",
                "send_time",
                "is_risk_order",
                "risk_type",
                "risk_level",
            ]
        )
        for r in rows1:
            lid = link_id_by_pair[(r.from_outlet_id, r.to_outlet_id)]
            fo = outlets.get(r.from_outlet_id)
            to = outlets.get(r.to_outlet_id)

            sender_name = r.sender_name or people.get(r.sender_person_id, "")
            receiver_name = r.receiver_name or people.get(r.receiver_person_id, "")

            w.writerow(
                [
                    lid,
                    r.from_outlet_id,
                    r.to_outlet_id,
                    r.waybill_id,
                    r.sender_person_id,
                    r.receiver_person_id,
                    fo.name if fo else "",
                    to.name if to else "",
                    r.from_city,
                    r.to_city,
                    sender_name,
                    receiver_name,
                    r.send_time,
                    r.is_risk_order,
                    r.risk_type,
                    r.risk_level,
                ]
            )

    # Table 2: one row per (waybill, person) to satisfy "人员ID" as a single column.
    path_people = os.path.join(out_dir, "link_order_people.csv")
    with open(path_people, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "link_id",
                "from_outlet_id",
                "to_outlet_id",
                "waybill_id",
                "person_id",
                "person_role",
                "person_name",
                "send_time",
                "is_risk_order",
                "risk_type",
                "risk_level",
            ]
        )
        for r in rows1:
            lid = link_id_by_pair[(r.from_outlet_id, r.to_outlet_id)]

            if r.sender_person_id:
                w.writerow(
                    [
                        lid,
                        r.from_outlet_id,
                        r.to_outlet_id,
                        r.waybill_id,
                        r.sender_person_id,
                        "sender",
                        (r.sender_name or people.get(r.sender_person_id, "")),
                        r.send_time,
                        r.is_risk_order,
                        r.risk_type,
                        r.risk_level,
                    ]
                )
            if r.receiver_person_id:
                w.writerow(
                    [
                        lid,
                        r.from_outlet_id,
                        r.to_outlet_id,
                        r.waybill_id,
                        r.receiver_person_id,
                        "receiver",
                        (r.receiver_name or people.get(r.receiver_person_id, "")),
                        r.send_time,
                        r.is_risk_order,
                        r.risk_type,
                        r.risk_level,
                    ]
                )

    return path_orders, path_people


def main() -> None:
    ap = argparse.ArgumentParser(description="Export link-level tables from waybills/outlets/people CSVs.")
    ap.add_argument(
        "--data_dir",
        type=str,
        default=str(SYNTHETIC_DIR),
        help="Folder containing common_personnel.csv, risk_personnel.csv, outlets.csv, waybills.csv",
    )
    ap.add_argument(
        "--out_dir",
        type=str,
        default=str(RESULTS_DIR / "link_tables"),
        help="Output folder for link_orders.csv and link_order_people.csv",
    )

    args = ap.parse_args()

    data_dir = args.data_dir
    waybill_csv = os.path.join(data_dir, "waybills.csv")
    outlet_csv = os.path.join(data_dir, "outlets.csv")
    common_people_csv = os.path.join(data_dir, "common_personnel.csv")
    risk_people_csv = os.path.join(data_dir, "risk_personnel.csv")

    path_orders, path_people = export_tables(
        out_dir=args.out_dir,
        waybill_csv=waybill_csv,
        outlet_csv=outlet_csv,
        common_people_csv=common_people_csv,
        risk_people_csv=risk_people_csv,
    )

    print(f"Wrote: {path_orders}")
    print(f"Wrote: {path_people}")


if __name__ == "__main__":
    main()
