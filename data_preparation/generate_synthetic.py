"""Generate a fictional delivery dataset using aggregate proportions."""

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from project_paths import PROJECT_ROOT, SYNTHETIC_DIR

RISKS = ('涉毒', '涉爆', '涉恐')
LEVELS = ('低风险', '中风险', '高风险')
CITIES = tuple(f'合成城市{i:02}' for i in range(1, 5))
ITEMS = (
    ('文具', '练习本套装', 0.2, 1.5, (27, 20, 6)),
    ('图书', '科普读物', 0.4, 3.2, (29, 22, 12)),
    ('服装', '棉质上衣', 0.2, 2.0, (34, 27, 11)),
    ('日用品', '收纳盒套装', 0.4, 4.0, (41, 31, 28)),
    ('电子配件', '桌面支架', 0.15, 1.0, (23, 16, 9)),
    ('运动用品', '健身垫', 0.5, 2.2, (65, 20, 20)),
    ('家纺', '布艺靠垫', 0.2, 2.8, (44, 34, 19)),
    ('办公用品', '文件夹套装', 0.3, 2.4, (34, 26, 14)),
)
WAYBILL_FIELDS = (
    '运单ID', '寄件人ID', '寄件人名称', '出发站市', '出发网点ID', '出发网点名称',
    '收件人ID', '收件人名称', '目的站市', '目的网点ID', '目的网点名称', '是否跨市',
    '物品名称', '物品类型', '物品重量', '物品尺寸', '是否自提件', '保价金额',
    '寄出时间', '签收时间', '是否风险订单', '风险类型', '风险等级', '订单类型', '生成日期',
)


def proportional_counts(counts, size):
    """Round proportions while preserving the requested total."""
    quotas = {key: size * count / sum(counts.values()) for key, count in counts.items()}
    allocated = {key: math.floor(quota) for key, quota in quotas.items()}
    by_remainder = sorted(quotas, key=lambda key: quotas[key] - allocated[key], reverse=True)
    for key in by_remainder[:size - sum(allocated.values())]:
        allocated[key] += 1
    return allocated


def expanded(counts):
    return [key for key, count in counts.items() for _ in range(count)]


def draw_levels(profile, size, rng):
    counts = {(drug, explosive, terror): count for drug, explosive, terror, count in profile}
    levels = expanded(proportional_counts(counts, size))
    rng.shuffle(levels)
    return levels


def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)


def generate(out, profile, order_count, seed):
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    people_counts = proportional_counts(profile['people_counts'], 528)
    people = []
    by_city = defaultdict(list)
    for group, levels in (
        ('common', [(LEVELS[0],) * 3] * people_counts['common']),
        ('risk', draw_levels(profile['risk_people_levels'], people_counts['risk'], rng)),
    ):
        rows = []
        for person_levels in levels:
            number = len(people) + 1
            person = (f'SYN-P{number:04}', f'合成人员{number:04}', *person_levels)
            city = CITIES[(number - 1) % len(CITIES)]
            people.append((person, city))
            by_city[city].append(person)
            rows.append(person)
        write_csv(out / f'{group}_personnel.csv', ('ID', '姓名', *RISKS), rows)

    outlets = defaultdict(list)
    outlet_rows = []
    for number, levels in enumerate(draw_levels(profile['outlet_levels'], 96, rng), 1):
        city = CITIES[(number - 1) % len(CITIES)]
        outlet = (f'SYN-O{number:03}', f'合成网点{number:03}', city, *levels)
        outlets[city].append(outlet)
        attributes = []
        for level in levels:
            grade = LEVELS.index(level)
            score = rng.uniform(grade / 3, (grade + 1) / 3)
            poi_count = rng.randint(2 + grade, 8 + grade)
            high_count = rng.randint(0, min(poi_count, grade * 2))
            attributes.extend((f'{score:.3f}', level, poi_count, high_count, ''))
        outlet_rows.append((*outlet[:2], '', '', '', *attributes, city))
    outlet_fields = ['网点ID', '网点名称', '经度', '纬度', '原始地址']
    for category in RISKS:
        outlet_fields.extend(f'{category}_{field}' for field in (
            '风险原始得分', '风险等级', '附近POI数量', '高风险POI数量', 'POI详情',
        ))
    write_csv(out / 'outlets.csv', (*outlet_fields, '城市'), outlet_rows)

    joint_counts = {(risk, level): count for risk, level, count in profile['waybill_type_level']}
    order_labels = expanded(proportional_counts(joint_counts, order_count))
    original_size = sum(joint_counts.values())
    cross_count = round(order_count * profile['cross_city_count'] / original_size)
    pickup_count = round(order_count * profile['pickup_count'] / original_size)
    cross_flags = [True] * cross_count + [False] * (order_count - cross_count)
    pickup_flags = [True] * pickup_count + [False] * (order_count - pickup_count)
    for values in (order_labels, cross_flags, pickup_flags):
        rng.shuffle(values)

    covering_senders = people.copy()
    rng.shuffle(covering_senders)
    higher_risk_senders = {
        risk: [(person, city) for person, city in people if person[2 + axis] in LEVELS[1:]]
        for axis, risk in enumerate(RISKS)
    }
    city_hubs = {city: rng.sample(outlets[city], 4) for city in CITIES}

    def choose_outlet(city, axis=None):
        pool = city_hubs[city] if rng.random() < 0.64 else outlets[city]
        if axis is None:
            return rng.choice(pool)
        return rng.choices(pool, weights=[1 + LEVELS.index(outlet[3 + axis]) for outlet in pool])[0]

    waybills = []
    start = datetime(2026, 3, 1, 8)
    for number, ((risk, level), cross, pickup) in enumerate(zip(order_labels, cross_flags, pickup_flags), 1):
        is_risk = risk != '无'
        axis = RISKS.index(risk) if is_risk else None
        if is_risk and higher_risk_senders[risk] and rng.random() < 0.8:
            sender, from_city = rng.choice(higher_risk_senders[risk])
        elif covering_senders and not is_risk:
            sender, from_city = covering_senders.pop()
        else:
            sender, from_city = rng.choice(people)
        to_city = rng.choice([city for city in CITIES if city != from_city]) if cross else from_city
        receiver = rng.choice([p for p in by_city[to_city] if p[0] != sender[0]])
        origin = choose_outlet(from_city, axis)
        destination = choose_outlet(to_city, axis)
        while destination[0] == origin[0]:
            destination = choose_outlet(to_city, axis)
        item_type, item_name, min_kg, max_kg, dimensions = rng.choice(ITEMS)
        weight = rng.uniform(min_kg, max_kg)
        insured = rng.choice((0, 0, 0, 100, 300, 500))
        send = start + timedelta(minutes=number * 22 + rng.randrange(0, 20))
        transit = rng.randint(24, 80) if cross else rng.randint(4, 32)
        signed = send + timedelta(hours=transit + (rng.randint(0, 24) if pickup else 0))
        waybills.append((
            f'SYN-W{number:05}', sender[0], sender[1], from_city, origin[0], origin[1],
            receiver[0], receiver[1], to_city, destination[0], destination[1], '是' if cross else '否',
            item_name, item_type, f'{weight:.2f}', 'x'.join(map(str, dimensions)), '是' if pickup else '否', insured,
            send.isoformat(sep=' ', timespec='seconds'), signed.isoformat(sep=' ', timespec='seconds'),
            str(is_risk), risk, level, '自提' if pickup else '派送', send.date().isoformat(),
        ))
    write_csv(out / 'waybills.csv', WAYBILL_FIELDS, waybills)
    link_counts = Counter((row[4], row[9]) for row in waybills)
    metadata = {
        'seed': seed, 'orders': len(waybills), 'people': len(people), 'people_by_table': people_counts,
        'outlets': len(outlet_rows), 'cities': len(CITIES), 'cross_city_orders': cross_count,
        'pickup_orders': pickup_count, 'risk_orders': sum(risk != '无' for risk, _ in order_labels),
        'risk_types': dict(sorted(Counter(risk for risk, _ in order_labels).items())),
        'risk_levels': dict(sorted(Counter(level for _, level in order_labels).items())),
        'directed_links': len(link_counts), 'links_with_multiple_orders': sum(n > 1 for n in link_counts.values()),
    }
    (out / 'summary.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=SYNTHETIC_DIR)
    parser.add_argument('--profile', type=Path, default=PROJECT_ROOT / 'configs/teaching_profile.json')
    parser.add_argument('--orders', type=int, default=2500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.orders < 1:
        parser.error('--orders must be positive')
    profile = json.loads(args.profile.read_text(encoding='utf-8'))
    print(json.dumps(generate(args.output, profile, args.orders, args.seed), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
