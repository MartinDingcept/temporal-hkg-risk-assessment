import csv
import json
import re
import unittest
from collections import Counter
from datetime import datetime

from project_paths import SYNTHETIC_DIR


class SyntheticDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def read(name):
            with (SYNTHETIC_DIR / name).open(encoding='utf-8', newline='') as file:
                return list(csv.DictReader(file))

        cls.common = read('common_personnel.csv')
        cls.risk = read('risk_personnel.csv')
        cls.outlets = read('outlets.csv')
        cls.orders = read('waybills.csv')
        cls.people_by_id = {row['ID']: row for row in (*cls.common, *cls.risk)}
        cls.outlets_by_id = {row['网点ID']: row for row in cls.outlets}
        cls.summary = json.loads((SYNTHETIC_DIR / 'summary.json').read_text(encoding='utf-8'))

    def test_fictional_entity_ids_and_no_addresses(self):
        self.assertEqual(len(self.people_by_id), len(self.common) + len(self.risk))
        self.assertEqual(len(self.outlets_by_id), len(self.outlets))
        for person_id, row in self.people_by_id.items():
            self.assertRegex(person_id, r'^SYN-P[0-9]{4}$')
            self.assertEqual(row['姓名'], f'合成人员{person_id[-4:]}')
        for outlet_id, row in self.outlets_by_id.items():
            self.assertRegex(outlet_id, r'^SYN-O[0-9]{3}$')
            self.assertEqual(row['网点名称'], f'合成网点{outlet_id[-3:]}')
            self.assertRegex(row['城市'], r'^合成城市0[1-4]$')
            for field in ('经度', '纬度', '原始地址', '涉毒_POI详情', '涉爆_POI详情', '涉恐_POI详情'):
                self.assertEqual(row[field], '')

    def test_waybill_references_and_timeline(self):
        ids = [row['运单ID'] for row in self.orders]
        self.assertEqual(len(ids), len(set(ids)))
        for row in self.orders:
            self.assertRegex(row['运单ID'], r'^SYN-W[0-9]{5,}$')
            self.assertNotEqual(row['寄件人ID'], row['收件人ID'])
            self.assertNotEqual(row['出发网点ID'], row['目的网点ID'])
            for prefix in ('寄件人', '收件人'):
                person = self.people_by_id[row[f'{prefix}ID']]
                self.assertEqual(row[f'{prefix}名称'], person['姓名'])
            for prefix in ('出发', '目的'):
                outlet = self.outlets_by_id[row[f'{prefix}网点ID']]
                self.assertEqual(row[f'{prefix}网点名称'], outlet['网点名称'])
                self.assertEqual(row[f'{prefix}站市'], outlet['城市'])
            cross_city = row['出发站市'] != row['目的站市']
            self.assertEqual(row['是否跨市'], '是' if cross_city else '否')
            self.assertEqual(row['订单类型'], '自提' if row['是否自提件'] == '是' else '派送')
            sent = datetime.fromisoformat(row['寄出时间'])
            signed = datetime.fromisoformat(row['签收时间'])
            self.assertGreater(signed, sent)
            self.assertEqual(row['生成日期'], sent.date().isoformat())
            self.assertGreater(float(row['物品重量']), 0)
            self.assertIsNotNone(re.fullmatch(r'[1-9][0-9]*x[1-9][0-9]*x[1-9][0-9]*', row['物品尺寸']))
            self.assertGreaterEqual(int(row['保价金额']), 0)

    def test_risk_labels_and_profile_totals(self):
        risk_types = {'涉毒', '涉爆', '涉恐'}
        levels = {'低风险', '中风险', '高风险'}
        for person in self.common:
            self.assertEqual({person[risk] for risk in risk_types}, {'低风险'})
        for person in self.risk:
            person_levels = {person[risk] for risk in risk_types}
            self.assertLessEqual(person_levels, levels)
            self.assertTrue(person_levels & {'中风险', '高风险'})
        for row in self.orders:
            if row['是否风险订单'] == 'True':
                self.assertIn(row['风险类型'], risk_types)
                self.assertIn(row['风险等级'], levels)
            else:
                self.assertEqual((row['是否风险订单'], row['风险类型'], row['风险等级']), ('False', '无', '无'))
        self.assertEqual(len(self.orders), self.summary['orders'])
        self.assertEqual(len(self.people_by_id), self.summary['people'])
        self.assertEqual(len(self.outlets), self.summary['outlets'])
        labels = Counter(row['风险类型'] for row in self.orders)
        self.assertEqual(labels, self.summary['risk_types'])
        self.assertEqual(len(self.orders) - labels['无'], self.summary['risk_orders'])
        self.assertEqual(sum(row['是否跨市'] == '是' for row in self.orders), self.summary['cross_city_orders'])
        self.assertEqual(sum(row['是否自提件'] == '是' for row in self.orders), self.summary['pickup_orders'])
        links = Counter((row['出发网点ID'], row['目的网点ID']) for row in self.orders)
        self.assertEqual(len(links), self.summary['directed_links'])
        self.assertEqual(sum(n > 1 for n in links.values()), self.summary['links_with_multiple_orders'])


if __name__ == '__main__':
    unittest.main()
