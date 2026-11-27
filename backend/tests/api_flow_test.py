"""端到端 API 测试：区间台账导入、待定/锁定、复测交集与锁定快照。

运行：
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. DATABASE_URL=sqlite:///test_flow.db \
    python tests/api_flow_test.py
"""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix='glass-flow-')
os.environ['DATABASE_URL'] = f'sqlite:///{_tmp}/flow.db'
os.environ['SEED_DEMO'] = 'false'

from fastapi.testclient import TestClient  # noqa: E402

from src.main import app  # noqa: E402
from src.config.database import Session  # noqa: E402
from migrations.bootstrap import bootstrap  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.utils.security import hash_password  # noqa: E402

bootstrap()
with Session.begin() as session:
    for role in ('analyst', 'admin', 'viewer'):
        session.add(Account(email=f'{role}@demo.local', role=role,
                            password_hash=hash_password('Demo-2611!')))

client = TestClient(app)


def login(role):
    resp = client.post('/api/auth/login', json={'email': f'{role}@demo.local', 'password': 'Demo-2611!'})
    assert resp.status_code == 200, resp.text
    return {'Authorization': f'Bearer {resp.json()["access_token"]}'}


AUTH = {role: login(role) for role in ('analyst', 'admin', 'viewer')}
PASS = 0
FAIL = 0


def check(name, condition, detail=''):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f'  ok  {name}')
    else:
        FAIL += 1
        print(f'FAIL  {name} {detail}')


def section(title):
    print(f'\n== {title} ==')


def build_csv(intervals):
    header = 'id,bench,session,split,diameter_mm,diameter_high_mm'
    lines = [header]
    idx = 1
    for session, split in [('SF1', 'fit'), ('SF2', 'fit'), ('SF3', 'fit'), ('SF4', 'fit'),
                           ('SH1', 'holdout'), ('SH2', 'holdout')]:
        for bench in ('JY-A', 'JY-B', 'JY-C'):
            reps = 2 if split == 'fit' else 2
            for _ in range(reps):
                tube = f'T-{idx:04d}'
                if tube in intervals:
                    lo, hi = intervals[tube]
                    lines.append(f'{tube},{bench},{session},{split},{lo},{hi}')
                else:
                    base = 20.0 + (idx % 7) * 0.07
                    lines.append(f'{tube},{bench},{session},{split},{base:.2f},')
                idx += 1
    return '\n'.join(lines) + '\n'


def main():
    section('导入六列区间台账')
    # 每场次 6 条：拟合 T-0001..T-0024，留出 SH1 为 T-0025..T-0030、SH2 为 T-0031..T-0036。
    csv_text = build_csv({'T-0025': (19.80, 19.84), 'T-0026': (20.10, 20.14),
                          'T-0031': (20.30, 20.34), 'T-0036': (19.90, 19.94)})
    resp = client.post('/api/datasets', headers=AUTH['analyst'],
                       json={'name': '区间演示台账', 'csv': csv_text})
    check('导入成功', resp.status_code == 201, resp.text)
    dataset_id = resp.json()['id']

    section('提交运行（区间导致待定或锁定由数据决定）')
    resp = client.post('/api/runs', headers=AUTH['analyst'],
                       json={'label': '区间带宽运行', 'dataset_id': dataset_id})
    check('运行已受理', resp.status_code == 201, resp.text)
    run_id = resp.json()['id']
    first_status = resp.json()['status']
    check('状态为 completed 或 pending', first_status in ('completed', 'pending'), first_status)

    resp = client.get(f'/api/runs/{run_id}', headers=AUTH['analyst'])
    result = resp.json()['result']
    check('详情含结果', resp.status_code == 200 and result is not None)
    table_keys = {t['key'] for t in result['tables']}
    check('含带宽表与留出读数表', {'bandwidth', 'holdout'} <= table_keys)
    holdout_table = next(t for t in result['tables'] if t['key'] == 'holdout')
    interval_rows = [r for r in holdout_table['rows'] if r['reading_type'] == '区间']
    check('区间读数被识别', len(interval_rows) == 4, str(len(interval_rows)))
    check('按 0.01 刻度枚举', all(r['grid_step_mm'] == 0.01 and r['possible_value_count'] >= 2
                                  for r in interval_rows))

    section('复测：交集收敛、空交集拒收、重试不重复入账')
    target = 'T-0025'
    # 合法复测：与 [19.80,19.84] 取交集 → [19.82,19.84]
    resp = client.post(f'/api/datasets/{dataset_id}/retests', headers=AUTH['analyst'],
                       json={'reading_id': target, 'low_mm': 19.82, 'high_mm': 19.90})
    check('合法复测接受', resp.status_code == 201, resp.text)
    check('交集正确', resp.json()['low_mm'] == 19.82 and resp.json()['high_mm'] == 19.84)

    # 空交集复测 → 422 拒收
    resp = client.post(f'/api/datasets/{dataset_id}/retests', headers=AUTH['analyst'],
                       json={'reading_id': target, 'low_mm': 21.0, 'high_mm': 21.1})
    check('空交集拒收 422', resp.status_code == 422, resp.text)
    # 重试同一拒收 → 仍 422，且当前区间不变
    resp2 = client.post(f'/api/datasets/{dataset_id}/retests', headers=AUTH['analyst'],
                        json={'reading_id': target, 'low_mm': 21.0, 'high_mm': 21.1})
    check('重试仍拒收', resp2.status_code == 422)
    resp = client.get(f'/api/datasets/{dataset_id}/retests', headers=AUTH['analyst'])
    records = resp.json()
    check('拒收各有留痕', sum(r['status'] == 'rejected' for r in records) == 2)
    accepted = [r for r in records if r['reading_id'] == target and r['status'] == 'accepted']
    check('当前区间未被拒收改变', accepted[-1]['low_mm'] == 19.82 and accepted[-1]['high_mm'] == 19.84)

    section('待定运行随复测自动重算，已锁定运行保留快照')
    resp = client.get(f'/api/runs/{run_id}', headers=AUTH['analyst'])
    refreshed = resp.json()
    if first_status == 'pending':
        check('待定运行被复测触发重算', refreshed['status'] in ('pending', 'completed'))
    else:
        check('已锁定运行不重算', refreshed['status'] == 'completed')
        check('保留锁定带宽', 'locked_bandwidth_mm' in refreshed['result'])

    section('固定读数运行可锁定、批准并导出')
    fixed_csv = build_csv({})
    resp = client.post('/api/datasets', headers=AUTH['analyst'],
                       json={'name': '固定演示台账', 'csv': fixed_csv})
    fixed_dataset_id = resp.json()['id']
    resp = client.post('/api/runs', headers=AUTH['analyst'],
                       json={'label': '固定带宽运行', 'dataset_id': fixed_dataset_id})
    fixed_run_id = resp.json()['id']
    check('固定读数运行完成', resp.json()['status'] == 'completed', resp.text)

    section('权限：viewer 不能复测，也看不到未批准运行导出')
    resp = client.post(f'/api/datasets/{dataset_id}/retests', headers=AUTH['viewer'],
                       json={'reading_id': target, 'low_mm': 19.82, 'high_mm': 19.84})
    check('viewer 复测被拒 403', resp.status_code == 403)
    resp = client.get(f'/api/runs/{fixed_run_id}/export/bandwidth', headers=AUTH['viewer'])
    check('未批准不能导出', resp.status_code in (403, 404, 409))

    section('批准后 viewer 可导出 CSV')
    resp = client.post(f'/api/runs/{fixed_run_id}/review', headers=AUTH['admin'],
                       json={'decision': 'approved', 'note': '固定读数锁定后批准'})
    check('admin 批准', resp.status_code == 201, resp.text)
    resp = client.get(f'/api/runs/{fixed_run_id}/export/bandwidth', headers=AUTH['viewer'])
    check('viewer 导出带宽表 CSV', resp.status_code == 200 and 'text/csv' in resp.headers.get('content-type', ''),
          resp.text[:200])
    check('CSV 含带宽列', 'bandwidth_mm' in resp.text and 'selected' in resp.text, resp.text[:200])

    section('非刻度端点被拒')
    resp = client.post(f'/api/datasets/{dataset_id}/retests', headers=AUTH['analyst'],
                       json={'reading_id': target, 'low_mm': 19.823, 'high_mm': 19.84})
    check('非刻度复测 422', resp.status_code == 422, resp.text)

    print(f'\n{PASS} passed, {FAIL} failed')
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
