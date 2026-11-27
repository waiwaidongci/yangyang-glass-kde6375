"""服务层测试：复测只重算待定运行，已锁定运行保留锁定那一刻的快照。"""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix='glass-svc-')
os.environ['DATABASE_URL'] = f'sqlite:///{_tmp}/svc.db'
os.environ['SEED_DEMO'] = 'false'

from src.config.database import Session  # noqa: E402
from migrations.bootstrap import bootstrap  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.models.run import Run  # noqa: E402
from src.schemas.retests import RetestCreate  # noqa: E402
from src.services.catalog import add_dataset  # noqa: E402
from src.services.retests import submit_retest  # noqa: E402
from src.utils.security import hash_password  # noqa: E402

bootstrap()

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


def rows_with(intervals):
    rows = []
    idx = 1
    for session, split in [('SF1', 'fit'), ('SF2', 'fit'), ('SF3', 'fit'), ('SF4', 'fit'),
                           ('SH1', 'holdout'), ('SH2', 'holdout')]:
        for bench in ('JY-A', 'JY-B', 'JY-C'):
            for _ in range(2):
                tube = f'T-{idx:04d}'
                if tube in intervals:
                    lo, hi = intervals[tube]
                    rows.append({'id': tube, 'bench': bench, 'session': session, 'split': split,
                                 'diameter_mm': lo, 'diameter_high_mm': hi})
                else:
                    base = 20.0 + (idx % 7) * 0.07
                    rows.append({'id': tube, 'bench': bench, 'session': session, 'split': split,
                                 'diameter_mm': round(base, 2), 'diameter_high_mm': None})
                idx += 1
    return rows


def main():
    with Session.begin() as session:
        analyst = Account(email='analyst@demo.local', role='analyst',
                          password_hash=hash_password('Demo-2611!'))
        session.add(analyst)
        session.flush()
        actor_id = analyst.id

        # 同一台账上先有一个固定读数运行（锁定），再把区间复测提交进来。
        wide = {'T-0025': (19.50, 20.50), 'T-0026': (19.60, 20.40),
                'T-0031': (19.70, 20.30), 'T-0036': (19.80, 20.20)}
        # 固定台账用于得到一个已锁定运行；区间台账是复测目标，二者同结构。
        fixed_ds = add_dataset(session, '固定台账', rows_with({}), actor_id)
        interval_ds = add_dataset(session, '区间台账', rows_with(wide), actor_id)
        session.flush()
        fixed_ds_id, interval_ds_id = fixed_ds.id, interval_ds.id

    from src.services.execution import calculate
    with Session() as session:
        from src.services.catalog import get_dataset
        fr = get_dataset(session, fixed_ds_id).rows
        ir = get_dataset(session, interval_ds_id).rows
        fixed_result, fixed_err = calculate(fr, {})
        pending_result, pending_err = calculate(ir, {})
        from src.constants.workflow import RunStatus
        # 把锁定运行也挂到区间台账上，验证同台账复测不会重算它。
        locked_run = Run(label='锁定运行', dataset_id=interval_ds_id, created_by=actor_id,
                         created_at='2026-11-27T00:00:00+00:00', settings={},
                         result=fixed_result, error=fixed_err, status=RunStatus.COMPLETED)
        pending_run = Run(label='待定运行', dataset_id=interval_ds_id, created_by=actor_id,
                          created_at='2026-11-27T00:00:00+00:00', settings={},
                          result=pending_result, error=pending_err, status=RunStatus.PENDING)
        session.add_all([locked_run, pending_run])
        session.commit()
        locked_id, pending_id = locked_run.id, pending_run.id
        locked_bandwidth = fixed_result['locked_bandwidth_mm']
        locked_snapshot = fixed_result['holdout_snapshot']

    section('复测只重算待定运行，锁定运行结果原样保留')
    with Session() as session:
        from src.services.catalog import get_dataset
        dataset = get_dataset(session, interval_ds_id)
        # 找一个有账号的 actor。
        actor = session.get(Account, actor_id)
        record, refreshed = submit_retest(
            session, dataset,
            RetestCreate(reading_id='T-0025', low_mm=19.90, high_mm=20.10), actor)
        check('复测被接受', record['status'] == 'accepted')
        statuses = {item['run_id']: item for item in refreshed}
        check('待定运行被重算', statuses[pending_id]['refreshed'] is True)
        check('锁定运行未重算', statuses[locked_id]['refreshed'] is False)

        stored_locked = session.get(Run, locked_id)
        stored_pending = session.get(Run, pending_id)
        check('锁定运行带宽保持锁定那一刻',
              stored_locked.result['locked_bandwidth_mm'] == locked_bandwidth)
        check('锁定运行区间快照不变',
              stored_locked.result['holdout_snapshot'] == locked_snapshot)
        check('锁定运行状态仍 completed', stored_locked.status == RunStatus.COMPLETED)
        check('待定运行仍为 pending（区间仍宽）', stored_pending.status == RunStatus.PENDING)

    section('拒收复测不改变任何运行与区间')
    with Session() as session:
        from src.services.catalog import get_dataset
        dataset = get_dataset(session, interval_ds_id)
        actor = session.get(Account, actor_id)
        before_rows = [dict(r) for r in dataset.rows]
        try:
            submit_retest(session, dataset,
                          RetestCreate(reading_id='T-0025', low_mm=30.0, high_mm=30.5), actor)
            check('空交集应抛 422', False)
        except Exception as exc:
            check('空交集抛错并拒收', getattr(exc, 'status_code', None) == 422, str(exc))
        session.rollback()
        after = get_dataset(session, interval_ds_id)
        check('台账区间未被拒收改变',
              [r['diameter_mm'] for r in after.rows] == [r['diameter_mm'] for r in before_rows])

    print(f'\n{PASS} passed, {FAIL} failed')
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
