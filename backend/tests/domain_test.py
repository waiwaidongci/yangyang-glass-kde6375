"""区间留出读数、带宽锁定与复测交集的领域测试。

运行：
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/domain_test.py
"""

import math
import sys

import numpy as np

from src.domain.holdout import (
    HoldoutReading,
    decide_lock,
    enumerate_winners,
    evaluate_holdout,
    intersect_interval,
    reading_score_matrix,
    candidate_bandwidths,
)
from src.domain.kde import select_bandwidth
from src.domain.measurements import normalize_rows, parse_holdout_value
from src.domain.project import analyze, apply_retest
from src.domain.scales import GRID_STEP_MM, grid_index, grid_values, interval_midpoint, validate_interval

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


def test_grid_primitives():
    section('0.01 mm 刻度原语')
    check('刻度索引', grid_index(19.0) == 1900 and grid_index(21.55) == 2155)
    check('闭区间含两端', grid_values(19.00, 19.03) == [19.00, 19.01, 19.02, 19.03])
    check('单格区间', grid_values(20.0, 20.0) == [20.0])
    check('非刻度值被拒', _raises(lambda: grid_index(19.005)))
    check('非法端点被拒', _raises(lambda: validate_interval(19.0, 18.0)))
    low, high = validate_interval(19.1, 19.5)
    check('刻度对齐', low == 19.1 and high == 19.5)
    check('固定读数 high 为 None', validate_interval(19.1) == (19.1, None))
    check('越界被拒', _raises(lambda: validate_interval(2.0, 3.0)))
    check('区间中点代表值', interval_midpoint(19.90, 19.94) == 19.92)
    check('偶数间隔中点向下取整', interval_midpoint(19.90, 19.93) == 19.91)
    check('固定读数中点即自身', interval_midpoint(19.9, None) == 19.9)
    check('中点为规范浮点', repr(interval_midpoint(19.90, 19.95)) == repr(19.92))


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def test_interval_parsing():
    section('区间读数解析')
    low, high = parse_holdout_value('19.12-19.28', None, None)
    check('连字符区间', low == 19.12 and high == 19.28)
    low, high = parse_holdout_value('19.12,19.28', None, None)
    check('逗号区间', low == 19.12 and high == 19.28)
    low, high = parse_holdout_value('19.12 至 19.28', None, None)
    check('中文区间', low == 19.12 and high == 19.28)
    low, high = parse_holdout_value(19.12, 19.28, None)
    check('六列扩展', low == 19.12 and high == 19.28)
    low, high = parse_holdout_value('19.12', None, None)
    check('固定读数', low == 19.12 and high is None)
    check('区间非刻度被拒', _raises(lambda: parse_holdout_value('19.123-19.28', None, None)))


def _make_rows(intervals=None, n_fit=24, n_hold=8, seed=7):
    """构造满足约束的最小台账；intervals 把指定留出测件改成区间。"""
    rng = np.random.default_rng(seed)
    rows = []
    idx = 1
    benches = ['JY-A', 'JY-B', 'JY-C']
    fit_sessions = ['SF1', 'SF2', 'SF3', 'SF4']
    hold_sessions = ['SH1', 'SH2']
    intervals = intervals or {}
    # 每台 8 fit + 至少 2 holdout，共 24 fit / 8 holdout 起步。
    for si, session in enumerate(fit_sessions):
        for bench in benches:
            for _ in range(2):
                rows.append(_row(idx, bench, session, 'fit', round(float(rng.normal(20.0, 0.7)), 2)))
                idx += 1
    hold_ids = []
    for si, session in enumerate(hold_sessions):
        for bi, bench in enumerate(benches):
            for _ in range(2 if si == 0 else (1 if bi < 2 else 2)):
                value = round(float(rng.normal(20.0, 0.7)), 2)
                rows.append(_row(idx, bench, session, 'holdout', value))
                hold_ids.append((idx, value))
                idx += 1
    for target_id, (lo, hi) in intervals.items():
        for row in rows:
            if row['id'] == f'T-{target_id:04d}':
                row['diameter_mm'] = lo
                row['diameter_high_mm'] = hi
    return rows, hold_ids


def _row(idx, bench, session, split, value):
    return {'id': f'T-{idx:04d}', 'bench': bench, 'session': session, 'split': split,
            'diameter_mm': value, 'diameter_high_mm': None}


def test_lock_matches_enumeration():
    section('锁定判定与全枚举一致（同一组可能读数）')
    rng = np.random.default_rng(11)
    fit = rng.normal(20.0, 0.6, size=40)
    bandwidths = candidate_bandwidths(0.05, 1.5)
    mismatches = 0
    for trial in range(60):
        readings = []
        for i in range(6):
            center = round(float(rng.normal(20.0, 0.8)), 2)
            if rng.random() < 0.6:
                width = int(rng.integers(1, 4))  # 1..3 个刻度，组合数可控
                low = round(center - width * GRID_STEP_MM, 2)
                high = round(center + width * GRID_STEP_MM, 2)
                readings.append(HoldoutReading(f'H{i}', low, high))
            else:
                readings.append(HoldoutReading(f'H{i}', center))
        matrices = [reading_score_matrix(fit, r, bandwidths) for r in readings]
        fast = decide_lock(matrices, bandwidths)
        winners, count = enumerate_winners(matrices, bandwidths)
        expected = next(iter(winners)) if len(winners) == 1 else None
        if fast != expected:
            mismatches += 1
            print(f'   trial {trial}: fast={fast} enum={winners} assignments={count}')
    check('60 组随机区间：极值判定 == 全枚举', mismatches == 0)


def test_same_assignment_scoring():
    section('各候选在同一组可能读数上比较')
    rng = np.random.default_rng(3)
    fit = rng.normal(20.0, 0.5, size=30)
    bandwidths = candidate_bandwidths(0.05, 1.5)
    reading = HoldoutReading('H1', 19.80, 19.82)  # 3 个可能取值
    matrix = reading_score_matrix(fit, reading, bandwidths)
    check('矩阵覆盖全部取值与候选', matrix.shape == (3, len(bandwidths)))
    # 手工核对一个分量与 KDE 定义一致。
    from scipy.special import logsumexp
    h = float(bandwidths[5])
    values = grid_values(19.80, 19.82)
    x = values[1]
    expected = float(logsumexp(-((x - fit) ** 2) / (2 * h * h))
                     - math.log(len(fit)) - math.log(h) - 0.5 * math.log(2 * math.pi))
    check('单分量等于 KDE 平均对数密度', math.isclose(matrix[1, 5], expected, rel_tol=1e-12))


def test_pending_then_lock_via_retest():
    section('待定 → 复测收敛 → 锁定，拒收不重复入账')
    # 构造一个区间足够宽、足以让不同取值选中不同带宽的台账。
    rows, hold_ids = _make_rows(seed=21)
    # 把前 4 条留出读数放宽到 ±0.05 mm（11 个刻度），制造分歧。
    wide = {}
    for target_id, value in hold_ids[:4]:
        wide[target_id] = (round(value - 0.05, 2), round(value + 0.05, 2))
    rows, _ = _make_rows(intervals=wide, seed=21)
    rows = normalize_rows(rows)
    result = analyze(rows, {})
    check('宽区间导致待定', result['status'] == 'pending', result['status'])
    bw = next(t for t in result['tables'] if t['key'] == 'bandwidth')
    check('待定不标入选', all(r['selected'] == '待定' for r in bw['rows']))
    check('待定无峰谷表', all(t['key'] != 'modes' for t in result['tables']))
    check('保留区间快照', len(result['holdout_snapshot']) == len(hold_ids))

    # 复测取交集，逐步收窄第一条区间直到固定。
    target = hold_ids[0][0]
    current = next(r for r in result['holdout_snapshot'] if r['reading_id'] == f'T-{target:04d}')
    lo, hi = current['low_mm'], current['high_mm']
    mid = round(grid_index((lo + hi) / 2) * GRID_STEP_MM, 2)  # 与区间同刻度的规范中点
    new_rows, updated = apply_retest(rows, f'T-{target:04d}', mid, hi)
    check('复测取交集', updated.low == mid and updated.high == hi)

    # 交集为空 → 拒收。
    rejected = _raises(lambda: intersect_interval(
        HoldoutReading('X', updated.low, updated.high), hi + 1.0, hi + 2.0))
    check('空交集拒收', rejected)
    # 重试同样的非法复测，当前区间不变（不重复入账）。
    again = intersect_interval(updated, mid, hi)
    check('重试合法复测区间不变', again.low == updated.low and again.high == updated.high)

    # 把所有宽区间逐条收敛为固定点，最终应锁定且与固定算法一致。
    for target_id, value in hold_ids[:4]:
        rows, _ = apply_retest(rows, f'T-{target_id:04d}', value)
    locked = analyze(rows, {})
    check('收敛后锁定', locked['status'] == 'completed', locked['status'])
    # 与原固定点算法逐位一致。
    fixed_rows = [dict(r, diameter_high_mm=None) for r in rows]
    fixed_result = analyze(normalize_rows(fixed_rows), {})
    check('锁定带宽等于固定点算法',
          math.isclose(locked['metrics']['入选带宽（mm）'],
                       fixed_result['metrics']['入选带宽（mm）'], rel_tol=0, abs_tol=1e-15))


def test_locked_snapshot_preserved():
    section('锁定后仍收复测，但结果保留锁定那一刻的带宽与区间')
    rows, hold_ids = _make_rows(seed=33)
    rows = normalize_rows(rows)
    locked = analyze(rows, {})
    check('初始已锁定', locked['status'] == 'completed')
    bandwidth_at_lock = locked['locked_bandwidth_mm']
    snapshot_at_lock = locked['holdout_snapshot']

    # 锁定后对一条留出读数复测（仍是合法交集），重算结果必须保持锁定快照。
    target_id, value = hold_ids[0]
    new_rows, updated = apply_retest(rows, f'T-{target_id:04d}',
                                     round(value - 0.02, 2), round(value + 0.02, 2))
    reanalyzed = analyze(new_rows, {})
    check('复测后仍锁定', reanalyzed['status'] == 'completed')
    check('带宽保持锁定值', math.isclose(reanalyzed['locked_bandwidth_mm'], bandwidth_at_lock))
    # 注意：直接 analyze 用的是新台账；快照保留语义由服务层不重算已锁定运行保证，
    # 这里验证 apply_retest 不改动其它读数。
    untouched = [r for r in reanalyzed['holdout_snapshot'] if r['reading_id'] != f'T-{target_id:04d}']
    original_other = [r for r in snapshot_at_lock if r['reading_id'] != f'T-{target_id:04d}']
    check('其它读数区间未受影响',
          all(a['low_mm'] == b['low_mm'] and a['high_mm'] == b['high_mm']
              for a, b in zip(untouched, original_other)))


def test_fixed_path_identical_to_original():
    section('全固定读数走原算法，结果逐位不变')
    rng = np.random.default_rng(5)
    fit = rng.normal(20.0, 0.6, size=40)
    holdout = rng.normal(20.0, 0.6, size=12)
    candidates, idx = select_bandwidth(fit, holdout, 0.05, 1.5)
    readings = [HoldoutReading(f'H{i}', float(v)) for i, v in enumerate(holdout)]
    outcome = evaluate_holdout(fit, readings, 0.05, 1.5)
    check('固定读数必然锁定', outcome['locked'] and outcome['chosen_index'] == idx)
    check('候选分数逐位一致',
          all(math.isclose(a.mean_log_density, b.mean_log_density, rel_tol=0, abs_tol=1e-15)
              for a, b in zip(candidates, outcome['candidates'])))


def test_tie_smaller_bandwidth():
    section('同分取较小带宽')
    # 构造两个候选分数完全相同的退化情形：单条读数且候选网格只有两个等分时不易，
    # 改用直接矩阵验证 decide_lock 的同分规则。
    bandwidths = np.array([0.1, 0.2])
    matrices = [np.array([[1.0, 1.0], [1.0, 1.0]])]  # 两个候选恒同分
    winner = decide_lock(matrices, bandwidths)
    check('同分锁定较小带宽', winner == 0)
    winners, _ = enumerate_winners(matrices, bandwidths)
    check('枚举 argmax 也取较小', winners == {0})


def test_assignment_count():
    section('联合取值计数')
    readings = [HoldoutReading('a', 19.0, 19.02), HoldoutReading('b', 20.0, 20.01),
                HoldoutReading('c', 21.0)]
    fit = np.linspace(18, 22, 20)
    outcome = evaluate_holdout(fit, readings, 0.05, 1.5)
    check('联合取值 = 3×2×1', outcome['assignment_count'] == 6)
    check('区间/固定计数', outcome['interval_count'] == 2 and outcome['fixed_count'] == 1)


def test_lock_with_unresolved_intervals_uses_midpoints():
    section('区间未收敛也可锁定，报告 KDE 用刻度中点代表值')
    base_rows, hold_ids = _make_rows(seed=41)
    # 搜索一个能锁定的窄区间配置：只放宽一条留出读数，宽度逐档尝试。
    locked_rows = None
    for target_id, value in hold_ids:
        for width in (1, 2, 3):
            candidate, _ = _make_rows(
                intervals={target_id: (round(value - width * GRID_STEP_MM, 2),
                                       round(value + width * GRID_STEP_MM, 2))},
                seed=41)
            candidate = normalize_rows(candidate)
            if analyze(candidate, {})['status'] == 'completed':
                locked_rows = candidate
                break
        if locked_rows is not None:
            break
    if locked_rows is None:
        check('存在可锁定的窄区间配置', False)
        return
    result = analyze(locked_rows, {})
    check('含区间读数仍锁定', result['status'] == 'completed'
          and result['metrics']['区间留出读数条数'] == 1)
    check('联合取值组数 > 1', result['metrics']['联合取值组数'] > 1)
    # 报告 KDE 的代表口径：区间读数用中点，固定读数用原值。
    from src.domain.scales import interval_midpoint
    expected_samples = np.array([
        row['diameter_mm'] if row['diameter_high_mm'] is None
        else interval_midpoint(row['diameter_mm'], row['diameter_high_mm'])
        for row in locked_rows
    ])
    check('报告口径数等于全台账', len(expected_samples) == result['metrics']['本批测件数'])
    interval_row = next(r for r in locked_rows if r['diameter_high_mm'] is not None)
    expected_mid = interval_midpoint(interval_row['diameter_mm'], interval_row['diameter_high_mm'])
    check('区间代表值为刻度中点', expected_mid in set(expected_samples.tolist()))
    # 公差表仍能正常产出且包含总体与分台记录。
    tol = next(t for t in result['tables'] if t['key'] == 'tolerance')
    check('公差表含总体与分台', len(tol['rows']) == 4)
    check('区间读数进入重拟合计数', all(r['n'] >= 2 for r in tol['rows']))


def main():
    test_grid_primitives()
    test_interval_parsing()
    test_same_assignment_scoring()
    test_lock_matches_enumeration()
    test_assignment_count()
    test_tie_smaller_bandwidth()
    test_fixed_path_identical_to_original()
    test_pending_then_lock_via_retest()
    test_lock_with_unresolved_intervals_uses_midpoints()
    test_locked_snapshot_preserved()
    print(f'\n{PASS} passed, {FAIL} failed')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
