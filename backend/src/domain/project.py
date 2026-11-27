"""共享台账、运行和复核入口使用的玻璃吹管领域接口。"""

import math

import numpy as np

from .holdout import evaluate_holdout, holdout_readings as build_readings, intersect_interval
from .kde import GaussianKDE, select_bandwidth
from .measurements import DATASET_NAME, DIAMETER_MAX, DIAMETER_MIN, FIELDS, HOLDOUT_HIGH_FIELD
from .measurements import demo_rows, normalize_rows
from .modes import find_turning_points, mode_evidence
from .reporting import audit_table, bandwidth_table, density_table, holdout_table, modes_table
from .reporting import sessions_table, tolerance_table
from .scales import interval_midpoint


SPEC = {
    'columns': list(FIELDS),
    'extended_columns': list(FIELDS) + [HOLDOUT_HIGH_FIELD],
    'fields': {**FIELDS, HOLDOUT_HIGH_FIELD: '留出区间上界（mm，仅 holdout 可填，缺省为固定读数）'},
    'holdout_grid_step_mm': 0.01,
    'settings': [
        {'key': 'bandwidth_min_mm', 'label': '候选带宽下限（mm）', 'default': 0.05, 'min': 0.03, 'max': 4, 'step': 0.01},
        {'key': 'bandwidth_max_mm', 'label': '候选带宽上限（mm）', 'default': 1.5, 'min': 0.03, 'max': 4, 'step': 0.01},
        {'key': 'tolerance_lower_mm', 'label': '内口径公差下限（mm）', 'default': 18.9, 'min': DIAMETER_MIN,
         'max': DIAMETER_MAX, 'step': 0.01},
        {'key': 'tolerance_upper_mm', 'label': '内口径公差上限（mm）', 'default': 21.55, 'min': DIAMETER_MIN,
         'max': DIAMETER_MAX, 'step': 0.01},
    ],
    'modules': {'datasets': '测径台账', 'runs': '带宽与公差设置', 'results': '峰谷与公差报告', 'reviews': '复查交班'},
    'limitation': '仅分析这批内口径。固定留出读数直接评分；区间留出读数按 0.01 mm 刻度枚举，'
                  '同一组可能读数上比较候选，全部取值选中同一带宽才锁定，否则待定等待复测。'
                  '最终密度使用全批测件，峰位随带宽变化，公差概率供测径复查。',
    'dataset_name': DATASET_NAME,
    'recommendation': '核对留出场次、区间刻度和带宽锁定状态，再按分台公差尾部、峰谷位置安排测径复测。',
}


def _settings(values):
    parameters = {item['key']: item for item in SPEC['settings']}
    if not isinstance(values, dict) or values.keys() - parameters.keys():
        raise ValueError('检测到未定义的测径运行参数')
    checked = {}
    for key, parameter in parameters.items():
        value = values.get(key, parameter['default'])
        if type(value) not in (int, float) or not math.isfinite(value) or not parameter['min'] <= value <= parameter['max']:
            raise ValueError(f'{parameter["label"]}须为 {parameter["min"]:g} 至 {parameter["max"]:g} 的有限数值')
        checked[key] = float(value)
    if checked['bandwidth_min_mm'] >= checked['bandwidth_max_mm']:
        raise ValueError('候选带宽下限须小于上限')
    if checked['tolerance_lower_mm'] >= checked['tolerance_upper_mm']:
        raise ValueError('内口径公差下限须小于上限')
    return checked


def _build_fit_arrays(rows):
    """返回 (全台账代表口径, 拟合口径)。

    拟合读数必为固定值；区间留出读数用 0.01 mm 刻度中点作为锁定后报告 KDE
    的代表口径，避免用区间下界带来的系统性偏差。
    """
    fit = np.array([row['diameter_mm'] for row in rows if row['split'] == 'fit'])
    samples = np.array([
        row['diameter_mm'] if row['diameter_high_mm'] is None
        else interval_midpoint(row['diameter_mm'], row['diameter_high_mm'])
        for row in rows
    ])
    return samples, fit


def select_for_rows(rows, checked):
    """按台账的固定/区间留出读数选择带宽，返回选择结论与留出读数快照。"""
    _, fit = _build_fit_arrays(rows)
    readings = build_readings(rows)
    if all(not reading.is_interval for reading in readings):
        # 全部固定读数：沿用原等对数网格评分，保证旧台账结果逐位不变。
        holdout = np.array([reading.low for reading in readings])
        candidates, chosen_index = select_bandwidth(
            fit, holdout, checked['bandwidth_min_mm'], checked['bandwidth_max_mm'])
        return {
            'candidates': candidates, 'chosen_index': chosen_index, 'locked': True,
            'assignment_count': 1, 'score_extrema': [
                {'bandwidth_mm': item.bandwidth,
                 'best_mean_log_density': item.mean_log_density,
                 'worst_mean_log_density': item.mean_log_density}
                for item in candidates
            ],
            'interval_count': 0, 'fixed_count': len(readings), 'bandwidths': None,
        }, readings
    outcome = evaluate_holdout(fit, readings, checked['bandwidth_min_mm'], checked['bandwidth_max_mm'])
    return outcome, readings


def analyze(rows, settings):
    checked = _settings(settings)
    rows = normalize_rows(rows)
    samples, _ = _build_fit_arrays(rows)
    selection, readings = select_for_rows(rows, checked)
    candidates = selection['candidates']
    chosen_index = selection['chosen_index']
    lower, upper = checked['tolerance_lower_mm'], checked['tolerance_upper_mm']

    tables = [
        bandwidth_table(candidates, chosen_index, selection),
        holdout_table(readings, selection),
    ]

    if not selection['locked']:
        # 待定：不锁定带宽，也不产出依赖带宽的峰谷/公差结论。
        return {
            'status': 'pending',
            'summary': (
                f"留出读数含 {selection['interval_count']} 条区间，联合取值 "
                f"{selection['assignment_count']} 组未共同选中同一带宽，带宽待定。"
                '请对区间读数安排复测，复测区间与当前区间取交集后重新评估。'
            ),
            'metrics': {
                '本批测件数': len(rows), '带宽锁定状态': '待定',
                '区间留出读数条数': selection['interval_count'],
                '固定留出读数条数': selection['fixed_count'],
                '联合取值组数': selection['assignment_count'],
            },
            'tables': tables + [
                sessions_table(rows),
                audit_table(rows, checked, candidates, chosen_index, None, selection),
            ],
            'warnings': ['区间留出读数的可能取值未就带宽达成一致，本次运行待定，复测收敛后再锁定。'],
            'holdout_snapshot': [reading.as_dict() for reading in readings],
        }

    chosen = candidates[chosen_index]
    model = GaussianKDE(samples, chosen.bandwidth)
    points, grid_spacing = find_turning_points(model)
    modes = mode_evidence(model, points, lower, upper)
    tolerance = tolerance_table(rows, model, lower, upper, readings)
    aggregate = tolerance['rows'][0]
    highest = max(tolerance['rows'][1:], key=lambda row: row['outside_pct'])
    warnings = []
    if selection['interval_count']:
        warnings.append(
            f"区间留出读数按 0.01 mm 刻度枚举 {selection['assignment_count']} 组联合取值，"
            '每组取值都选中同一带宽后锁定；报告密度仍以全台账固定口径重拟合。'
        )
    else:
        warnings.append('留出场次参与了带宽选择。最终概率和峰谷使用全台账重拟合，留出实测比例仅供对照。')
    if chosen_index in (0, len(candidates) - 1):
        warnings.append('最优候选落在带宽范围边界，可调整候选范围再核对峰谷和尾部。')
    if len(modes) > 1 and min(row['valley_depth_pct'] for row in modes) < 10:
        warnings.append('有相邻峰的谷深不足峰高的 10%，请结合分台测径记录复查。')
    if any(point.is_peak and point.flat_width is not None for point in points):
        warnings.append('有数值平顶的峰，以平顶区间中点作为报告峰位。')
    bench_summary = f'分台中 {highest["bench"]} 的估计超差质量最高'
    if highest['below_pct'] != highest['above_pct']:
        side = '下侧' if highest['below_pct'] > highest['above_pct'] else '上侧'
        bench_summary += f'，主要在{side}'
    return {
        'status': 'completed',
        'summary': (
            f'以 {sum(row["split"] == "fit" for row in rows)} 条拟合测件建模，用 '
            f'{len(readings)} 条留出测件（{selection["interval_count"]} 条区间）选出 '
            f'{chosen.bandwidth:.3g} mm 带宽，{selection["assignment_count"]} 组联合取值一致锁定。'
            f'全台账重拟合检出 {len(modes)} 个密度峰，{lower:g}–{upper:g} mm 之外的估计质量为 '
            f'{aggregate["outside_pct"]:.2f}%。{bench_summary}。'
        ),
        'metrics': {
            '本批测件数': len(rows), '入选带宽（mm）': chosen.bandwidth,
            '入选留出平均对数密度': chosen.mean_log_density, '检出密度峰数': len(modes),
            '估计超差质量（%）': aggregate['outside_pct'],
            '带宽锁定状态': '已锁定', '区间留出读数条数': selection['interval_count'],
            '联合取值组数': selection['assignment_count'],
        },
        'tables': [
            tolerance, modes_table(modes), tables[0], density_table(model, points, lower, upper),
            audit_table(rows, checked, candidates, chosen_index, grid_spacing, selection),
            sessions_table(rows), tables[1],
        ],
        'warnings': warnings,
        # 锁定那一刻的区间快照：锁定后再到的复测不改变本次运行结果。
        'holdout_snapshot': [reading.as_dict() for reading in readings],
        'locked_bandwidth_mm': chosen.bandwidth,
    }


def apply_retest(rows, reading_id, retest_low, retest_high=None):
    """对一条留出读数应用复测，返回 (新台账行列表, 交集读数)。

    并发复测与当前区间取交集；交集为空时抛出 ValueError，由服务层记录拒收。
    入参为已规范化台账行（含 diameter_high_mm），直接按当前区间求交。
    """
    readings = build_readings(rows)
    current = next((item for item in readings if item.reading_id == reading_id), None)
    if current is None:
        raise LookupError(f'找不到留出测件 {reading_id}')
    updated = intersect_interval(current, retest_low, retest_high)
    new_rows = [dict(row) for row in rows]
    for row in new_rows:
        if row['id'] == reading_id:
            row['diameter_mm'] = updated.low
            row['diameter_high_mm'] = updated.high
    return new_rows, updated
