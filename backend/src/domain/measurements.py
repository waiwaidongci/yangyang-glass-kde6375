"""吹管测径台账与按场次留出的输入约束。"""

import math
import re
from collections import Counter
from random import Random

from .scales import grid_index, validate_interval


FIELDS = {
    'id': '吹管测件编号',
    'bench': '测径台',
    'session': '采样场次',
    'split': '拟合或留出（fit / holdout）',
    'diameter_mm': '吹管内口径（mm）',
}
# 区间留出读数的可选第二列，缺省时全部读数按固定点处理，保持旧台账兼容。
HOLDOUT_HIGH_FIELD = 'diameter_high_mm'
EXTENDED_FIELDS = {**FIELDS, HOLDOUT_HIGH_FIELD: '留出区间上界（mm，仅 holdout 可填）'}
DEMO_SEED = 261138
DATASET_NAME = '涧焰吹管口径_2026-11-25.csv'
DIAMETER_MIN = 5.0
DIAMETER_MAX = 60.0
MAX_ROWS = 5000
MIN_FIT = 16
MIN_HOLDOUT = 8
IDENTIFIER = re.compile(r'[^\W_][\w-]*')
INTERVAL_CELL = re.compile(r'^\s*([^,;\s][^,;]*?)\s*(?:,|;|~|至|—|–|-)\s*([^,;\s][^,;]*?)\s*$')


def demo_rows():
    rng = Random(DEMO_SEED)
    benches = (('JY-A', 4, -0.05), ('JY-B', 3, 0.02), ('JY-C', 2, 0.08))
    sessions = ('S0720', 'S0740', 'S0800', 'S0820', 'S0840', 'S0900', 'S0920', 'S0940')
    rows = []
    for session_index, session in enumerate(sessions):
        session_shift = rng.uniform(-0.05, 0.05)
        for bench, narrow_count, bench_shift in benches:
            sizes = [0] * narrow_count + [1] * (6 - narrow_count)
            rng.shuffle(sizes)
            for size in sizes:
                center, spread = ((18.98, 0.20), (21.32, 0.25))[size]
                rows.append({
                    'id': f'JW-20261125-{len(rows) + 1:04d}',
                    'bench': bench,
                    'session': session,
                    'split': 'fit' if session_index < 6 else 'holdout',
                    'diameter_mm': round(rng.gauss(center + bench_shift + session_shift, spread), 2),
                })
    return rows


def _identifier(value, field, line, max_length):
    if isinstance(value, str):
        value = value.strip()
        if len(value) <= max_length and IDENTIFIER.fullmatch(value):
            return value
    raise ValueError(f'第 {line} 行{FIELDS[field]}应为 1 至 {max_length} 位文字、数字、下划线或连字符，且以文字或数字开头')


def _finite_diameter(raw_value, line):
    try:
        if type(raw_value) not in (str, int, float):
            raise ValueError
        diameter = float(raw_value)
        if not math.isfinite(diameter) or not DIAMETER_MIN <= diameter <= DIAMETER_MAX:
            raise ValueError
    except (ValueError, OverflowError) as error:
        raise ValueError(f'第 {line} 行内口径须为 {DIAMETER_MIN:g} 至 {DIAMETER_MAX:g} mm 的有限数值') from error
    return diameter


def parse_holdout_value(raw_value, raw_high, line):
    """解析一条留出读数，返回 (low, high)；high 为 None 表示固定读数。

    支持两种区间写法：

    - 扩展六列台账：``diameter_mm`` 填下界，``diameter_high_mm`` 填上界；
    - 五列台账单元格内区间：``"19.12-19.28"``、``"19.12,19.28"``、
      ``"19.12~19.28"``、``"19.12 至 19.28"`` 等。

    区间端点必须落在 0.01 mm 刻度上；拟合读数不允许使用区间。
    """
    if raw_high is not None and str(raw_high).strip() != '':
        low = _finite_diameter(raw_value, line)
        high = _finite_diameter(raw_high, line)
        return validate_interval(low, high)

    if isinstance(raw_value, str):
        text = raw_value.strip().removeprefix('[').removesuffix(']')
        match = INTERVAL_CELL.match(text)
        if match:
            low = _finite_diameter(match.group(1), line)
            high = _finite_diameter(match.group(2), line)
            return validate_interval(low, high)

    low = _finite_diameter(raw_value, line)
    # 固定读数同样要求落在刻度上，与仪器 0.01 mm 分辨率一致。
    grid_index(low)
    return low, None


def normalize_rows(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError('台账没有测径记录')
    if len(rows) > MAX_ROWS:
        raise ValueError(f'单个测径台账最多 {MAX_ROWS} 行')

    seen = set()
    session_splits = {}
    bench_splits = Counter()
    split_counts = Counter()
    normalized = []
    for line, row in enumerate(rows, start=2):
        if not isinstance(row, dict) or row.keys() not in (FIELDS.keys(), EXTENDED_FIELDS.keys()):
            raise ValueError('第 %d 行字段必须为 ' % line + '、'.join(FIELDS)
                             + f'；区间台账可追加 {HOLDOUT_HIGH_FIELD} 列')
        tube_id = _identifier(row['id'], 'id', line, 64)
        if tube_id in seen:
            raise ValueError(f'第 {line} 行测件编号 {tube_id} 重复，每根吹管只应提供一次测量')
        seen.add(tube_id)
        bench = _identifier(row['bench'], 'bench', line, 24)
        session = _identifier(row['session'], 'session', line, 32)
        raw_split = row['split']
        split = raw_split.strip() if isinstance(raw_split, str) else ''
        if split not in ('fit', 'holdout'):
            raise ValueError(f'第 {line} 行采样用途须填 fit 或 holdout')
        if session_splits.setdefault(session, split) != split:
            raise ValueError(f'采样场次 {session} 同时出现在拟合和留出中，请整场分组')
        raw_high = row.get(HOLDOUT_HIGH_FIELD)
        if split == 'fit' and raw_high is not None and str(raw_high).strip() != '':
            raise ValueError(f'第 {line} 行拟合读数必须固定，不允许填写区间上界')
        low, high = parse_holdout_value(row['diameter_mm'], raw_high, line)
        if split == 'fit' and high is not None:
            raise ValueError(f'第 {line} 行拟合读数必须固定，不允许使用区间')
        normalized.append({
            'id': tube_id, 'bench': bench, 'session': session, 'split': split,
            'diameter_mm': low,
            'diameter_high_mm': high,
        })
        bench_splits[bench, split] += 1
        split_counts[split] += 1

    if split_counts['fit'] < MIN_FIT or split_counts['holdout'] < MIN_HOLDOUT:
        raise ValueError(f'至少需要 {MIN_FIT} 条拟合测量和 {MIN_HOLDOUT} 条留出测量')
    for bench in sorted({row['bench'] for row in normalized}):
        if bench_splits[bench, 'fit'] < 4 or bench_splits[bench, 'holdout'] < 2:
            raise ValueError(f'测径台 {bench} 至少需要 4 条拟合测量和 2 条留出测量')
    return sorted(normalized, key=lambda row: row['id'])
