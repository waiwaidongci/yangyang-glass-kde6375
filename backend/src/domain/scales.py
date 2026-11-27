"""留出区间读数的刻度原语：0.01 mm 分辨率、网格枚举与区间校验。

独立成叶模块，避免 holdout 与 measurements 之间的循环导入。
口径物理范围与 measurements.DIAMETER_* 保持同一常量。
"""

import math

DIAMETER_MIN = 5.0
DIAMETER_MAX = 60.0

# 仪器分辨率：区间读数只能按 0.01 mm 刻度取值。
GRID_STEP_MM = 0.01
# 对数密度同分判定的相对容差，避免浮点舍入制造本不存在的同分/不同分。
SCORE_EPSILON = 1e-12
# 刻度索引的判定容差（单位：个刻度），吸收 0.01 的二进制表示误差。
INDEX_EPSILON = 1e-6


def grid_index(value):
    """把一个口径值换算到 0.01 mm 刻度索引，并校验它确实落在刻度上。"""
    if not math.isfinite(value):
        raise ValueError('区间端点须为有限数值')
    index = round(value / GRID_STEP_MM)
    if abs(value - index * GRID_STEP_MM) > INDEX_EPSILON * GRID_STEP_MM:
        raise ValueError(f'区间端点须落在 {GRID_STEP_MM:g} mm 刻度上：{value:g}')
    return index


def grid_values(low, high):
    """闭区间 [low, high] 内 0.01 mm 刻度上的全部可能读数。"""
    start = grid_index(low)
    stop = grid_index(high)
    if stop < start:
        raise ValueError('区间下限不能大于上限')
    return [index * GRID_STEP_MM for index in range(start, stop + 1)]


def validate_interval(low, high=None):
    """校验一条区间读数并返回刻度对齐后的 (low, high)。

    刻度对齐后 round 回两位小数，得到与录入 ``19.90`` 相同的规范浮点，
    避免 1990×0.01 的二进制尾差改变台账 SHA-256。
    """
    low_index = grid_index(low)
    low_value = round(low_index * GRID_STEP_MM, 2)
    if not DIAMETER_MIN <= low_value <= DIAMETER_MAX:
        raise ValueError(f'区间读数须在 {DIAMETER_MIN:g} 至 {DIAMETER_MAX:g} mm 内')
    if high is None:
        return low_value, None
    high_index = grid_index(high)
    if high_index < low_index:
        raise ValueError('区间下限不能大于上限')
    high_value = round(high_index * GRID_STEP_MM, 2)
    if not DIAMETER_MIN <= high_value <= DIAMETER_MAX:
        raise ValueError(f'区间读数须在 {DIAMETER_MIN:g} 至 {DIAMETER_MAX:g} mm 内')
    return low_value, high_value


def interval_midpoint(low, high):
    """区间读数在 0.01 mm 刻度上的代表值（中点）。

    带宽可能在区间尚未复测收敛时就锁定，报告 KDE 仍需要一个确定口径。
    取刻度索引中点；刻度数为偶数个间隔时向下取整，约定固定且可复算。
    固定读数（high 为 None）原样返回。
    """
    if high is None:
        return low
    mid_index = (grid_index(low) + grid_index(high)) // 2
    return round(mid_index * GRID_STEP_MM, 2)
