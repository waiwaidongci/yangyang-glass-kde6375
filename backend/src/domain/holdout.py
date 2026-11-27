"""区间留出读数、复测交集与带宽锁定判定。

留出读数有时只报区间（复测前不能确定具体口径），等复测再锁带宽会耽误选带宽。
本模块把区间读数展开到 0.01 mm 刻度上的可能取值，并保证每个候选带宽都在
*同一组可能读数* 上比较平均对数密度：

- 拟合读数固定；
- 区间读数按 0.01 mm 刻度枚举端点之间（含两端）的全部可能值；
- 对每一种联合取值，按 kde.select_bandwidth 的同一口径计算各候选的平均
  对数密度，同分取较小带宽；
- 所有联合取值都选中同一带宽时锁定，否则待定；
- 并发复测与当前区间取交集，交集为空的记录拒收；
- 锁定后仍收复测，但运行结果保留锁定那一刻的带宽和区间快照。

联合取值的数量随区间读数条数组合爆炸，不能全枚举。注意总分对各读数可加：
候选 j 在联合取值 a 下的总分是 ``Σ读数 score_读数,j(取值_读数)``，因此
某候选的最好/最劣总分可以按读数分别取极值后相加，锁定判定只需比较候选间
的极值，复杂度为候选数的平方乘以读数条数，与区间宽度无关。
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .kde import CANDIDATE_COUNT, Candidate, _LOG_SQRT_TWO_PI
from .scales import SCORE_EPSILON, grid_values, validate_interval

# 全枚举交叉校验允许的联合取值上限，仅测试使用。
ENUMERATION_LIMIT = 200_000


@dataclass(frozen=True)
class HoldoutReading:
    """一条留出读数。``high`` 为空时是固定读数，否则是区间读数。"""

    reading_id: str
    low: float
    high: float | None = None
    rejected: bool = False

    @property
    def is_interval(self):
        return self.high is not None

    @property
    def values(self):
        if self.is_interval:
            return np.array(grid_values(self.low, self.high), dtype=float)
        return np.array([self.low], dtype=float)

    @property
    def width_mm(self):
        return (self.high - self.low) if self.is_interval else 0.0

    def as_dict(self):
        return {
            'reading_id': self.reading_id,
            'low_mm': self.low,
            'high_mm': self.high,
            'is_interval': self.is_interval,
            'candidate_values': [float(value) for value in self.values],
            'rejected': self.rejected,
        }


def holdout_readings(rows):
    """从规范化台账提取留出读数，区间读数按 0.01 mm 刻度保留上下界。"""
    return [
        HoldoutReading(row['id'], row['diameter_mm'], row.get('diameter_high_mm'))
        for row in rows if row['split'] == 'holdout'
    ]


def intersect_interval(current, retest_low, retest_high=None):
    """并发复测与当前区间取交集。

    返回交集后的新读数；交集为空时抛出 ``ValueError``，由调用方拒收该复测。
    拒收不改变当前区间，因此重试同一条复测不会重复入账。
    """
    retest_low, retest_high = validate_interval(retest_low, retest_high)
    low = max(current.low, retest_low)
    if current.high is None:
        high = current.low if retest_high is None else min(current.low, retest_high)
    elif retest_high is None:
        high = min(current.high, retest_low)
    else:
        high = min(current.high, retest_high)
    if high < low:
        current_high = current.high if current.high is not None else current.low
        retest_end = retest_high if retest_high is not None else retest_low
        raise ValueError(
            f'复测区间 [{retest_low:g}, {retest_end:g}] 与当前区间 '
            f'[{current.low:g}, {current_high:g}] 无交集，该复测已拒收'
        )
    if math.isclose(high, low):
        return HoldoutReading(current.reading_id, low, None)
    validate_interval(low, high)
    return HoldoutReading(current.reading_id, low, high)


def candidate_bandwidths(minimum, maximum):
    """与 kde.select_bandwidth 一致的等对数间距候选带宽（含两端、去重）。"""
    grid = np.geomspace(minimum, maximum, CANDIDATE_COUNT)
    return np.unique(np.clip(grid, minimum, maximum))


def reading_score_matrix(fit, reading, bandwidths):
    """单条读数在各候选带宽下、对每个可能取值的平均对数密度分量。

    KDE 平均对数密度对读数可加（再除以读数条数），这里返回每条读数的分量，
    形状为 ``(可能取值数, 候选数)``。固定读数只有一行。
    """
    values = reading.values
    squared = np.square(values[:, None] - fit)
    matrix = np.empty((len(values), len(bandwidths)), dtype=float)
    for index, bandwidth in enumerate(bandwidths):
        log_kernel = logsumexp(-squared / (2 * bandwidth**2), axis=1)
        matrix[:, index] = (
            log_kernel - math.log(len(fit)) - math.log(bandwidth) - _LOG_SQRT_TWO_PI
        )
    return matrix


def decide_lock(matrices, bandwidths):
    """判定是否所有联合取值都共同选中同一带宽（同分取较小带宽）。

    候选 j 在*每一种*联合取值下都胜出，当且仅当对每个其它候选 k，都不存在
    让 k 击败 j 的取值。总分跨读数可加，因此“j 相对 k 能取得的最大总分
    优势”等于各读数上最大分量优势之和：

        max_取值 Σ_r (s_rj − s_rk) = Σ_r max_取值 (s_rj − s_rk)

    - 该最大优势 < 0：存在取值让 k 严格领先，j 不能锁定；
    - k < j（k 带宽更小）时同分判给 k，j 必须严格领先，即优势 > 0；
    - k > j 时同分判给 j，最大优势 >= 0 即可。

    满足对所有 k 都不败的 j 即为共同选择；这样的 j 至多一个，否则待定。
    """
    winners = []
    for j in range(len(bandwidths)):
        locked = True
        for k in range(len(bandwidths)):
            if k == j:
                continue
            advantage = sum(float(np.max(matrix[:, j] - matrix[:, k])) for matrix in matrices)
            tolerance = SCORE_EPSILON * max(1.0, abs(advantage))
            if k < j and advantage <= tolerance:
                locked = False
                break
            if k > j and advantage < -tolerance:
                locked = False
                break
        if locked:
            winners.append(j)
    if len(winners) == 1:
        return winners[0]
    return None


def enumerate_winners(matrices, bandwidths):
    """全枚举所有联合取值并返回各自选中的候选序号（同分取较小带宽）。

    仅用于测试和小规模交叉校验；联合取值超过 ENUMERATION_LIMIT 时拒绝枚举。
    """
    assignment_count = 1
    for matrix in matrices:
        assignment_count *= len(matrix)
    if assignment_count > ENUMERATION_LIMIT:
        raise ValueError(f'联合取值数 {assignment_count} 超过枚举上限 {ENUMERATION_LIMIT}')

    winners = set()

    def walk(position, totals):
        if position == len(matrices):
            winners.add(int(np.argmax(totals)))
            return
        for row in range(len(matrices[position])):
            walk(position + 1, totals + matrices[position][row])

    walk(0, np.zeros(len(bandwidths)))
    return winners, assignment_count


def evaluate_holdout(fit, readings, minimum, maximum):
    """在区间留出读数上评估候选带宽并给出锁定结论。

    返回字典，包含候选带宽、与 kde.Candidate 同构的候选列表（平均对数密度
    取该候选在全部联合取值上的均值；读数全固定时与原算法完全一致）、锁定
    候选序号（待定时为 None）、联合取值总数、逐候选最好/最差分数和读数计数。
    """
    if not readings:
        raise ValueError('没有留出读数无法选择带宽')
    bandwidths = candidate_bandwidths(minimum, maximum)
    matrices = [reading_score_matrix(fit, reading, bandwidths) for reading in readings]

    assignment_count = 1
    for matrix in matrices:
        assignment_count *= len(matrix)

    chosen_index = decide_lock(matrices, bandwidths)
    locked = chosen_index is not None

    total_mean = sum(matrix.mean(axis=0) for matrix in matrices) / len(readings)
    best_total = sum(matrix.max(axis=0) for matrix in matrices)
    worst_total = sum(matrix.min(axis=0) for matrix in matrices)
    candidates = [
        Candidate(float(bandwidth), float(score))
        for bandwidth, score in zip(bandwidths, total_mean)
    ]
    score_extrema = [
        {
            'bandwidth_mm': float(bandwidths[index]),
            'best_mean_log_density': float(best_total[index] / len(readings)),
            'worst_mean_log_density': float(worst_total[index] / len(readings)),
        }
        for index in range(len(bandwidths))
    ]
    interval_count = sum(reading.is_interval for reading in readings)
    return {
        'bandwidths': bandwidths,
        'candidates': candidates,
        'chosen_index': chosen_index,
        'locked': locked,
        'assignment_count': assignment_count,
        'score_extrema': score_extrema,
        'interval_count': interval_count,
        'fixed_count': len(readings) - interval_count,
    }
