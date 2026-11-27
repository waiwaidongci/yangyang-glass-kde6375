"""区间留出读数的并发复测：交集收敛、拒收留痕与锁定快照。"""

from fastapi import HTTPException
from sqlalchemy import select

from src.constants.workflow import RunStatus
from src.domain.holdout import holdout_readings, intersect_interval
from src.models.holdout_review import HoldoutReview
from src.models.run import Run
from src.services.catalog import get_dataset
from src.services.execution import calculate
from src.utils.time import utc_stamp


def _current_reading(dataset, reading_id):
    current = next((item for item in holdout_readings(dataset.rows) if item.reading_id == reading_id), None)
    if current is None:
        raise LookupError(f'找不到留出测件 {reading_id}')
    return current


def _record_info(record):
    return {
        'id': record.id, 'dataset_id': record.dataset_id, 'reading_id': record.reading_id,
        'status': record.status, 'low_mm': record.low_mm, 'high_mm': record.high_mm,
        'previous_low_mm': record.previous_low_mm, 'previous_high_mm': record.previous_high_mm,
        'detail': record.detail, 'created_at': record.created_at,
    }


def list_records(session, dataset_id):
    statement = select(HoldoutReview).where(HoldoutReview.dataset_id == dataset_id).order_by(HoldoutReview.id)
    return [_record_info(record) for record in session.scalars(statement)]


def submit_retest(session, dataset, payload, actor):
    """提交一次复测并按交集规则更新台账区间。

    - 交集非空：更新 dataset.rows 中该测件的区间，记录 accepted；
    - 交集为空：区间不变，记录 rejected；重试同一复测仍各自留痕，但当前
      区间保持不变，不会重复入账改变结果；
    - 随后重算该台账下所有 pending 运行；已锁定运行保留锁定快照，不重算。
    """
    current = _current_reading(dataset, payload.reading_id)
    created_at = utc_stamp()
    try:
        updated = intersect_interval(current, payload.low_mm, payload.high_mm)
    except ValueError as error:
        record = HoldoutReview(
            dataset_id=dataset.id, reading_id=payload.reading_id, status='rejected',
            low_mm=payload.low_mm, high_mm=payload.high_mm,
            previous_low_mm=current.low, previous_high_mm=current.high,
            detail=str(error), payload=payload.model_dump(),
            created_by=actor.id, created_at=created_at)
        session.add(record)
        session.commit()
        raise HTTPException(422, str(error))

    new_rows = [dict(row) for row in dataset.rows]
    for row in new_rows:
        if row['id'] == payload.reading_id:
            row['diameter_mm'] = updated.low
            row['diameter_high_mm'] = updated.high
    dataset.rows = new_rows

    previous_end = current.high if current.high is not None else current.low
    new_end = updated.high if updated.high is not None else updated.low
    detail = (f'复测区间与当前区间 [{current.low:g}, {previous_end:g}] 取交集，'
              f'收敛为 [{updated.low:g}, {new_end:g}]')
    record = HoldoutReview(
        dataset_id=dataset.id, reading_id=payload.reading_id, status='accepted',
        low_mm=updated.low, high_mm=updated.high,
        previous_low_mm=current.low, previous_high_mm=current.high,
        detail=detail, payload=payload.model_dump(),
        created_by=actor.id, created_at=created_at)
    session.add(record)
    session.flush()

    refreshed = [_refresh_pending_run(session, run) for run in
                 session.scalars(select(Run).where(Run.dataset_id == dataset.id)).all()]
    session.commit()
    return _record_info(record), refreshed


def _refresh_pending_run(session, run):
    """只重算待定运行；已锁定（完成）运行保留锁定那一刻的带宽和区间快照。"""
    if run.status != RunStatus.PENDING:
        return {'run_id': run.id, 'status': run.status, 'refreshed': False}
    rows = get_dataset(session, run.dataset_id).rows
    result, error = calculate(rows, run.settings)
    run.result, run.error = result, error
    run.status = RunStatus.FAILED if error is not None else RunStatus(result['status'])
    return {'run_id': run.id, 'status': run.status, 'refreshed': True}
