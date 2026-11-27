from sqlalchemy import JSON, ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class HoldoutReview(Base):
    """一条留出测件的复测记录。

    区间留出读数随复测收敛：每次复测与当前区间取交集后落库一条记录。
    交集为空的复测拒收，只保留拒收事件而不改变当前区间，重试不会重复入账。
    """

    __tablename__ = 'holdout_reviews'
    __table_args__ = (Index('ix_holdout_reviews_dataset_reading', 'dataset_id', 'reading_id'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'), index=True)
    reading_id: Mapped[str] = mapped_column(String(96))
    # accepted：交集非空并已更新当前区间；rejected：交集为空，拒收。
    status: Mapped[str] = mapped_column(String(16), index=True)
    low_mm: Mapped[float]
    high_mm: Mapped[float | None] = mapped_column(nullable=True)
    previous_low_mm: Mapped[float]
    previous_high_mm: Mapped[float | None] = mapped_column(nullable=True)
    detail: Mapped[str] = mapped_column(Text)
    payload: Mapped[dict] = mapped_column(JSON)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
