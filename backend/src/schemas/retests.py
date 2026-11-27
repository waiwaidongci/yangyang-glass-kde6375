from pydantic import BaseModel, ConfigDict, Field


class RetestCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    reading_id: str = Field(min_length=1, max_length=96)
    low_mm: float = Field(ge=5, le=60)
    high_mm: float | None = Field(default=None, ge=5, le=60)


class RetestInfo(BaseModel):
    id: int
    dataset_id: int
    reading_id: str
    status: str
    low_mm: float
    high_mm: float | None
    previous_low_mm: float
    previous_high_mm: float | None
    detail: str
    created_at: str
