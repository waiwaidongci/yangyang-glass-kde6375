from src.config.database import Base, engine
from src.models import account, dataset, holdout_review, review, run  # noqa: F401


def bootstrap():
    Base.metadata.create_all(engine)
