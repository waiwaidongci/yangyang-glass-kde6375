from fastapi import APIRouter

from src.controllers.dependencies import Actor, Db, Writer
from src.schemas.retests import RetestCreate, RetestInfo
from src.services import retests
from src.services.catalog import get_dataset

router = APIRouter(prefix='/datasets/{dataset_id}/retests')


@router.get('', response_model=list[RetestInfo])
def list_all(dataset_id: int, session: Db, actor: Actor):
    get_dataset(session, dataset_id)
    return retests.list_records(session, dataset_id)


@router.post('', response_model=RetestInfo, status_code=201)
def submit(dataset_id: int, payload: RetestCreate, session: Db, actor: Writer):
    dataset = get_dataset(session, dataset_id)
    record, _refreshed = retests.submit_retest(session, dataset, payload, actor)
    return record
