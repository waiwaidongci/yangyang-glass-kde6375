# 区间留出读数与带宽锁定测试

三个测试互不依赖数据库文件，各自使用临时目录的 SQLite，可独立运行：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/domain_test.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/service_snapshot_test.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/api_flow_test.py
```

- `domain_test.py`：0.01 mm 刻度原语、区间解析、同一组可能读数评分、
  多项式锁定判定与全枚举对账（60 组随机区间）、同分取较小带宽、复测交集、
  拒收不重复入账、锁定后快照、固定读数结果与原算法逐位一致。
- `service_snapshot_test.py`：复测只重算 `pending` 运行，已锁定运行保留
  锁定那一刻的带宽和区间；空交集拒收复测不改变台账。
- `api_flow_test.py`：FastAPI 全流程，含六列区间台账导入、运行待定/锁定、
  复测交集与拒收留痕、角色权限、复核与 CSV 导出。

`api_flow_test.py` 依赖 `httpx`（FastAPI TestClient），见 `requirements-dev.txt`。
