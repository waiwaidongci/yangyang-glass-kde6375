# 玻璃吹管口径双峰巡查

小型传统机器学习后端。留出选择高斯 KDE 带宽、模态和公差质量。提供台账校验与导入、参数校验与同步计算、结果复核和 CSV 导出。完整业务口径见 [BUSINESS.md](BUSINESS.md)。

## 本地运行

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19347/api/health
curl -fsS http://127.0.0.1:19347/api/spec
```

API 默认监听 `127.0.0.1:19347`。接口文档在 `/api/docs`，机器可读规范在 `/api/openapi.json`。数据保存在 SQLite 具名卷中，`docker compose down` 后仍可使用。服务首次启动会装载模拟业务数据。

| 本地演示账号 | 口令 | 权限 |
|---|---|---|
| `analyst@demo.local` | `Demo-2611!` | 导入数据、运行计算、核对结果 |
| `admin@demo.local` | `Demo-2611!` | 分析员权限及结果复核 |
| `viewer@demo.local` | `Demo-2611!` | 查阅来源、已批准的结果并导出 CSV |

## API 工作流

1. `POST /api/auth/login` 接收带 `email`、`password` 的 JSON。后续业务请求通过 `Authorization: Bearer <access_token>` 鉴权。
2. `GET /api/spec` 查看 CSV 列、参数和结果口径。`GET /api/datasets` 查找演示台账，或用 `POST /api/datasets` 提交带 `name`、`csv` 的 JSON。留出读数可在五列后追加 `diameter_high_mm` 列报区间，或在 `diameter_mm` 内写 `19.12-19.28`；端点须落在 0.01 mm 刻度。
3. `POST /api/runs` 提交 `dataset_id`、`label` 和可选的 `settings`。响应包含运行 ID 及最终状态（`completed` / `pending` / `failed`）。区间留出读数的所有联合取值选中同一带宽才锁定，否则 `pending` 待定。`GET /api/runs/{id}` 返回业务指标、表格或失败原因。
4. `POST /api/datasets/{id}/retests` 提交 `reading_id`、`low_mm`、可选 `high_mm`，与当前区间取交集收敛；空交集返回 422 拒收并留痕。接受复测只重算 `pending` 运行，已锁定运行保留锁定快照。`GET /api/datasets/{id}/retests` 查看复测留痕。
5. 负责人调用 `POST /api/runs/{id}/review`，提交 `decision`（`approved` 或 `rejected`）和 `note`，仅 `completed` 运行可复核。批准后可通过 `GET /api/runs/{id}/export/{table_key}` 下载业务表。表名和字段从运行结果取得。

## 测试

在 `backend/` 目录、激活含 NumPy/SciPy/FastAPI/httpx 的虚拟环境后运行：

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/domain_test.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/service_snapshot_test.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python tests/api_flow_test.py
```

## 代码与配置

- `backend/src/domain` 实现数据规范、模拟样本和业务算法。
- `backend/src/services` 与 `backend/src/models` 实现台账、计算、用户权限和复核记录。
- `backend/src/routes`、`schemas` 和 `controllers` 提供 FastAPI 接口与输入输出约束。
- `backend/migrations` 和 `backend/scripts` 提供 SQLite 初始化和可重复执行的演示数据装载。

可在 `.env` 中配置 `BACKEND_PORT`、`SEED_DEMO` 和 `JWT_SECRET`。演示账号、默认签名密钥及模拟台账用于本地验证。启用演示数据也可执行 `docker compose exec -T backend python -m scripts.seed_demo`。
