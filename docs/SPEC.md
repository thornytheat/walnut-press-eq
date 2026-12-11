# 数据契约与接口规范（SPEC）

## 1. 核心数据对象

### 1.1 榨膛采样记录（`PressTelemetryRow`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_uid` | `str` | 样本唯一标识，参与规范排序尾键 |
| `expeller_id` | `str` | 榨油机编号（如 `EX-01`、`EX-02`、`EX-03`） |
| `chamber_zone` | `int` | 榨膛区段序号（1..5） |
| `press_epoch_ms` | `int` | 采样毫秒时间戳 |
| `batch_seq` | `int` | 机台内部批次序号 |
| `cultivar` | `str` | 核桃品种标识（如 `standard_yangbi`、`yunnan_thin`、`aksu_paper`） |
| `cavity_mask` | `bool` | `True` 表示实料压榨槽位，`False` 表示空腔/冲洗/补齐占位槽位 |
| `moisture_pct` | `float` | 入榨核桃仁水分百分比 |
| `barrel_temp_c` | `float` | 榨膛温度（摄氏度） |
| `auger_rpm` | `float` | 螺旋轴转速（转/分） |
| `cake_gap_mm` | `float` | 出饼环间隙（毫米） |
| `feed_kg_hr` | `float` | 喂料流量（千克/小时） |
| `oil_content_pct` | `float` | 原料核桃仁含油率百分比 |
| `residual_oil_pct` | `float` | 实测饼粕残油率百分比（回归目标） |

### 1.2 压榨时段边界（`PressWindowSpec`）

采用左闭右开区间 `[window_start_ms, window_end_ms)`，位于窗口之外的采样记录在接入阶段被标记裁剪，不进入后续特征缩放与分片归约。

### 1.3 缺失哨兵与极端量级约束

- 配置于 `config/nut_moisture.json` 中的哨兵值（`-999.0`、`-888.0`、`-9999.0`、`99999.0`）以及 `NaN`/`Inf` 在特征缩放阶段被隔离，对应维度置零并标记缺失位，不计入有效均值与标准差。
- 极端量级数值（如 `1e120` 或 `1e-120`）经幂次枢轴缩放计算标准差，禁止产生 `inf` 或 `NaN`。
- 零方差列（标准差低于 `1e-12`）输出标准化值 `0.0` 并附带零方差提示。

## 2. 五态等价验收规范

对于同一批经过窗口筛选与异常守卫的合法样本集合，以下五种执行路径产出的归约均值、方差、累积梯度与更新后岭回归权重的最大绝对偏差须满足 `max_abs_diff <= 1e-11`：

1. `single_record`：微批大小为 `1`，逐条累积并归约。
2. `micro_batch`：微批大小为 `4`（或任意正整数 `k`）。
3. `full_batch`：全量单批一次性归约。
4. `shuffled_order`：按固定随机种子打乱输入顺序后归约。
5. `multi_shard_merge`：按 `expeller_id` 拆分为独立分片分别计算 `ShardMomentPack`，再执行树形或线性合并。

## 3. HTTP API 规范

所有接口返回 `application/json; charset=utf-8`。

### 3.1 `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "walnut_press_eq",
  "active_recipe": "press-v2026.04",
  "latest_revision": 1
}
```

### 3.2 `GET /routes`
返回 `200 OK` 及全部路由清单。

### 3.3 `POST /oilpress/batches/align`
请求体：
```json
{
  "batch_id": "BP-20260410-01",
  "shard_id": "SHARD-EX01-01",
  "recipe_ver": "press-v2026.04",
  "idempotency_key": "idem-bp-01",
  "expected_revision": 0,
  "micro_batch_size": 4,
  "window": {"start_ms": 1700000000000, "end_ms": 1700003600000},
  "records": []
}
```
状态码：
- `200 OK`：提交成功或幂等重放成功（返回 `replayed` 标志、检查点修订号、归约摘要、残差对账与五态等价偏差）。
- `400 Bad Request`：JSON 非法、缺少必需字段或参数类型错误。
- `409 Conflict`：乐观锁修订号冲突、幂等键负载冲突或规则版本未注册。

### 3.4 `GET /oilpress/archive`
返回当前生效规则版本、最新检查点权重摘要、已提交分片列表与已撤回分片列表。

### 3.5 `POST /oilpress/shards/retract`
请求体：`{"shard_id": "SHARD-EX02-FAULT", "reason": "thermocouple_drift", "expected_revision": 2}`。
状态码：`200 OK` 返回回滚后的新修订号、剩余有效分片数与重算后的模型权重摘要；修订号不匹配返回 `409 Conflict`；分片不存在返回 `404 Not Found`。

撤回为按 `shard_id` 持久化的幂等动作：首次撤回在同一写事务内置 `RETRACTED`、写入 `ROLLED_BACK` 检查点与 `retraction_receipts` 回执表。重启后或并发的同一撤回重试（相同 `reason`/`idempotency_key`，或 `replay=true`）不再重算、不新增修订，直接返回原 `RetractionOutcome` 并标记 `replayed=true`（`new_revision`、`checkpoint_id` 与首次完全一致）。并发首次撤回由进程锁 + `BEGIN IMMEDIATE` + 回执主键保证仅一次生效，落败者读取并返回胜者回执。对已撤回分片发起*不同*撤回指令且未声明回放时，仍返回 `409 shard_already_retracted`。

撤回后的回滚状态按剩余全部 `COMMITTED` 分片的**洁净整批**规范重建：汇总各分片（按其原始窗口重新接入）记录 → 守卫裁决 → 仅以守卫放行的活动样本拟合新的全线标定轮廓 → 以初始模型对全部剩余向量做一次统一归一化梯度步进，得到与“这些洁净记录作为一个整批、任意分批/乱序到达”完全一致的标定轴与回归权重（容差沿用 §2 的 `1e-11`）。

### 3.6 `POST /oilpress/rules`
请求体：`{"recipe_ver": "press-v2026.05", "ridge_lambda": 0.1, "learning_rate": 0.04, "max_grad_norm": 3.5, "activate": true}`。
状态码：`200 OK` 返回已注册版本与梯度累积器清零状态。

### 3.7 全线标定启用门槛与治理快照（`calibration`）

每次 `align` 成功落库后，编排器按该配方当前全部 `COMMITTED` 分片重建标定治理状态，并在响应 `calibration`（同义键 `line_calibration`、`calibration_state`）与 `GET /oilpress/calibration?recipe_ver=...` 中返回：

```json
{
  "recipe_ver": "press-v2026.04",
  "calibration_revision": 3,
  "status": "line_ready",
  "ready": true,
  "profile": {"axes": ["版本化放缩轴"]},
  "readiness": {
    "ready": true,
    "status": "line_ready",
    "expeller_count": 3,
    "clean_sample_count": 18,
    "shard_count": 3,
    "constant_columns": [],
    "reasons": [],
    "gate": {"min_expellers": 2, "min_clean_samples": 4, "require_varied_columns": true}
  },
  "source_shard_ids": ["SHARD-EX02-CLEAN", "SHARD-EX03-CLEAN"]
}
```

启用（`ready=true`、`status="line_ready"`）必须同时满足：

1. 洁净证据覆盖至少 `min_expellers`（默认 `2`）台不同榨油机——单机首报即使样本很多也只能是 `provisional`；
2. 守卫放行（非 `masked`/`isolated` 且权重为正）的活动样本不少于 `min_clean_samples`（默认 `4`）；
3. 六个特征列在洁净证据上均非恒定（`zero_variance=false`）；恒定出饼间隙 `cake_gap_mm` 等列会产生 `constant_feature_column:<name>` 阻断原因。

未达门槛时系统仍用当前最优（首批引导或已池化洁净）轮廓完成早班预测，响应明确给出 `provisional` 与阻断原因；标定轮廓只由守卫放行样本拟合，温传飞点、卡料与非物理读数在 `expeller_guard` 阶段隔离（权重 0），不进入均值/尺度基准。门槛参数可在 `config/expeller_lines.json` 的 `calibration_gate` 或构造 `WalnutPressOrchestrator(calibration_gate={...})` 时调整。标定状态持久化于 `calibration_states` 表，重启后随编排器恢复。

## 4. CLI 命令规范

- `python3 -m walnut_press_eq demo`：执行多机台压榨演示并输出 JSON 格式的五态等价校验与残差对账结果。
- `python3 -m walnut_press_eq bench --runs 600 --pack-size 32`：执行线性吞吐、P95 延迟与 `tracemalloc` 峰值内存基准并输出 JSON。
- `python3 -m walnut_press_eq fault-replay`：回放包含温传飞点、空腔槽位、大偏移特征、幂等重放、规则换版与故障分片撤回的综合场景。
- `python3 -m walnut_press_eq serve --host 127.0.0.1 --port 8080 --db ./press_archive.sqlite3`：启动 HTTP 服务。

## 5. 二期接口扩展约定

后续扩展跨厂同步、榨螺磨损评估与前馈推荐时，可在 `/oilpress/` 前缀下增量扩展只读诊断端点与异步归档导出接口，保持现有 `ShardMomentPack` 序列化字段与 SQLite 账本主键向后兼容。
