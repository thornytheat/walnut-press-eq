> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 核桃仁压榨螺旋榨膛饼粕残油微批分片聚合与重排等价（`walnut_press_eq`）

本工程面向多台核桃仁螺旋榨油机产线，围绕压榨温压流量批次与饼粕残油率回归建模，提供确定性微批切分、版本化特征放缩、异常榨膛分片降权、高精度多机台分片归约、分段稳健岭回归梯度累积、SQLite WAL 档案回滚以及五态等价对拍验证能力。运行时仅依赖 Python 3.11 标准库，无需安装外部依赖即可在本机直接运行与验证。

## 快速验证与命令行探测

在项目根目录直接执行全量单元测试与命令行验证：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

若本机已安装 `pytest`，也可直接运行：

```bash
PYTHONPATH=src pytest -q
```

执行内置业务演示、性能基准与故障回放命令：

```bash
PYTHONPATH=src python3 -m walnut_press_eq demo
PYTHONPATH=src python3 -m walnut_press_eq bench --runs 600 --pack-size 32
PYTHONPATH=src python3 -m walnut_press_eq fault-replay
PYTHONPATH=src python3 -m walnut_press_eq serve --host 127.0.0.1 --port 8080 --db ./press_archive.sqlite3
```

## 模块架构与业务链路

代码位于 `src/walnut_press_eq/`，由八个物理独立的业务子包按单向依赖图组织，跨模块仅通过公开契约（`contracts.py`）与服务接口（`service.py`）交互：

1. `kernel_intake`：多机台螺旋榨膛采样批次接入、压榨时段边界裁剪、空腔/填充槽位掩码识别以及规范键微批切分。
2. `oil_standard`：版本化入榨水分、膛温、螺杆转速、出饼厚度、喂料量与核桃含油率特征放缩，隔离传感器缺失哨兵，处理极端尺度数值并防止零方差除零。
3. `expeller_guard`：识别榨膛卡料、温传飞点与非物理读数，对异常分片执行隔离降权，同时保留云南薄壳与阿克苏纸皮等高含油长尾原料工况。
4. `auger_reduce`：多榨油机分片确定性归约，采用规范排序、双分量补偿累加与锚点平移二阶矩，保障单条、微批、合批、乱序与多机台分片合并五态严格等价，抵抗大偏移量抵消。
5. `cake_gradient`：版本锁定的饼粕残油率分段稳健岭回归微批梯度累积、梯度范数裁剪步进，并在工艺换版时强制清空旧版残留状态。
6. `line_calibration`：全线标定治理。按已提交洁净分片池化证据，用守卫放行样本重新拟合版本化放缩基线，并依据“≥2 台机台、≥4 条洁净样本、关键特征列非恒定”的门槛判断何时启用全线标定；单机首报、恒定出饼间隙或混入飞点的首批只停留在 `provisional`，飞点经守卫隔离后不进入基线。首批撤回后按剩余洁净整批重新推导标定与权重，与分批/乱序到达无关。
7. `press_archive`：基于 SQLite WAL 的持久化档案管理，支持压榨规则版本表、批次检查点快照、幂等提交回执、乐观锁版本冲突检测、撤回回执台账（`retraction_receipts`）以及迟到或故障机台分片撤回回滚；撤回按分片幂等，重启后并发重试只生效一次并返回原回执。
8. `residual_eval`：批前与批后饼粕残油率残差对账、五态等价自动对拍验证器以及基于 `tracemalloc` 的线性吞吐与内存基准。

详细架构设计与契约规范请参阅 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口与配置说明

服务启动后通过标准库 `ThreadingHTTPServer` 监听指定端口（默认 `8080`），提供以下路由：

- `GET /healthz`：服务健康检查与当前生效压榨规则版本。
- `GET /routes`：返回全部已注册接口路径与方法清单。
- `POST /oilpress/batches/align`：接入并对齐一个压榨微批或多分片批次，完成残油率归约、梯度步进与幂等落库；响应额外包含 `calibration` 全线标定治理快照（启用门槛、机台/洁净样本计数、恒定列与原因、洁净整批标定轴）。
- `GET /oilpress/archive`：查询当前生效规则、最新检查点修订号、已提交与已撤回分片台账以及各配方标定状态。
- `GET /oilpress/calibration?recipe_ver=...`：查询指定配方（默认当前生效配方）的全线标定门槛状态与标定轮廓。
- `POST /oilpress/shards/retract`：撤回指定机台故障或迟到分片，并按剩余有效分片重算回滚检查点。撤回按 `shard_id` 持久化回执幂等：同一撤回的重启后重试或并发重试只生效一次，重复调用返回原回执（`retraction.replayed=true`，修订号与 `checkpoint_id` 不变）；携带相同 `reason` 的重试即视为同一撤回，显式 `replay:true` 或相同 `idempotency_key` 也可回放原回执，针对已撤回分片发起不同指令仍返回 `409 shard_already_retracted`。
- `POST /oilpress/rules`：注册并切换新版压榨特征放缩与回归规则，触发旧版梯度状态清零。

默认产线机台参数与品种含油配置文件位于 `config/expeller_lines.json` 与 `config/nut_moisture.json`。

## 可选容器化部署

如需以单容器方式运行 HTTP 服务（宿主机端口 `18548` 映射至容器 `8080`），可使用随附配置：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18548/healthz
```
