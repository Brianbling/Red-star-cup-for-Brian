# 实时手语识别系统 — 架构设计 v1

## 总体管线

```
                         摄像头帧 (单路, 30fps)
                               │
                               ▼
                    ┌──────────────────────┐
                    │     统一预处理         │
                    │  resize 256×256       │
                    │  BGR→RGB              │
                    │  归一化               │
                    └──────┬───────────────┘
                           │
              ┌────────────┴────────────┐
              │                         │
              ▼                         ▼
    ┌─────────────────┐      ┌──────────────────┐
    │  MediaPipe Hands │      │  YOLOv8n 静态分类  │
    │  左右手各21点     │      │  (每5帧跑1次)      │
    │  + presence      │      │  输出: 手势类别+置信度│
    └────────┬────────┘      └────────┬─────────┘
             │                        │
             ▼                        │
    ┌─────────────────┐               │
    │  置信度清洗       │               │
    │  presence<0.6    │               │
    │  → 坐标置零       │               │
    └────────┬────────┘               │
             │                        │
             ▼                        │
    ┌─────────────────┐               │
    │  坐标归一化       │               │
    │  每只手独立:      │               │
    │  (点-手腕)/腕→中指根距 │            │
    └────────┬────────┘               │
             │                        │
             ▼                        │
    ┌─────────────────┐               │
    │  滑动窗口 (3秒)   │               │
    │  最多保留90帧     │               │
    │  旧帧自动出队     │               │
    └────────┬────────┘               │
             │                        │
             ▼                        ▼
    ┌──────────────────────────────────────────┐
    │              融合仲裁层                    │
    │                                          │
    │  位移速度 = 相邻帧手部关键点平均位移        │
    │          (归一化后坐标)                    │
    │                                          │
    │  状态机:                                  │
    │  ┌──────────┐  速度>阈值   ┌──────────┐   │
    │  │   静默    │ ──────────→ │   动态    │   │
    │  │          │ ←────────── │          │   │
    │  └──────────┘  连续T帧     └──────────┘   │
    │                 速度<阈值     │            │
    │     │                         │            │
    │     ▼                         ▼            │
    │  检查静态词                  主路激活       │
    │  三重AND门:                  抑制旁路       │
    │  ① 处于静默态                             │
    │  ② YOLO同类别≥N帧                         │
    │  ③ MediaPipe置信度>0.6                    │
    │     │                         │            │
    │     ▼                         ▼            │
    │  输出静态词              送入时序模型       │
    └──────────────────────────────────────────┘
             │                        │
             ▼                        ▼
    ┌─────────────┐      ┌────────────────────────┐
    │  静态词文本   │      │    时序模型 (主路)      │
    │  (旁路)      │      │                        │
    └─────────────┘      │  1D Conv (关键点编码)   │
                         │  BiLSTM (2层,双向)      │
                         │  Linear → CTC          │
                         └──────────┬─────────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   CTC 贪心解码        │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   后处理清洗          │
                         │   连续重复字符合并     │
                         │   blank/空格过滤      │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │   实时文本输出        │
                         └──────────────────────┘
```

---

## 模块说明

### 0. 统一预处理
- 摄像头帧 resize 到 256×256
- BGR→RGB 转换
- 一份预处理结果同时给 MediaPipe 和 YOLO 使用
- MediaPipe 内部不再独立做一次预处理（API 直接传入已处理帧）

### 1. 特征提取 — MediaPipe Hands
- 仅使用 MediaPipe Hands（非 Holistic），省掉全身 33 点计算
- **IMAGE 模式实测耗时（2026-09-17 复测，真实视频帧）**：92ms/帧 @640×480、75ms @256×256；无人手的空帧仅 ~33ms（有无手决定是否跑完整 landmark 模型）。此数字是整句模式的性能上限来源，见 v2 章节
- 输出：左手 21 点 + 右手 21 点，每点 (x, y, presence)
- 缺点级处理：
  - **置信度清洗**：`presence < 0.6` 的关键点坐标置零
  - **坐标归一化**：每只手独立，`(点 - 手腕) / ‖中指根 - 手腕‖₂`（`src/preprocess_keypoints.py` 的 `normalize_hand()`）。**兜底下限 scale<0.02 时用 0.1**（2026-08-02 审计修复：原 1e-6 兜底会把 1e-6~0.02 的极小 scale 放大 12~650 倍），消除远近拍摄影响。E: 全部 1,247,783 帧已验证 wrist=[0,0]、腕→中指根距离=1.0
  - **手部丢失处理**：连续 M 帧手部置信度均 < 阈值 → 清空滑动窗口 + 重置 CTC 隐状态

### 2. 滑动窗口
- 固定保留最近 **3 秒**（约 90 帧 @30fps）的关键点序列
- 超出窗口的旧帧自动出队，防止内存无限增长
- 每次送入时序模型的是窗口内的完整序列

### 3. 静态手势分流 — YOLO
- 轻量检测/分类模型，单帧判断静态手势类别（字母、数字、简单词）
- 运行频率：**每 5 帧跑 1 次**（约 167ms 间隔），不每帧跑
- **分类模型已就绪**：L1290 数据集（35 类，2148 训练图）用 yolov8s + COCO 预训练，100 epochs，最优 **mAP50=0.985**（epoch 18）、mAP50-95=0.805（epoch 55），权重 `YOLOv8/runs/l1290/weights/best.pt`。注意 ultralytics 8.4.105 下必须传 `.pt` 文件才会真正加载预训练权重
- **集成待做**：把 L1290 权重接入推理管线（每 5 帧跑一次检测 + 类别判断 + 三重 AND 门控）
- 低算力设备可完全关闭此模块，退化为纯时序识别

### 4. 融合仲裁层
状态机，三个状态：

| 状态 | 进入条件 | 行为 |
|------|---------|------|
| **动态** | 关键点位移速度 > 阈值 | 主路激活，旁路静默 |
| **静默** | 连续 T 帧速度 < 阈值 | 允许旁路输出 |
| **缓冲** | 动态→静默过渡中 | 维持主路锁定，不切换 |

仲裁规则：
```
if 处于动态态:
    主路输出，忽略 YOLO
elif 处于静默态 AND YOLO 同类别 ≥ N 帧 AND 手部置信度 > 0.6:
    输出 YOLO 静态词
else:
    无输出
```

关键参数（可调）：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 速度阈值 | 0.01 (归一化) | 区分动态/静态 |
| 静默确认帧数 T | 10 帧 (~0.3s) | 防抖 |
| YOLO 确认帧数 N | 15 帧 (~0.5s) | 持久化门控 |
| YOLO 运行间隔 | 5 帧 | 降频省算力 |
| 手部丢失清缓存帧数 M | 30 帧 (~1s) | 连续丢失才清 |

### 5. 时序模型
- **1D Conv 编码层**：84 维输入 → 两个 Conv1d(kernel=3, stride=2) 级联（总降采样 /4），升维到 256 维（T→T/4）+ LayerNorm
- **BiLSTM**：2 层双向 LSTM（hidden_size=512），13.5M 参数（3515 词表）/ 10.4M（vocab=479 词表，实测 13,515,451 / 10,403,551）
- **Linear + LogSoftmax**：输出到词表大小的 log 概率
- **blank_bias 初始化**：FC 层 blank token 的 bias 初始化为 +5.32，使 P(blank) ~ 0.995。不给正 bias 时 P(blank) 会在 1 epoch 内从 0 → 1.0，导致 blank 坍塌。这是训练稳定性必需的设计，非 hack
- **可选视觉融合**：支持 MobileNetV3-Small 576d 特征融合（`--visual-fusion raw/projected`），但实验证明 ImageNet 特征不适用于手语，当前默认 kp-only

### 6. CTC 解码 + 后处理
- 贪心解码（取每帧最大概率的词）
- 后处理：连续重复字符合并 + blank 标签过滤
- blank penalty 正则（threshold=0.55, weight=20.0）防止 blank 坍塌
- 熵正则（weight=0.01）鼓励多样化输出

### 7. Activity Detection（数据预处理）
- 训练时检测手部丢失帧（全零帧），切掉首尾丢失段
- 保留连续有效段（≥5 帧），间隔 ≤3 帧的短丢失合并
- 效果：collapse 31.2% → 9.4%（-70%），但 WER 未显著改善（token 错误是主要瓶颈）

---

## v1 明确不做（v2 考虑）

| 项目 | 原因 |
|------|------|
| BiLSTM 替为单向 | 双向带来 ~150-300ms 延迟，人无感知 |
| 语言模型校正 | 贪心后接 KenLM/n-gram，先跑通再优化 |
| Beam search | 实验证明与贪心等价（P(blank)≈0.77，概率分布太尖锐）。不改模型架构无价值 |
| 近形手势混淆 | 属训练数据和模型能力问题，非架构问题 |
| MediaPipe Holistic | Hands 够用，肢体语义不明显时省算力 |
| MobileNetV3 视觉特征 | ImageNet 预训练特征与手语无关，实验证明反而降低 WER（84.79% vs 66.58%）。domain-specific 视觉 encoder 留 v2 |

---

## 训练流程（离线）

```
CE-CSL 视频
  → MediaPipe Hands 逐帧提取关键点
  → normalize_hand 手腕归一化
  → 保存 .npy (每个视频一个文件)
  → activity_detect 切手部丢失帧
  → 标签按 / 分割为词序列
  → 训练 1D Conv(/4 降采样) + BiLSTM(2层,双向) + CTC
  → 导出 .pt 权重
```

训练代码为独立实现（`src/train.py`、`src/dataset.py`、`src/model.py`），未复用 TFNet 训练框架。

**数据扩展路径（已交付）**：
- 孤立词：`src/extract_isolated_words.py`（MediaPipe + normalize_hand → (T,84) .npy）+ `src/build_isolated_index.py`（clean_word 匹配 top-478 词表）+ `src/isolated_dataset.py`（IsolatedKeypointDataset + CombinedDataset 混入 CE-CSL train）。产物：`isolated_words/` 1098 .npy + index.json（87 token / 94 匹配视频）
- 后续：SLR_Dataset 25K 孤立词预训练 + CSL-Daily 20K 数据扩展（详见 `docs/temporary/实验方案.md`）

---

## TFNet 复用清单

实际只复用了 `WER.py`。模型、训练、数据加载均为独立实现（`src/model.py`、`src/train.py`、`src/dataset.py`）。

| 模块 | 状态 |
|------|------|
| `WER.py` | 复用（唯一） |
| 其余所有模块 | 未复用，独立实现 |

---

# 前后端实时识别系统（Web 应用架构 v2）

## 动机与目标

Phase 5 旁路 YOLO 静态手势权重已训好（L1290 mAP50=0.985），但主路实时管线（Phase 4）尚未实现。为验证训练结果 + 承载后续主路/静态词，搭建 Web 化实时识别系统。分阶段落地，S1 先验证 YOLO 训练成果，S2/S3 逐步接入主路与融合仲裁。

**设计原则**：推理与 API 解耦（推理跑独立线程/进程，不阻塞 WS 事件循环）；前端采集摄像头、后端只算识别（演示灵活）；低算力设备可关闭旁路退化为纯时序识别（延续 v1 约束）。

## 总体架构

```
┌─────────────── 前端（浏览器）────────────────┐
│  getUserMedia 摄像头                         │
│  Canvas 缩放(480p) + JPEG 压缩 → 10fps 抽帧  │
│  渲染层：画面 + 识别词条 + 句子文本 + 状态灯   │
│  WebSocket 客户端                            │
└───────────────┬─────────────────────────────┘
                │ WS：帧上行 / 结果下行
┌───────────────▼────────────── 后端 ──────────┐
│  FastAPI（asyncio，原生 WS 支持）            │
│  ┌──────── 推理核心（独立线程，防阻塞）──────┐  │
│  │  帧 → 旁路: YOLO 静态分类(每5帧)         │  │
│  │     → 主路: MediaPipe→84d→滑动窗口       │  │
│  │            → BiLSTM+CTC→句子文本         │  │
│  │     → 仲裁层(速度门控+防抖+三态状态机)    │  │
│  │     → 词/句结果回传                       │  │
│  └──────────────────────────────────────────┘  │
│  模型: hand_landmarker.task / l1290 best.pt    │
│        / csldaily_iso best.pt / vocab.json     │
│  配置: config.yaml（顺带解决路径硬编码待办）    │
└───────────────────────────────────────────────┘
```

## 技术选型

| 项 | 选择 | 理由 |
|----|------|------|
| 后端框架 | FastAPI | 原生 asyncio + WebSocket，实时推流不额外开线程处理长连接；Flask 需第三方插件 |
| 前端摄像头 | 浏览器 `getUserMedia` | 任何带摄像头设备都能连，演示灵活（推荐方案） |
| 帧传输 | Canvas 缩放 480p + `toDataURL` JPEG（~50-150KB/帧）@ 10fps | 局域网延迟 ~10-30ms；主路识别节奏秒级，10fps 足够 |
| 推理隔离 | 独立线程（后续可独立进程） | YOLO ~30-80ms/帧、BiLSTM 150-300ms 不卡死 WS 事件循环 |

## 分阶段落地

| 阶段 | 内容 | 状态 |
|------|------|------|
| **S1** | 只接旁路 YOLO：帧→YOLO→35类→防抖→前端显示 | **已完成**（2026-08-02），验证了 `l1290 best.pt` |
| **整句主路** | VAD 切句 → TFNet 整句 → 可选 LLM 通顺化，作为**默认模式** | **已完成**（2026-09-17，取代原 S2 计划） |
| **S3** | 仲裁层双路融合（并行而非前端切换） | 未做 |

**与原计划的偏差（为什么）**：原 S2 计划接关键点主路（MediaPipe→84d→滑动窗口→BiLSTM+CTC，顺带完成 Phase 4）。实际改为接 2026-08-22 研究出的「VAD + TFNet 整句」链路——关键点主路的 ~64% 是模态信息上限（已由多轮实验确认），接进 Web 只是把低天花板搬上界面。**关键点主路至今仍未接入 Web。**

实装文件布局（新代码放项目根目录，不混入 TFNet-main/）：

```
backend/main.py               # FastAPI 页面守卫 + 账号/历史/媒体 API + WS 鉴权/单会话 + recog-infer 线程
backend/media.py              # 图片一次性识别 + 视频异步任务/进度/媒体槽位（2026-12-15）
backend/storage.py            # SQLite（users/sessions/history）、PBKDF2 密码、会话 token 哈希
                              #   挂载 /static → frontend/（缺这行前端资源全 404，详见下方"已知限制"）
inference/realtime_pipeline.py    # 整句主路入口（VAD→TFNet→可选 LLM）
inference/sentence_recognizer.py  # SentenceVAD + 流式 SentenceRecognizer
inference/tfnet_recognizer.py     # TFNet 权重封装 + CTC 贪心解码
inference/static_yolo.py          # 旁路静态词（35 类 + 防抖）
inference/runtime_config.py       # config.yaml 加载 + 项目根推导
frontend/index.html + app.js      # 工作台（需登录）：摄像头/识别/LLM/结果/状态 + 历史写入
frontend/video.html + video.js    # 视频识别页（需登录）：上传/模式/LLM/附件进度/分段结果
frontend/image.html + image.js    # 图片识别页（需登录）：上传/静态词结果
frontend/login.html + login.js    # 登录/注册页（公开）
frontend/history.html + history.js # 识别历史页（需登录）
frontend/settings.html + settings.js # 设置页（需登录）：显示名称/修改密码
frontend/shell.js                 # 公共顶栏：用户显示名 / 退出 / 401 跳登录
frontend/app.css                  # 柔和界面风（light）token 与全部页面组件样式（覆盖 Tabler 主题）
frontend/vendor/                  # Tabler v1.5.1 本地 vendor（MIT）+ LICENSE.tabler.txt（基础 reset/表单）
config.yaml                       # 权重路径、VAD/防抖、feed_stride、refine、storage.db_path/session_days
data/app.db                       # 本地 SQLite（账号/会话/历史，含密码摘要；gitignore，不入库）
start_server.py                   # 一键启动（自签证书 + HTTPS），在仓库根目录
```

**前端样式来源**：页面视觉为「柔和界面风」（light；Indigo/Mist/Cloud 等 token、24px 卡片圆角、彩色柔光阴影、宽留白），全部定义在 `frontend/app.css`；Tabler `@tabler/core@1.5.1`（MIT，本地 vendor 不走 CDN）仅提供基础 reset / 表单样式，主题已被覆盖为浅色柔和。Tabler CSS 自带 `[hidden]{display:none!important}`，故靠 `hidden` 切换面板可靠。`vendor/tabler.min.js` 已下载但**当前未引用**（本页不需要其 JS 组件）。界面清单、结构关系与交互逻辑见 `docs/permanent/UI_SPEC.md`。

## WS 接口契约（实装）

- **鉴权**：需有效 `rs_session` Cookie（HttpOnly）；未登录 → 下发 `error` 后 `close(4401)`，前端跳 `/login`，不重连。
- **单会话**：推理状态为进程级全局，`_active_ws` 保证同一时刻仅一个活跃识别会话；被占用（或媒体任务占用媒体槽位）时下发 `error` 后 `close(4409)`。模型未加载则 `close(1013)`。
- **上行**：`WS /ws/recog`
  - `{type:"frame", data:"data:image/jpeg;base64,...", ts}` — 10fps，480p JPEG q0.6（实测 ~33KB/帧）
  - `{type:"mode", mode:"sentence"|"static"}` — 默认 `sentence`；模式按会话保持
  - `{type:"config", refine:bool, api_key:str}` — LLM 开关与 key（仅存内存，不落盘不日志）
- **下行**：
  - `{type:"sentence", words:[...], refined:"...", ts}` — `refined` 空串＝未修正（正常降级）
  - `{type:"static_word", word, conf, ts}`
  - `{type:"error", msg}` — 登录失效/会话占用/模型加载进度与推理异常（同错 5s 内只发一条，防逐帧刷屏）
- 模式是**前端切换**，非并行融合（S3 才做仲裁）

## 账号、会话与历史（2026-12-14 追加）

- **页面**：`/login`（公开，登录/注册）、`/`（需登录）、`/history`（需登录）、`/settings`（需登录）。未登录访问受保护页面 `303 → /login`；已登录访问 `/login` `303 → /`。完整页面清单/流程详见 `docs/permanent/UI_SPEC.md`。
- **账号 API**：`POST /api/auth/register|login|logout|profile|password`、`GET /api/auth/me`。密码存 PBKDF2-HMAC-SHA256（随机盐、310k 迭代）；会话 token 随机生成，DB 只存 SHA-256；Cookie `rs_session` 为 `HttpOnly; SameSite=Lax; Path=/; Max-Age=7d`，HTTPS 或 `RS_COOKIE_SECURE=1` 时加 `Secure`；登录失败同 IP+用户名 60s 内 ≥5 次返回 429。
- **历史 API**：`GET/POST/DELETE /api/history`、`DELETE /api/history/{id}`，均按当前登录 user_id 隔离；记录由工作台前端在结果卡片入列时通过 `fetch` 写入（写入失败静默，不阻塞展示）。
- **存储**：`backend/storage.py` + SQLite `data/app.db`（表 users / sessions / history）；`config.yaml` 的 `storage.db_path` / `storage.session_days`，可用 `RS_DB_PATH` 覆盖数据库路径。`data/` 已加入 .gitignore。
- **多用户边界**：账号/历史/设置页面可多用户并发；**识别（WS）仍为全局单会话**（第二个连接 4409），因为推理线程/队列/识别器状态未按会话隔离。要真并发需重构推理会话状态。

## 媒体识别（2026-12-15 追加：图片 / 视频）

- **页面**：`/video`（上传视频 + 模式/LLM 选项 + 异步进度/分段结果）、`/image`（上传图片 + 一次性静态词识别）；顶部栏导航扩展为 `识别 / 视频 / 图片 / 历史 / 设置`，均需登录。
- **API**：`POST /api/media/image`（multipart，JPEG/PNG/WebP ≤10MB，`predict_once` 无去抖，响应含 `saved`）；`POST /api/media/video`（multipart + `mode/refine/api_key`，≤100MB、≤30 秒，立即返回 `job_id`）；`GET /api/media/video/{job_id}`（仅创建者，返回状态/进度/结果/错误/`saved`）。页面与路由保护在 `backend/main.py`；识别业务在 `backend/media.py`。
- **并发**：媒体任务共享一个进程级槽位，同一时刻只运行一个；WS 活跃时媒体接口 409，媒体槽位占用时 WS 返回 `close(4409)`。图片复用主 YOLO 的 `predict_once()`；视频整句/静态词分别建独立 `RealtimePipeline` / `StaticYOLO` 实例，避免与摄像头串状态。
- **结果与历史**：整句结果 `kind="sentence"`（`ts` 为相对视频开头的毫秒数），静态结果 `kind="static"`；任务结束后把识别结果自动写入当前用户 `history`；临时视频文件处理后删除；任务状态仅内存（约 1 小时/200 条，重启丢失）。
- **静态去重**：同一词连续输出只保留一次；连续约 2 个采样帧（0.2s）没有确认词后再次出现同词才作为新手势输出。
- **部署依赖**：`requirements.txt` 增加 `python-multipart>=0.0.20`；生产 nginx `client_max_body_size` 已从 16m 调到 128m（2026-12-15 已随功能部署同步）。
- **验证**：新增 `tests/test_media.py` 27 项；与 LLM key 测试合计 36 项全部通过；本地 8011 真实 HTTP 与 Edge CDP 上传图片/视频（桌面/390px 移动）验证通过，详见 `UI_SPEC.md` 第 9 节与 `CHANGELOG.md`。

## 性能约束与实测（2026-09-17）

| 项 | 实测 | 影响 |
|----|------|------|
| MediaPipe IMAGE 模式 | **92ms/帧 @640×480**（真实视频帧）、75ms @256×256；无人手的空帧仅 ~33ms | 处理上限 ~11fps ≈ 前端 10fps 推流速率，**余量几乎为零** |
| TFNet 整句前向 | 22-128ms（依窗口长度，RTX 5060） | 可接受，非瓶颈 |
| TFNet 首载 | 10.2-10.8s（838MB 权重） | 故惰性加载；加载期经 `error` 通道告知前端 |
| YOLO 静态推理 | ~17ms/帧（GPU） | 非瓶颈 |

**降载决策：`config.yaml` 的 `sentence.feed_stride: 2`** — VAD 以 5fps 采样喂入（每 2 帧取 1 帧），让处理速率反超到达速率。实测 `[perf]` 日志队列深度恒为 0、平均 81ms/帧。
**代价（必须记住）**：模型看到的手势采样率约为训练的 1/6（原 30fps → 5fps），识别召回下降（dev-00001 词数 5→3）。**拿满质量需给 MediaPipe 上 GPU delegate 或换更快检测器，属后续工作。**

**空闲兜底**：VAD 靠"动→静 silence_frames 帧"切句，说完就停/视频末尾没有这段静默时本句会永远攒着（离线脚本是靠末尾显式 `flush()` 才拿到结果的）。后端在无新帧达 `sentence.idle_flush_s`(1.5s) 时主动 flush，并丢弃在途旧帧避免污染下一句。

## 已知限制

- **前端资源必须挂静态目录**：`backend/main.py` 早期只注册 `GET /` 返回 index.html，导致 `/app.js` `/app.css` `/vendor/*` 全部 404 —— 浏览器里是**无样式且不连 WS 的空壳**，而 `GET /` 一直返回 200。现已 `app.mount("/static", StaticFiles(FRONTEND_DIR))`，页面引用走 `/static/...`。**验证前端不能只测根路径。**
- **整句模式是"说完再出"**：VAD 需静默 20 帧（10fps 下 2s）判定句末，再加推理 22-128ms 与可选 LLM 联网时间 → 秒级延迟。前端用静态文案说明，不做假的逐字输出
- **浏览器实测**：离线（20 条 dev，WER 52.99%、平均切句 2.0）与 WS 端到端（推真实视频帧收到 `sentence`）已验证；UI 用无头 Edge 截图确认渲染（1440×1000 / 820×1180 / 390×844）；2026-12-14 追加用 Edge CDP 实测登录页、DOM 登录、工作台、历史/设置页、显示名称保存与移动端无横向溢出；2026-12-15 追加图片/视频上传、任务轮询、静句/静态结果与移动端两页验证通过。**真实摄像头画面与真实连续手语视频的识别质量仍需用户实测**。
- **LLM 修正默认关闭**：`text_refine.py` 用 DeepSeek 改写词序列，属 v1 约束（"不做语言模型校正"）之外的可选增强，默认不联网
- `vendor/tabler.min.js`（83KB）当前未被引用，保留待后续使用 Tabler 交互组件
- **账号系统边界**：开放注册（无邮箱验证/邀请码/关闭注册开关）、无找回密码/账号注销/管理后台、登录限流为单进程内存计数、无 CSRF token/CSP/HSTS；**识别 WS/媒体任务全局单槽位**（多用户仅账号/历史/设置/页面可并发）。详见 `UI_SPEC.md` 第 7、9 节。

## 平板/局域网访问（S1 已实现）

**核心约束**：`getUserMedia` 摄像头要求 **secure context**（HTTPS 或 localhost）。平板经局域网 `http://192.168.x.x:8000` 访问会被浏览器拦截摄像头。**唯一可用路径是 HTTPS**（自签证书，平板接受证书警告后可用）。

- **访问方式**：平板浏览器打开 `https://<局域网IP>:8000`（当前 `192.168.1.8`），接受自签证书警告 → 启动摄像头即测
- **证书**：`certs/cert.pem + key.pem`（自签，365 天），`backend/main.py` 检测存在即启用 HTTPS + 绑定 `0.0.0.0`；`start_server.py`（**在仓库根目录**）一键生成证书 + 启动
- **前端 WS 自适应**：`app.js` 按页面协议选 WS URL——页面 https → `wss://location.host`，否则 `ws://`（保证 wss 与 https 同源，避免 mixed-content 拦截）
- **前后端同源部署**：FastAPI 同时服务 `/`（静态页）和 `/ws/recog`（WS），避免跨源

**已确认的 L1290 权重性质**：yolov8s **检测**模型（task=detect，35 类），`infer()` 取整帧最高置信度框 class_id 映射类名（`YOLOv8/l1290_data.yaml` names）。类名如"时间/时候""你/您/你的/这"（一词多义以 / 分隔）。

**服务启停规范**：停服务必须用**精确 PID**（`Stop-Process -Id <pid>`），**禁止** `taskkill //F //IM python.exe` 按进程名全杀（2026-08-02 事故：误杀 CSL-Daily 训练进程）。查 PID：`Get-CimInstance Win32_Process -Filter "Name='python.exe'"`。
