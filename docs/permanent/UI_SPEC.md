# 无声之眼 · 前端界面与交互说明

> 本文只描述**当前已经实现、可运行的界面与交互**，以代码为准（冲突裁决：代码 > CHANGELOG > 本文）。
> 适用范围：`frontend/`（index/login/history/settings 页面、app/shell/login/history/settings 脚本、app.css）、`backend/main.py`、`backend/storage.py`、`config.yaml`。
> 更新日期：2026-12-14。每新增页面 / 弹窗 / 路由 / API / WebSocket 消息类型，必须同步更新本文的清单、路由表与交互流程。

## 1. 界面清单与统计

### 1.1 统计

| 类型 | 数量 | 说明 |
|---|---|---|
| 独立页面（路由页面） | **4** | `/login` 登录/注册页（公开）；`/` 识别工作台（需登录）；`/history` 识别历史（需登录）；`/settings` 账号设置（需登录） |
| 二级页面 / 子状态页 | 0 | 全部为独立路由页或同页子状态，无额外嵌套路由 |
| Tab 视图 | **2 组（4 个）** | 登录页「登录 / 注册」；工作台「整句识别 / 静态词」 |
| 自建弹窗 / 抽屉 / 浮层 | 0 | 无 modal / drawer / popover |
| 浏览器原生对话框 | 2 | ① 摄像头启动失败 `alert(...)`；② 历史页「清空全部」`confirm(...)` |
| 条件提示层（非独立页面） | 4 | 非 HTTPS 顶部提示条 `#https-banner`；后端状态徽标 `#back-hint`；模式提示 `#sent-hint`；摄像头未启动占位 `.video-placeholder` |
| 其他状态标记 | 3 | `.live-badge`（摄像头运行中）、`.video-chip`（10fps·480p）、`.empty-hint`（结果/历史空态） |
| 后端入口 | 见 2.3 | 4 个页面路由 + `/static/*` + `/health` + 10 个 `/api/*` + `WS /ws/recog` |

### 1.2 页面清单与结构

**页面列表**

| 页面 | 路由 / 文件 | 访问权限 | 作用 |
|---|---|---|---|
| 登录 / 注册页 | `/login` → `frontend/login.html` + `login.js` | 公开；已登录访问会 303 到 `/` | 登录、注册、自动登录后跳工作台 |
| 识别工作台 | `/` → `frontend/index.html` + `shell.js` + `app.js` | 需登录；未登录 303 到 `/login` | 摄像头采集、整句/静态词识别、LLM 开关、结果卡片、状态条 |
| 识别历史 | `/history` → `frontend/history.html` + `shell.js` + `history.js` | 需登录；未登录 303 到 `/login` | 查看当前账号的云端识别记录、删除单条、清空全部 |
| 设置 | `/settings` → `frontend/settings.html` + `shell.js` + `settings.js` | 需登录；未登录 303 到 `/login` | 修改显示名称、修改密码 |

**公共顶部栏（`/`、`/history`、`/settings` 共用，`shell.js` 注入用户信息与退出逻辑）**

```
┌ 顶部栏 .app-topbar ─────────────────────────────────────────────────┐
│ 品牌（图标 + 无声之眼 + Silent Eye · 实时手语识别）                     │
│ 导航 .app-nav：识别(/) · 历史(/history) · 设置(/settings)              │
│ 右侧操作（按页面）：[整句+静态词 标签] [WS 连接状态 #ws-dot/#ws-label]    │
│                     [用户胶囊 #nav-user-name] [退出 #nav-logout]       │
└──────────────────────────────────────────────────────────────────────┘
```

**工作台 `/` 结构**（12 栏桌面：摄像头 7 + 识别记录 5；≤1024px 单列）：

```
/
├── 顶部栏（品牌 / 导航 / 模式标签 / WS 状态 / 用户 / 退出）
├── 全局条件层 #https-banner（仅非 HTTPS）
├── Hero .hero（eyebrow / 主标题「让手语，被看见。」/ 说明 / 两个能力标签）
├── 工作区 .workspace
│   ├── 摄像头面板 #camera-panel
│   │   ├── 标题 + 说明
│   │   ├── 视频框（#video / 占位 / LIVE / 10fps·480p）
│   │   └── 操作行（#btn-start、#btn-stop、#btn-fullscreen、#cam-state）
│   └── 识别记录面板 #results-panel
│       ├── 标题 + 副标题「最近 5 条 · 实时更新」
│       ├── 模式切换（#mode-sentence / #mode-static）
│       ├── LLM 选项（#refine-toggle、#refine-key、说明）
│       ├── 模式提示（#sent-hint）+ 后端状态（#back-hint）
│       └── 结果列表（#sentence-list / #word-list，互斥显示）
└── 状态条 .status-strip（#lamp-conn/#lamp-recog/#lamp-conf + #foot-* 统计）
```

**登录 / 注册页 `/login` 结构**：

```
├── 顶部栏（品牌 + 标签「CSL 手语实时识别」）
└── 居中卡片 .auth-card
    ├── 图标 + 标题「欢迎回来」+ 说明
    ├── Tab：登录（#tab-login）/ 注册（#tab-register）
    ├── 登录表单 #login-form：用户名 #login-username、密码 #login-password、错误 #login-error、提交 #login-submit
    ├── 注册表单 #register-form（hidden）：用户名 #reg-username、显示名称 #reg-display、
    │   密码 #reg-password、确认 #reg-confirm、错误 #register-error、提交 #register-submit
    └── 底部说明（HttpOnly Cookie / 7 天 / HTTPS）
```

**识别历史页 `/history` 结构**：顶部栏 → 页面头（标题「识别历史」、说明、`#history-count` 计数、`#history-clear` 清空全部）→ 白色卡片（错误提示 `#history-msg`、空态 `#history-empty`（去识别链接）、记录列表 `#history-list`）。每条记录 `.history-item`：类型标签（整句/静态词）、时间、删除按钮、词 chips、修正文本（或「未修正」/静态词「置信度 N%」）。

**设置页 `/settings` 结构**：顶部栏 → 页面头（标题「设置」）→ 两列卡片（≤1024px 单列）：
- 个人资料 `#profile-form`：用户名（只读禁用）、显示名称、保存按钮、错误/成功提示；
- 修改密码 `#password-form`：当前密码、新密码、确认新密码、更新按钮、错误/成功提示。

### 1.3 子状态（同页内视觉态，不是独立页面）

| 维度 | 状态 | 触发方式 | 界面表现 |
|---|---|---|---|
| 登录页 Tab | 登录 / 注册 | 点击 `#tab-login` / `#tab-register` | 对应按钮 `.active` + `aria-selected`；对应表单显示，另一个 `hidden`；清空错误提示 |
| 表单提交 | 进行中 | submit 后 fetch 进行中 | 提交按钮 `disabled`；登录/注册按钮文案变「登录中…」/「注册中…」；返回后恢复 |
| 表单错误 | 校验/接口错误 | 客户端校验失败或服务端 4xx | 行内 `.form-error` 显示中文错误；提交按钮恢复可用 |
| 登录态（全站） | 未登录 | 无有效 `rs_session` Cookie | 访问 `/`、`/history`、`/settings` → 303 `/login`；API → 401；WS → error + close 4401 |
| | 已登录 | 登录/注册成功（Set-Cookie） | 可访问页面；顶栏用户胶囊显示显示名称；访问 `/login` → 303 `/` |
| | 会话失效 | 过期 / 改密后旧会话被删 / Cookie 失效 | API 401；WS 以 4401 关闭；`app.js` 收到 4401 后跳 `/login`；`shell.js` / 页面脚本收到 401 跳 `/login` |
| WebSocket 连接 | 连接中 / 已连接 / 未连接 / 连接错误 | `connect()` 状态机 | 同原工作台：#ws-dot、#ws-label、#lamp-conn、#foot-ws；未连接 2s 自动重连 |
| | 识别会话被占用（4409） | 另一个已登录用户正在识别 | 收到 `error` 消息显示在 `#back-hint`，WS 以 4409 关闭；当前客户端仍会按 2s 重试（直到服务端空闲） |
| 摄像头 | 未启动 / 运行中 / 启动失败 | 同原工作台 | 同原工作台（占位/LIVE/按钮状态/柔光/错误 `#cam-state` + `alert`） |
| 识别模式 | 整句识别 / 静态词 | 点击 `#mode-sentence` / `#mode-static` | `#sentence-list` 与 `#word-list` 互斥显示；`#sent-hint` 仅整句可见；重置去重/置信度/识别灯 |
| 识别状态灯 | 空闲 / 识别中 / 识别完成 | 初始、切模式、收到 `static_word`/`sentence` | class `idle` / `recog`；文字同步 |
| LLM 修正 | 关（默认） / 开 | `#refine-toggle` change | `#refine-key` 显示或隐藏禁用；发 `config`；key 仅写 sessionStorage |
| 结果列表 | 空态 / 有结果 | `sentence` / `static_word` 到达 | `empty-hint` 被移除；prepend；最多 5 条 |
| 整句模型加载 | 加载中 / 已就绪 | 整句首帧后端下发 `error` | `#back-hint` 显示对应消息 |
| 历史页 | 加载中 / 空态 / 有记录 / 错误 | 进入页面 fetch；删除/清空后刷新；请求失败 | 加载时列表为空；无记录显示 `#history-empty`（带「去识别」按钮）；有记录显示计数与「清空全部」可用；失败 `#history-msg` 显示错误 |
| 设置页 | 已保存 / 错误 | 提交资料/密码 | `#profile-ok` / `#password-ok` 显示后 2.5s 隐藏；错误行内显示 |
| 全屏 | 开 / 关 | `#btn-fullscreen` | 浏览器 Fullscreen API；无额外页面状态 |

## 2. 界面之间关系（结构）

### 2.1 站点地图 / 信息架构

```
（公开）
└── /login  登录/注册页
      │ 登录/注册成功（Set-Cookie rs_session）
      ▼
（需登录，未登录访问均 303 → /login）
├── /            识别工作台
├── /history     识别历史（顶部栏导航「历史」）
└── /settings    账号设置（顶部栏导航「设置」）
```

- 顶部栏导航只在三个登录后页面出现，链接为 `/`、`/history`、`/settings`；当前页 `.nav-link.active`。
- 所有页面共享视觉外壳（品牌、soft card、按钮、输入、弹窗/提示样式）；登录页不显示导航，只显示品牌。
- 无侧边栏、无多级菜单、无前端路由库（不是 SPA；页面切换是浏览器整页跳转，由 FastAPI 返回对应 HTML / 303 重定向）。

### 2.2 关系说明（不是路由跳转的部分）

- **页面内 Tab**：登录页「登录/注册」切换两个表单（`hidden`）；工作台「整句识别/静态词」切换两个结果列表（`hidden`）。均不刷新页面、不改 URL。
- **页面 ↔ 后端**：
  - 页面 HTML：`GET /login`、`/`、`/history`、`/settings`（服务端按 Cookie 校验并 303 重定向）。
  - 账号/历史数据：`fetch` JSON API（`/api/auth/*`、`/api/history*`），同源、携带 Cookie。
  - 识别流：只有一条 WebSocket 长连接 `/ws/recog` 承载帧、模式、配置、识别结果；需有效登录 Cookie。
  - `/health` 仅供运维/探针，页面不调用。
- **共享脚本**：`shell.js` 在三个登录后页面加载，负责 `/api/auth/me` 填充 `#nav-user-name`、处理 `#nav-logout`，遇到 401 跳 `/login`。
- **弹窗归属**：无自建弹窗；原生 `alert` 由摄像头启动失败触发（工作台）；原生 `confirm` 由历史页「清空全部」触发。
- **重连关系**：WS 断开不离开页面，2s 自动重连并补发 mode/config；但会话失效(4401)直接回 `/login`；单会话占用(4409)则继续重试（错误显示在 `#back-hint`）。摄像头流不因 WS 重连自动停止。

### 2.3 路由表

**页面 / 静态 / 探针**

| 路径 | 方法 | 载体 | 权限 | 参数 | 说明 |
|---|---|---|---|---|---|
| `/login` | GET | `frontend/login.html` | 公开；已登录 303 → `/` | 无 | 登录/注册页 |
| `/` | GET | `frontend/index.html` | 需登录 Cookie；未登录 303 → `/login` | 无 | 识别工作台 |
| `/history` | GET | `frontend/history.html` | 需登录；未登录 303 → `/login` | 无 | 识别历史页 |
| `/settings` | GET | `frontend/settings.html` | 需登录；未登录 303 → `/login` | 无 | 账号设置页 |
| `/static/*` | GET | `frontend/` 静态目录 | 公开 | 路径 | `app.css`、各 `.js`、`vendor/tabler.min.css` 等 |
| `/health` | GET | `health()` | 公开 | 无 | 返回 `status / static_loaded / classes / sentence_loaded / mode / refine` |

**账号 API（除注册/登录/登出外均需登录 Cookie）**

| 路径 | 方法 | 权限 | 请求 JSON | 主要响应 / 错误 |
|---|---|---|---|---|
| `/api/auth/register` | POST | 公开 | `{username, password, display_name?}` | `200 {ok,user}` + Set-Cookie；`400` 校验失败；`409` 用户名已存在 |
| `/api/auth/login` | POST | 公开 | `{username, password}` | `200 {ok,user}` + Set-Cookie；`401` 用户名或密码错误；`429` 尝试过于频繁 |
| `/api/auth/logout` | POST | 公开（带 Cookie 则删会话） | — | `200 {ok}` 并清除 Cookie |
| `/api/auth/me` | GET | 需登录 | — | `200 {user}`；`401` 未登录或过期 |
| `/api/auth/profile` | POST | 需登录 | `{display_name}` | `200 {ok,user}`；`400` 校验失败；`401` |
| `/api/auth/password` | POST | 需登录 | `{current_password, new_password}` | `200 {ok}`；`400` 当前密码错误/新密码不合法；`401` |

**识别历史 API（均需登录；查询/删除均限定当前 user_id）**

| 路径 | 方法 | 权限 | 请求/参数 | 响应 / 错误 |
|---|---|---|---|---|
| `/api/history` | GET | 需登录 | query `limit`（默认 50，范围 1–200） | `200 {items:[...]}`，按 id 倒序 |
| `/api/history` | POST | 需登录 | `{kind:"sentence"\|"static", words:[...], refined?, conf?, ts?}` | `200 {ok,item}`；`400` kind 不合法；`401` |
| `/api/history/{item_id}` | DELETE | 需登录 | 路径 item_id | `200 {ok}`；`404` 不存在或不属于当前用户 |
| `/api/history` | DELETE | 需登录 | — | `200 {ok,removed}`（清空当前用户全部历史） |

**WebSocket**

| 路径 | 协议 | 权限 | 参数 | 说明 |
|---|---|---|---|---|
| `/ws/recog` | WebSocket | 需登录 Cookie；进程级同一时刻仅一个活跃识别会话 | 无 query | 上行 `frame` / `mode` / `config`；下行 `sentence` / `static_word` / `error`；未登录 close 4401；被占用 close 4409；模型未加载 close 1013 |

> `getUserMedia` 需要安全上下文：浏览器仅在 **HTTPS 或 localhost** 允许摄像头。局域网 HTTP 页面会显示 `#https-banner`，且摄像头会被浏览器拦截。

## 3. 关键业务流程（正常流 + 异常流）

### 3.1 访问守卫与会话

```mermaid
flowchart TD
    A[访问 / 或 /history 或 /settings] --> B{rs_session Cookie 有效?}
    B -- 否 --> C[303 Redirect /login]
    B -- 是 --> D[200 返回对应页面]
    E[访问 /login] --> F{已登录?}
    F -- 是 --> G[303 Redirect /]
    F -- 否 --> H[200 返回登录页]
    I[调用需登录 API] --> J{有效会话?}
    J -- 否 --> K[401 未登录或登录已过期]
    J -- 是 --> L[执行业务并返回]
    M[打开 WS /ws/recog] --> N{Cookie 有效?}
    N -- 否 --> O[下发 error 并以 4401 关闭]
    N -- 是 --> P{已有活跃识别会话?}
    P -- 是 --> Q[下发 error 并以 4409 关闭]
    P -- 否 --> R[接受并占用 _active_ws]
```

- 前端各页面脚本在收到 API 401 时跳 `/login`；`app.js` 在 WS `onclose` 且 code=4401 时跳 `/login`；`shell.js` 在 `/api/auth/me` 401 时跳 `/login`。
- 会话有效期由 `storage.session_days`（默认 7 天）决定；服务端每次校验都检查 `expires_at > now`。

### 3.2 注册 / 登录 / 退出 / 改密

- **注册**：登录页切到注册 Tab → 客户端校验（用户名≥3、密码≥8、两次密码一致）→ `POST /api/auth/register` → 服务端校验用户名格式（3-32 位中英文/数字/_.-）、密码长度（8-128）、显示名称（≤32，默认用户名）→ 唯一性（409）→ 写入 PBKDF2 摘要 + 随机盐 → 创建会话 token（DB 只存 SHA-256）→ `Set-Cookie: rs_session`（HttpOnly, SameSite=Lax, Secure 当 HTTPS 或 `RS_COOKIE_SECURE=1`, Path=/, Max-Age=7d）→ 前端 `location.replace('/')`。异常：校验 400 / 重复 409 / 网络错误显示在 `#register-error`，提交按钮恢复。
- **登录**：`POST /api/auth/login` → 同 IP+用户名 60 秒内失败 ≥5 次返回 429「尝试过于频繁，请稍后再试」；查用户并验证 PBKDF2（用 `hmac.compare_digest`）→ 失败 401「用户名或密码错误」；成功清空失败计数 → 创建会话 → Set-Cookie → `location.replace('/')`。异常显示在 `#login-error`。
- **退出**：三个登录后页面的 `#nav-logout` → `POST /api/auth/logout`（删除当前 token hash 对应会话行）→ 清除 Cookie → 跳 `/login`；即使网络失败前端也回登录页。
- **修改密码**：设置页提交 → 客户端校验当前密码非空、新密码≥8、两次一致 → 服务端先验证当前密码（错误 400）→ 更新摘要 → **删除该用户其他所有会话**（当前会话保留）；成功清空表单并显示「密码已更新」；旧密码登录失败，其他设备会话 `GET /api/auth/me` 变 401。
- **空/非法输入**：前端先拦截并给出中文提示；服务端仍独立校验，防止绕过前端。

### 3.3 启动 / 停止摄像头

```mermaid
flowchart TD
    A[点击 #btn-start] --> B[getUserMedia video 1280x720]
    B -- 成功 --> C[video.srcObject = stream; video.play()]
    C --> D[启动禁用 / 停止启用；占位隐藏、LIVE 显示；边框柔光]
    B -- 失败 --> E[cam-state 显示原因 + 原生 alert]
    F[点击 #btn-stop] --> G[停止所有 track；清空 srcObject]
    G --> H[启动可用 / 停止禁用；状态复位；识别灯置空闲]
    H --> I[WS 不断开；结果与历史不变]
```

### 3.4 帧上行循环（工作台）

- `setInterval(sendFrame, 100)`；前提：`stream` 存在、`ws.readyState === OPEN`、`video.readyState ≥ 2`；节流 `now - lastFrameTs < 100ms` 则跳过。
- 发送前若 `ws.bufferedAmount > 4 * 640 * 480 * 0.5` 则 `dropCount++`（无逐帧 ack 的积压估算）。
- 取帧：canvas 640×480 → `toDataURL('image/jpeg', 0.6)` → `ws.send({type:'frame', data, ts})` → `sentCount++` → `renderStats()`。
- 异常：无流/未连接/视频未就绪直接跳过；`ws.send` 失败静默；连接断开由 `onclose` 进入重连或 4401 跳登录。

### 3.5 模式切换（工作台 Tab）

- 点击 `#mode-sentence` / `#mode-static` → `switchMode(next)`：同步 `.active` 与 `aria-pressed`；互斥显示 `#sentence-list` / `#word-list`；`#sent-hint` 仅整句可见；重置 `lastWord`/`lastWordTs`、`#lamp-conf`=「--」、识别灯置「空闲」；发送 `{type:'mode', mode}`。
- WS 不连通时 `sendMsg` 静默丢弃；`onopen` 会补发当前 mode 与 config，保证 UI 与服务端一致；单会话占用时仅本地切换，重连后按当前值补发。

### 3.6 识别结果回显与历史写入

```mermaid
flowchart TD
    A[ws.onmessage] --> B{JSON 合法?}
    B -- 否 --> Z[忽略]
    B -- 是 --> C[recvCount++]
    C --> D{msg.type}
    D -- sentence --> E[addSentenceCard：词 chips + 修正文本/未修正]
    E --> F[sentenceCount++；识别灯=识别完成；保存历史 POST /api/history]
    D -- static_word --> G{有效且与上次不同或间隔>2.5s?}
    G -- 是 --> H[addCard + 保存历史 POST /api/history]
    G -- 否 --> I[不入卡；仍更新识别灯/置信度]
    D -- error --> J[#back-hint 显示 msg]
    E --> K[renderStats]
    H --> K
    I --> K
    J --> K
```

- 正常：`sentence` → 整句卡（最多 5 条）→ `saveHistory('sentence', words, refined, null, ts)`；`static_word` → 通过前端 2.5 秒同词去重后入卡 → `saveHistory('static', [word], '', conf, ts)`。
- 历史写入由前端 `fetch('/api/history', POST)` 完成（同源 Cookie）；失败静默、不重试、不阻塞识别展示；因此「只保存浏览器实际展示过的结果」，若写入失败该条本地仍显示但不会进历史。
- `error` → `#back-hint` 转义显示；空串隐藏；后端对推理异常有 5 秒同错抑制。
- 异常：字段缺省/类型不符时卡片渲染有降级；断线期间收到的服务端结果不补发；刷新后工作台结果列表清空（历史在 `/history`）。

### 3.7 LLM 文本修正开关与 Key

- 初始 `refineOn=false`；`#refine-key` 隐藏禁用；从 `sessionStorage['refine_key']` 恢复输入框内容但开关保持关。
- 勾选 → 显示并启用 key 输入框 → 发送 `config {refine:true, api_key:<当前值>}`；取消 → 隐藏禁用 → `config {refine:false, api_key:""}`。
- key 输入 `input` 时写 sessionStorage；若开关开启立即重发 config（覆盖「先开开关后填 key」）。
- 后端 `refine` 仅当「开且有非空 key（或环境变量 `DSH_DS_KEY`）」才调用 DeepSeek；失败 `refine_text` 降级返回原词序列，前端看到空 `refined` 显示「未修正」；不阻塞展示。API key 不写入后端数据库，也不写入历史表；只在 WS 内存配置中持有。

### 3.8 历史页交互

- 进入 `/history`：`history.js` 调 `GET /api/history?limit=100`。成功 → 渲染 `#history-list`（倒序），更新 `#history-count`（共 N 条）与 `#history-clear` 可用性；空 → 显示 `#history-empty`。
- 删除单条：点击记录内「删除」→ 按钮禁用 → `DELETE /api/history/{id}` → 成功移除 DOM 项、更新计数/空态；404/网络错误在 `#history-msg` 显示，按钮恢复可用。后端校验 user_id，不能删除其他用户记录。
- 清空全部：点击 `#history-clear` → 原生 `confirm('确定清空全部识别历史吗？此操作不可撤销。')` → 确认后 `DELETE /api/history` → 清空列表、显示空态；取消不做任何事；失败提示并恢复按钮。
- 所有记录字段用 `textContent` 创建 DOM（不拼 innerHTML），避免 XSS。
- 401：跳 `/login`。

### 3.9 设置页交互

- 进入 `/settings`：`shell.js` 与 `settings.js` 各调一次 `/api/auth/me`（分别填顶栏用户名与表单）；401 跳 `/login`。
- 个人资料：显示名称非空且 ≤32 → `POST /api/auth/profile {display_name}` → 成功更新表单、`#nav-user-name`、显示「已保存」（2.5s 后隐藏）；失败显示 `#profile-error`。用户名 `disabled` 不可改。
- 修改密码：当前密码非空、新密码 ≥8、两次一致 → `POST /api/auth/password {current_password,new_password}` → 成功清空密码表单并显示「密码已更新」；当前密码错/新密码不合法/网络错误显示 `#password-error`。
- 取消/刷新：页面直接重载，未提交字段丢失（应用无草稿保存）。

### 3.10 全屏与非 HTTPS 提示

- 全屏：点击 `#btn-fullscreen` → 有 `document.fullscreenElement` 则 `exitFullscreen()`，否则 `requestFullscreen(document.documentElement)`；异常 `.catch` 静默；无业务状态变化。
- 非 HTTPS：工作台加载时若 `location.protocol !== 'https:'` 显示 `#https-banner`；点击 `#banner-close` 隐藏。WS URL 自适应：`https` → `wss://location.host/ws/recog`，否则 `ws://...`。

### 3.11 后端侧对应流程（与页面强相关）

- **WS 建立**：`accept` → 读 `rs_session` Cookie 校验会话（失败：下发错误并 `close(4401)`）→ 检查 `_active_ws`（被占用：下发错误并 `close(4409)`）→ 占用 `_active_ws` → 若 YOLO 未加载则 error + `close(1013)` → 重置 YOLO/管道状态、`_mode='sentence'`、`_refine` 取配置/环境默认 → 启动 `_pump` 输出泵 → 进入消息循环；全部包在 `try/finally`，结束清理 `_active_ws` 与 YOLO 防抖。
- **惰性加载**：整句模式首帧且整句管道未加载 → 下发 `error: "整句模型首次加载中（约 10 秒），请稍候…"` → `warmup` 约 10 秒 → `error: "整句模型已就绪"` → 入队。
- **推理线程**：全局单线程消费 `_in_q`；整句模式按 `feed_stride=2` 抽帧喂入、空闲 `idle_flush_s=1.5s` 主动 flush 兜底；静态模式逐帧 YOLO + 同类别连续帧防抖；异常 `error` 下行（同错 5s 抑制）。输出队列泵在超时（`static.frame_timeout_s` 默认 2s）时只在 static 模式重置 YOLO 防抖。
- **数据库初始化**：`storage.init_db()` 在模块加载和 startup 调用；文件默认 `data/app.db`，可用 `storage.db_path` 配置或 `RS_DB_PATH` 环境变量覆盖。

## 4. 单页面交互说明（按控件）

| 页面 / 控件 | 类型 | 触发 → 判断 → 结果 | 回退 / 异常 |
|---|---|---|---|
| 顶部栏导航 `.nav-link`（识别/历史/设置） | 链接 | 点击 → 浏览器整页跳转对应受保护路由 → 未登录 303 `/login` | 已登录直接进入；当前项 `.active` |
| `#nav-logout` 退出 | 按钮 | 点击 → 禁用 → `POST /api/auth/logout` → 跳 `/login` | 网络失败也跳登录页；会话过期自然失效 |
| 登录页 `#tab-login` / `#tab-register` | Tab 按钮 | 点击 → 切换 `.active`/aria-selected 与两个表单 hidden；清空错误 | 不刷新页面、不改 URL |
| 登录表单 `#login-form` | 表单 | submit → 非空校验 → `POST /api/auth/login` → 成功 `location.replace('/')` | 401/429/网络错误显示 `#login-error`；按钮恢复 |
| 注册表单 `#register-form` | 表单 | submit → 用户名≥3、密码≥8、两次一致 → `POST /api/auth/register` → 成功跳 `/` | 400/409/网络错误显示 `#register-error`；按钮恢复 |
| 工作台 `#btn-start` / `#btn-stop` / `#btn-fullscreen` | 按钮 | 同 3.3 / 3.10 | 同 3.3 / 3.10 |
| 工作台模式 Tab、LLM 开关、`#refine-key` | 控件 | 同 3.5 / 3.7 | WS 未连接时本地生效、重连补发 |
| 结果列表 `#sentence-list` / `#word-list` | 列表 | 收到识别消息 → prepend 卡片，最多 5 条；移除空态 | 写入历史失败不影响展示 |
| `#history-clear` 清空全部 | 按钮 | 点击 → 无记录时 disabled；否则 `confirm` → 确认 `DELETE /api/history` | 取消无操作；失败 `#history-msg` + 按钮恢复 |
| 历史项「删除」 | 按钮 | 点击 → 禁用 → `DELETE /api/history/{id}` → 移除该项并更新计数/空态 | 404/网络失败提示并恢复按钮 |
| 设置页 `#profile-form` | 表单 | submit → 显示名称非空且≤32 → `POST /api/auth/profile` → 更新导航名 +「已保存」 | 失败 `#profile-error`；按钮期间？仅提交时 disable 后恢复（当前代码未禁用 submit，见实现） |
| 设置页 `#password-form` | 表单 | submit → 当前密码非空、新密码≥8、两次一致 → `POST /api/auth/password` → 清空 +「密码已更新」 | 400/网络错误 `#password-error`；其他设备会话失效 |
| `#banner-close`、`#back-hint` 等原有提示 | 提示 | 同原工作台逻辑 | 同原工作台逻辑 |

### 4.1 键盘与可访问性

- 所有交互控件为原生 `button` / `a` / `input` / `form`；Tab 键可遍历，Enter/Space 可触发；登录页 Tab 使用 `role="tablist"` / `role="tab"` / `aria-selected` / `aria-controls`。
- 表单字段用 `<label>` 包裹并配 `.field-label`；`#refine-key` 有 `aria-label`；全屏按钮、banner 关闭按钮有 `aria-label`；错误/成功信息为 `role="alert"` / `role="status"`；历史页列表容器 `aria-live="polite"`。
- 焦点环：`:focus-visible` 统一使用 3px 靛蓝外环（见 `app.css`）；输入框/开关 focus 使用柔光外环。
- 颜色对比：正文 `#1f2937`、次要 `#64748b` 于 `#f1f5f9`/`#ffffff`；错误文字 `#9d174d` 于浅粉底。
- `prefers-reduced-motion: reduce` 下关闭卡片入场、LIVE 脉冲等动画与位移。

## 5. 数据传递规则

### 5.1 URL / query / params / 路由参数

- 无路由参数、无 hash 路由；页面路径固定为 `/login`、`/`、`/history`、`/settings`。
- 仅历史列表查询使用 query 参数 `limit`（默认 50，上限 200）；其他无 query。
- 前端不读取 `/health`；不携带自定义鉴权头（使用浏览器自动携带的同源 Cookie）。

### 5.2 账号 API 请求/响应字段

- 用户对象 `user`：`{id:int, username:str, display_name:str, created_at:int}`（秒级时间戳）；`public_user` 不暴露密码盐/摘要。
- 校验规则：用户名 `^[A-Za-z0-9_.\-\u4e00-\u9fff]{3,32}$`；密码 8–128 字符；显示名称 1–32 字符（空串时回退为当前值/用户名）。
- 错误响应：FastAPI 默认 `{"detail":"中文错误信息"}`；前端 `detailOf()` 优先显示字符串 detail。
- Cookie：`rs_session=<随机 token>`；`HttpOnly; SameSite=Lax; Path=/; Max-Age=7天`；`Secure` 当请求 scheme 为 https 或设置 `RS_COOKIE_SECURE=1`。

### 5.3 WebSocket 消息契约（`/ws/recog`）

**上行（浏览器 → 后端）**

| type | 字段 | 发送时机 | 说明 |
|---|---|---|---|
| `frame` | `data`: `data:image/jpeg;base64,...`；`ts`: 毫秒时间戳 | 摄像头运行且 WS 打开时每 100ms 取帧 | JPEG q0.6，640×480；后端校验前缀并解码 |
| `mode` | `mode`: `"sentence"` \| `"static"` | 模式切换；WS onopen 补发 | 其他值忽略 |
| `config` | `refine`: bool；`api_key`: string | LLM 开关变化 / key 输入（开启时）；WS onopen 补发 | key 只保存在 WS 内存；空则回落环境变量 `DSH_DS_KEY` |

**下行（后端 → 浏览器）**

| type | 字段 | 触发 | 前端处理 |
|---|---|---|---|
| `sentence` | `words: string[]`；`refined: string`；`ts` | 整句识别成句 | 整句卡片 + `POST /api/history`；`refined` 空串显示「未修正」 |
| `static_word` | `word: string`；`conf: number`；`ts` | 静态词通过后端防抖 | 2.5s 同词去重后入卡 + `POST /api/history`；更新置信度灯 |
| `error` | `msg: string` | 登录失效 / 会话占用 / 模型加载进度 / 模型未加载 / 推理异常 | `#back-hint` 显示；空串隐藏 |

**关闭码**：`4401` 未登录/会话失效（前端跳 `/login`、不重连）；`4409` 识别会话被占用（前端显示错误并按原逻辑 2s 重试）；`1013` 模型未加载（前端按断开处理）；其他断开重连 2s。

### 5.4 前端内存状态（无全局 store 框架）

- 各页面脚本用 IIFE 隔离；`app.js` 为工作台模块级状态：`ws`、`stream`、`lastFrameTs`、`sentCount`、`recvCount`、`dropCount`、`sentenceCount`、`mode`（默认 `sentence`）、`refineOn`（默认 false）、`lastWord`/`lastWordTs`、`frameCanvas`/`frameCtx`。
- `shell.js`：仅负责用户显示名与退出；`login.js` / `history.js` / `settings.js` 各自维护局部状态；无跨页面共享内存（整页跳转重置）。

### 5.5 本地存储

| 存储 | key | 值 | 生命周期 | 说明 |
|---|---|---|---|---|
| Cookie | `rs_session` | 会话 token（服务端只存其 SHA-256） | 7 天（Max-Age）；登出/改密（其他会话）清除 | `HttpOnly; SameSite=Lax; Path=/`；HTTPS 时 Secure |
| `sessionStorage` | `refine_key` | DeepSeek API Key 字符串 | 当前标签页会话 | 仅恢复输入框内容，开关仍默认关闭；不落库、不进历史 |
| Cookie / localStorage / IndexedDB | — | — | — | 未使用其他持久化 |

### 5.6 服务端存储与共享状态

- **SQLite（`data/app.db`，默认；`storage.db_path` / `RS_DB_PATH` 可覆盖，已被 .gitignore）**：表 `users`（id, username UNIQUE, display_name, password_salt, password_hash, created_at）、`sessions`（token_hash PK, user_id FK, created_at, expires_at）、`history`（id, user_id FK, kind, words_json, refined_text, conf, ts, created_at）。
- 密码：PBKDF2-HMAC-SHA256、每用户 16 字节随机盐、310,000 次迭代；比较用 `hmac.compare_digest`。
- 会话：`secrets.token_urlsafe(32)`；DB 存 token 的 SHA-256；查询时校验 `expires_at` 并清理过期行；改密保留当前会话、删除其他会话。
- 历史隔离：所有查询/删除带 `user_id` 条件；删除他人条目返回 404；`words` 最多 50 项、每项 100 字符，`refined` 最多 500 字符。
- **当前多用户限制**：推理线程、输入/输出队列、`_mode` / `_refine`、识别器状态是进程级全局的；因此 WS 层用 `_active_ws` 保证**同一时间只有一个活跃识别会话**，第二个已登录用户连接会收到 4409 提示并在其释放后可再连。账号、历史、设置页面可多用户并发使用。
- 登录限流：同 IP + 用户名 60 秒内失败 ≥5 次返回 429（进程内存字典，重启清空；不跨多进程共享）。

## 6. 视觉规范落地（柔和界面风，light / airy）

| 类别 | 规范 | 实现位置 / 值 |
|---|---|---|
| 主题 | light；低饱和；排除纯黑、纯饱和、1px 实色描边 | `frontend/app.css`（`<html>` 无 `data-bs-theme`；`app.css` 无 `border: 1px solid`） |
| 颜色 | Indigo `#6366f1` / Mist `#f1f5f9` / Cloud `#ffffff` / Blossom `#ec4899` / Mint `#10b981` / Amber `#f59e0b` | `:root` 变量；Blossom 只用于小面积情绪强调（eyebrow 点、LIVE 点、「最新」标签）；Mint 用于成功/连接/识别完成；Amber 用于连接中/丢帧/非 HTTPS 提示 |
| 字体 | Inter，回落 Nunito / system-ui / Segoe UI / 中文系统字体；字重 400/500/600/700；字号 12/14/16/20/28/36 | `--font-sans`、`--text-*`；不加载外部字体 |
| 圆角 | 卡片 24px；按钮 / 输入 16px；图标 999px；结果/历史小卡 20px | `--radius-*` |
| 间距 | 8px 基准；最大宽度 1200px；容器 24px；卡片内边距 32px（窄屏 24/20）；元素间距 24px；Hero 与工作区间距 96px（窄屏递减） | `--page-max-width`、`--section-gap`、`.soft-card`、`.workspace` 等 |
| 阴影 | 卡片 rest `0 12px 32px rgba(148,163,184,.25)`；hover `0 24px 48px rgba(99,102,241,.20)`；按钮 rest `0 10px 24px rgba(99,102,241,.25)`；hover `0 18px 32px rgba(99,102,241,.35)`；pressed `inset 0 4px 10px rgba(67,56,202,.28)` | `--shadow-*` |
| 按钮 | 主按钮靛蓝填充 / 白字 / 16px 圆角 / 16px·500 / padding 12px 24px；hover 上浮 4px；active 缩放 .96 + 内阴影；过渡 300ms | `.btn.btn-soft-primary`；次按钮 `.btn-soft-secondary`；圆形 `.btn.icon-btn`；紧凑导航按钮 `.btn-nav` |
| 卡片交互 | hover 上浮 8px、阴影转靛蓝 20%、图标块放大 1.1、底色 10%→16%；过渡 500ms | `.soft-card`、`.panel-icon` |
| 输入 | Mist 底 / 无描边 / 16px 圆角 / padding 14px 20px；focus 转白 + 4px 靛蓝 20% 外环 + `0 10px 26px` 14% 柔光；300ms | `.form-control.soft-input`、`.form-control.refine-key` |
| Icon Chip | 圆形 40px（品牌/面板/用户头像）、56px（空态/占位/登录头）；主色 10% 底、主色图标；无边框无阴影 | `.brand-mark`、`.panel-icon`、`.empty-art`、`.placeholder-icon`、`.user-avatar` |
| 新增页面组件 | 登录卡 `.auth-card`（居中、宽 460）；导航胶囊 `.nav-link.active`；历史卡 `.history-item`（Mist 底 20px 圆角）；设置双列 `.settings-grid`（≤1024px 单列）；错误 `.form-error`（浅粉底深玫红字）；成功 `.form-ok`（薄荷底深绿字） | `app.css` 对应区块 |
| 动效 | 卡片 hover 500ms；按钮 300ms；入场 `cardIn` 300ms；`prefers-reduced-motion` 关闭全部动画与位移 | `@keyframes cardIn/livePulse`、媒体查询 |
| 响应式 | ≤1024px：工作区单列、设置单列、卡片 padding 24、视频框横幅、隐藏顶栏标签；≤640px：容器 16、卡片 20、主标题 28、模式 Tab 占满、顶栏换行（品牌/右侧/导航）、无横向溢出（实测 390px scrollWidth=390） | `@media (max-width: 1024px)` / `(max-width: 640px)` |

**偏离/说明**：Inter 字体未随仓库携带，按规范优先级回落到系统字体；不引入外部 CDN（局域网/平板离线可用）。Tabler 仅提供基础 reset / 表单样式，主题全部由 `app.css` 覆盖为柔和浅色。

## 7. 上线相关能力与未做项

**已具备**
- 账号：开放注册（用户名+密码）、登录、退出、登录限流、显示名称修改、密码修改（其他设备会话失效）、PBKDF2 哈希、HttpOnly/SameSite Cookie。
- 数据：每用户隔离的识别历史（查看、删除单条、清空全部），页面刷新后仍可查；SQLite 单文件存储（默认 `data/app.db`，已 gitignore）。
- 访问控制：4 个页面路由守卫 + 10 个 API 鉴权 + WS 鉴权；所有用户数据接口按 user_id 隔离。
- 识别：原有整句/静态词识别、LLM 开关、单会话保护（4409）。
- 部署相关环境变量：`RS_DB_PATH`（数据库路径）、`RS_COOKIE_SECURE=1`（反向代理终止 TLS 时强制 Secure Cookie）、`DSH_DS_KEY`（服务端 LLM 默认 key）；`config.yaml` 的 `storage.db_path` / `storage.session_days`。

**未做 / 已知边界（上线前按需补）**
- 无邮箱/手机号验证、无找回密码、无账号注销/管理后台、无邀请码/关闭注册开关（当前任何能访问 `/login` 的人都能注册）。
- 识别会话全局单槽位（第二个用户会收到 4409 重试）；无法同时多用户识别。账号/历史/设置可并发。
- 无图形验证码、无 2FA、无审计日志、无会话管理页；登录限流为单进程内存计数。
- 无 CSRF token（依赖 SameSite=Lax Cookie + JSON 同源请求；跨源带 JSON 会触发预检而本服务未开 CORS）；无 CSP/HSTS 响应头。
- 历史写入由前端保存：网络失败/关闭页面时可能丢记录；无重试队列。历史无分页 UI（取最近 100 条）。
- 无前端构建链/PWA（无 manifest/service worker），仍为原生静态页面。

## 8. 在哪里看（按优先级）

### ① 产品 / 设计交付（最权威，需求层面）

- 本项目**没有** PRD、Axure/墨刀/Figma 原型或独立交互批注文件；视觉规范来自用户提供的「柔和界面风」规范，其 token 与组件落地在 `frontend/app.css`。
- 历史设计参考记录：`docs/permanent/CHANGELOG.md`（2026-09-17 前端 Tabler 化；2026-12-14 柔和界面风、命名改为「无声之眼」；2026-12-14 续：登录/注册/历史/设置）。
- 参考技能目录 `frontend-page-generator/` 是外部/辅助的前端生成规范，**不是本项目的产品文档**，也不作为技术栈依据；本项目只取其可适用规范（内联 SVG 图标、动效与可访问性、空/加载/错误态、无全局 reset）。

### ② 代码仓库（真实实现）

| 文件 | 作用 | 看什么 |
|---|---|---|
| `frontend/index.html` + `app.js` | 工作台（需登录） | 摄像头/识别记录/状态条；`connect()`（WS 与消息分发、4401 跳转）、摄像头启停、10fps 取帧、模式切换、LLM 开关、`saveHistory()`；25 个 JS 引用 id 契约 |
| `frontend/login.html` + `login.js` | 登录/注册页 | 两个 Tab 表单、客户端校验、`fetch` 到 `/api/auth/login|register`、错误显示 |
| `frontend/history.html` + `history.js` | 识别历史页 | `GET/DELETE /api/history*`、列表渲染（textContent 防 XSS）、单条删除、confirm 清空、空态/错误态 |
| `frontend/settings.html` + `settings.js` | 设置页 | `/api/auth/me` 加载资料、资料保存、密码修改、成功/错误提示 |
| `frontend/shell.js` | 公共顶栏逻辑 | `/api/auth/me` 填充用户名、401 跳登录、退出按钮 POST logout |
| `frontend/app.css` | 全部视觉与组件样式 | `:root` token、`.soft-card`、`.btn.btn-soft-primary`、`.mode-switch`、`.sentence-card`、`.word-card`、新增 `.app-nav` / `.auth-*` / `.page-head` / `.history-*` / `.settings-*`、响应式与 reduced-motion |
| `backend/main.py` | FastAPI 应用 | 页面路由与守卫、账号 API、历史 API、`/health`、`/static` 挂载、`ws_recog`（登录态 + `_active_ws` 单会话 + 识别循环）、登录限流 |
| `backend/storage.py` | SQLite 存储层 | `init_db / create_user / hash_password / verify_password / create_session / get_user_by_session / delete_other_sessions / add_history / list_history / delete_history / clear_history` |
| `config.yaml` | 运行配置 | `storage.db_path`、`storage.session_days` 及既有推理配置 |
| `docs/permanent/CHANGELOG.md` | 决策记录 | 每次新增页面/接口的原因与验证输出 |

### ③ 运行时 / 调试工具

- 启动：`python start_server.py`（用 conda env `yolov8` 的 Python；HTTPS + 自签证书）或 `python -m backend.main --no-https`（仅本机调试）。
- 浏览器：打开 `/login` 注册/登录；DevTools → **Network** 看 `/api/*` 与 `WS /ws/recog` 报文，**Application → Cookies** 看 `rs_session`（HttpOnly），**Application → Session Storage** 看 `refine_key`；**Console** 看客户端异常。
- 接口探针：`GET /health`；`GET /api/auth/me`（带 Cookie）验证会话；无 Cookie 访问受保护页面应 303 到 `/login`。
- 首次用整句模型仍需加载约 10 秒；页面会在 `#back-hint` 显示后端消息。
- 无 Storybook、无页面流插件（无前端构建工具，无 `unplugin-pageflow`）。

### ④ 补充

- 当前界面数量与权限口径以本文第 1、2 节为准；如后续提供 PRD / Figma，应先对照并更新本文。
- 若未来要支持多用户同时识别：需要把推理状态从进程全局改为按会话隔离（模型共享、VAD/缓冲/解码状态独立，或每会话独立 worker），并移除 `_active_ws` 单槽位保护；届时更新第 5.6 节与第 7 节。
- 若未来加邮箱验证/密码重置/管理员/关闭注册，请同步更新第 2.3 节路由表、第 3.2 节流程与第 7 节能力清单。
