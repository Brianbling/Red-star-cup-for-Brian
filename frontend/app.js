'use strict';

// WS 地址跟随页面协议：页面是 https（平板经局域网访问）→ wss；否则 ws
const WS_URL = (location.protocol === 'https:'
  ? 'wss://' + location.host
  : 'ws://' + location.host) + '/ws/recog';
const FPS = 10;                 // 上行帧率
const FRAME_MS = 1000 / FPS;    // 采样周期
const JPEG_QUALITY = 0.6;       // 与后端契约一致
const W = 640, H = 480;         // 480p 目标尺寸
const CARD_MAX = 5;             // 结果卡片上限
const FRAME_TIMEOUT_MS = 400;   // 超过该时长无新帧 → 判定连接卡住
const REFINE_KEY_STORE = 'refine_key';  // LLM key 只存本会话

// ---- DOM ----
const $ = id => document.getElementById(id);
const video      = $('video');
const btnStart   = $('btn-start');
const btnStop    = $('btn-stop');
const btnFull    = $('btn-fullscreen');
const camState   = $('cam-state');
const banner     = $('https-banner');
const bannerClose = $('banner-close');
const wsDot      = $('ws-dot');
const wsLabel    = $('ws-label');
const lampConn   = $('lamp-conn');
const lampRecog  = $('lamp-recog');
const lampConf   = $('lamp-conf');
const wordList   = $('word-list');
const sentenceList = $('sentence-list');
const btnModeSentence = $('mode-sentence');
const btnModeStatic   = $('mode-static');
const sentHint   = $('sent-hint');
const backHint   = $('back-hint');
const refineToggle = $('refine-toggle');
const refineKey  = $('refine-key');
const footWs     = $('foot-ws');
const footSent   = $('foot-sent');
const footRecv   = $('foot-recv');
const footDrop   = $('foot-drop');
const footSentence = $('foot-sentence');

// ---- 状态 ----
let ws = null;
let stream = null;
let lastFrameTs = 0;
let sentCount = 0;
let recvCount = 0;
let dropCount = 0;
let sentenceCount = 0;
let mode = 'sentence';     // 'sentence' 整句 | 'static' 静态词
let refineOn = false;      // LLM 文本修正开关
let lastWord = '';         // 防抖：同词不重复入卡
let lastWordTs = 0;

// ---- 摄像头 ----
async function startCamera() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    video.classList.remove('placeholder');
    btnStart.disabled = true;
    btnStop.disabled = false;
    camState.textContent = '运行中 · 10fps · 480p JPEG 上行';
  } catch (err) {
    camState.textContent = '摄像头启动失败：' + (err && err.message ? err.message : err);
    alert('无法访问摄像头，请检查浏览器权限设置。');
  }
}

function stopCamera() {
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
    video.srcObject = null;
  }
  btnStart.disabled = false;
  btnStop.disabled = true;
  camState.textContent = '未启动 · 10fps · 480p JPEG';
  setRecogState('空闲');
}

// ---- 取帧上行（防抖：上一次发送未落盘则不叠发，计丢帧） ----
const frameCanvas = document.createElement('canvas');
frameCanvas.width = W;
frameCanvas.height = H;
const frameCtx = frameCanvas.getContext('2d');

function sendFrame() {
  if (!stream || !ws || ws.readyState !== WebSocket.OPEN) return;
  if (video.readyState < 2) return; // 无可用帧

  const now = Date.now();
  if (now - lastFrameTs < FRAME_MS) return; // 节流到 10fps
  lastFrameTs = now;

  // 发送缓冲区积压超过约 4 帧时，旧帧作废、新帧取代 → 计丢帧
  // （后端无逐帧 ack，唯一可靠的丢帧信号是浏览器 send 缓冲积压）
  if (ws.bufferedAmount > 4 * (W * H * 0.5)) {
    dropCount++;
  }

  frameCtx.drawImage(video, 0, 0, W, H);
  const dataUrl = frameCanvas.toDataURL('image/jpeg', JPEG_QUALITY);

  try {
    ws.send(JSON.stringify({ type: 'frame', data: dataUrl, ts: now }));
    sentCount++;
  } catch (err) {
    // 发送失败通常意味着连接已断，交给 onclose 统一处理
  }
  renderStats();
}

// ---- 模式 / LLM 修正上行 ----
// WS 未打开时静默丢弃：模式与配置在 onopen 里补发，避免重连后退回服务端默认
function sendMsg(obj) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  try {
    ws.send(JSON.stringify(obj));
  } catch (err) {
    // 发送失败通常意味着连接已断，交给 onclose 统一处理
  }
}

function sendConfig(refine) {
  sendMsg({ type: 'config', refine: refine, api_key: refine ? refineKey.value.trim() : '' });
}

function switchMode(next) {
  mode = next;
  const isSentence = next === 'sentence';
  btnModeSentence.classList.toggle('active', isSentence);
  btnModeStatic.classList.toggle('active', !isSentence);
  btnModeSentence.setAttribute('aria-pressed', String(isSentence));
  btnModeStatic.setAttribute('aria-pressed', String(!isSentence));
  sentenceList.hidden = !isSentence;
  wordList.hidden = isSentence;
  sentHint.hidden = !isSentence;
  // 切换后服务端与前端展示都从这一句重新开始
  lastWord = '';
  lastWordTs = 0;
  lampConf.textContent = '--';
  setRecogState('空闲');
  sendMsg({ type: 'mode', mode: next });
}

// ---- WebSocket ----
function connect() {
  // 建连期状态灯置"连接中"
  wsDot.className = 'dot';
  wsLabel.textContent = '连接中';
  lampConn.textContent = '连接中';
  lampConn.className = 'lamp-value connecting';
  footWs.textContent = '连接中';

  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    wsDot.className = 'dot ok';
    wsLabel.textContent = '已连接';
    lampConn.textContent = '已连接';
    lampConn.className = 'lamp-value recog';
    footWs.textContent = '已连接';
    // 重连后服务端状态退回默认，补发当前模式与修正配置
    sendMsg({ type: 'mode', mode: mode });
    sendConfig(refineOn);
    // 连接恢复后重启采样
    lastFrameTs = 0;
  };

  ws.onmessage = (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (err) {
      return;
    }
    recvCount++;
    if (msg.type === 'static_word') {
      // 后端已做同类别连续帧防抖；前端再按 2.5s 去重展示，避免同一手势反复入卡
      const now = Date.now();
      if (msg.word && (msg.word !== lastWord || now - lastWordTs > 2500)) {
        lastWord = msg.word;
        lastWordTs = now;
        addCard(msg.word, msg.conf, msg.ts);
        saveHistory('static', [msg.word], '', msg.conf, msg.ts);
      }
      setRecogState('识别中');
      lampConf.textContent = formatConf(msg.conf);
    } else if (msg.type === 'sentence') {
      // 整句模式没有中间态：VAD 攒够静默后一次前向直接出词序列 + 修正文本
      addSentenceCard(msg.words, msg.refined, msg.ts);
      sentenceCount++;
      setRecogState('识别完成');
      saveHistory('sentence', Array.isArray(msg.words) ? msg.words : [], msg.refined || '', null, msg.ts);
    } else if (msg.type === 'error') {
      // 后端把加载进度/异常走这条通道；不显示的话整句首次加载会静默十秒
      showBackendStatus(msg.msg);
    }
    renderStats();
  };

  ws.onclose = (ev) => {
    wsDot.className = 'dot bad';
    wsLabel.textContent = '未连接';
    lampConn.textContent = '未连接';
    lampConn.className = 'lamp-value idle';
    footWs.textContent = '未连接';
    setRecogState('空闲');
    // 会话失效：服务端以 4401 关闭，回到登录页而不是无限重连
    if (ev && ev.code === 4401) {
      location.href = '/login';
      return;
    }
    // 断线重连
    setTimeout(connect, 2000);
  };

  ws.onerror = () => {
    wsDot.className = 'dot bad';
    wsLabel.textContent = '连接错误';
    footWs.textContent = '错误';
  };
}

// ---- 结果渲染 ----
function addCard(word, conf, ts) {
  // 移除占位提示
  const empty = wordList.querySelector('.empty-hint');
  if (empty) empty.remove();

  const li = document.createElement('li');
  li.className = 'word-card';
  li.innerHTML =
    '<span class="word">' + escapeHtml(word) + '</span>' +
    '<span class="meta"><span class="conf">' + formatConf(conf) +
    '</span><br><span class="time">' + fmtTime(ts) + '</span></span>';
  wordList.prepend(li);

  // 只保留最近 CARD_MAX 条
  while (wordList.children.length > CARD_MAX) {
    wordList.removeChild(wordList.lastChild);
  }
}

function addSentenceCard(words, refined, ts) {
  const empty = sentenceList.querySelector('.empty-hint');
  if (empty) empty.remove();

  const list = Array.isArray(words) ? words.filter(w => String(w).trim() !== '') : [];
  const text = refined ? String(refined).trim() : '';

  const li = document.createElement('li');
  li.className = 'sentence-card';
  li.innerHTML =
    '<div class="sent-words">' + (list.length
      ? list.map(w => '<span class="chip">' + escapeHtml(w) + '</span>').join('')
      : '<span class="sent-empty">未识别到词</span>') + '</div>' +
    // refined 为空串是正常降级（未开 LLM 或调用失败），不留空行
    '<div class="sent-note ' + (text ? 'refined' : 'unrefined') + '">' +
      escapeHtml(text || '未修正') + '</div>' +
    '<div class="sent-time">' + fmtTime(ts) + '</div>';
  sentenceList.prepend(li);

  while (sentenceList.children.length > CARD_MAX) {
    sentenceList.removeChild(sentenceList.lastChild);
  }
}

// 写入云端识别历史（失败静默，不阻塞识别展示；登录态由 HttpOnly Cookie 携带）
function saveHistory(kind, words, refined, conf, ts) {
  try {
    fetch('/api/history', {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({
        kind: kind,
        words: Array.isArray(words) ? words : [],
        refined: refined || '',
        conf: conf === null || conf === undefined ? null : Number(conf),
        ts: ts || null,
      }),
    }).catch(() => {});
  } catch (err) {
    // 忽略：历史记录是次要功能
  }
}

// 后端状态/异常提示（加载进度走这里，避免整句首次加载静默十秒）
function showBackendStatus(text) {
  backHint.innerHTML = escapeHtml(text || '');
  backHint.hidden = !text;
}

function setRecogState(text) {
  lampRecog.textContent = text;
  const active = text === '识别中' || text === '识别完成';
  lampRecog.className = 'lamp-value ' + (active ? 'recog' : 'idle');
}

function fmtTime(ts) {
  return ts ? new Date(ts).toLocaleTimeString('zh-CN', { hour12: false }) : '--';
}

function formatConf(conf) {
  const c = Number(conf);
  if (isNaN(c)) return '--';
  return (c * 100).toFixed(0) + '%';
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderStats() {
  footSent.textContent = sentCount;
  footRecv.textContent = recvCount;
  footDrop.textContent = dropCount;
  footSentence.textContent = sentenceCount;
}

// ---- 驱动 ----
btnStart.addEventListener('click', startCamera);
btnStop.addEventListener('click', stopCamera);
btnFull.addEventListener('click', () => {
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  } else {
    document.documentElement.requestFullscreen().catch(() => {});
  }
});

// 非 secure context（局域网 http）下摄像头会被浏览器拦截，引导用户走 https
if (location.protocol !== 'https:') {
  banner.hidden = false;
}
bannerClose.addEventListener('click', () => { banner.hidden = true; });

btnModeSentence.addEventListener('click', () => { switchMode('sentence'); });
btnModeStatic.addEventListener('click', () => { switchMode('static'); });

// key 仅从 sessionStorage 恢复输入框内容，开关保持关闭，由用户手动开启
refineKey.value = sessionStorage.getItem(REFINE_KEY_STORE) || '';

refineToggle.addEventListener('change', () => {
  refineOn = refineToggle.checked;
  refineKey.hidden = !refineOn;
  refineKey.disabled = !refineOn;
  sendConfig(refineOn);
});

// 先开开关再填 key 也要生效：输入即重发当前配置
refineKey.addEventListener('input', () => {
  sessionStorage.setItem(REFINE_KEY_STORE, refineKey.value.trim());
  if (refineOn) sendConfig(true);
});

// 全局采样循环：有流且 WS 打开时定时取帧
setInterval(sendFrame, FRAME_MS);
connect();
