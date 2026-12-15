(function () {
  'use strict';

  const input = document.getElementById('video-input');
  const dropzone = document.getElementById('video-dropzone');
  const previewWrap = document.getElementById('video-preview-wrap');
  const preview = document.getElementById('video-preview');
  const fileName = document.getElementById('video-file-name');
  const fileMeta = document.getElementById('video-file-meta');
  const clearBtn = document.getElementById('video-clear');
  const errorEl = document.getElementById('video-error');
  const options = document.getElementById('video-options');
  const modeSentence = document.getElementById('video-mode-sentence');
  const modeStatic = document.getElementById('video-mode-static');
  const refineBlock = document.getElementById('video-refine-block');
  const refineToggle = document.getElementById('video-refine-toggle');
  const refineKey = document.getElementById('video-refine-key');
  const modeHint = document.getElementById('video-mode-hint');
  const actions = document.getElementById('video-actions');
  const submitBtn = document.getElementById('video-submit');
  const emptyEl = document.getElementById('video-result-empty');
  const emptyTitle = document.getElementById('video-empty-title');
  const emptyDesc = document.getElementById('video-empty-desc');
  const progressEl = document.getElementById('video-progress');
  const progressTitle = document.getElementById('video-progress-title');
  const progressPercent = document.getElementById('video-progress-percent');
  const progressTrack = document.getElementById('video-progress-track');
  const progressBar = document.getElementById('video-progress-bar');
  const progressText = document.getElementById('video-progress-text');
  const resultBody = document.getElementById('video-result-body');
  const summaryEl = document.getElementById('video-result-summary');
  const listEl = document.getElementById('video-result-list');
  const savedEl = document.getElementById('video-saved');

  const MAX_BYTES = 100 * 1024 * 1024;
  const MAX_SECONDS = 30;
  const JOB_TIMEOUT_MS = 6 * 60 * 1000;
  const ALLOWED_TYPES = ['video/mp4', 'video/webm', 'video/quicktime'];
  const ALLOWED_EXT = /\.(mp4|webm|mov|mkv|avi)$/i;

  let currentFile = null;
  let objectUrl = null;
  let mode = 'sentence';
  let busy = false;
  let pollTimer = null;
  let pollStarted = 0;
  let pollFailures = 0;

  function setError(text) {
    errorEl.textContent = text || '';
    errorEl.hidden = !text;
  }

  function setEmpty(title, desc) {
    emptyTitle.textContent = title;
    emptyDesc.textContent = desc;
    emptyEl.hidden = false;
    progressEl.hidden = true;
    resultBody.hidden = true;
    savedEl.hidden = true;
  }

  function resetResult() {
    setEmpty('等待识别…', '先选择一个视频，再点击「开始识别」，结果会按时间顺序显示在这里。');
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + ' KB';
    return (bytes / 1024 / 1024).toFixed(1) + ' MB';
  }

  function formatDuration(sec) {
    const n = Number(sec);
    if (!Number.isFinite(n) || n <= 0) return '—';
    return n.toFixed(1) + ' 秒';
  }

  function formatTimecode(ms) {
    const n = Number(ms);
    if (!Number.isFinite(n)) return '—';
    const total = Math.max(0, Math.round(n / 1000));
    const m = Math.floor(total / 60);
    const s = total % 60;
    return (m < 10 ? '0' : '') + m + ':' + (s < 10 ? '0' : '') + s;
  }

  function detailOf(data) {
    if (!data) return '';
    if (typeof data.detail === 'string') return data.detail;
    if (Array.isArray(data.detail) && data.detail.length) {
      return data.detail.map((x) => (x && x.msg) || '').filter(Boolean).join('；');
    }
    if (typeof data.message === 'string') return data.message;
    return '';
  }

  function make(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  function revokeUrl() {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
  }

  function syncModeUi() {
    const sentence = mode === 'sentence';
    modeSentence.classList.toggle('active', sentence);
    modeSentence.setAttribute('aria-pressed', sentence ? 'true' : 'false');
    modeStatic.classList.toggle('active', !sentence);
    modeStatic.setAttribute('aria-pressed', sentence ? 'false' : 'true');
    refineBlock.hidden = !sentence;
    modeHint.textContent = sentence
      ? '整句模式：说完一句、静止约 2 秒后出结果；视频末尾会自动补一句识别。'
      : '静态词模式：同一个手势稳定约 1.5 秒才会输出，适合一个动作定格。';
  }

  function syncRefineUi() {
    refineKey.hidden = !refineToggle.checked;
    refineKey.disabled = busy || !refineToggle.checked;
  }

  function setBusy(next) {
    busy = next;
    dropzone.disabled = next;
    input.disabled = next;
    clearBtn.disabled = next || !currentFile;
    submitBtn.disabled = next || !currentFile;
    submitBtn.textContent = next ? '识别中…' : '开始识别';
    modeSentence.disabled = next;
    modeStatic.disabled = next;
    refineToggle.disabled = next;
    refineKey.disabled = next || !refineToggle.checked;
  }

  function clearPoll() {
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  }

  function updateProgress(percent, title, message) {
    const p = Math.max(0, Math.min(100, Number(percent) || 0));
    progressEl.hidden = false;
    emptyEl.hidden = true;
    resultBody.hidden = true;
    savedEl.hidden = true;
    progressBar.style.width = p + '%';
    progressPercent.textContent = Math.round(p) + '%';
    progressTrack.setAttribute('aria-valuenow', String(Math.round(p)));
    progressTitle.textContent = title || '正在识别…';
    progressText.textContent = message || '';
  }

  function commitFile(file, url, duration) {
    revokeUrl();
    objectUrl = url;
    currentFile = file;
    preview.src = objectUrl;
    preview.load();
    fileName.textContent = file.name;
    fileMeta.textContent = formatBytes(file.size) + (Number.isFinite(duration) ? ' · 时长 ' + duration.toFixed(1) + ' 秒' : '');
    dropzone.hidden = true;
    previewWrap.hidden = false;
    options.hidden = false;
    actions.hidden = false;
    setError('');
    resetResult();
    setBusy(false);
    input.value = '';
  }

  function selectFile(file) {
    if (!file || busy) return;
    setError('');
    const typeOk = ALLOWED_TYPES.indexOf(file.type) !== -1 || ALLOWED_EXT.test(file.name);
    if (!typeOk) {
      setError('只支持 MP4、WebM、MOV 等视频格式。');
      return;
    }
    if (file.size > MAX_BYTES) {
      setError('视频不能超过 100 MB，请压缩或剪短后再试。');
      return;
    }

    const url = URL.createObjectURL(file);
    const probe = document.createElement('video');
    probe.preload = 'metadata';
    probe.muted = true;
    probe.style.display = 'none';
    document.body.appendChild(probe);

    let handled = false;
    const finish = () => {
      if (handled) return;
      handled = true;
      probe.removeAttribute('src');
      probe.load();
      probe.remove();
    };

    probe.onloadedmetadata = () => {
      const duration = Number(probe.duration);
      finish();
      if (Number.isFinite(duration) && duration > MAX_SECONDS + 0.05) {
        URL.revokeObjectURL(url);
        setError('视频不能超过 30 秒，请剪短后再试。');
        return;
      }
      commitFile(file, url, duration);
    };
    probe.onerror = () => {
      finish();
      URL.revokeObjectURL(url);
      setError('无法读取这个视频，请换一个 MP4 / WebM 文件。');
    };
    probe.src = url;
  }

  function renderResults(job) {
    clearPoll();
    const results = Array.isArray(job.results) ? job.results : [];
    const finishedMode = job.mode === 'static' ? 'static' : 'sentence';
    if (!results.length) {
      setBusy(false);
      setEmpty(
        '没有识别到结果',
        finishedMode === 'sentence'
          ? '这段视频里没有切出完整的句子，试试光线更亮、动作更完整的视频。'
          : '这段视频里没有稳定的静态手势，试试拍一个定住的单词动作。'
      );
      return;
    }

    listEl.textContent = '';
    if (finishedMode === 'sentence') {
      results.forEach((item, index) => {
        const li = make('li', 'sentence-card media-result-item');
        const words = make('div', 'sent-words');
        const list = Array.isArray(item.words) ? item.words.filter((w) => String(w).trim() !== '') : [];
        if (list.length) {
          list.forEach((w) => words.appendChild(make('span', 'chip', String(w))));
        } else {
          words.appendChild(make('span', 'sent-empty', '未识别到词'));
        }
        const refined = item.refined ? String(item.refined).trim() : '';
        const note = make('p', 'sent-note ' + (refined ? 'refined' : 'unrefined'), refined || '未修正');
        const time = make('p', 'sent-time', formatTimecode(item.ts) + ' · 第 ' + (index + 1) + ' 句');
        li.appendChild(words);
        li.appendChild(note);
        li.appendChild(time);
        listEl.appendChild(li);
      });
    } else {
      results.forEach((item) => {
        const li = make('li', 'word-card media-result-item');
        const word = make('span', 'word', item.word ? String(item.word) : '--');
        const meta = make('span', 'meta');
        const conf = Number(item.conf);
        const confText = Number.isFinite(conf) ? '置信度 ' + Math.round(conf * 100) + '%' : '置信度 --';
        const confEl = make('span', 'conf', confText);
        const timeEl = make('span', 'time', formatTimecode(item.ts));
        meta.appendChild(confEl);
        meta.appendChild(document.createElement('br'));
        meta.appendChild(timeEl);
        li.appendChild(word);
        li.appendChild(meta);
        listEl.appendChild(li);
      });
    }

    summaryEl.textContent = (finishedMode === 'sentence' ? '整句识别' : '静态词')
      + ' · ' + formatDuration(job.duration) + ' · ' + results.length
      + (finishedMode === 'sentence' ? ' 段' : ' 个结果');
    savedEl.hidden = !job.saved;
    progressEl.hidden = true;
    emptyEl.hidden = true;
    resultBody.hidden = false;
    setBusy(false);
  }

  function failJob(message) {
    clearPoll();
    setBusy(false);
    setError(message || '视频识别失败，请稍后再试。');
    setEmpty('识别失败', '请查看上方的提示，或换一个视频再试。');
  }

  function pollJob(jobId) {
    pollTimer = setTimeout(async () => {
      if (!jobId) return;
      if (Date.now() - pollStarted > JOB_TIMEOUT_MS) {
        failJob('识别任务超时，请换一段更短的视频再试。');
        return;
      }
      try {
        const res = await fetch('/api/media/video/' + encodeURIComponent(jobId), {
          credentials: 'same-origin',
          headers: { Accept: 'application/json' },
        });
        if (res.status === 401) {
          location.href = '/login';
          return;
        }
        let data = null;
        try { data = await res.json(); } catch (err) { data = null; }
        if (!res.ok) {
          failJob(detailOf(data) || '查询识别任务失败。');
          return;
        }
        const job = data && data.job;
        if (!job) {
          failJob('识别任务返回为空。');
          return;
        }
        pollFailures = 0;
        if (job.status === 'done') {
          renderResults(job);
          return;
        }
        if (job.status === 'error') {
          failJob(job.error || job.message || '视频识别失败。');
          return;
        }
        const title = job.status === 'queued' ? '等待处理…' : '正在识别视频';
        updateProgress(job.progress, title, job.message || '正在处理视频，请稍候…');
        pollJob(jobId);
      } catch (err) {
        pollFailures += 1;
        if (pollFailures >= 5) {
          failJob('无法获取识别进度，请检查网络后重试。');
          return;
        }
        pollJob(jobId);
      }
    }, 800);
  }

  async function submit() {
    if (!currentFile || busy) return;
    setError('');
    setBusy(true);
    updateProgress(0, '正在上传…', '正在上传视频文件，请稍候。');

    const form = new FormData();
    form.append('file', currentFile, currentFile.name);
    form.append('mode', mode);
    form.append('refine', refineToggle.checked ? '1' : '0');
    if (refineToggle.checked) form.append('api_key', refineKey.value.trim());

    try {
      const res = await fetch('/api/media/video', {
        method: 'POST',
        body: form,
        credentials: 'same-origin',
      });
      if (res.status === 401) {
        location.href = '/login';
        return;
      }
      let data = null;
      try { data = await res.json(); } catch (err) { data = null; }
      if (!res.ok) {
        failJob(detailOf(data) || '视频上传失败，请稍后再试。');
        return;
      }
      if (!data || !data.job_id) {
        failJob('服务端没有返回识别任务。');
        return;
      }
      pollStarted = Date.now();
      pollFailures = 0;
      updateProgress(0, '等待处理…', '正在排队，马上开始识别。');
      pollJob(data.job_id);
    } catch (err) {
      failJob('网络异常，视频识别失败。');
    }
  }

  modeSentence.addEventListener('click', () => {
    if (busy || mode === 'sentence') return;
    mode = 'sentence';
    syncModeUi();
  });
  modeStatic.addEventListener('click', () => {
    if (busy || mode === 'static') return;
    mode = 'static';
    syncModeUi();
  });
  refineToggle.addEventListener('change', () => {
    syncRefineUi();
    if (refineToggle.checked) refineKey.focus();
  });
  refineKey.addEventListener('input', () => {
    try { sessionStorage.setItem('refine_key', refineKey.value); } catch (err) { /* 忽略隐私模式限制 */ }
  });

  dropzone.addEventListener('click', () => {
    if (!busy) input.click();
  });
  clearBtn.addEventListener('click', () => {
    if (!busy) input.click();
  });
  input.addEventListener('change', () => {
    if (input.files && input.files[0]) selectFile(input.files[0]);
  });
  submitBtn.addEventListener('click', submit);

  ['dragenter', 'dragover'].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add('is-dragging');
    });
  });
  ['dragleave', 'dragend'].forEach((evt) => {
    dropzone.addEventListener(evt, () => dropzone.classList.remove('is-dragging'));
  });
  dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('is-dragging');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      selectFile(e.dataTransfer.files[0]);
    }
  });
  document.addEventListener('dragover', (e) => e.preventDefault());
  document.addEventListener('drop', (e) => e.preventDefault());

  try { refineKey.value = sessionStorage.getItem('refine_key') || ''; } catch (err) { refineKey.value = ''; }
  submitBtn.disabled = true;
  syncModeUi();
  syncRefineUi();
  resetResult();
})();
