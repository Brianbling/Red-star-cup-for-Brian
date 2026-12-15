(function () {
  'use strict';

  const input = document.getElementById('image-input');
  const dropzone = document.getElementById('image-dropzone');
  const previewWrap = document.getElementById('image-preview-wrap');
  const preview = document.getElementById('image-preview');
  const fileName = document.getElementById('image-file-name');
  const fileMeta = document.getElementById('image-file-meta');
  const clearBtn = document.getElementById('image-clear');
  const errorEl = document.getElementById('image-error');
  const actions = document.getElementById('image-actions');
  const submitBtn = document.getElementById('image-submit');
  const resultEmpty = document.getElementById('image-result-empty');
  const emptyTitle = document.getElementById('image-empty-title');
  const emptyDesc = document.getElementById('image-empty-desc');
  const resultBody = document.getElementById('image-result-body');
  const resultWord = document.getElementById('image-result-word');
  const resultConf = document.getElementById('image-result-conf');
  const resultNote = document.getElementById('image-result-note');
  const savedEl = document.getElementById('image-saved');

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
  let currentFile = null;
  let objectUrl = null;
  let busy = false;

  function setError(text) {
    errorEl.textContent = text || '';
    errorEl.hidden = !text;
  }

  function setEmpty(title, desc) {
    emptyTitle.textContent = title;
    emptyDesc.textContent = desc;
    resultEmpty.hidden = false;
    resultBody.hidden = true;
    savedEl.hidden = true;
  }

  function resetResult() {
    setEmpty('等待识别…', '先选择一张图片，再点击「识别手势」，结果会显示在这里。');
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + ' KB';
    return (bytes / 1024 / 1024).toFixed(1) + ' MB';
  }

  function typeLabel(file) {
    const t = (file.type || '').toLowerCase();
    if (t === 'image/png' || /\.png$/i.test(file.name)) return 'PNG';
    if (t === 'image/webp' || /\.webp$/i.test(file.name)) return 'WebP';
    return 'JPG';
  }

  function revokeUrl() {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      objectUrl = null;
    }
  }

  function selectFile(file) {
    if (!file || busy) return;
    setError('');
    const typeOk = ALLOWED_TYPES.indexOf(file.type) !== -1 || /\.(jpe?g|png|webp)$/i.test(file.name);
    if (!typeOk) {
      setError('只支持 JPG、PNG、WebP 格式的图片。');
      return;
    }
    if (file.size > MAX_BYTES) {
      setError('图片不能超过 10 MB，请压缩后再试。');
      return;
    }
    revokeUrl();
    objectUrl = URL.createObjectURL(file);
    currentFile = file;
    preview.src = objectUrl;
    preview.alt = '待识别的图片预览：' + file.name;
    fileName.textContent = file.name;
    fileMeta.textContent = typeLabel(file) + ' · ' + formatBytes(file.size);
    dropzone.hidden = true;
    previewWrap.hidden = false;
    actions.hidden = false;
    submitBtn.disabled = false;
    clearBtn.disabled = false;
    resetResult();
    input.value = '';
  }

  function showBusyResult() {
    setEmpty('正在识别…', '正在分析图片中的手势，请稍候。');
  }

  function renderResult(data) {
    const word = data && data.word;
    if (!word) {
      const msg = data && data.message ? data.message : '这张图片里没有检测到 35 类静态手势，换一张更清晰的照片试试。';
      setEmpty('没有识别到明确手势', msg);
      return;
    }
    const conf = data.conf;
    resultWord.textContent = word;
    if (conf === null || conf === undefined || Number.isNaN(Number(conf))) {
      resultConf.hidden = true;
      resultConf.textContent = '置信度 --';
    } else {
      resultConf.hidden = false;
      resultConf.textContent = '置信度 ' + Math.round(Number(conf) * 100) + '%';
    }
    resultNote.textContent = '识别到的静态手语词：' + word + '。';
    savedEl.hidden = !data.saved;
    resultEmpty.hidden = true;
    resultBody.hidden = false;
  }

  async function submit() {
    if (!currentFile || busy) return;
    setError('');
    busy = true;
    submitBtn.disabled = true;
    clearBtn.disabled = true;
    submitBtn.textContent = '识别中…';
    showBusyResult();

    const form = new FormData();
    form.append('file', currentFile, currentFile.name);
    try {
      const res = await fetch('/api/media/image', {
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
        const msg = (data && (data.detail || data.message)) || '图片识别失败，请稍后再试。';
        setError(msg);
        setEmpty('识别失败', '请查看上方的提示，修改后重试。');
        return;
      }
      renderResult(data || {});
    } catch (err) {
      setError('网络异常，图片识别失败。');
      setEmpty('识别失败', '请检查网络连接后重试。');
    } finally {
      busy = false;
      submitBtn.textContent = '识别手势';
      submitBtn.disabled = !currentFile;
      clearBtn.disabled = !currentFile;
    }
  }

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

  resetResult();
})();
