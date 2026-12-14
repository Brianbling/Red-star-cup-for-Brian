(function () {
  'use strict';

  const listEl = document.getElementById('history-list');
  const emptyEl = document.getElementById('history-empty');
  const msgEl = document.getElementById('history-msg');
  const countEl = document.getElementById('history-count');
  const clearBtn = document.getElementById('history-clear');

  let items = [];

  function setMsg(text) {
    msgEl.textContent = text || '';
    msgEl.hidden = !text;
  }

  function fmtDateTime(ts) {
    if (!ts) return '--';
    const d = new Date(ts);
    if (isNaN(d.getTime())) return '--';
    return d.toLocaleString('zh-CN', { hour12: false });
  }

  function make(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined && text !== null) el.textContent = text;
    return el;
  }

  function updateMeta() {
    const n = items.length;
    countEl.textContent = '共 ' + n + ' 条';
    countEl.hidden = n === 0;
    clearBtn.disabled = n === 0;
    emptyEl.hidden = n !== 0;
    listEl.hidden = n === 0;
  }

  function buildItem(item) {
    const li = make('li', 'history-item');
    li.dataset.id = String(item.id);

    const head = make('div', 'history-item-head');
    const kind = make('span', 'history-kind ' + (item.kind === 'static' ? 'static' : 'sentence'),
      item.kind === 'static' ? '静态词' : '整句');
    const time = make('span', 'history-time', fmtDateTime(item.ts || item.created_at * 1000));
    const del = make('button', 'btn btn-soft-secondary btn-nav history-delete', '删除');
    del.type = 'button';
    del.setAttribute('aria-label', '删除这条识别记录');
    del.addEventListener('click', () => deleteItem(item, li, del));
    head.appendChild(kind);
    head.appendChild(time);
    head.appendChild(del);

    const words = make('div', 'history-words');
    const wordList = Array.isArray(item.words) ? item.words : [];
    if (wordList.length) {
      wordList.forEach((w) => words.appendChild(make('span', 'chip', String(w))));
    } else {
      words.appendChild(make('span', 'history-empty-words', '（未识别到词）'));
    }

    const note = make('p', 'history-text');
    if (item.kind === 'static') {
      const conf = Number(item.conf);
      note.className += ' static-note';
      note.textContent = isNaN(conf) ? '置信度 --' : '置信度 ' + (conf * 100).toFixed(0) + '%';
    } else if (item.refined) {
      note.textContent = item.refined;
    } else {
      note.className += ' unrefined';
      note.textContent = '未修正';
    }

    li.appendChild(head);
    li.appendChild(words);
    li.appendChild(note);
    return li;
  }

  async function request(url, options) {
    const res = await fetch(url, Object.assign({ credentials: 'same-origin' }, options || {}));
    if (res.status === 401) {
      location.href = '/login';
      return null;
    }
    let data = null;
    try { data = await res.json(); } catch (err) { data = null; }
    return { res, data };
  }

  async function deleteItem(item, li, btn) {
    btn.disabled = true;
    setMsg('');
    try {
      const out = await request('/api/history/' + encodeURIComponent(item.id), { method: 'DELETE' });
      if (!out) return;
      if (!out.res.ok) {
        setMsg((out.data && out.data.detail) || '删除失败，请稍后再试。');
        btn.disabled = false;
        return;
      }
      items = items.filter((x) => x.id !== item.id);
      li.remove();
      updateMeta();
    } catch (err) {
      setMsg('网络异常，删除失败。');
      btn.disabled = false;
    }
  }

  async function load() {
    try {
      const out = await request('/api/history?limit=100');
      if (!out) return;
      if (!out.res.ok) {
        setMsg((out.data && out.data.detail) || '加载历史失败。');
        return;
      }
      items = (out.data && Array.isArray(out.data.items)) ? out.data.items : [];
      listEl.textContent = '';
      items.forEach((item) => listEl.appendChild(buildItem(item)));
      updateMeta();
    } catch (err) {
      setMsg('网络异常，无法加载识别历史。');
    }
  }

  clearBtn.addEventListener('click', async () => {
    if (!items.length) return;
    if (!window.confirm('确定清空全部识别历史吗？此操作不可撤销。')) return;
    clearBtn.disabled = true;
    setMsg('');
    try {
      const out = await request('/api/history', { method: 'DELETE' });
      if (!out) return;
      if (!out.res.ok) {
        setMsg((out.data && out.data.detail) || '清空失败，请稍后再试。');
        clearBtn.disabled = false;
        return;
      }
      items = [];
      listEl.textContent = '';
      updateMeta();
    } catch (err) {
      setMsg('网络异常，清空失败。');
      clearBtn.disabled = false;
    }
  });

  load();
})();
