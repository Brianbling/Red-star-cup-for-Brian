(function () {
  'use strict';

  const usernameEl = document.getElementById('profile-username');
  const displayEl = document.getElementById('profile-display');
  const profileForm = document.getElementById('profile-form');
  const profileSubmit = document.getElementById('profile-submit');
  const profileError = document.getElementById('profile-error');
  const profileOk = document.getElementById('profile-ok');

  const passwordForm = document.getElementById('password-form');
  const passwordSubmit = document.getElementById('password-submit');
  const passwordError = document.getElementById('password-error');
  const passwordOk = document.getElementById('password-ok');
  const navName = document.getElementById('nav-user-name');

  function setState(el, text) {
    el.textContent = text || '';
    el.hidden = !text;
  }

  function detailOf(data, fallback) {
    if (data && typeof data.detail === 'string') return data.detail;
    return fallback;
  }

  async function api(url, method, body) {
    const res = await fetch(url, {
      method: method || 'GET',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (res.status === 401) {
      location.href = '/login';
      return null;
    }
    let data = null;
    try { data = await res.json(); } catch (err) { data = null; }
    return { res, data };
  }

  async function loadProfile() {
    try {
      const out = await api('/api/auth/me');
      if (!out) return;
      if (!out.res.ok) {
        setState(profileError, detailOf(out.data, '加载账号信息失败。'));
        return;
      }
      const user = out.data.user;
      usernameEl.value = user.username;
      displayEl.value = user.display_name || user.username;
    } catch (err) {
      setState(profileError, '网络异常，无法加载账号信息。');
    }
  }

  profileForm.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    setState(profileError, '');
    setState(profileOk, '');
    const displayName = displayEl.value.trim();
    if (!displayName) {
      setState(profileError, '显示名称不能为空。');
      return;
    }
    if (displayName.length > 32) {
      setState(profileError, '显示名称不能超过 32 个字符。');
      return;
    }
    profileSubmit.disabled = true;
    try {
      const out = await api('/api/auth/profile', 'POST', { display_name: displayName });
      if (!out) return;
      if (!out.res.ok) {
        setState(profileError, detailOf(out.data, '保存失败，请稍后再试。'));
        return;
      }
      const user = out.data.user;
      displayEl.value = user.display_name;
      if (navName) navName.textContent = user.display_name || user.username;
      setState(profileOk, '已保存');
      setTimeout(() => setState(profileOk, ''), 2500);
    } catch (err) {
      setState(profileError, '网络异常，保存失败。');
    } finally {
      profileSubmit.disabled = false;
    }
  });

  passwordForm.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    setState(passwordError, '');
    setState(passwordOk, '');
    const current = document.getElementById('pw-current').value;
    const next = document.getElementById('pw-new').value;
    const confirm = document.getElementById('pw-confirm').value;
    if (!current) {
      setState(passwordError, '请输入当前密码。');
      return;
    }
    if (next.length < 8) {
      setState(passwordError, '新密码至少 8 位。');
      return;
    }
    if (next !== confirm) {
      setState(passwordError, '两次输入的新密码不一致。');
      return;
    }
    passwordSubmit.disabled = true;
    try {
      const out = await api('/api/auth/password', 'POST', {
        current_password: current,
        new_password: next,
      });
      if (!out) return;
      if (!out.res.ok) {
        setState(passwordError, detailOf(out.data, '密码更新失败，请稍后再试。'));
        return;
      }
      passwordForm.reset();
      setState(passwordOk, '密码已更新');
      setTimeout(() => setState(passwordOk, ''), 2500);
    } catch (err) {
      setState(passwordError, '网络异常，密码更新失败。');
    } finally {
      passwordSubmit.disabled = false;
    }
  });

  [displayEl].forEach((el) => el.addEventListener('input', () => { setState(profileError, ''); setState(profileOk, ''); }));
  ['pw-current', 'pw-new', 'pw-confirm'].forEach((id) => {
    document.getElementById(id).addEventListener('input', () => { setState(passwordError, ''); setState(passwordOk, ''); });
  });

  loadProfile();
})();
