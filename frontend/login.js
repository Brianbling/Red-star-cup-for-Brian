(function () {
  'use strict';

  const tabLogin = document.getElementById('tab-login');
  const tabRegister = document.getElementById('tab-register');
  const loginForm = document.getElementById('login-form');
  const registerForm = document.getElementById('register-form');
  const loginError = document.getElementById('login-error');
  const registerError = document.getElementById('register-error');
  const loginSubmit = document.getElementById('login-submit');
  const registerSubmit = document.getElementById('register-submit');

  function showTab(which) {
    const isLogin = which === 'login';
    tabLogin.classList.toggle('active', isLogin);
    tabRegister.classList.toggle('active', !isLogin);
    tabLogin.setAttribute('aria-selected', String(isLogin));
    tabRegister.setAttribute('aria-selected', String(!isLogin));
    loginForm.hidden = !isLogin;
    registerForm.hidden = isLogin;
    setError(isLogin ? registerError : loginError, '');
  }

  function setError(el, message) {
    el.textContent = message || '';
    el.hidden = !message;
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: 'POST',
      credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(body),
    });
    let data = null;
    try { data = await res.json(); } catch (err) { data = null; }
    return { res, data };
  }

  function detailOf(data, fallback) {
    if (data && typeof data.detail === 'string') return data.detail;
    return fallback;
  }

  tabLogin.addEventListener('click', () => { showTab('login'); document.getElementById('login-username').focus(); });
  tabRegister.addEventListener('click', () => { showTab('register'); document.getElementById('reg-username').focus(); });

  loginForm.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    setError(loginError, '');
    const username = document.getElementById('login-username').value.trim();
    const password = document.getElementById('login-password').value;
    if (!username || !password) {
      setError(loginError, '请输入用户名和密码。');
      return;
    }
    loginSubmit.disabled = true;
    loginSubmit.textContent = '登录中…';
    try {
      const { res, data } = await postJson('/api/auth/login', { username, password });
      if (res.ok) {
        location.replace('/');
        return;
      }
      setError(loginError, detailOf(data, '登录失败，请稍后再试。'));
    } catch (err) {
      setError(loginError, '网络异常，请检查服务是否运行。');
    } finally {
      loginSubmit.disabled = false;
      loginSubmit.textContent = '登录';
    }
  });

  registerForm.addEventListener('submit', async (ev) => {
    ev.preventDefault();
    setError(registerError, '');
    const username = document.getElementById('reg-username').value.trim();
    const displayName = document.getElementById('reg-display').value.trim();
    const password = document.getElementById('reg-password').value;
    const confirm = document.getElementById('reg-confirm').value;
    if (username.length < 3) {
      setError(registerError, '用户名至少 3 位。');
      return;
    }
    if (password.length < 8) {
      setError(registerError, '密码至少 8 位。');
      return;
    }
    if (password !== confirm) {
      setError(registerError, '两次输入的密码不一致。');
      return;
    }
    registerSubmit.disabled = true;
    registerSubmit.textContent = '注册中…';
    try {
      const { res, data } = await postJson('/api/auth/register', {
        username,
        password,
        display_name: displayName,
      });
      if (res.ok) {
        location.replace('/');
        return;
      }
      setError(registerError, detailOf(data, '注册失败，请稍后再试。'));
    } catch (err) {
      setError(registerError, '网络异常，请检查服务是否运行。');
    } finally {
      registerSubmit.disabled = false;
      registerSubmit.textContent = '注册并登录';
    }
  });

  [document.getElementById('login-username'), document.getElementById('login-password')].forEach((el) => {
    el.addEventListener('input', () => setError(loginError, ''));
  });
  [document.getElementById('reg-username'), document.getElementById('reg-password'), document.getElementById('reg-confirm')].forEach((el) => {
    el.addEventListener('input', () => setError(registerError, ''));
  });
})();
