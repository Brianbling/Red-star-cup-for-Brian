(function () {
  'use strict';

  const nameEl = document.getElementById('nav-user-name');
  const logoutBtn = document.getElementById('nav-logout');

  async function loadUser() {
    try {
      const res = await fetch('/api/auth/me', {
        credentials: 'same-origin',
        headers: { Accept: 'application/json' },
      });
      if (res.status === 401) {
        location.href = '/login';
        return;
      }
      if (!res.ok) return;
      const data = await res.json();
      if (nameEl && data && data.user) {
        nameEl.textContent = data.user.display_name || data.user.username;
      }
    } catch (err) {
      // 网络异常时保留占位文案，交给页面其他请求统一处理
    }
  }

  if (logoutBtn) {
    logoutBtn.addEventListener('click', async () => {
      logoutBtn.disabled = true;
      try {
        await fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' });
      } catch (err) {
        // 即使网络失败也回到登录页；服务端会话可通过过期自然失效
      }
      location.href = '/login';
    });
  }

  loadUser();
})();
