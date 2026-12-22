/* NumPy CLIP · 图文检索 前端交互 */
(function () {
  'use strict';

  const $ = (sel) => document.querySelector(sel);

  const el = {
    badge: $('#statusBadge'),
    shutdownBtn: $('#shutdownBtn'),
    tabs: Array.from(document.querySelectorAll('.tab')),
    paneText: $('#paneText'),
    paneImage: $('#paneImage'),
    queryInput: $('#queryInput'),
    hintText: $('#hintText'),
    chips: $('#chips'),
    dropzone: $('#dropzone'),
    fileInput: $('#fileInput'),
    pickBtn: $('#pickBtn'),
    fileHint: $('#fileHint'),
    preview: $('#preview'),
    previewImg: $('#previewImg'),
    previewName: $('#previewName'),
    topK: $('#topK'),
    searchBtn: $('#searchBtn'),
    emptyState: $('#emptyState'),
    loadingState: $('#loadingState'),
    resultsBody: $('#resultsBody'),
    queryLine: $('#queryLine'),
    resultsTitle: $('#resultsTitle'),
    grid: $('#grid'),
    toast: $('#toast'),
    stopped: $('#stopped'),
  };

  const TOPIC_LABELS = {
    arts_culture: '文化艺术',
    food: '美食',
    health_science: '健康科学',
    homes_lifestyle: '家居生活',
    society_economy: '社会财经',
    sports: '体育',
    technology_transport: '科技交通',
    travel: '旅行',
  };

  const MAX_BYTES = 8 * 1024 * 1024;
  const ALLOWED_TYPES = ['image/png', 'image/jpeg', 'image/webp', 'image/bmp'];

  const state = {
    mode: 'text',
    file: null,
    dataUrl: null,
    busy: false,
    stopped: false,
    timer: null,
  };

  /* ---------- 小工具 ---------- */
  function escapeHtml(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  let toastTimer = null;
  function toast(message) {
    el.toast.textContent = message;
    el.toast.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add('hidden'), 2600);
  }

  function showState(name) {
    el.emptyState.classList.toggle('hidden', name !== 'empty');
    el.loadingState.classList.toggle('hidden', name !== 'loading');
    el.resultsBody.classList.toggle('hidden', name !== 'results');
  }

  function setBusy(busy) {
    state.busy = busy;
    el.searchBtn.disabled = busy;
    el.searchBtn.textContent = busy ? '正在检索与推理…' : '开始检索';
  }

  /* ---------- 状态栏 ---------- */
  async function loadStatus() {
    try {
      const res = await fetch('/api/status');
      if (!res.ok) throw new Error('bad status');
      const data = await res.json();
      el.badge.textContent =
        '本地模式 · ' + data.gallery_images + ' 张图片 · ' + data.gallery_captions + ' 条 caption';
    } catch (err) {
      el.badge.textContent = '无法连接本地服务';
    }
  }

  /* ---------- 标签切换 ---------- */
  function switchMode(mode) {
    state.mode = mode;
    el.tabs.forEach((tab) => tab.classList.toggle('active', tab.dataset.mode === mode));
    el.paneText.classList.toggle('hidden', mode !== 'text');
    el.paneImage.classList.toggle('hidden', mode !== 'image');
  }

  /* ---------- 上传 ---------- */
  function resetFile() {
    state.file = null;
    state.dataUrl = null;
    el.fileInput.value = '';
    el.preview.classList.add('hidden');
    el.previewImg.removeAttribute('src');
    el.previewName.textContent = '';
    el.fileHint.classList.remove('hidden');
  }

  function handleFile(file) {
    if (!file) return;
    if (!ALLOWED_TYPES.includes(file.type)) {
      toast('请选择 PNG、JPG 或 WebP 图片');
      return;
    }
    if (file.size > MAX_BYTES) {
      toast('图片超过 8 MB，请换一张小一点的图片');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      state.file = file;
      state.dataUrl = String(reader.result || '');
      el.previewImg.src = state.dataUrl;
      el.previewName.textContent = file.name;
      el.preview.classList.remove('hidden');
      el.fileHint.classList.add('hidden');
    };
    reader.onerror = () => toast('读取图片失败，请重试');
    reader.readAsDataURL(file);
  }

  /* ---------- 渲染结果 ---------- */
  function renderResults(data) {
    const isText = data.kind === 'text';
    const kindLabel = isText ? '文字检索' : '图片检索';
    const seconds = ((data.elapsed_ms || 0) / 1000).toFixed(2);
    el.queryLine.textContent =
      kindLabel + '：' + data.query + ' · ' + seconds + ' 秒 · 候选库 ' +
      data.gallery_images + ' 张图片 / ' + data.gallery_captions + ' 条 caption';
    el.resultsTitle.classList.toggle('hidden', isText);

    el.grid.innerHTML = (data.results || []).map((item) => {
      const topic = TOPIC_LABELS[item.topic] || item.topic || '';
      const metaParts = ['The New York Times', topic].filter(Boolean).map(escapeHtml);
      const link = item.url
        ? ' · <a href="' + escapeHtml(item.url) + '" target="_blank" rel="noopener">原文</a>'
        : '';
      return (
        '<article class="card">' +
          '<div class="card-img"><img loading="lazy" src="' + escapeHtml(item.image) +
            '" alt="图库图片"></div>' +
          '<div class="card-body">' +
            '<div class="card-top">' +
              '<span class="rank">#' + escapeHtml(item.rank) + '</span>' +
              '<span class="score">余弦相似度 ' + Number(item.score).toFixed(4) + '</span>' +
            '</div>' +
            '<p class="caption">' + escapeHtml(item.caption) + '</p>' +
            '<p class="meta">' + metaParts.join(' · ') + link + '</p>' +
          '</div>' +
        '</article>'
      );
    }).join('');

    showState('results');
  }

  /* ---------- 检索 ---------- */
  async function runSearch() {
    if (state.busy || state.stopped) return;

    const topK = Number(el.topK.value) || 5;
    let url = '';
    let payload = null;

    if (state.mode === 'text') {
      const text = el.queryInput.value.trim();
      if (!text) {
        toast('请先输入英文描述');
        el.queryInput.focus();
        return;
      }
      url = '/api/search/text';
      payload = { text: text, top_k: topK };
    } else {
      if (!state.file || !state.dataUrl) {
        toast('请先选择一张图片');
        return;
      }
      url = '/api/search/image';
      payload = { image: state.dataUrl, filename: state.file.name, top_k: topK };
    }

    setBusy(true);
    showState('loading');
    try {
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.error || '检索失败，请重试');
      renderResults(data);
    } catch (err) {
      showState('empty');
      toast(err.message || '检索失败，请重试');
    } finally {
      setBusy(false);
    }
  }

  /* ---------- 停止服务 ---------- */
  async function shutdown() {
    if (state.stopped) return;
    try {
      await fetch('/api/shutdown', { method: 'POST' });
    } catch (err) { /* 服务可能已退出 */ }
    state.stopped = true;
    el.stopped.classList.remove('hidden');
  }

  /* ---------- 事件绑定 ---------- */
  el.tabs.forEach((tab) => {
    tab.addEventListener('click', () => switchMode(tab.dataset.mode));
  });

  el.chips.addEventListener('click', (event) => {
    const chip = event.target.closest('.chip');
    if (!chip) return;
    el.queryInput.value = chip.dataset.q || '';
    runSearch();
  });

  el.queryInput.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') runSearch();
  });

  el.searchBtn.addEventListener('click', runSearch);

  el.pickBtn.addEventListener('click', (event) => {
    event.stopPropagation();
    el.fileInput.click();
  });

  el.dropzone.addEventListener('click', () => el.fileInput.click());
  el.fileInput.addEventListener('change', () => handleFile(el.fileInput.files[0]));

  el.dropzone.addEventListener('dragover', (event) => {
    event.preventDefault();
    el.dropzone.classList.add('dragover');
  });
  el.dropzone.addEventListener('dragleave', () => el.dropzone.classList.remove('dragover'));
  el.dropzone.addEventListener('drop', (event) => {
    event.preventDefault();
    el.dropzone.classList.remove('dragover');
    const file = event.dataTransfer && event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  el.shutdownBtn.addEventListener('click', shutdown);

  /* ---------- 初始化 ---------- */
  switchMode('text');
  resetFile();
  showState('empty');
  loadStatus();

  // 支持 ?q=a+panda 直接检索，方便演示时直接打开某个查询
  const params = new URLSearchParams(window.location.search);
  const initialQuery = params.get('q');
  if (initialQuery) {
    switchMode('text');
    el.queryInput.value = initialQuery;
    runSearch();
  }
})();
