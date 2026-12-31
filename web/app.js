'use strict';

/* MiniRAG Inspector — vanilla JS, no external dependencies. */

const state = {
  meta: null,
  stats: null,
  sources: [],
  health: {},
  busy: false,
  tab: 'lab',
  lastAsk: null,
  chunksLoaded: false,
  chunkOffset: 0,
  chunkLimit: 20,
  chunkQuery: '',
  chunkSource: '',
  chunkTotal: 0,
  chunkRequestId: 0,
  chunkTimer: null,
  healthTimer: null,
};

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const HTML_ESCAPES = {
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;',
};

function escapeHtml(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, (character) => HTML_ESCAPES[character]);
}

function formatInt(value) {
  return Number(value).toLocaleString('en-US');
}

function headingPath(path) {
  if (!Array.isArray(path) || path.length === 0) return '（无标题）';
  return path.join(' > ');
}

function clamp(number, low, high) {
  return Math.max(low, Math.min(high, number));
}

async function request(path, options = {}) {
  const response = await fetch(path, options);
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch (_) {
      data = null;
    }
  }
  if (!response.ok) {
    const message = data && data.error ? data.error : `HTTP ${response.status}`;
    throw new Error(message);
  }
  return data;
}

function jsonPost(payload) {
  return {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  };
}

/* ---------- top-level data ---------- */

function applyHealth(health) {
  const values = health || {};
  [
    ['embedding', '#pill-embed'],
    ['chat', '#pill-chat'],
  ].forEach(([key, selector]) => {
    const element = $(selector);
    const value = values[key] || 'down';
    const online = value === 'ok';
    element.classList.toggle('ok', online);
    element.classList.toggle('down', !online);
    $('.status-value', element).textContent = online ? 'online' : value;
  });
}

async function refreshHealth() {
  try {
    applyHealth(await request('/api/health'));
  } catch (_) {
    applyHealth({});
  }
}

function renderStats(data) {
  $('#statChunks').textContent = formatInt(data.stats.chunk_count);
  $('#statSources').textContent = formatInt(data.stats.source_count);
  $('#statDim').textContent = formatInt(data.stats.dim);
  $('#statTokens').textContent = formatInt(data.stats.total_chunk_tokens);
  $('#statAvg').textContent = Number(data.stats.avg_chunk_tokens).toFixed(1) + ' tokens/chunk';
}

function populateSourceSelect(sources) {
  const select = $('#sourceFilter');
  const options = ['<option value="">全部来源（' + sources.length + '）</option>'];
  for (const source of sources) {
    options.push(
      '<option value="' + escapeHtml(source.source) + '">' +
        escapeHtml(source.source) + '（' + formatInt(source.chunk_count) + '）' +
      '</option>'
    );
  }
  select.innerHTML = options.join('');
  select.value = state.chunkSource;
}

function renderSourceChart(sources) {
  const max = Math.max(1, ...sources.map((source) => source.chunk_count));
  $('#sourceChart').innerHTML = sources.map((source) => {
    const width = Math.max(2, Math.round((source.chunk_count / max) * 100));
    return (
      '<button type="button" class="source-row" data-source="' + escapeHtml(source.source) +
      '" title="' + escapeHtml(source.source + ' · ' + formatInt(source.total_tokens) + ' tokens') + '">' +
        '<span class="source-row-name">' + escapeHtml(source.source) + '</span>' +
        '<span class="source-row-bar"><span style="width:' + width + '%"></span></span>' +
        '<span class="source-row-count">' + formatInt(source.chunk_count) + '</span>' +
      '</button>'
    );
  }).join('');
}

function metaRow(key, value, long = false) {
  return (
    '<div class="meta-row">' +
      '<span class="meta-key">' + escapeHtml(key) + '</span>' +
      '<span class="meta-val' + (long ? ' long' : '') + '">' + escapeHtml(value) + '</span>' +
    '</div>'
  );
}

function renderMeta(meta) {
  const m = meta || {};
  const rows = [
    metaRow('format', m.format || '—'),
    metaRow('created_at', m.created_at || '—'),
    metaRow('source_commit', m.source_commit || '—', true),
    metaRow('dim', m.dim == null ? '—' : m.dim),
    metaRow('chunk_size', m.chunk_size == null ? '—' : m.chunk_size),
    metaRow('overlap', m.overlap == null ? '—' : m.overlap),
    metaRow('embedding_input', m.embedding_input || '—'),
    metaRow('normalized', String(m.normalized)),
    metaRow('batch_size', m.batch_size == null ? '—' : m.batch_size),
    metaRow('total_chunk_tokens', m.total_chunk_tokens == null ? '—' : formatInt(m.total_chunk_tokens)),
    metaRow('max_chunk_tokens', m.max_chunk_tokens == null ? '—' : m.max_chunk_tokens),
    metaRow('chunks_sha256', m.chunks_sha256 || '—', true),
    metaRow('embed_url', m.embed_url || '—'),
    metaRow('vectors_file', m.vectors_file || '—'),
  ];
  $('#metaList').innerHTML = rows.join('');
}

async function loadMeta() {
  const data = await request('/api/meta');
  state.meta = data.meta;
  state.stats = data.stats;
  state.sources = data.sources || [];
  state.health = data.health || {};
  renderStats(data);
  applyHealth(data.health);
  populateSourceSelect(state.sources);
  renderSourceChart(state.sources);
  renderMeta(data.meta);
  state.chunkLimit = Number($('#chunkLimit').value) || 20;
}

/* ---------- tabs ---------- */

function switchTab(tab) {
  state.tab = tab;
  $$('.tab-btn').forEach((button) => {
    const active = button.dataset.tab === tab;
    button.classList.toggle('active', active);
    button.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  $$('.tab-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === 'panel-' + tab);
  });
}

/* ---------- lab ---------- */

function showNotice(message, kind = 'info') {
  const element = $('#labNotice');
  if (!message) {
    element.hidden = true;
    return;
  }
  element.hidden = false;
  element.className = 'notice ' + kind;
  element.textContent = message;
}

function setBusy(busy) {
  state.busy = busy;
  $('#searchBtn').disabled = busy;
  $('#askBtn').disabled = busy;
  const stack = $('.result-stack');
  if (stack) stack.setAttribute('aria-busy', busy ? 'true' : 'false');
}

function getQuestion() {
  const question = $('#questionInput').value.trim();
  if (!question) {
    showNotice('请先输入一个问题，或点击一个示例芯片。', 'warn');
    return null;
  }
  return question;
}

function getTopK() {
  return clamp(Number($('#topK').value) || 5, 1, 10);
}

function renderAnswerMarkup(answer, usedCount) {
  const escaped = escapeHtml(answer);
  return escaped.replace(/\[(\d+)\]/g, (match, digits) => {
    const number = Number(digits);
    if (number >= 1 && number <= usedCount) {
      return '<button type="button" class="cite" data-cite="' + number + '" title="定位到引用 [' + number + ']">[' + number + ']</button>';
    }
    return match;
  });
}

function renderAnswer(data) {
  $('#answerText').innerHTML = renderAnswerMarkup(data.answer, data.used_count);
  $('#answerMeta').textContent = formatInt(data.prompt_tokens) + ' prompt tokens · ' +
    data.used_count + ' 个来源 · ' + Math.round(data.timings.total_ms) + ' ms';
  $('#promptText').textContent = data.prompt;
  $('#promptShortMeta').textContent = formatInt(data.prompt_tokens) + ' tokens · budget ' +
    formatInt(data.prompt_budget);
  $('#promptDetails').open = false;
  $('#answerCard').classList.remove('hidden');
  $('#emptyState').classList.add('hidden');
}

function renderHits(hits, options = {}) {
  const isAsk = Boolean(options.ask);
  const cards = (hits || []).map((hit) => {
    const cited = isAsk && Number(hit.citation) >= 1;
    const classes = 'hit-card' + (isAsk && !cited ? ' unused' : '');
    const citationData = cited ? ' data-citation="' + Number(hit.citation) + '"' : '';
    let citationBadge = '';
    if (isAsk && cited) {
      citationBadge = '<span class="cite-badge">→ 引用 [' + Number(hit.citation) + ']</span>';
    } else if (isAsk) {
      citationBadge = '<span class="cite-badge">未进入 prompt</span>';
    }
    const width = clamp(Number(hit.score) * 100, 0, 100).toFixed(1);
    return (
      '<article class="' + classes + '" data-rank="' + Number(hit.rank) + '"' + citationData + '>' +
        '<div class="hit-head">' +
          '<span class="rank-badge">#' + Number(hit.rank) + '</span>' +
          '<div class="hit-heading">' +
            '<div class="hit-source">' + escapeHtml(hit.source) + '</div>' +
            '<div class="hit-path">' + escapeHtml(headingPath(hit.heading_path)) + '</div>' +
          '</div>' +
          '<div class="score-box"><strong>' + Number(hit.score).toFixed(4) + '</strong><span>cosine</span></div>' +
        '</div>' +
        '<div class="score-bar"><span style="width:' + width + '%"></span></div>' +
        '<div class="hit-meta">' +
          '<span class="chip">行 ' + Number(hit.line_start) + '–' + Number(hit.line_end) + '</span>' +
          '<span class="chip">' + formatInt(hit.token_count) + ' tokens</span>' +
          citationBadge +
          '<span class="chunk-mini">' + escapeHtml(hit.chunk_id) + '</span>' +
        '</div>' +
        '<details class="hit-details"><summary>查看 chunk 原文</summary>' +
          '<pre>' + escapeHtml(hit.text) + '</pre>' +
        '</details>' +
      '</article>'
    );
  }).join('');
  $('#hitsList').innerHTML = cards;
  $('#hitsSection').classList.remove('hidden');
  $('#emptyState').classList.add('hidden');
}

function focusCitation(number) {
  const card = $('#hitsList [data-citation="' + Number(number) + '"]');
  if (!card) return;
  const details = $('details', card);
  if (details) details.open = true;
  card.scrollIntoView({ behavior: 'smooth', block: 'center' });
  card.classList.remove('flash');
  void card.offsetWidth;
  card.classList.add('flash');
  window.setTimeout(() => card.classList.remove('flash'), 1300);
}

async function runSearch() {
  if (state.busy) return;
  const question = getQuestion();
  if (!question) return;
  const topK = getTopK();
  setBusy(true);
  showNotice('检索中：问题 → embedding → Flat 余弦 top-k…', 'info');
  try {
    const data = await request('/api/search', jsonPost({ question, top_k: topK }));
    state.lastAsk = null;
    $('#answerCard').classList.add('hidden');
    renderHits(data.hits, { ask: false });
    $('#hitsMeta').textContent = 'top-' + data.top_k + ' · dim ' + data.dim + ' · ' +
      Number(data.elapsed_ms).toFixed(1) + ' ms';
    showNotice('仅检索完成：在 ' + formatInt(state.stats ? state.stats.chunk_count : '') +
      ' 个 chunk 中取 top-' + data.top_k + '，没有调用生成模型。', 'info');
  } catch (error) {
    showNotice('检索失败：' + error.message + '（检查 embedding 8081 是否在运行）', 'error');
  } finally {
    setBusy(false);
  }
}

async function runAsk() {
  if (state.busy) return;
  const question = getQuestion();
  if (!question) return;
  const topK = getTopK();
  const promptBudget = Number($('#promptBudget').value) || 3000;
  setBusy(true);
  showNotice('生成中：检索 → 拼 prompt → /v1/chat/completions…', 'info');
  try {
    const data = await request('/api/ask', jsonPost({
      question,
      top_k: topK,
      prompt_budget: promptBudget,
    }));
    state.lastAsk = data;
    renderAnswer(data);
    renderHits(data.hits, { ask: true });
    $('#hitsMeta').textContent = data.used_count + ' 个来源进入 prompt · top-' + data.top_k +
      ' · 总 ' + Math.round(data.timings.total_ms) + ' ms';
    showNotice('回答已生成：prompt ' + formatInt(data.prompt_tokens) + ' tokens · ' +
      Math.round(data.timings.total_ms) + ' ms · 模型返回 ' +
      formatInt(data.usage.completion_tokens || 0) + ' tokens。', 'info');
  } catch (error) {
    showNotice('生成失败：' + error.message + '（确认 embedding 8081 与 chat 8080 的 llama-server 正在运行）', 'error');
  } finally {
    setBusy(false);
  }
}

/* ---------- chunk browser ---------- */

function renderChunks(data) {
  const chunks = data.chunks || [];
  const start = chunks.length ? data.offset + 1 : 0;
  const end = data.offset + chunks.length;
  $('#chunkInfo').textContent = data.total
    ? '显示 ' + formatInt(start) + '–' + formatInt(end) + ' / ' + formatInt(data.total) + ' 个 chunk'
    : '没有匹配的 chunk';
  $('#chunkPrev').disabled = data.offset <= 0;
  $('#chunkNext').disabled = end >= data.total;

  if (!chunks.length) {
    $('#chunkList').innerHTML = '<div class="chunk-empty">没有匹配的 chunk。试试放宽关键词，或切换来源。</div>';
    return;
  }

  $('#chunkList').innerHTML = chunks.map((chunk) =>
    '<details class="chunk-row">' +
      '<summary>' +
        '<span class="chunk-source">' + escapeHtml(chunk.source) + '</span>' +
        '<span class="chunk-lines">L' + Number(chunk.line_start) + '–' + Number(chunk.line_end) + '</span>' +
        '<span class="chunk-heading">' + escapeHtml(headingPath(chunk.heading_path)) + '</span>' +
        '<span class="chunk-token">' + formatInt(chunk.token_count) + ' tok</span>' +
      '</summary>' +
      '<div class="chunk-body">' +
        '<pre>' + escapeHtml(chunk.text) + '</pre>' +
        '<div class="chunk-detail-meta">' +
          '<span>chunk_id ' + escapeHtml(chunk.chunk_id) + '</span>' +
          '<span>sha256 ' + escapeHtml(chunk.content_sha256).slice(0, 20) + '…</span>' +
        '</div>' +
      '</div>' +
    '</details>'
  ).join('');
}

async function loadChunks() {
  const requestId = ++state.chunkRequestId;
  const params = new URLSearchParams();
  params.set('limit', String(state.chunkLimit));
  params.set('offset', String(state.chunkOffset));
  if (state.chunkSource) params.set('source', state.chunkSource);
  if (state.chunkQuery) params.set('q', state.chunkQuery);
  $('#chunkInfo').textContent = '加载中…';
  try {
    const data = await request('/api/chunks?' + params.toString());
    if (requestId !== state.chunkRequestId) return;
    state.chunksLoaded = true;
    state.chunkTotal = data.total;
    renderChunks(data);
  } catch (error) {
    if (requestId !== state.chunkRequestId) return;
    $('#chunkInfo').textContent = '加载失败：' + error.message;
    $('#chunkList').innerHTML = '';
  }
}

function selectSourceFromChart(source) {
  state.chunkSource = source;
  state.chunkOffset = 0;
  $('#sourceFilter').value = source;
  switchTab('chunks');
  loadChunks();
}

/* ---------- events / init ---------- */

function bindEvents() {
  $$('.tab-btn').forEach((button) => {
    button.addEventListener('click', () => {
      const tab = button.dataset.tab;
      switchTab(tab);
      if (tab === 'chunks' && !state.chunksLoaded) loadChunks();
    });
  });

  $('#topK').addEventListener('input', (event) => {
    $('#topKOut').textContent = event.target.value;
  });
  $('#searchBtn').addEventListener('click', runSearch);
  $('#askBtn').addEventListener('click', runAsk);

  $$('.example-chip').forEach((button) => {
    button.addEventListener('click', () => {
      $('#questionInput').value = button.dataset.q || '';
      runAsk();
    });
  });

  $('#questionInput').addEventListener('keydown', (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter') {
      event.preventDefault();
      runAsk();
    }
  });

  $('#copyPromptBtn').addEventListener('click', async () => {
    if (!state.lastAsk) return;
    try {
      await navigator.clipboard.writeText(state.lastAsk.prompt);
      $('#copyPromptBtn').textContent = '已复制 ✓';
    } catch (_) {
      $('#copyPromptBtn').textContent = '复制失败';
    }
    window.setTimeout(() => { $('#copyPromptBtn').textContent = '复制 prompt'; }, 1300);
  });

  $('#answerText').addEventListener('click', (event) => {
    const button = event.target.closest('[data-cite]');
    if (button) focusCitation(button.dataset.cite);
  });

  $('#sourceChart').addEventListener('click', (event) => {
    const row = event.target.closest('.source-row');
    if (row) selectSourceFromChart(row.dataset.source);
  });

  $('#chunkSearch').addEventListener('input', (event) => {
    window.clearTimeout(state.chunkTimer);
    state.chunkTimer = window.setTimeout(() => {
      state.chunkQuery = event.target.value.trim();
      state.chunkOffset = 0;
      loadChunks();
    }, 240);
  });
  $('#sourceFilter').addEventListener('change', (event) => {
    state.chunkSource = event.target.value;
    state.chunkOffset = 0;
    loadChunks();
  });
  $('#chunkLimit').addEventListener('change', (event) => {
    state.chunkLimit = Number(event.target.value) || 20;
    state.chunkOffset = 0;
    loadChunks();
  });
  $('#chunkRefresh').addEventListener('click', loadChunks);
  $('#chunkPrev').addEventListener('click', () => {
    state.chunkOffset = Math.max(0, state.chunkOffset - state.chunkLimit);
    loadChunks();
  });
  $('#chunkNext').addEventListener('click', () => {
    state.chunkOffset += state.chunkLimit;
    loadChunks();
  });
}

async function init() {
  bindEvents();
  state.chunkLimit = Number($('#chunkLimit').value) || 20;
  try {
    await loadMeta();
  } catch (error) {
    showNotice('无法加载索引：' + error.message + '。请确认已运行 index，且 serve 读取的 data/index 存在。', 'error');
    $('#emptyState').innerHTML = '<h2>无法加载索引</h2><p>' + escapeHtml(error.message) + '</p>';
    return;
  }
  refreshHealth();
  state.healthTimer = window.setInterval(refreshHealth, 20000);
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init);
} else {
  init();
}
