/* global acquireVsCodeApi */
(function () {
  'use strict';
  const vscode = acquireVsCodeApi();
  const app = document.getElementById('app');

  let state = {
    name: '',
    summary: null,
    pageSize: 100,
    page: 0,
    total: 0,
    rows: [],
    selected: null,
    tab: 'tensors',
    req: 0,
  };

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function post(msg) {
    state.req += 1;
    vscode.postMessage({ ...msg, req: state.req });
  }

  function fmtSize(n) {
    if (n >= 1073741824) return `${(n / 1073741824).toFixed(2)} GB`;
    if (n >= 1048576) return `${(n / 1048576).toFixed(1)} MB`;
    if (n >= 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${n} B`;
  }

  function renderShell() {
    const s = state.summary;
    const quantOpts = (s.quants || []).map((q) => `<option value="${esc(q.type)}">${esc(q.type)} (${q.tensorCount})</option>`).join('');
    const warnChip = s.warningCount > 0 ? `<span class="chip warn"><b>Warnings:</b> ${s.warningCount}</span>` : '';
    const errChip = s.errorCount > 0 ? `<span class="chip bad"><b>Errors:</b> ${s.errorCount}</span>` : '';

    app.innerHTML = `
      <div class="top">
        <div class="title">
          <span class="name">${esc(state.name)}</span>
          <span class="kind">GGUF v${s.version} · ${esc(s.architecture)} · ${fmtSize(s.totalFileSize)} (read ${fmtSize(s.headerBytesRead)} header) · 100% offline</span>
        </div>
        <div class="summary">
          <span class="chip"><b>Quant:</b> ${esc(s.fileType)}</span>
          <span class="chip"><b>Params:</b> ${esc(s.totalParamsText)}</span>
          <span class="chip"><b>Context:</b> ${s.contextLength || '-'}</span>
          <span class="chip"><b>VRAM (4K/8K):</b> ${esc(s.vram4k)} / ${esc(s.vram8k)}</span>
          <span class="chip"><b>Tensors:</b> ${s.tensorCount}</span>
          <span class="chip"><b>KV:</b> ${s.kvCount}</span>
          ${errChip}${warnChip}
        </div>
        <div class="toolbar">
          <input id="q" type="search" placeholder="Filter tensors by name, quant or shape..." />
          <select id="quantFilter">
            <option value="">All quant types</option>
            ${quantOpts}
          </select>
          <button id="filterBtn" type="button">Filter</button>
          <span class="sep"></span>
          <div id="protools"></div>
        </div>
        <div class="tabs">
          <button class="tab on" data-tab="tensors" type="button">Tensors (${s.parsedTensorCount})</button>
          <button class="tab" data-tab="metadata" type="button">Metadata (${s.kvCount})</button>
          <button class="tab" data-tab="quants" type="button">Quantization (${s.quants.length})</button>
          <button class="tab" data-tab="findings" type="button">Checks (${s.errorCount + s.warningCount})</button>
        </div>
        <div id="hint" class="hint"></div>
      </div>
      <div class="main">
        <div id="leftPane" class="tablewrap"></div>
        <div id="detail" class="detail"><p class="muted">Select a tensor to inspect its shape, GGML type, byte offset and model summary.</p></div>
      </div>
      <div class="pager">
        <button id="prev" type="button">Prev</button>
        <span id="pageInfo"></span>
        <button id="next" type="button">Next</button>
      </div>
    `;

    const q = document.getElementById('q');
    const qSel = document.getElementById('quantFilter');
    const runFilter = () => {
      state.page = 0;
      post({ type: 'filter', filter: { text: q.value, quant: qSel.value } });
    };
    document.getElementById('filterBtn').addEventListener('click', runFilter);
    q.addEventListener('keydown', (e) => { if (e.key === 'Enter') runFilter(); });
    qSel.addEventListener('change', runFilter);

    document.querySelectorAll('.tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.tab').forEach((b) => b.classList.remove('on'));
        btn.classList.add('on');
        state.tab = btn.dataset.tab;
        renderPane();
      });
    });

    document.getElementById('prev').addEventListener('click', () => {
      if (state.page > 0) { state.page -= 1; loadPage(); }
    });
    document.getElementById('next').addEventListener('click', () => {
      if ((state.page + 1) * state.pageSize < state.total) { state.page += 1; loadPage(); }
    });
  }

  function loadPage() {
    post({ type: 'page', from: state.page * state.pageSize, n: state.pageSize });
  }

  function renderPane() {
    const left = document.getElementById('leftPane');
    const pager = document.querySelector('.pager');
    const s = state.summary;

    if (state.tab === 'metadata') {
      pager.style.display = 'none';
      const rows = (s.metadata || []).map((m) => `<tr>
        <td class="num">${m.index}</td>
        <td><strong><code>${esc(m.key)}</code></strong></td>
        <td><code>${esc(m.type)}</code></td>
        <td>${esc(m.display)}</td>
      </tr>`).join('');
      left.innerHTML = `<table id="grid">
        <thead><tr><th class="num">#</th><th>Metadata Key</th><th>Type</th><th>Value</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="4" class="muted">No metadata keys found.</td></tr>'}</tbody>
      </table>`;
      return;
    }

    if (state.tab === 'quants') {
      pager.style.display = 'none';
      const rows = (s.quants || []).map((q) => `<tr>
        <td><strong><code>${esc(q.type)}</code></strong></td>
        <td class="num">${q.tensorCount}</td>
        <td class="num">${esc(q.elementsText)}</td>
        <td class="num">${esc(q.sizeText)}</td>
        <td class="num">${q.sharePct}%</td>
      </tr>`).join('');
      left.innerHTML = `<table id="grid">
        <thead><tr><th>GGML Type</th><th class="num">Tensors</th><th class="num">Parameters</th><th class="num">Est. Size</th><th class="num">Share</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="5" class="muted">No tensor quantization data.</td></tr>'}</tbody>
      </table>`;
      return;
    }

    if (state.tab === 'findings') {
      pager.style.display = 'none';
      const fRows = (s.findings || []).map((f) => `<tr>
        <td class="${f.severity === 'error' ? 'bad' : ''}">${esc(f.severity.toUpperCase())}</td>
        <td>${esc(f.category)}</td>
        <td>${esc(f.finding)}</td>
      </tr>`).join('');
      left.innerHTML = fRows
        ? `<table id="grid"><thead><tr><th>Severity</th><th>Category</th><th>Finding</th></tr></thead><tbody>${fRows}</tbody></table>`
        : '<p class="muted" style="padding:12px;">All GGUF header checks passed.</p>';
      return;
    }

    pager.style.display = 'flex';
    const body = state.rows.map((r) => {
      const sel = state.selected === r.index ? ' class="sel"' : '';
      return `<tr data-idx="${r.index}"${sel}>
        <td class="num">${r.index}</td>
        <td><strong><code>${esc(r.name)}</code></strong></td>
        <td><code>${esc(r.quant)}</code></td>
        <td><code>${esc(r.shape)}</code></td>
        <td class="num">${esc(r.elementsText)}</td>
        <td class="num">${esc(r.sizeText)}</td>
        <td class="num"><code>0x${r.offset.toString(16)}</code></td>
      </tr>`;
    }).join('');
    left.innerHTML = `<table id="grid">
      <thead><tr><th class="num">#</th><th>Tensor Name</th><th>Quant</th><th>Shape</th><th class="num">Params</th><th class="num">Est. Size</th><th class="num">Offset</th></tr></thead>
      <tbody>${body || '<tr><td colspan="7" class="muted">No matching tensors.</td></tr>'}</tbody>
    </table>`;

    left.querySelectorAll('tbody tr[data-idx]').forEach((tr) => {
      tr.addEventListener('click', () => {
        const idx = Number(tr.dataset.idx);
        state.selected = idx;
        left.querySelectorAll('tbody tr').forEach((row) => row.classList.toggle('sel', Number(row.dataset.idx) === idx));
        post({ type: 'detail', index: idx });
      });
    });

    const pages = Math.max(1, Math.ceil(state.total / state.pageSize));
    document.getElementById('pageInfo').textContent = `Page ${state.page + 1} of ${pages} (${state.total} tensors)`;
    document.getElementById('prev').disabled = state.page <= 0;
    document.getElementById('next').disabled = (state.page + 1) * state.pageSize >= state.total;
  }

  function renderDetail(d) {
    const el = document.getElementById('detail');
    const s = state.summary;
    if (!d) {
      el.innerHTML = '<p class="muted">No tensor selected.</p>';
      return;
    }
    const pairs = [
      ['Tensor', d.name],
      ['GGML Quant', `${d.quant} (id ${d.typeId})`],
      ['Dimensions', `${d.nDims}D [${d.shape}]`],
      ['Parameters', `${d.elements.toLocaleString()} (${d.elementsText})`],
      ['Est. Weight Bytes', d.sizeText],
      ['Data Offset', `${d.offsetHex} (${d.offset})`],
    ];
    const mPairs = [
      ['Model Name', s.modelName],
      ['Architecture', s.architecture],
      ['Embedding / Blocks', `${s.embeddingLength || '-'} / ${s.blockCount || '-'}`],
      ['Heads / KV Heads', `${s.headCount || '-'} / ${s.headCountKv || '-'}`],
      ['Tokenizer', s.tokenizerModel || '(unspecified)'],
      ['License', s.license || '(missing)'],
      ['VRAM (4K / 8K / 32K)', `${s.vram4k} / ${s.vram8k} / ${s.vram32k}`],
    ];
    const rows = pairs.map(([k, v]) => `<tr><td><strong>${esc(k)}</strong></td><td><code>${esc(v)}</code></td></tr>`).join('');
    const mRows = mPairs.map(([k, v]) => `<tr><td><strong>${esc(k)}</strong></td><td><code>${esc(v)}</code></td></tr>`).join('');
    el.innerHTML = `
      <div class="dhead"><strong>${esc(d.name)}</strong><span class="muted">${esc(d.quant)}</span></div>
      <table class="splits"><thead><tr><th>Tensor Field</th><th>Value</th></tr></thead><tbody>${rows}</tbody></table>
      <div class="attr-head"><strong>Model Overview</strong></div>
      <table class="splits"><thead><tr><th>Property</th><th>Value</th></tr></thead><tbody>${mRows}</tbody></table>
      ${s.chatTemplatePreview ? `<div class="attr-head"><strong>Chat Template Preview</strong></div><pre class="tpl">${esc(s.chatTemplatePreview)}</pre>` : ''}
    `;
  }

  window.addEventListener('message', (ev) => {
    const m = ev.data;
    if (!m || typeof m !== 'object') return;
    switch (m.type) {
      case 'init':
        if (m.error) {
          app.innerHTML = `<div class="error"><strong>Could not open ${esc(m.name)}</strong><p>${esc(m.error)}</p></div>`;
          return;
        }
        state.name = m.name;
        state.summary = m.summary;
        state.pageSize = m.pageSize || 100;
        state.page = 0;
        renderShell();
        loadPage();
        return;
      case 'pageResult':
        state.total = m.total;
        state.rows = m.rows || [];
        renderPane();
        if (state.rows.length && state.selected == null) {
          state.selected = state.rows[0].index;
          post({ type: 'detail', index: state.selected });
        }
        return;
      case 'filterResult':
        state.total = m.count;
        document.getElementById('hint').textContent = m.count < m.total ? `Showing ${m.count} of ${m.total} tensors.` : '';
        loadPage();
        return;
      case 'detailResult':
        renderDetail(m.detail);
        return;
      case 'zovoAlso': {
        const anchor = m.anchor && document.getElementById(m.anchor);
        if (anchor && m.html) {
          const old = document.querySelector('.zovo-also');
          if (old) old.remove();
          anchor.insertAdjacentHTML('afterend', m.html);
        }
        return;
      }
      case 'hint':
        if (document.getElementById('hint')) document.getElementById('hint').textContent = m.text || '';
        return;
      default:
    }
  });

  post({ type: 'ready' });
})();
