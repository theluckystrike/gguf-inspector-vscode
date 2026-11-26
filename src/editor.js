'use strict';
// Custom editor for GGUF model files. Reads only a bounded header slice so multi-GB files open immediately.
const vscode = require('vscode');
const fs = require('fs');
const path = require('path');
const { editorHtml } = require('./html');
const support = require('./support');
const { parseGgufHeader } = require('./gguf');
const { GgufViewModel } = require('./view');

const VIEW_TYPE = 'zovo-gguf.viewer';
const PREFIX = 'zovoGguf';
const setting = (k, d) => vscode.workspace.getConfiguration(PREFIX).get(k, d);
const PAGE_MAX = 500;

async function readBoundedHeader(uri, maxHeaderBytes) {
  if (uri.scheme === 'file' && uri.fsPath) {
    const stat = fs.statSync(uri.fsPath);
    const readLen = Math.min(stat.size, maxHeaderBytes);
    const buf = Buffer.allocUnsafe(readLen);
    const fd = fs.openSync(uri.fsPath, 'r');
    try {
      let total = 0;
      while (total < readLen) {
        const n = fs.readSync(fd, buf, total, readLen - total, total);
        if (n <= 0) break;
        total += n;
      }
      return { buf: total === readLen ? buf : buf.subarray(0, total), totalFileSize: stat.size };
    } finally {
      fs.closeSync(fd);
    }
  }
  const bytes = await vscode.workspace.fs.readFile(uri);
  const full = Buffer.from(bytes);
  return { buf: full.length > maxHeaderBytes ? full.subarray(0, maxHeaderBytes) : full, totalFileSize: full.length };
}

class GgufEditorProvider {
  constructor(context, hooks = {}) {
    this.context = context;
    this.hooks = hooks;
    this.docs = new Set();
    this.active = null;
    this.activePanel = null;
  }

  dispose() {
    this.docs.clear();
  }

  openCustomDocument(uri) {
    const doc = {
      uri,
      name: path.posix.basename(uri.path),
      panels: new Set(),
      model: null,
      failed: null,
      rendered: false,
      dispose: () => {
        this.docs.delete(doc);
        if (this.active === doc) this.active = null;
      },
    };
    this.docs.add(doc);
    return doc;
  }

  async load(doc) {
    if (doc.model || doc.failed) return;
    const maxHeaderMB = Math.max(1, Math.min(128, Number(setting('maxHeaderMB', 16)) || 16));
    try {
      const { buf, totalFileSize } = await readBoundedHeader(doc.uri, maxHeaderMB * 1024 * 1024);
      const parsed = parseGgufHeader(buf, doc.name, { totalFileSize });
      doc.model = new GgufViewModel(parsed, doc.name);
    } catch (e) {
      doc.failed = String((e && e.message) || e);
    }
  }

  async resolveCustomEditor(doc, panel) {
    doc.panels.add(panel);
    const ext = this.context.extensionUri;
    const media = vscode.Uri.joinPath(ext, 'media');
    const reach = this.hooks.reach ? this.hooks.reach() : null;
    panel.webview.options = {
      enableScripts: true,
      localResourceRoots: [media],
      enableCommandUris: (reach ? reach.commandIds() : []).concat(support.commandUris(PREFIX)),
    };
    const u = (f) => panel.webview.asWebviewUri(vscode.Uri.joinPath(media, f)).toString();
    panel.webview.html = editorHtml({
      cspSource: panel.webview.cspSource,
      script: u('viewer.js'),
      styleUri: u('viewer.css'),
      title: doc.name,
      head: reach ? (n) => reach.headHtml(n) : undefined,
      showSupportLinks: setting('showSupportLinks', true) !== false,
    });
    if (reach) reach.attach(panel.webview, panel);
    const setActive = () => { if (panel.active) { this.active = doc; this.activePanel = panel; } };
    setActive();
    panel.onDidChangeViewState(setActive);
    panel.onDidDispose(() => {
      doc.panels.delete(panel);
      panel.disposed = true;
      if (this.activePanel === panel) {
        this.activePanel = null;
        if (this.active === doc) this.active = null;
      }
    });
    panel.webview.onDidReceiveMessage(async (m) => {
      if (reach && reach.onMessage(m)) return;
      if (!m || typeof m !== 'object' || typeof m.type !== 'string') return;
      try { await this.onMessage(doc, panel, m); }
      catch (e) { this.send(panel.webview, { type: 'hint', text: String((e && e.message) || e), req: m.req }); }
    });
  }

  send(webview, msg) {
    try {
      const r = webview.postMessage(msg);
      if (r && r.then) r.then(undefined, () => false);
      return r;
    } catch (e) {
      return undefined;
    }
  }

  async onMessage(doc, panel, m) {
    const n = Math.max(1, Math.min(PAGE_MAX, Number(m.n) || 100));
    const from = Math.max(0, Number(m.from) || 0);
    switch (m.type) {
      case 'ready': {
        await this.load(doc);
        if (doc.failed) {
          this.send(panel.webview, { type: 'init', name: doc.name, error: doc.failed });
          if (this.hooks.onFailure) this.hooks.onFailure(doc);
          return;
        }
        this.send(panel.webview, {
          type: 'init',
          name: doc.name,
          summary: doc.model.summary(),
          pageSize: Number(setting('pageSize', 100)) || 100,
        });
        doc.rendered = true;
        if (this.hooks.onSuccess) this.hooks.onSuccess(doc);
        return;
      }
      case 'page':
        if (!doc.model) return;
        this.send(panel.webview, {
          type: 'pageResult',
          req: m.req,
          from,
          total: doc.model.count(),
          rows: doc.model.rows(from, n),
        });
        return;
      case 'filter': {
        if (!doc.model) return;
        const count = doc.model.setFilter(m.filter || null);
        this.send(panel.webview, {
          type: 'filterResult',
          req: m.req,
          count,
          total: doc.model.totalCount(),
          filter: doc.model.filter,
        });
        if (doc.model.filter.text && this.hooks.onFilter) this.hooks.onFilter(doc, panel);
        return;
      }
      case 'detail':
        if (!doc.model) return;
        this.send(panel.webview, { type: 'detailResult', req: m.req, detail: doc.model.detail(Number(m.index) || 1) });
        return;
      case 'runTool':
        if (typeof m.tool === 'string' && /^(auditModel|diffModels|exportModelCard)$/.test(m.tool)) {
          if (!panel.active) panel.reveal(undefined, false);
          await vscode.commands.executeCommand(`${PREFIX}.${m.tool}`, { surface: 'toolbar' });
        }
        return;
      default:
    }
  }
}

module.exports = { GgufEditorProvider, VIEW_TYPE, readBoundedHeader };
