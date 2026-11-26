'use strict';
// Pro tools for GGUF Model Header Inspector:
//   1. auditModel: Offline Markdown VRAM, quantization, license & chat-template audit for one GGUF or folder.
//   2. diffModels: Two-GGUF header/metadata/quant/tensor Markdown diff.
//   3. exportModelCard: Non-destructive Markdown model card + CSV tensor inventory export.
const vscode = require('vscode');
const fs = require('fs');
const path = require('path');
const {
  parseGgufHeader,
  buildAuditMarkdown,
  buildDiffMarkdown,
  buildTensorCsv,
  buildModelCardMarkdown,
} = require('./gguf');
const { readBoundedHeader } = require('./editor');

const GGUF_FILTERS = { 'GGUF Model Files': ['gguf'] };
const DEFAULT_SLICE_BYTES = 16 * 1024 * 1024;

function uniquePath(targetPath) {
  if (!fs.existsSync(targetPath)) return targetPath;
  const dir = path.dirname(targetPath);
  const ext = path.extname(targetPath);
  const base = path.basename(targetPath, ext);
  for (let i = 1; i < 10000; i += 1) {
    const cand = path.join(dir, `${base}-${i}${ext}`);
    if (!fs.existsSync(cand)) return cand;
  }
  return path.join(dir, `${base}-${Date.now()}${ext}`);
}

async function resolveTargetUri(uri, provider, openLabel = 'Select GGUF model file') {
  if (uri && uri.scheme) return uri;
  if (provider && provider.active && provider.active.uri) return provider.active.uri;
  const picked = await vscode.window.showOpenDialog({
    canSelectMany: false,
    filters: GGUF_FILTERS,
    openLabel,
  });
  return picked && picked[0] ? picked[0] : null;
}

function listGgufFilesInDir(dirPath, maxDepth = 4) {
  const out = [];
  function walk(dir, depth) {
    if (depth > maxDepth) return;
    let entries;
    try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch (e) { return; }
    for (const e of entries) {
      if (e.name === 'node_modules' || e.name === '.git') continue;
      const full = path.join(dir, e.name);
      if (e.isFile() && /\.gguf$/i.test(e.name)) out.push(full);
      else if (e.isDirectory() && depth < maxDepth) walk(full, depth + 1);
    }
  }
  walk(dirPath, 0);
  return out.sort();
}

function createTools({ provider, pro, reach }) {
  async function auditModel(uri, opts = {}) {
    if (!(await pro.allowed('auditModel', opts))) return undefined;
    const target = await resolveTargetUri(uri, provider);
    if (!target) return undefined;

    const targetPath = target.fsPath;
    const isDir = target.scheme === 'file' && fs.existsSync(targetPath) && fs.statSync(targetPath).isDirectory();
    const files = isDir ? listGgufFilesInDir(targetPath).map((f) => vscode.Uri.file(f)) : [target];
    if (!files.length) {
      vscode.window.showInformationMessage('No GGUF model files (*.gguf) were found in this folder.');
      return undefined;
    }

    const entries = [];
    for (const u of files) {
      const { buf, totalFileSize } = await readBoundedHeader(u, DEFAULT_SLICE_BYTES);
      const name = path.basename(u.fsPath || u.path);
      entries.push({ fileName: name, parsed: parseGgufHeader(buf, name, { totalFileSize }) });
    }
    const md = buildAuditMarkdown(entries);
    const doc = await vscode.workspace.openTextDocument({ content: md, language: 'markdown' });
    await vscode.window.showTextDocument(doc, { preview: false });
    await pro.produced('auditModel');
    if (reach) reach.refresh();
    return { files: files.length, markdown: md };
  }

  async function diffModels(uri, opts = {}) {
    if (!(await pro.allowed('diffModels', opts))) return undefined;
    const left = await resolveTargetUri(uri, provider, 'Select baseline GGUF model');
    if (!left) return undefined;

    let right = opts.compareUri || null;
    if (!right) {
      const picked = await vscode.window.showOpenDialog({
        canSelectMany: false,
        filters: GGUF_FILTERS,
        openLabel: 'Select second GGUF model to compare',
      });
      right = picked && picked[0] ? picked[0] : null;
    }
    if (!right) return undefined;

    const lRead = await readBoundedHeader(left, DEFAULT_SLICE_BYTES);
    const rRead = await readBoundedHeader(right, DEFAULT_SLICE_BYTES);
    const leftName = path.basename(left.fsPath || left.path);
    const rightName = path.basename(right.fsPath || right.path);
    const md = buildDiffMarkdown(
      leftName,
      parseGgufHeader(lRead.buf, leftName, { totalFileSize: lRead.totalFileSize }),
      rightName,
      parseGgufHeader(rRead.buf, rightName, { totalFileSize: rRead.totalFileSize }),
    );
    const doc = await vscode.workspace.openTextDocument({ content: md, language: 'markdown' });
    await vscode.window.showTextDocument(doc, { preview: false });
    await pro.produced('diffModels');
    if (reach) reach.refresh();
    return { markdown: md };
  }

  async function exportModelCard(uri, opts = {}) {
    if (!(await pro.allowed('exportModelCard', opts))) return undefined;
    const target = await resolveTargetUri(uri, provider);
    if (!target) return undefined;

    const targetPath = target.fsPath;
    const { buf, totalFileSize } = await readBoundedHeader(target, DEFAULT_SLICE_BYTES);
    const baseName = path.basename(targetPath);
    const parsed = parseGgufHeader(buf, baseName, { totalFileSize });
    const stemRaw = baseName.replace(/\.gguf$/i, '') || 'model';
    const defaultOut = uniquePath(path.join(path.dirname(targetPath), `${stemRaw}.model-card.md`));
    const saveUri = opts.outPath
      ? vscode.Uri.file(uniquePath(opts.outPath))
      : await vscode.window.showSaveDialog({
        defaultUri: vscode.Uri.file(defaultOut),
        filters: { 'Markdown Model Card': ['md'] },
        saveLabel: 'Save GGUF model card',
      });
    if (!saveUri) return undefined;

    const mdPath = uniquePath(saveUri.fsPath);
    const dir = path.dirname(mdPath);
    const stem = path.basename(mdPath, '.md').replace(/\.model-card$/i, '');
    const csvPath = uniquePath(path.join(dir, `${stem}.tensors.csv`));

    fs.writeFileSync(mdPath, buildModelCardMarkdown(parsed, baseName), 'utf8');
    fs.writeFileSync(csvPath, buildTensorCsv(parsed), 'utf8');

    const doc = await vscode.workspace.openTextDocument(vscode.Uri.file(mdPath));
    await vscode.window.showTextDocument(doc, { preview: false });
    await pro.produced('exportModelCard');
    if (reach) reach.refresh();
    return { files: [mdPath, csvPath], tensors: parsed.tensors.length };
  }

  return { auditModel, diffModels, exportModelCard };
}

module.exports = { createTools, uniquePath, listGgufFilesInDir };
