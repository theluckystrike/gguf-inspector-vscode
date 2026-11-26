'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const {
  parseGgufHeader,
  ggmlTypeInfo,
  estimateTensorBytes,
  buildAuditMarkdown,
  buildDiffMarkdown,
  buildTensorCsv,
  buildModelCardMarkdown,
} = require('../src/gguf');
const { GgufViewModel } = require('../src/view');
const { editorHtml, csp } = require('../src/html');

test('parses sample GGUF v3 binary header, metadata, quants and VRAM estimate', () => {
  const buf = fs.readFileSync(path.join(__dirname, '..', 'samples', 'tiny-llama-q4km.gguf'));
  const parsed = parseGgufHeader(buf, 'tiny-llama-q4km.gguf', { totalFileSize: 668000000 });
  assert.equal(parsed.magic, 'GGUF');
  assert.equal(parsed.version, 3);
  assert.equal(parsed.architecture, 'llama');
  assert.equal(parsed.fileType, 'MOSTLY_Q4_K_M');
  assert.equal(parsed.contextLength, 4096);
  assert.equal(parsed.embeddingLength, 2048);
  assert.equal(parsed.blockCount, 22);
  assert.equal(parsed.license, 'apache-2.0');
  assert.equal(parsed.hasChatTemplate, true);
  assert.equal(parsed.stats.tensorCount, 12);
  assert.equal(parsed.stats.parsedTensorCount, 12);
  assert.equal(parsed.stats.kvCount, 15);
  assert.ok(parsed.quants.some((q) => q.type === 'Q4_K'));
  assert.ok(parsed.quants.some((q) => q.type === 'Q6_K'));
  assert.ok(parsed.vram.ctx8k.totalBytes > parsed.vram.ctx4k.totalBytes);
  assert.equal(parsed.findings.length, 0);
});

test('handles bounded truncated header slice gracefully without crashing', () => {
  const buf = fs.readFileSync(path.join(__dirname, '..', 'samples', 'tiny-llama-q4km.gguf'));
  const partial = buf.subarray(0, 120);
  const parsed = parseGgufHeader(partial, 'huge-70b.gguf', { totalFileSize: 42 * 1024 * 1024 * 1024 });
  assert.equal(parsed.headerTruncated, true);
  assert.equal(parsed.totalFileSize, 42 * 1024 * 1024 * 1024);
  assert.ok(parsed.findings.some((f) => f.category === 'slice'));
});

test('rejects invalid magic or tiny files cleanly', () => {
  assert.throws(() => parseGgufHeader(Buffer.from('NOPE'), 'bad.gguf'), /too small/);
  assert.throws(() => parseGgufHeader(Buffer.alloc(32, 0x41), 'bad.gguf'), /Invalid GGUF magic/);
});

test('ggmlTypeInfo and estimateTensorBytes compute accurate block-quantized sizes', () => {
  assert.equal(ggmlTypeInfo(12).name, 'Q4_K');
  assert.equal(estimateTensorBytes(256, 12), 144);
  assert.equal(estimateTensorBytes(1024, 0), 4096);
});

test('GgufViewModel filters tensors by name and quant type', () => {
  const buf = fs.readFileSync(path.join(__dirname, '..', 'samples', 'tiny-llama-q4km.gguf'));
  const parsed = parseGgufHeader(buf, 'tiny-llama-q4km.gguf');
  const vm = new GgufViewModel(parsed, 'tiny-llama-q4km.gguf');
  assert.equal(vm.totalCount(), 12);
  assert.equal(vm.setFilter({ text: 'attn_q', quant: '' }), 1);
  assert.equal(vm.setFilter({ text: '', quant: 'Q6_K' }), 3);
  const det = vm.detail(1);
  assert.equal(det.name, 'token_embd.weight');
  assert.equal(det.quant, 'Q4_K');
});

test('Pro report builders output audit, diff, CSV and model card Markdown', () => {
  const buf = fs.readFileSync(path.join(__dirname, '..', 'samples', 'tiny-llama-q4km.gguf'));
  const left = parseGgufHeader(buf, 'model-a.gguf');
  const right = parseGgufHeader(buf, 'model-b.gguf');
  const audit = buildAuditMarkdown([{ fileName: 'model-a.gguf', parsed: left }]);
  assert.match(audit, /GGUF Model VRAM, Quantization & License Audit/);
  assert.match(audit, /MOSTLY_Q4_K_M/);
  const diff = buildDiffMarkdown('model-a.gguf', left, 'model-b.gguf', right);
  assert.match(diff, /GGUF Model Header Diff/);
  const csv = buildTensorCsv(left);
  assert.match(csv, /^index,name,quant,shape,elements,est_bytes,offset/);
  assert.match(csv, /token_embd\.weight/);
  const card = buildModelCardMarkdown(left, 'model-a.gguf');
  assert.match(card, /# Model Card:/);
});

test('editorHtml enforces strict CSP with nonce and no unsafe-inline', () => {
  const html = editorHtml({ cspSource: 'vscode-webview://test', script: 'v.js', styleUri: 'v.css', title: 'm.gguf', nonce: 'abc123' });
  assert.match(html, /default-src 'none'/);
  assert.match(html, /script-src 'nonce-abc123'/);
  assert.doesNotMatch(csp('vscode-webview://test', 'abc123'), /unsafe-inline/);
});
