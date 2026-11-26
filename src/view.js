'use strict';
// View model for GGUF Model Header Inspector: pagination, search/filter, quant breakdown and detail lookup.
const { formatBytes, formatParams } = require('./gguf');

class GgufViewModel {
  constructor(parsed, name) {
    this.parsed = parsed;
    this.name = name;
    this.filter = { text: '', quant: '' };
    this.filtered = parsed.tensors.slice();
  }

  summary() {
    const p = this.parsed;
    const s = p.stats;
    return {
      name: this.name,
      modelName: p.modelName,
      version: p.version,
      architecture: p.architecture,
      fileType: p.fileType,
      totalFileSize: p.totalFileSize,
      headerBytesRead: p.headerBytesRead,
      headerTruncated: p.headerTruncated,
      contextLength: p.contextLength,
      embeddingLength: p.embeddingLength,
      blockCount: p.blockCount,
      headCount: p.headCount,
      headCountKv: p.headCountKv,
      tokenizerModel: p.tokenizerModel,
      license: p.license,
      hasChatTemplate: p.hasChatTemplate,
      chatTemplatePreview: p.chatTemplatePreview,
      tensorCount: s.tensorCount,
      parsedTensorCount: s.parsedTensorCount,
      kvCount: s.kvCount,
      totalParams: s.totalParams,
      totalParamsText: formatParams(s.totalParams),
      estWeightBytes: s.totalEstWeightBytes,
      vram4k: formatBytes(p.vram.ctx4k.totalBytes),
      vram8k: formatBytes(p.vram.ctx8k.totalBytes),
      vram32k: formatBytes(p.vram.ctx32k.totalBytes),
      errorCount: s.errorCount,
      warningCount: s.warningCount,
      quants: p.quants.map((q) => ({
        type: q.type,
        tensorCount: q.tensorCount,
        elementsText: formatParams(q.elements),
        sizeText: formatBytes(q.estBytes),
        sharePct: q.sharePct,
      })),
      metadata: p.metadata.slice(0, 400).map((m) => ({
        index: m.index,
        key: m.key,
        type: m.type,
        display: m.display,
      })),
      findings: p.findings,
    };
  }

  totalCount() {
    return this.parsed.tensors.length;
  }

  count() {
    return this.filtered.length;
  }

  setFilter(f) {
    const text = f && typeof f.text === 'string' ? f.text.trim().toLowerCase() : '';
    const quant = f && typeof f.quant === 'string' ? f.quant.trim() : '';
    this.filter = { text, quant };
    this.filtered = this.parsed.tensors.filter((t) => {
      if (quant && t.quant !== quant) return false;
      if (text) {
        const hay = `${t.name} ${t.quant} ${t.shape}`.toLowerCase();
        if (!hay.includes(text)) return false;
      }
      return true;
    });
    return this.filtered.length;
  }

  rows(from, limit) {
    const start = Math.max(0, Number(from) || 0);
    const n = Math.max(1, Math.min(500, Number(limit) || 100));
    return this.filtered.slice(start, start + n).map((t) => ({
      index: t.index,
      name: t.name,
      quant: t.quant,
      shape: t.shape,
      elementsText: formatParams(t.elements),
      sizeText: formatBytes(t.estBytes),
      offset: t.offset,
    }));
  }

  detail(index) {
    const t = this.parsed.tensors.find((x) => x.index === index) || this.parsed.tensors[0] || null;
    if (!t) return null;
    return {
      index: t.index,
      name: t.name,
      quant: t.quant,
      typeId: t.typeId,
      nDims: t.nDims,
      dims: t.dims,
      shape: t.shape,
      elements: t.elements,
      elementsText: formatParams(t.elements),
      sizeText: formatBytes(t.estBytes),
      offset: t.offset,
      offsetHex: `0x${t.offset.toString(16)}`,
    };
  }
}

module.exports = { GgufViewModel };
