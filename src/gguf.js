'use strict';
// Pure JavaScript GGUF v2/v3 binary header, metadata KV, tensor table and VRAM estimator.
// Reads only the header prefix buffer so multi-GB GGUF files never blow up RAM.

const GGUF_MAGIC = 'GGUF';

const VALUE_TYPES = {
  0: 'UINT8',
  1: 'INT8',
  2: 'UINT16',
  3: 'INT16',
  4: 'UINT32',
  5: 'INT32',
  6: 'FLOAT32',
  7: 'BOOL',
  8: 'STRING',
  9: 'ARRAY',
  10: 'UINT64',
  11: 'INT64',
  12: 'FLOAT64',
};

// GGML tensor type ID -> { name, blockSize, typeSize } (bytes per block of blockSize weights)
const GGML_TYPES = {
  0: { name: 'F32', blockSize: 1, typeSize: 4 },
  1: { name: 'F16', blockSize: 1, typeSize: 2 },
  2: { name: 'Q4_0', blockSize: 32, typeSize: 18 },
  3: { name: 'Q4_1', blockSize: 32, typeSize: 20 },
  6: { name: 'Q5_0', blockSize: 32, typeSize: 22 },
  7: { name: 'Q5_1', blockSize: 32, typeSize: 24 },
  8: { name: 'Q8_0', blockSize: 32, typeSize: 34 },
  9: { name: 'Q8_1', blockSize: 32, typeSize: 36 },
  10: { name: 'Q2_K', blockSize: 256, typeSize: 84 },
  11: { name: 'Q3_K', blockSize: 256, typeSize: 110 },
  12: { name: 'Q4_K', blockSize: 256, typeSize: 144 },
  13: { name: 'Q5_K', blockSize: 256, typeSize: 176 },
  14: { name: 'Q6_K', blockSize: 256, typeSize: 210 },
  15: { name: 'Q8_K', blockSize: 256, typeSize: 292 },
  16: { name: 'IQ2_XXS', blockSize: 256, typeSize: 66 },
  17: { name: 'IQ2_XS', blockSize: 256, typeSize: 74 },
  18: { name: 'IQ3_XXS', blockSize: 256, typeSize: 98 },
  19: { name: 'IQ1_S', blockSize: 256, typeSize: 50 },
  20: { name: 'IQ4_NL', blockSize: 32, typeSize: 18 },
  21: { name: 'IQ3_S', blockSize: 256, typeSize: 110 },
  22: { name: 'IQ2_S', blockSize: 256, typeSize: 82 },
  23: { name: 'IQ4_XS', blockSize: 256, typeSize: 136 },
  24: { name: 'I8', blockSize: 1, typeSize: 1 },
  25: { name: 'I16', blockSize: 1, typeSize: 2 },
  26: { name: 'I32', blockSize: 1, typeSize: 4 },
  27: { name: 'I64', blockSize: 1, typeSize: 8 },
  28: { name: 'F64', blockSize: 1, typeSize: 8 },
  29: { name: 'IQ1_M', blockSize: 256, typeSize: 56 },
  30: { name: 'BF16', blockSize: 1, typeSize: 2 },
  34: { name: 'TQ1_0', blockSize: 256, typeSize: 54 },
  35: { name: 'TQ2_0', blockSize: 256, typeSize: 66 },
};

const FILE_TYPES = {
  0: 'ALL_F32',
  1: 'MOSTLY_F16',
  2: 'MOSTLY_Q4_0',
  3: 'MOSTLY_Q4_1',
  7: 'MOSTLY_Q8_0',
  8: 'MOSTLY_Q5_0',
  9: 'MOSTLY_Q5_1',
  10: 'MOSTLY_Q2_K',
  11: 'MOSTLY_Q3_K_S',
  12: 'MOSTLY_Q3_K_M',
  13: { label: 'MOSTLY_Q3_K_L' }.label,
  14: 'MOSTLY_Q4_K_S',
  15: 'MOSTLY_Q4_K_M',
  16: 'MOSTLY_Q5_K_S',
  17: 'MOSTLY_Q5_K_M',
  18: 'MOSTLY_Q6_K',
  19: 'MOSTLY_IQ2_XXS',
  20: 'MOSTLY_IQ2_XS',
  21: 'MOSTLY_Q2_K_S',
  22: 'MOSTLY_IQ3_XS',
  23: 'MOSTLY_IQ3_XXS',
  24: 'MOSTLY_IQ1_S',
  25: 'MOSTLY_IQ4_NL',
  26: 'MOSTLY_IQ3_S',
  27: 'MOSTLY_IQ3_M',
  28: 'MOSTLY_IQ2_S',
  29: 'MOSTLY_IQ2_M',
  30: 'MOSTLY_IQ4_XS',
  31: 'MOSTLY_IQ1_M',
  32: 'MOSTLY_BF16',
};

const SCALAR_BYTES = {
  0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8,
};

function ggmlTypeInfo(id) {
  return GGML_TYPES[id] || { name: `TYPE_${id}`, blockSize: 1, typeSize: 2 };
}

function estimateTensorBytes(elements, typeId) {
  const info = ggmlTypeInfo(typeId);
  if (!elements || elements <= 0) return 0;
  return Math.ceil(elements / info.blockSize) * info.typeSize;
}

function formatBytes(n) {
  const v = Number(n) || 0;
  if (v >= 1073741824) return `${(v / 1073741824).toFixed(2)} GB`;
  if (v >= 1048576) return `${(v / 1048576).toFixed(1)} MB`;
  if (v >= 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${v} B`;
}

function formatParams(n) {
  const v = Number(n) || 0;
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(v);
}

class BinReader {
  constructor(buf) {
    this.buf = Buffer.isBuffer(buf) ? buf : Buffer.from(buf);
    this.pos = 0;
  }

  remaining() {
    return this.buf.length - this.pos;
  }

  ensure(n) {
    if (this.pos + n > this.buf.length) {
      const err = new Error(`Header slice ended at byte ${this.pos} (needed ${n} more bytes).`);
      err.code = 'TRUNCATED';
      throw err;
    }
  }

  u8() { this.ensure(1); const v = this.buf.readUInt8(this.pos); this.pos += 1; return v; }
  i8() { this.ensure(1); const v = this.buf.readInt8(this.pos); this.pos += 1; return v; }
  u16() { this.ensure(2); const v = this.buf.readUInt16LE(this.pos); this.pos += 2; return v; }
  i16() { this.ensure(2); const v = this.buf.readInt16LE(this.pos); this.pos += 2; return v; }
  u32() { this.ensure(4); const v = this.buf.readUInt32LE(this.pos); this.pos += 4; return v; }
  i32() { this.ensure(4); const v = this.buf.readInt32LE(this.pos); this.pos += 4; return v; }
  f32() { this.ensure(4); const v = this.buf.readFloatLE(this.pos); this.pos += 4; return v; }
  f64() { this.ensure(8); const v = this.buf.readDoubleLE(this.pos); this.pos += 8; return v; }
  u64() {
    this.ensure(8);
    const lo = this.buf.readUInt32LE(this.pos);
    const hi = this.buf.readUInt32LE(this.pos + 4);
    this.pos += 8;
    const big = (BigInt(hi) << 32n) | BigInt(lo);
    return big <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(big) : big.toString();
  }
  i64() {
    this.ensure(8);
    const v = this.buf.readBigInt64LE(this.pos);
    this.pos += 8;
    return v >= BigInt(Number.MIN_SAFE_INTEGER) && v <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(v) : v.toString();
  }
  str(maxCopy = 16384) {
    const len = Number(this.u64());
    if (!Number.isFinite(len) || len < 0) throw new Error('Invalid GGUF string length.');
    this.ensure(len);
    const sliceLen = Math.min(len, maxCopy);
    const out = this.buf.toString('utf8', this.pos, this.pos + sliceLen);
    this.pos += len;
    return len > maxCopy ? `${out}... (+${len - maxCopy} bytes)` : out;
  }
  skip(n) {
    this.ensure(n);
    this.pos += n;
  }
}

function readValue(reader, valueType) {
  switch (valueType) {
    case 0: return reader.u8();
    case 1: return reader.i8();
    case 2: return reader.u16();
    case 3: return reader.i16();
    case 4: return reader.u32();
    case 5: return reader.i32();
    case 6: return Number(reader.f32().toFixed(6));
    case 7: return reader.u8() !== 0;
    case 8: return reader.str();
    case 10: return reader.u64();
    case 11: return reader.i64();
    case 12: return Number(reader.f64().toFixed(6));
    case 9: {
      const elemType = reader.u32();
      const count = Number(reader.u64());
      if (!Number.isFinite(count) || count < 0) throw new Error('Invalid GGUF array length.');
      const sample = [];
      const sampleCap = 8;
      if (SCALAR_BYTES[elemType]) {
        const take = Math.min(count, sampleCap);
        for (let i = 0; i < take; i += 1) sample.push(readValue(reader, elemType));
        const rem = count - take;
        if (rem > 0) reader.skip(rem * SCALAR_BYTES[elemType]);
      } else {
        for (let i = 0; i < count; i += 1) {
          if (elemType === 8) {
            if (i < sampleCap) sample.push(reader.str(128));
            else {
              const sLen = Number(reader.u64());
              reader.skip(sLen);
            }
          } else {
            const v = readValue(reader, elemType);
            if (i < sampleCap) sample.push(v);
          }
        }
      }
      return {
        isArray: true,
        elementType: VALUE_TYPES[elemType] || `TYPE_${elemType}`,
        length: count,
        sample,
      };
    }
    default:
      throw new Error(`Unsupported GGUF metadata value type: ${valueType}`);
  }
}

function formatMetaValue(val) {
  if (val && typeof val === 'object' && val.isArray) {
    const preview = val.sample.slice(0, 4).map((x) => JSON.stringify(x)).join(', ');
    return `[${val.elementType} x ${val.length}]${preview ? ` ${preview}${val.length > 4 ? ', ...' : ''}` : ''}`;
  }
  if (typeof val === 'string') {
    const oneLine = val.replace(/\s+/g, ' ').trim();
    return oneLine.length > 160 ? `${oneLine.slice(0, 160)}...` : oneLine;
  }
  return String(val);
}

function estimateVramBytes(metaMap, weightBytes, contextLen) {
  const arch = String(metaMap['general.architecture'] || '');
  const layers = Number(metaMap[`${arch}.block_count`]) || 0;
  const embd = Number(metaMap[`${arch}.embedding_length`]) || 0;
  const heads = Number(metaMap[`${arch}.attention.head_count`]) || 0;
  const kvHeads = Number(metaMap[`${arch}.attention.head_count_kv`]) || heads;
  const headDim = heads > 0 && embd > 0 ? Math.floor(embd / heads) : 128;
  // FP16 KV cache: 2 (K+V) * layers * kvHeads * headDim * 2 bytes * contextLen
  const kvBytes = layers > 0 && kvHeads > 0 ? (2 * layers * kvHeads * headDim * 2 * contextLen) : 0;
  const runtimeOverhead = 512 * 1024 * 1024; // 0.5 GB compute buffer & runtime overhead
  return {
    contextLen,
    weightBytes,
    kvBytes,
    totalBytes: weightBytes + kvBytes + runtimeOverhead,
  };
}

function parseGgufHeader(buf, fileName = 'model.gguf', opts = {}) {
  const raw = Buffer.isBuffer(buf) ? buf : Buffer.from(buf);
  const totalFileSize = Number(opts.totalFileSize) || raw.length;
  if (raw.length < 24) {
    throw new Error(`File "${fileName}" is too small (${raw.length} bytes) to be a valid GGUF header.`);
  }
  const magic = raw.toString('ascii', 0, 4);
  if (magic !== GGUF_MAGIC) {
    throw new Error(`Invalid GGUF magic "${magic.replace(/[^\x20-\x7E]/g, '?')}". Expected "GGUF".`);
  }

  const reader = new BinReader(raw);
  reader.pos = 4;
  const version = reader.u32();
  if (version < 1 || version > 3) {
    throw new Error(`Unsupported GGUF version ${version}. Supported versions are v2 and v3.`);
  }
  const tensorCount = Number(reader.u64());
  const kvCount = Number(reader.u64());

  const metadata = [];
  const metaMap = Object.create(null);
  let headerTruncated = false;

  for (let i = 0; i < kvCount; i += 1) {
    try {
      const key = reader.str(512);
      const vType = reader.u32();
      const val = readValue(reader, vType);
      const display = formatMetaValue(val);
      metaMap[key] = val;
      metadata.push({
        index: i + 1,
        key,
        type: VALUE_TYPES[vType] || `TYPE_${vType}`,
        value: val,
        display,
      });
    } catch (e) {
      if (e && e.code === 'TRUNCATED') {
        headerTruncated = true;
        break;
      }
      throw e;
    }
  }

  const tensors = [];
  let totalParams = 0;
  let totalEstWeightBytes = 0;
  const quantMap = new Map();

  if (!headerTruncated) {
    for (let i = 0; i < tensorCount; i += 1) {
      try {
        const name = reader.str(512);
        const nDims = reader.u32();
        const dims = [];
        let elements = 1;
        for (let d = 0; d < nDims; d += 1) {
          const dim = Number(reader.u64());
          dims.push(dim);
          elements *= dim;
        }
        const typeId = reader.u32();
        const offset = reader.u64();
        const tInfo = ggmlTypeInfo(typeId);
        const estBytes = estimateTensorBytes(elements, typeId);
        totalParams += elements;
        totalEstWeightBytes += estBytes;

        const q = quantMap.get(tInfo.name) || { type: tInfo.name, typeId, tensorCount: 0, elements: 0, estBytes: 0 };
        q.tensorCount += 1;
        q.elements += elements;
        q.estBytes += estBytes;
        quantMap.set(tInfo.name, q);

        tensors.push({
          index: i + 1,
          name,
          nDims,
          dims,
          shape: dims.join(' x '),
          elements,
          typeId,
          quant: tInfo.name,
          estBytes,
          offset: Number(offset) || 0,
        });
      } catch (e) {
        if (e && e.code === 'TRUNCATED') {
          headerTruncated = true;
          break;
        }
        throw e;
      }
    }
  }

  const arch = String(metaMap['general.architecture'] || 'unknown');
  const modelName = String(metaMap['general.name'] || fileName.replace(/\.gguf$/i, ''));
  const fileTypeId = metaMap['general.file_type'];
  const fileTypeLabel = FILE_TYPES[fileTypeId] || (fileTypeId != null ? `TYPE_${fileTypeId}` : 'unspecified');
  const contextLength = Number(metaMap[`${arch}.context_length`]) || 0;
  const embeddingLength = Number(metaMap[`${arch}.embedding_length`]) || 0;
  const blockCount = Number(metaMap[`${arch}.block_count`]) || 0;
  const headCount = Number(metaMap[`${arch}.attention.head_count`]) || 0;
  const headCountKv = Number(metaMap[`${arch}.attention.head_count_kv`]) || 0;
  const tokenizerModel = String(metaMap['tokenizer.ggml.model'] || '');
  const license = String(metaMap['general.license'] || metaMap['general.license.name'] || '');
  const chatTemplate = typeof metaMap['tokenizer.chat_template'] === 'string' ? metaMap['tokenizer.chat_template'] : '';

  const quants = Array.from(quantMap.values())
    .map((q) => ({
      ...q,
      sharePct: totalEstWeightBytes > 0 ? Number(((q.estBytes / totalEstWeightBytes) * 100).toFixed(1)) : 0,
    }))
    .sort((a, b) => b.estBytes - a.estBytes);

  const effectiveWeightBytes = totalEstWeightBytes > 0 ? totalEstWeightBytes : Math.max(0, totalFileSize - reader.pos);
  const vram = {
    ctx4k: estimateVramBytes(metaMap, effectiveWeightBytes, 4096),
    ctx8k: estimateVramBytes(metaMap, effectiveWeightBytes, 8192),
    ctx32k: estimateVramBytes(metaMap, effectiveWeightBytes, 32768),
  };

  const findings = [];
  if (version < 2) {
    findings.push({ severity: 'warning', category: 'format', finding: `Legacy GGUF v${version} header detected. Modern runtimes expect GGUF v2 or v3.` });
  }
  if (!metaMap['general.architecture']) {
    findings.push({ severity: 'error', category: 'metadata', finding: 'Missing required general.architecture metadata key.' });
  }
  if (!license) {
    findings.push({ severity: 'warning', category: 'license', finding: 'No general.license metadata key recorded in the GGUF header.' });
  }
  if (!chatTemplate) {
    findings.push({ severity: 'warning', category: 'tokenizer', finding: 'No tokenizer.chat_template key found. Instruct runtimes will need a manual prompt template.' });
  }
  if (headerTruncated) {
    findings.push({ severity: 'warning', category: 'slice', finding: `Header exceeded the ${formatBytes(raw.length)} slice limit. Increase zovoGguf.maxHeaderMB to read all metadata and tensors.` });
  }
  const hasF32 = quants.some((q) => q.type === 'F32' && q.sharePct >= 50);
  if (hasF32) {
    findings.push({ severity: 'warning', category: 'quantization', finding: 'Over 50% of tensor bytes are unquantized F32. Quantizing to Q4_K_M or Q8_0 cuts VRAM substantially.' });
  }

  const errorCount = findings.filter((f) => f.severity === 'error').length;
  const warningCount = findings.filter((f) => f.severity === 'warning').length;

  return {
    fileName,
    magic,
    version,
    headerBytesRead: raw.length,
    headerEndOffset: reader.pos,
    headerTruncated,
    totalFileSize,
    modelName,
    architecture: arch,
    fileType: fileTypeLabel,
    contextLength,
    embeddingLength,
    blockCount,
    headCount,
    headCountKv,
    tokenizerModel,
    license,
    hasChatTemplate: Boolean(chatTemplate),
    chatTemplatePreview: chatTemplate ? chatTemplate.slice(0, 400) : '',
    metadata,
    metaMap,
    tensors,
    quants,
    vram,
    findings,
    stats: {
      tensorCount,
      parsedTensorCount: tensors.length,
      kvCount,
      parsedKvCount: metadata.length,
      totalParams,
      totalEstWeightBytes: effectiveWeightBytes,
      quantTypeCount: quants.length,
      errorCount,
      warningCount,
    },
  };
}

function buildAuditMarkdown(entries) {
  const lines = ['# GGUF Model VRAM, Quantization & License Audit', ''];
  lines.push(`Models audited: **${entries.length}**`, '');
  lines.push('| File | Arch | Quant | Params | Context | VRAM (4K) | VRAM (8K) | License | Chat Template | Findings |');
  lines.push('| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: |');
  for (const { fileName, parsed } of entries) {
    lines.push(`| ${fileName} | ${parsed.architecture} | ${parsed.fileType} | ${formatParams(parsed.stats.totalParams)} | ${parsed.contextLength || '-'} | ${formatBytes(parsed.vram.ctx4k.totalBytes)} | ${formatBytes(parsed.vram.ctx8k.totalBytes)} | ${parsed.license || '(missing)'} | ${parsed.hasChatTemplate ? 'yes' : 'no'} | ${parsed.findings.length} |`);
  }
  lines.push('');
  for (const { fileName, parsed } of entries) {
    lines.push(`## ${fileName} (${parsed.modelName})`, '');
    lines.push(`- **Format:** GGUF v${parsed.version} (${parsed.stats.tensorCount} tensors, ${parsed.stats.kvCount} KV entries)`);
    lines.push(`- **Architecture:** ${parsed.architecture}, ${parsed.blockCount || '?'} layers, embedding ${parsed.embeddingLength || '?'}, context ${parsed.contextLength || '?'}`);
    lines.push(`- **Estimated VRAM:** 4K = ${formatBytes(parsed.vram.ctx4k.totalBytes)}, 8K = ${formatBytes(parsed.vram.ctx8k.totalBytes)}, 32K = ${formatBytes(parsed.vram.ctx32k.totalBytes)}`);
    if (parsed.quants.length) {
      lines.push(`- **Quantization Mix:** ${parsed.quants.map((q) => `${q.type} (${q.tensorCount} tensors, ${q.sharePct}%)`).join(', ')}`);
    }
    if (parsed.findings.length) {
      lines.push('', '### Findings', '');
      for (const f of parsed.findings) {
        lines.push(`- **[${f.severity.toUpperCase()}] ${f.category}:** ${f.finding}`);
      }
    }
    lines.push('');
  }
  return `${lines.join('\n')}\n`;
}

function buildDiffMarkdown(leftName, left, rightName, right) {
  const lines = ['# GGUF Model Header Diff', ''];
  lines.push(`- **Left:** \`${leftName}\` (GGUF v${left.version}, ${left.architecture}, ${left.fileType})`);
  lines.push(`- **Right:** \`${rightName}\` (GGUF v${right.version}, ${right.architecture}, ${right.fileType})`, '');
  lines.push('## Summary Comparison', '');
  lines.push('| Metric | Left | Right |');
  lines.push('| --- | --- | --- |');
  lines.push(`| Architecture | ${left.architecture} | ${right.architecture} |`);
  lines.push(`| File Type | ${left.fileType} | ${right.fileType} |`);
  lines.push(`| Parameters | ${formatParams(left.stats.totalParams)} | ${formatParams(right.stats.totalParams)} |`);
  lines.push(`| Tensors | ${left.stats.tensorCount} | ${right.stats.tensorCount} |`);
  lines.push(`| Context Length | ${left.contextLength || '-'} | ${right.contextLength || '-'} |`);
  lines.push(`| VRAM (8K) | ${formatBytes(left.vram.ctx8k.totalBytes)} | ${formatBytes(right.vram.ctx8k.totalBytes)} |`);
  lines.push(`| License | ${left.license || '(none)'} | ${right.license || '(none)'} |`);
  lines.push('');

  const allKeys = Array.from(new Set([
    ...left.metadata.map((m) => m.key),
    ...right.metadata.map((m) => m.key),
  ])).sort();
  const changedMeta = [];
  for (const k of allKeys) {
    const l = left.metadata.find((m) => m.key === k);
    const r = right.metadata.find((m) => m.key === k);
    const lv = l ? l.display : '(missing)';
    const rv = r ? r.display : '(missing)';
    if (lv !== rv) changedMeta.push({ key: k, lv, rv });
  }
  lines.push(`## Metadata Differences (${changedMeta.length})`, '');
  if (changedMeta.length) {
    lines.push('| Key | Left | Right |');
    lines.push('| --- | --- | --- |');
    for (const c of changedMeta.slice(0, 100)) {
      lines.push(`| \`${c.key}\` | ${c.lv.replace(/\|/g, '\\|')} | ${c.rv.replace(/\|/g, '\\|')} |`);
    }
  } else {
    lines.push('No metadata differences.');
  }
  lines.push('');

  const leftT = new Map(left.tensors.map((t) => [t.name, t]));
  const rightT = new Map(right.tensors.map((t) => [t.name, t]));
  const tensorDiffs = [];
  for (const name of new Set([...leftT.keys(), ...rightT.keys()])) {
    const lt = leftT.get(name);
    const rt = rightT.get(name);
    if (!lt) tensorDiffs.push({ name, change: 'ADDED', detail: `${rt.quant} [${rt.shape}]` });
    else if (!rt) tensorDiffs.push({ name, change: 'REMOVED', detail: `${lt.quant} [${lt.shape}]` });
    else if (lt.quant !== rt.quant || lt.shape !== rt.shape) {
      tensorDiffs.push({ name, change: 'CHANGED', detail: `${lt.quant} [${lt.shape}] -> ${rt.quant} [${rt.shape}]` });
    }
  }
  lines.push(`## Tensor Differences (${tensorDiffs.length})`, '');
  if (tensorDiffs.length) {
    lines.push('| Change | Tensor | Detail |');
    lines.push('| --- | --- | --- |');
    for (const d of tensorDiffs.slice(0, 120)) {
      lines.push(`| ${d.change} | \`${d.name}\` | ${d.detail} |`);
    }
  } else {
    lines.push('All parsed tensors match in name, shape and quantization.');
  }
  lines.push('');
  return `${lines.join('\n')}\n`;
}

function csvCell(v) {
  const s = String(v == null ? '' : v);
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function buildTensorCsv(parsed) {
  const header = ['index', 'name', 'quant', 'shape', 'elements', 'est_bytes', 'offset'].join(',');
  const rows = parsed.tensors.map((t) => [
    t.index, t.name, t.quant, t.shape, t.elements, t.estBytes, t.offset,
  ].map(csvCell).join(','));
  return `${[header, ...rows].join('\n')}\n`;
}

function buildModelCardMarkdown(parsed, fileName) {
  const lines = [`# Model Card: ${parsed.modelName}`, ''];
  lines.push(`- **File:** \`${fileName}\` (${formatBytes(parsed.totalFileSize)})`);
  lines.push(`- **Format:** GGUF v${parsed.version}`);
  lines.push(`- **Architecture:** ${parsed.architecture}`);
  lines.push(`- **Quantization:** ${parsed.fileType}`);
  lines.push(`- **Parameters:** ${formatParams(parsed.stats.totalParams)}`);
  lines.push(`- **Context Length:** ${parsed.contextLength || 'unspecified'}`);
  lines.push(`- **Embedding Size:** ${parsed.embeddingLength || 'unspecified'}`);
  lines.push(`- **Blocks / Heads:** ${parsed.blockCount || '?'} blocks, ${parsed.headCount || '?'} attn heads (${parsed.headCountKv || '?'} KV)`);
  lines.push(`- **License:** ${parsed.license || 'unspecified'}`);
  lines.push(`- **Tokenizer:** ${parsed.tokenizerModel || 'unspecified'}`);
  lines.push(`- **VRAM Estimate:** 4K ${formatBytes(parsed.vram.ctx4k.totalBytes)} · 8K ${formatBytes(parsed.vram.ctx8k.totalBytes)} · 32K ${formatBytes(parsed.vram.ctx32k.totalBytes)}`, '');
  lines.push('## Quantization Breakdown', '');
  lines.push('| Quant Type | Tensors | Parameters | Est. Size | Share |');
  lines.push('| --- | ---: | ---: | ---: | ---: |');
  for (const q of parsed.quants) {
    lines.push(`| \`${q.type}\` | ${q.tensorCount} | ${formatParams(q.elements)} | ${formatBytes(q.estBytes)} | ${q.sharePct}% |`);
  }
  lines.push('');
  return `${lines.join('\n')}\n`;
}

module.exports = {
  GGUF_MAGIC,
  VALUE_TYPES,
  GGML_TYPES,
  FILE_TYPES,
  ggmlTypeInfo,
  estimateTensorBytes,
  formatBytes,
  formatParams,
  parseGgufHeader,
  buildAuditMarkdown,
  buildDiffMarkdown,
  buildTensorCsv,
  buildModelCardMarkdown,
};
