'use strict';
// Generates a valid binary GGUF v3 sample file (samples/tiny-llama-q4km.gguf) with realistic metadata & tensor table.
const fs = require('fs');
const path = require('path');

function u32(v) { const b = Buffer.alloc(4); b.writeUInt32LE(v >>> 0, 0); return b; }
function u64(v) { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); return b; }
function f32(v) { const b = Buffer.alloc(4); b.writeFloatLE(v, 0); return b; }
function str(s) { const d = Buffer.from(String(s), 'utf8'); return Buffer.concat([u64(d.length), d]); }

function kvStr(k, v) { return Buffer.concat([str(k), u32(8), str(v)]); }
function kvU32(k, v) { return Buffer.concat([str(k), u32(4), u32(v)]); }
function kvF32(k, v) { return Buffer.concat([str(k), u32(6), f32(v)]); }
function kvStrArr(k, arr) {
  return Buffer.concat([str(k), u32(9), u32(8), u64(arr.length), ...arr.map(str)]);
}

function tensorInfo(name, dims, typeId, offset) {
  return Buffer.concat([
    str(name),
    u32(dims.length),
    ...dims.map(u64),
    u32(typeId),
    u64(offset),
  ]);
}

const kvs = [
  kvStr('general.architecture', 'llama'),
  kvStr('general.name', 'TinyLlama-1.1B-Chat-v1.0-Q4_K_M'),
  kvU32('general.file_type', 15),
  kvStr('general.license', 'apache-2.0'),
  kvU32('general.quantization_version', 2),
  kvU32('llama.context_length', 4096),
  kvU32('llama.embedding_length', 2048),
  kvU32('llama.block_count', 22),
  kvU32('llama.feed_forward_length', 5632),
  kvU32('llama.attention.head_count', 32),
  kvU32('llama.attention.head_count_kv', 4),
  kvF32('llama.rope.freq_base', 10000.0),
  kvStr('tokenizer.ggml.model', 'llama'),
  kvStrArr('tokenizer.ggml.tokens', ['<unk>', '<s>', '</s>', 'Hello', 'world']),
  kvStr('tokenizer.chat_template', '{% for message in messages %}<|{{ message.role }}|>\n{{ message.content }}</s>\n{% endfor %}'),
];

const tensors = [
  tensorInfo('token_embd.weight', [2048, 32000], 12, 0),
  tensorInfo('blk.0.attn_norm.weight', [2048], 0, 36864000),
  tensorInfo('blk.0.attn_q.weight', [2048, 2048], 12, 36872192),
  tensorInfo('blk.0.attn_k.weight', [2048, 256], 12, 39231488),
  tensorInfo('blk.0.attn_v.weight', [2048, 256], 14, 39526400),
  tensorInfo('blk.0.attn_output.weight', [2048, 2048], 12, 39956480),
  tensorInfo('blk.0.ffn_norm.weight', [2048], 0, 42315776),
  tensorInfo('blk.0.ffn_gate.weight', [2048, 5632], 12, 42323968),
  tensorInfo('blk.0.ffn_up.weight', [2048, 5632], 12, 48812032),
  tensorInfo('blk.0.ffn_down.weight', [5632, 2048], 14, 55300096),
  tensorInfo('output_norm.weight', [2048], 0, 64761856),
  tensorInfo('output.weight', [2048, 32000], 14, 64770048),
];

const header = Buffer.concat([
  Buffer.from('GGUF', 'ascii'),
  u32(3),
  u64(tensors.length),
  u64(kvs.length),
  ...kvs,
  ...tensors,
  Buffer.alloc(64), // small aligned payload padding
]);

const outPath = path.join(__dirname, '..', 'samples', 'tiny-llama-q4km.gguf');
fs.mkdirSync(path.dirname(outPath), { recursive: true });
fs.writeFileSync(outPath, header);
console.log(`Wrote ${outPath} (${header.length} bytes)`);
