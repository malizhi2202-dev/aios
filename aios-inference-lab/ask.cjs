// Qwen3 chat template and byte-level BPE for the two local Q4_K_M files.
// For other tokenizers, send model-specific IDs to aios-lab generate directly.
const fs = require('node:fs');
const path = require('node:path');
const {spawnSync} = require('node:child_process');
const root = path.resolve(__dirname, '..');
const exe = path.join(root,'output/aios-lab/release/aios-lab.exe');
const files = new Map([
  ['4B', 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'],
  ['0.6B', 'Qwen3-0.6B-Q4_K_M.gguf'],
]);

function tokenizer(file) {
  // Both supported GGUF files store the full tokenizer in the first 8 MiB.
  const header = Buffer.alloc(8 << 20);
  const fd = fs.openSync(file, 'r');
  try { fs.readSync(fd, header); } finally { fs.closeSync(fd); }
  function strings(key, count) {
    const pos = header.indexOf(key);
    let i = pos + key.length;
    if (pos < 8 || header.readBigUInt64LE(pos-8) !== BigInt(key.length) ||
        header.readUInt32LE(i) !== 9 || header.readUInt32LE(i+4) !== 8 ||
        header.readBigUInt64LE(i+8) !== BigInt(count)) throw Error('Unsupported Qwen3 vocabulary');
    i += 16;
    return Array.from({length:count}, () => {
      const n = Number(header.readBigUInt64LE(i));
      i += 8;
      if (n > header.length-i) throw Error('Incomplete tokenizer metadata');
      const s = header.toString('utf8', i, i+n);
      i += n;
      return s;
    });
  }
  const tokens = strings('tokenizer.ggml.tokens', 151936);
  const ranks = new Map(strings('tokenizer.ggml.merges', 151387).map((pair,i) => [pair,i]));
  const ids = new Map(tokens.map((s,i) => [s,i]));
  const alphabet = Array.from({length:256}, (_,b) => b).filter(b =>
    (b>=33 && b<=126) || (b>=161 && b<=172) || b>=174);
  for (let b=0; b<256; b++) if (!alphabet.includes(b)) alphabet.push(b);
  const symbols = [], bytes = new Map();
  alphabet.forEach((b,i) => { symbols[b] = tokens[i]; bytes.set(tokens[i],b); });
  const stops = [ids.get('<|im_end|>'),ids.get('<|endoftext|>')];
  const start = ids.get('<|im_start|>');
  if (start !== 151644 || stops[0] !== 151645 || stops[1] !== 151643)
    throw Error('Unexpected Qwen3 special tokens');
  function encode(text) {
    const result = [];
    const pieces = /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
    for (const [piece] of text.matchAll(pieces)) {
      const parts = Array.from(Buffer.from(piece), b => symbols[b]);
      for (;;) {
        let best = Infinity, at = -1;
        for (let i=1; i<parts.length; i++) {
          const rank = ranks.get(parts[i-1]+' '+parts[i]);
          if (rank < best) { best = rank; at = i-1; }
        }
        if (at < 0) break;
        parts.splice(at, 2, parts[at]+parts[at+1]);
      }
      for (const s of parts) {
        if (!ids.has(s)) throw Error('Unknown BPE token');
        result.push(ids.get(s));
      }
    }
    return result;
  }
  function prompt(text) {
    return [start,...encode('user\n'),...encode(text),stops[0],...encode('\n'),start,...encode('assistant\n')];
  }
  function decode(sequence) {
    const output = [];
    for (const id of sequence) {
      if (stops.includes(id)) break;
      for (const ch of tokens[id]) {
        if (!bytes.has(ch)) throw Error('Invalid byte token');
        output.push(bytes.get(ch));
      }
    }
    return Buffer.from(output).toString('utf8');
  }
  return {prompt, decode, stops};
}

// The 35B joint-wave driver takes a TSV. Restrict this adapter to one row
// and always select the lab executable, including on a clean installation.
function ask35(text, limit) {
  if (/[\r\n\t]/.test(text)) throw Error('35B expects one line of text without tabs');
  const tmp = fs.mkdtempSync(path.join(require('node:os').tmpdir(),'aios-lab-'));
  const input = path.join(tmp, 'request.tsv');
  const env = Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('AIOS_')));
  try {
    fs.writeFileSync(input, '#v3\n0\t0\t1\t'+limit+'\tchat\tuser\t'+text+'\n',{flag:'wx'});
    const r = spawnSync(process.execPath,['tools/qwen4-cpu.cjs','--set='+input,limit,'96'],{
      cwd:root,encoding:'utf8',windowsHide:true,env:{
        ...env, AIOS_QWEN4_EXE:exe, AIOS_CPU_WEIGHTS:'q8',AIOS_Q4_THREADS:'10',
        AIOS_CPU_WAVE:'1',AIOS_CPU_JOINT:'1',AIOS_CPU_HEADER:'1',
        AIOS_Q4_MTP:'output/qwen4-mtp-q8-v1',AIOS_QWEN4_PREFILL:'chunked',
        AIOS_Q4_PRELOAD:'off',AIOS_CPU_RESIDUAL_DIR:'off',AIOS_CPU_Q8_MMAP:'0',
        AIOS_Q4_GPU_HEAD:'0',AIOS_Q4_DX12:'off',AIOS_LAB_Q8_DX12:'head',
        AIOS_LAB_HOT_PROFILE:'docs/benchmark/inference-sets/records/0066-q8-hot/routes.tsv',
        AIOS_LAB_HOT_K:'42', AIOS_LAB_KV:process.env.AIOS_LAB_KV ?? 'fp32',
      }
    });
    if (r.error) throw r.error;
    if (r.status !== 0) throw Error(r.stderr);
    const row = r.stdout.split(/\r?\n/).find(s => s.startsWith('{"text":'));
    if (!row) throw Error('35B produced no reply');
    return JSON.parse(row).text.replace(/<\|(?:im_end|endoftext)\|>$/, '');
  } finally {
    if (fs.existsSync(input)) fs.unlinkSync(input);
    fs.rmdirSync(tmp);
  }
}

function ask(size, text, limit='128', backend) {
  if ((!files.has(size) && size!=='35B') || !text?.trim() || Buffer.byteLength(text)>8192 ||
      !/^\d+$/.test(limit) || +limit<1 || +limit>2048 ||
      (backend!==undefined && (size==='35B' || !['cpu','dx12','verify'].includes(backend))))
    throw Error('Usage: node aios-inference-lab/ask.cjs 4B|0.6B|35B "question" [1..2048] [cpu|dx12|verify (Qwen3 only)]');
  if (size==='35B') return ask35(text, limit);
  const file = path.join(root, 'models', files.get(size));
  const t = tokenizer(file);
  const result = spawnSync(exe,
    ['generate',file,limit,'8',t.stops.join(',')],
    {input:t.prompt(text).join(' ')+'\n',encoding:'utf8',windowsHide:true,
      env:{...process.env,AIOS_CPU_TILE_MODE:'matrix',
        AIOS_LAB_GGUF_DX12:backend===undefined ? (process.env.AIOS_LAB_GGUF_DX12 ?? 'off')
          : ({cpu:'off',dx12:'head',verify:'verify'})[backend]}});
  if (result.error) throw result.error;
  if (result.status !== 0) throw Error(result.stderr);
  if (result.stderr.includes('dx6_calls=')) process.stderr.write(result.stderr);
  return t.decode(JSON.parse(result.stdout).ids);
}
if (require.main === module) console.log(ask(...process.argv.slice(2)));
module.exports = {tokenizer, files};
