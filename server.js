// FITCORE AI server: accounts, per-user data, backups, data download and AI features.
// Zero npm dependencies. Requires Node.js 18+. Run with: npm start
const http = require('http');
const fs = require('fs');
const path = require('path');
const crypto = require('crypto');

const ROOT = __dirname;
(function loadEnv() {
  const f = path.join(ROOT, '.env');
  if (!fs.existsSync(f)) return;
  for (const line of fs.readFileSync(f, 'utf8').split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Z0-9_]+)\s*=\s*(.*?)\s*$/i);
    if (m && !line.trim().startsWith('#') && process.env[m[1]] === undefined) process.env[m[1]] = m[2].replace(/^["']|["']$/g, '');
  }
})();

const PORT = Number(process.env.PORT) || 3000;
const KEY = process.env.ANTHROPIC_API_KEY || '';
const MODEL = process.env.ANTHROPIC_MODEL || 'claude-haiku-5-5';
const PUBLIC = path.join(ROOT, 'public');
const STORE = path.join(ROOT, 'data', 'store');
const USERS_FILE = path.join(STORE, 'users.json');
const MAX_BODY = 20 * 1024 * 1024;
fs.mkdirSync(STORE, { recursive: true });

const FOODS = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'processed', 'foods.json'), 'utf8'));
const MIME = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml', '.ico': 'image/x-icon' };
const sessions = new Map(); // token -> email (in memory: users log in again after a server restart)

const readJSON = (f, d) => { try { return fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, 'utf8')) : d; } catch (e) { return d; } };
const writeJSON = (f, o) => { const tmp = f + '.tmp'; fs.writeFileSync(tmp, JSON.stringify(o)); fs.renameSync(tmp, f); };
const hid = e => crypto.createHash('sha256').update(e).digest('hex').slice(0, 32);
const dataFile = e => path.join(STORE, 'user_' + hid(e) + '.json');
const bkDir = e => path.join(STORE, 'backups_' + hid(e));
const derive = (pw, salt) => new Promise((ok, bad) => crypto.pbkdf2(pw, salt, 100000, 32, 'sha256', (err, k) => err ? bad(err) : ok(k.toString('hex'))));
const fail = (res, code, error) => send(res, code, { error });
const httpError = (status, message) => Object.assign(new Error(message), { status });

function send(res, code, obj, headers = {}) {
  res.writeHead(code, Object.assign({ 'Content-Type': 'application/json; charset=utf-8' }, headers));
  res.end(JSON.stringify(obj));
}
function readBody(req, limit) {
  return new Promise((ok, bad) => {
    let n = 0; const chunks = [];
    req.on('data', c => { n += c.length; if (n > limit) { bad(httpError(413, 'Request too large')); req.destroy(); } else chunks.push(c); });
    req.on('end', () => ok(Buffer.concat(chunks).toString('utf8')));
    req.on('error', bad);
  });
}
async function jsonBody(req, limit = 1e6) {
  const t = await readBody(req, limit);
  try { return JSON.parse(t || '{}'); } catch (e) { throw httpError(400, 'Invalid JSON'); }
}
function currentUser(req) {
  const h = req.headers.authorization || '';
  const t = h.startsWith('Bearer ') ? h.slice(7) : '';
  const email = sessions.get(t);
  return email ? { email, token: t } : null;
}
function issue(res, email, name) {
  const token = crypto.randomBytes(32).toString('hex');
  sessions.set(token, email);
  send(res, 200, { token, email, name });
}
function parseJSONLoose(text) {
  const s = String(text).replace(/```json|```/g, '');
  const a = s.indexOf('{'), b = s.lastIndexOf('}');
  if (a < 0 || b < a) throw httpError(502, 'The AI returned an unreadable answer. Try a clearer photo.');
  try { return JSON.parse(s.slice(a, b + 1)); } catch (e) { throw httpError(502, 'The AI returned an unreadable answer. Try a clearer photo.'); }
}


const OPENAI_KEY = process.env.OPENAI_API_KEY || '';
const ANTH_KEY = process.env.ANTHROPIC_API_KEY || '';
const CFG = {
  anthropic: { model: process.env.ANTHROPIC_MODEL || 'claude-haiku-5-5' },
  openai: { model: process.env.OPENAI_MODEL || 'gpt-4o-mini' },
  ollama: { url: (process.env.OLLAMA_URL || 'http://localhost:11434').replace(/\/$/, ''), model: process.env.OLLAMA_MODEL || 'llama3.2', vision: process.env.OLLAMA_VISION_MODEL || 'llama3.2-vision' }
};
// Choose the provider: AI_PROVIDER=anthropic | openai | ollama. If not set, use a key that is present.
function providerName() {
  const want = (process.env.AI_PROVIDER || '').toLowerCase();
  if (want === 'anthropic') return ANTH_KEY ? 'anthropic' : null;
  if (want === 'openai') return OPENAI_KEY ? 'openai' : null;
  if (want === 'ollama') return 'ollama';
  if (ANTH_KEY) return 'anthropic';
  if (OPENAI_KEY) return 'openai';
  return null;
}
const keyHint = k => (k && k.length > 12) ? k.slice(0, 7) + '…' + k.slice(-4) : (k ? 'too short' : 'not found');

function parseImg(dataUrl) {
  const m = String(dataUrl || '').match(/^data:(image\/(?:jpeg|png|webp|gif));base64,([A-Za-z0-9+/=]+)$/);
  if (!m) throw httpError(400, 'Upload a JPEG, PNG, WEBP or GIF image.');
  if (m[2].length > 8 * 1024 * 1024) throw httpError(400, 'Image is too large. Use a photo under about 6 MB.');
  return { mime: m[1], b64: m[2], url: dataUrl };
}
// Normalises chat messages. Only the newest user message keeps its photo, to save tokens.
function normMessages(list) {
  return list.map((m, idx) => {
    const last = idx === list.length - 1;
    let parts;
    if (typeof m.content === 'string') parts = [{ type: 'text', text: m.content.slice(0, 4000) }];
    else parts = (Array.isArray(m.content) ? m.content : []).slice(0, 4).map(p => p.type === 'image' ? { type: 'image', img: parseImg(p.data) } : { type: 'text', text: String(p.text || '').slice(0, 4000) });
    if (!last) parts = parts.map(p => p.type === 'image' ? { type: 'text', text: '[photo shared earlier]' } : p);
    return { role: m.role, parts };
  });
}
async function post(url, headers, body, label) {
  let r;
  try {
    r = await fetch(url, { method: 'POST', headers, body: JSON.stringify(body), signal: AbortSignal.timeout(120000) });
  } catch (e) {
    throw httpError(502, 'Could not reach ' + label + '. Check your internet connection' + (label === 'Ollama' ? ', and make sure Ollama is running (ollama serve).' : ' and API key.'));
  }
  const j = await r.json().catch(() => ({}));
  if (!r.ok) {
    const msg = (j.error && (j.error.message || j.error)) || ('request failed (' + r.status + ')');
    throw httpError(r.status === 401 || r.status === 403 ? 401 : 502, label + ' rejected the request: ' + msg);
  }
  return j;
}
async function llm({ system, messages, max_tokens, vision }) {
  const prov = providerName();
  if (!prov) throw httpError(503, 'AI is not set up. Add ANTHROPIC_API_KEY or OPENAI_API_KEY (or AI_PROVIDER=ollama) to the .env file and restart the server.');
  if (prov === 'anthropic') {
    const msgs = messages.map(m => ({ role: m.role, content: m.parts.map(p => p.type === 'image' ? { type: 'image', source: { type: 'base64', media_type: p.img.mime, data: p.img.b64 } } : { type: 'text', text: p.text }) }));
    const j = await post('https://api.anthropic.com/v1/messages', { 'content-type': 'application/json', 'x-api-key': ANTH_KEY, 'anthropic-version': '2023-06-01' }, { model: CFG.anthropic.model, max_tokens, system, messages: msgs }, 'Anthropic');
    return (j.content || []).filter(b => b.type === 'text').map(b => b.text).join('\n').trim();
  }
  if (prov === 'openai') {
    const msgs = [{ role: 'system', content: system }].concat(messages.map(m => ({
      role: m.role,
      content: (m.parts.length === 1 && m.parts[0].type === 'text') ? m.parts[0].text : m.parts.map(p => p.type === 'image' ? { type: 'image_url', image_url: { url: p.img.url } } : { type: 'text', text: p.text })
    })));
    const j = await post('https://api.openai.com/v1/chat/completions', { 'content-type': 'application/json', authorization: 'Bearer ' + OPENAI_KEY }, { model: CFG.openai.model, max_tokens, messages: msgs }, 'OpenAI');
    return ((j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '').trim();
  }
  // Ollama: free, runs on this computer, no key and no usage limit.
  const model = vision ? CFG.ollama.vision : CFG.ollama.model;
  const msgs = [{ role: 'system', content: system }].concat(messages.map(m => {
    const imgs = m.parts.filter(p => p.type === 'image').map(p => p.img.b64);
    const o = { role: m.role, content: m.parts.filter(p => p.type === 'text').map(p => p.text).join('\n') };
    if (imgs.length) o.images = imgs;
    return o;
  }));
  const j = await post(CFG.ollama.url + '/api/chat', { 'content-type': 'application/json' }, { model, messages: msgs, stream: false, options: { num_predict: max_tokens } }, 'Ollama');
  return ((j.message && j.message.content) || '').trim();
}
async function aiStatus(live) {
  const prov = providerName();
  const out = { provider: prov || 'none', configured: !!prov, keyFound: false, keyHint: '', model: '', visionModel: '', live: null };
  if (prov === 'anthropic') { out.keyFound = true; out.keyHint = keyHint(ANTH_KEY); out.model = CFG.anthropic.model; }
  if (prov === 'openai') { out.keyFound = true; out.keyHint = keyHint(OPENAI_KEY); out.model = CFG.openai.model; }
  if (prov === 'ollama') { out.keyFound = true; out.keyHint = 'no key needed (runs on this computer)'; out.model = CFG.ollama.model; out.visionModel = CFG.ollama.vision; }
  if (!prov) out.keyHint = 'no key found. Add ANTHROPIC_API_KEY or OPENAI_API_KEY, or set AI_PROVIDER=ollama, in .env';
  if (live && prov) {
    try {
      if (prov === 'ollama') {
        const r = await fetch(CFG.ollama.url + '/api/tags', { signal: AbortSignal.timeout(5000) });
        const j = await r.json();
        const names = (j.models || []).map(x => x.name);
        const ok = names.some(n => n.split(':')[0] === CFG.ollama.model.split(':')[0]);
        out.live = { ok, message: ok ? 'Ollama is running and the model is installed.' : 'Ollama is running, but the model "' + CFG.ollama.model + '" is not installed. Run: ollama pull ' + CFG.ollama.model };
      } else {
        await llm({ system: 'Reply with the single word OK.', messages: [{ role: 'user', parts: [{ type: 'text', text: 'ping' }] }], max_tokens: 5 });
        out.live = { ok: true, message: 'Key accepted. The connection works.' };
      }
    } catch (e) {
      out.live = { ok: false, message: prov === 'ollama' ? 'Could not reach Ollama at ' + CFG.ollama.url + '. Install Ollama from ollama.com, run it, then: ollama pull ' + CFG.ollama.model : e.message };
    }
  }
  return out;
}

// Summary of a user's stored data for the AI (computed on the server, from stored records only).
function summarise(d) {
  const iso = x => x.toISOString().slice(0, 10), today = iso(new Date());
  const ALL = [...FOODS, ...(d.custom || [])];
  const kcalOn = dt => {
    let k = 0, p = 0;
    Object.values((d.meals || {})[dt] || {}).forEach(list => list.forEach(it => { const f = ALL[it.i]; if (f) { k += f.v[0] * it.g / 100; p += f.v[2] * it.g / 100; } }));
    return { kcal: Math.round(k), proteinG: Math.round(p) };
  };
  const sumCounts = k => Object.values(d.counts || {}).reduce((s, x) => s + (x[k] || 0), 0);
  const acts = Object.values(d.act || {});
  const sum = f => acts.reduce((s, a) => s + (f(a) || 0), 0);
  const prs = {};
  Object.values(d.work || {}).flat().forEach(s => s.ex.forEach(e => e.sets.forEach(x => { if (x.w > (prs[e.n] || 0)) prs[e.n] = x.w; })));
  const last = (d.body || []).slice().sort((a, b) => a.d < b.d ? -1 : 1).pop() || null;
  return {
    profile: d.profile ? { name: d.profile.name, age: d.profile.age, heightCm: d.profile.h, weightKg: d.profile.w, targetWeightKg: d.profile.tw, targetMonths: d.profile.months, goal: d.profile.goal, bodyType: d.profile.bt, experience: d.profile.exp, trainingDaysPerWeek: d.profile.days, diet: d.profile.diet, limitations: d.profile.lim } : null,
    today: { date: today, nutrition: kcalOn(today), pushups: (d.counts || {})[today]?.pushup || 0, pullups: (d.counts || {})[today]?.pullup || 0 },
    lifetime: { pushups: sumCounts('pushup'), pullups: sumCounts('pullup'), squats: sumCounts('squat'), boxJumps: sumCounts('box'), runKm: +sum(a => a.runKm).toFixed(1), walkKm: +sum(a => a.walkKm).toFixed(1), steps: sum(a => a.steps), meditationMin: (d.med || []).reduce((s, m) => s + m.min, 0) },
    personalRecordsKg: prs,
    bodyLatest: last,
    bodyTarget: d.bodyTarget || 'athletic',
    standardsLogs: Object.fromEntries(Object.entries(d.std || {}).map(([k, v]) => [k, (v || []).slice(-1)[0]?.sets || []])),
    dietSelections: d.dietSel || [],
    reminders: (d.reminders || []).map(r => ({ time: r.time, label: r.label, on: r.on }))
  };
}

const XH = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>';
const addDaysISO = (s, n) => { const d = new Date(s + 'T00:00:00Z'); d.setUTCDate(d.getUTCDate() + n); return d.toISOString().slice(0, 10); };
const todayISO = () => new Date().toISOString().slice(0, 10);
const RETAIN_DAYS = 30;
// Food logs and Excel data older than 30 days are deleted automatically.
function prune(d) {
  const cut = addDaysISO(todayISO(), -RETAIN_DAYS);
  Object.keys(d.meals || {}).forEach(k => { if (k < cut) delete d.meals[k]; });
  return d;
}
function sweepAll() {
  const users = readJSON(USERS_FILE, {});
  Object.keys(users).forEach(email => {
    const f = dataFile(email);
    if (!fs.existsSync(f)) return;
    const d = readJSON(f, {});
    const before = JSON.stringify(d.meals || {});
    prune(d);
    if (JSON.stringify(d.meals || {}) !== before) writeJSON(f, d);
  });
}
const CRC_T = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(buf) { let c = 0xFFFFFFFF; for (const b of buf) c = CRC_T[(c ^ b) & 255] ^ (c >>> 8); return (c ^ 0xFFFFFFFF) >>> 0; }
function makeZip(files) {
  const parts = [], central = []; let off = 0;
  for (const f of files) {
    const name = Buffer.from(f.name, 'utf8'), data = Buffer.from(f.data, 'utf8'), crc = crc32(data);
    const lh = Buffer.alloc(30);
    lh.writeUInt32LE(0x04034b50, 0); lh.writeUInt16LE(20, 4); lh.writeUInt16LE(0, 6); lh.writeUInt16LE(0, 8); lh.writeUInt16LE(0, 10); lh.writeUInt16LE(0x21, 12);
    lh.writeUInt32LE(crc, 14); lh.writeUInt32LE(data.length, 18); lh.writeUInt32LE(data.length, 22); lh.writeUInt16LE(name.length, 26); lh.writeUInt16LE(0, 28);
    parts.push(lh, name, data);
    const ch = Buffer.alloc(46);
    ch.writeUInt32LE(0x02014b50, 0); ch.writeUInt16LE(20, 4); ch.writeUInt16LE(20, 6); ch.writeUInt16LE(0, 8); ch.writeUInt16LE(0, 10); ch.writeUInt16LE(0, 12); ch.writeUInt16LE(0x21, 14);
    ch.writeUInt32LE(crc, 16); ch.writeUInt32LE(data.length, 20); ch.writeUInt32LE(data.length, 24); ch.writeUInt16LE(name.length, 28); ch.writeUInt32LE(0, 38); ch.writeUInt32LE(off, 42);
    central.push(ch, name);
    off += lh.length + name.length + data.length;
  }
  const cd = Buffer.concat(central), end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(files.length, 8); end.writeUInt16LE(files.length, 10); end.writeUInt32LE(cd.length, 12); end.writeUInt32LE(off, 16);
  return Buffer.concat([...parts, cd, end]);
}
const xesc = s => String(s == null ? '' : s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const colName = i => { let s = '', n = i + 1; while (n > 0) { const m = (n - 1) % 26; s = String.fromCharCode(65 + m) + s; n = Math.floor((n - 1) / 26); } return s; };
function sheetXML(rows) {
  return XH + '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>' + rows.map((r, ri) => '<row r="' + (ri + 1) + '">' + r.map((c, ci) => {
    const ref = colName(ci) + (ri + 1);
    return typeof c === 'number' && isFinite(c) ? '<c r="' + ref + '"><v>' + c + '</v></c>' : '<c r="' + ref + '" t="inlineStr"><is><t xml:space="preserve">' + xesc(c) + '</t></is></c>';
  }).join('') + '</row>').join('') + '</sheetData></worksheet>';
}
function makeXlsx(sheets) {
  const R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships';
  const ct = XH + '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>' + sheets.map((s, i) => '<Override PartName="/xl/worksheets/sheet' + (i + 1) + '.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>').join('') + '</Types>';
  const rels = XH + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="' + R + '/officeDocument" Target="xl/workbook.xml"/></Relationships>';
  const wb = XH + '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="' + R + '"><sheets>' + sheets.map((s, i) => '<sheet name="' + xesc(s.name) + '" sheetId="' + (i + 1) + '" r:id="rId' + (i + 1) + '"/>').join('') + '</sheets></workbook>';
  const wbr = XH + '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + sheets.map((s, i) => '<Relationship Id="rId' + (i + 1) + '" Type="' + R + '/worksheet" Target="worksheets/sheet' + (i + 1) + '.xml"/>').join('') + '<Relationship Id="rId' + (sheets.length + 1) + '" Type="' + R + '/styles" Target="styles.xml"/></Relationships>';
  const styles = XH + '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts><fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs></styleSheet>';
  return makeZip([{ name: '[Content_Types].xml', data: ct }, { name: '_rels/.rels', data: rels }, { name: 'xl/workbook.xml', data: wb }, { name: 'xl/_rels/workbook.xml.rels', data: wbr }, { name: 'xl/styles.xml', data: styles }].concat(sheets.map((s, i) => ({ name: 'xl/worksheets/sheet' + (i + 1) + '.xml', data: sheetXML(s.rows) }))));
}
function excelRows(d, dates) {
  const ALL = [...FOODS, ...(d.custom || [])], order = ['breakfast', 'pre', 'post', 'lunch', 'dinner', 'snack'];
  const names = { breakfast: 'Breakfast', pre: 'Pre-workout', post: 'Post-workout', lunch: 'Lunch', dinner: 'Dinner', snack: 'Snacks' };
  const food = [['Date', 'Meal', 'Food', 'Source', 'Amount (g)', 'Calories (kcal)', 'Protein (g)', 'Carbs (g)', 'Fat (g)', 'Fibre (g)', 'Sodium (mg)']];
  const totals = [['Date', 'Calories (kcal)', 'Protein (g)', 'Carbs (g)', 'Fat (g)', 'Fibre (g)', 'Sodium (mg)', 'Steps', 'Running (km)', 'Walking (km)', 'Push-ups', 'Pull-ups', 'Meditation (min)']];
  dates.forEach(dt => {
    const T = [0, 0, 0, 0, 0, 0];
    const meals = (d.meals || {})[dt] || {};
    order.forEach(k => (meals[k] || []).forEach(it => {
      const f = ALL[it.i]; if (!f) return;
      const g = Number(it.g) || 0, v = f.v.map(x => (x || 0) * g / 100);
      T[0] += v[0]; T[1] += v[2]; T[2] += v[1]; T[3] += v[3]; T[4] += v[5]; T[5] += v[6];
      food.push([dt, names[k], f.n, f.k || 'Database', g, Math.round(v[0]), Math.round(v[2] * 10) / 10, Math.round(v[1] * 10) / 10, Math.round(v[3] * 10) / 10, Math.round(v[5] * 10) / 10, Math.round(v[6])]);
    }));
    const a = (d.act || {})[dt] || {}, c = (d.counts || {})[dt] || {};
    totals.push([dt, Math.round(T[0]), Math.round(T[1] * 10) / 10, Math.round(T[2] * 10) / 10, Math.round(T[3] * 10) / 10, Math.round(T[4] * 10) / 10, Math.round(T[5]), a.steps || 0, a.runKm || 0, a.walkKm || 0, c.pushup || 0, c.pullup || 0, ((d.med || []).filter(m => m.d === dt).reduce((s, m) => s + m.min, 0))]);
  });
  return { food, totals };
}

async function api(req, res, url) {
  const m = req.method, p = url.pathname;
  if (m === 'GET' && p === '/api/health') return send(res, 200, { ok: true, aiProvider: providerName() || 'none' });

  if (m === 'POST' && p === '/api/auth/register') {
    const b = await jsonBody(req);
    const name = String(b.name || '').trim().slice(0, 80), email = String(b.email || '').trim().toLowerCase(), pw = String(b.password || '');
    if (!name) return fail(res, 400, 'Enter your name.');
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) return fail(res, 400, 'Enter a valid email address.');
    if (pw.length < 8) return fail(res, 400, 'Password must be at least 8 characters.');
    const users = readJSON(USERS_FILE, {});
    if (users[email]) return fail(res, 409, 'An account with this email already exists. Please log in.');
    const salt = crypto.randomBytes(16).toString('hex');
    users[email] = { name, salt, hash: await derive(pw, salt), created: new Date().toISOString() };
    writeJSON(USERS_FILE, users);
    return issue(res, email, name);
  }
  if (m === 'POST' && p === '/api/auth/login') {
    const b = await jsonBody(req);
    const email = String(b.email || '').trim().toLowerCase(), pw = String(b.password || '');
    const u = readJSON(USERS_FILE, {})[email];
    if (!u) return fail(res, 401, 'No account found for this email. Please register.');
    const h = await derive(pw, u.salt);
    if (!crypto.timingSafeEqual(Buffer.from(h, 'hex'), Buffer.from(u.hash, 'hex'))) return fail(res, 401, 'Incorrect password.');
    return issue(res, email, u.name);
  }
  if (m === 'POST' && p === '/api/auth/logout') {
    const u = currentUser(req); if (u) sessions.delete(u.token);
    return send(res, 200, { ok: true });
  }

  // Everything below needs a logged-in user.
  const u = currentUser(req);
  if (!u) return send(res, 401, { error: 'Please log in again.' });

  if (m === 'GET' && p === '/api/me') return send(res, 200, { email: u.email, name: (readJSON(USERS_FILE, {})[u.email] || {}).name || '' });
  if (m === 'GET' && p === '/api/data') return send(res, 200, readJSON(dataFile(u.email), {}));
  if (m === 'PUT' && p === '/api/data') {
    const body = await jsonBody(req, MAX_BODY);
    if (!body || typeof body !== 'object' || Array.isArray(body)) return fail(res, 400, 'Invalid data.');
    prune(body);
    writeJSON(dataFile(u.email), body);
    return send(res, 200, { ok: true, savedAt: new Date().toISOString() });
  }
  if (m === 'GET' && p === '/api/export') {
    const data = readJSON(dataFile(u.email), {});
    return send(res, 200, data, { 'Content-Disposition': 'attachment; filename="fitcore-data-' + new Date().toISOString().slice(0, 10) + '.json"' });
  }
  if (m === 'GET' && p === '/api/backups') {
    const dir = bkDir(u.email);
    if (!fs.existsSync(dir)) return send(res, 200, []);
    const list = fs.readdirSync(dir).filter(f => /^\d+\.json$/.test(f)).map(f => {
      const id = f.replace('.json', '');
      return { id, createdAt: new Date(Number(id)).toISOString(), size: fs.statSync(path.join(dir, f)).size };
    }).sort((a, b) => b.id.localeCompare(a.id));
    return send(res, 200, list);
  }
  if (m === 'POST' && p === '/api/backups') {
    const dir = bkDir(u.email);
    fs.mkdirSync(dir, { recursive: true });
    const id = String(Date.now());
    fs.writeFileSync(path.join(dir, id + '.json'), JSON.stringify(readJSON(dataFile(u.email), {})));
    return send(res, 200, { id });
  }
  const rs = p.match(/^\/api\/backups\/(\d+)\/restore$/);
  if (m === 'POST' && rs) {
    const f = path.join(bkDir(u.email), rs[1] + '.json');
    if (!fs.existsSync(f)) return fail(res, 404, 'Backup not found.');
    // Safety copy of the current data before restoring.
    fs.mkdirSync(bkDir(u.email), { recursive: true });
    fs.writeFileSync(path.join(bkDir(u.email), String(Date.now()) + '.json'), JSON.stringify(readJSON(dataFile(u.email), {})));
    const data = readJSON(f, {});
    writeJSON(dataFile(u.email), data);
    return send(res, 200, data);
  }

  if (m === 'GET' && p === '/api/ai/status') {
    return send(res, 200, await aiStatus(url.searchParams.get('live') === '1'));
  }
  if (m === 'GET' && p === '/api/excel') {
    const d = readJSON(dataFile(u.email), {});
    const today = todayISO(), cut = addDaysISO(today, -RETAIN_DAYS);
    let dates = [];
    const single = url.searchParams.get('date');
    const from = url.searchParams.get('from') || single, to = url.searchParams.get('to') || single;
    if (!from || !to || !/^\d{4}-\d{2}-\d{2}$/.test(from) || !/^\d{4}-\d{2}-\d{2}$/.test(to)) return fail(res, 400, 'Choose a valid date.');
    for (let x = from; x <= to && dates.length < 31; x = addDaysISO(x, 1)) dates.push(x);
    dates = dates.filter(x => x >= cut && x <= today);
    if (!dates.length) return fail(res, 410, 'Those days are older than 30 days and were deleted automatically.');
    const { food, totals } = excelRows(d, dates);
    const buf = makeXlsx([{ name: 'Food log', rows: food }, { name: 'Daily totals', rows: totals }]);
    const name = dates.length === 1 ? 'fitcore-food-' + dates[0] + '.xlsx' : 'fitcore-food-' + dates[0] + '-to-' + dates[dates.length - 1] + '.xlsx';
    res.writeHead(200, { 'Content-Type': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', 'Content-Disposition': 'attachment; filename="' + name + '"', 'Content-Length': buf.length });
    return res.end(buf);
  }
  if (m === 'POST' && p === '/api/ai/chat') {
    const b = await jsonBody(req, 30e6);
    const list = (Array.isArray(b.messages) ? b.messages : []).filter(x => x && (x.role === 'user' || x.role === 'assistant') && (typeof x.content === 'string' || Array.isArray(x.content))).slice(-10);
    if (!list.length || list[list.length - 1].role !== 'user') return fail(res, 400, 'Send a question first.');
    const data = readJSON(dataFile(u.email), {});
    const system = 'You are FITCORE AI, a knowledgeable fitness, bodybuilding, nutrition (Indian foods included) and mindfulness coach inside the FITCORE app. Use the user data below when relevant and say when data is missing. If the user shares a photo, describe what you can see (posture, training form, a meal or a dish) and do NOT estimate body fat percentage from photos. Give concise, practical, step-by-step answers. Do not diagnose or give medical treatment; recommend a doctor for symptoms, injuries or medication questions.\n\nUser data (JSON):\n' + JSON.stringify(summarise(data)).slice(0, 15000);
    const answer = await llm({ system, messages: normMessages(list), max_tokens: 700 });
    return send(res, 200, { answer });
  }
  if (m === 'POST' && p === '/api/ai/vision') {
    const b = await jsonBody(req, 15e6);
    const img = parseImg(b.image);
    const w = Number(b.weight) || 0;
    const prompt = 'Identify the main dish in this photo. Reply with JSON only, no markdown: {"dish":"dish name","confidence":0.0-1.0,"ingredients":[{"name":"ingredient","grams":number}]}. List 2 to 8 likely ingredients. ' + (w ? 'The whole dish weighs about ' + w + ' g, so the grams should add up to about ' + w + ' g.' : 'Estimate grams for one typical serving.');
    const text = await llm({ system: 'You are a food recognition assistant. Output strict JSON only.', messages: [{ role: 'user', parts: [{ type: 'image', img }, { type: 'text', text: prompt }] }], max_tokens: 600, vision: true });
    const j = parseJSONLoose(text);
    const ingredients = (Array.isArray(j.ingredients) ? j.ingredients : []).slice(0, 12).map(x => ({ name: String(x.name || '').slice(0, 60), grams: Math.max(0, Math.min(2000, Math.round(Number(x.grams) || 0))) })).filter(x => x.name);
    return send(res, 200, { dish: String(j.dish || '').slice(0, 120), confidence: Math.max(0, Math.min(1, Number(j.confidence) || 0.5)), ingredients });
  }
  return send(res, 404, { error: 'Not found' });
}

const server = http.createServer(async (req, res) => {
  try {
    const url = new URL(req.url, 'http://localhost');
    if (url.pathname.startsWith('/api/')) return await api(req, res, url);
    if (req.method !== 'GET' && req.method !== 'HEAD') { res.writeHead(405); return res.end(); }
    const rel = url.pathname === '/' ? '/index.html' : decodeURIComponent(url.pathname);
    const file = path.resolve(PUBLIC, '.' + rel);
    if (!file.startsWith(PUBLIC + path.sep)) { res.writeHead(403); return res.end('Forbidden'); }
    if (!fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end('Not found'); }
    res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-cache' });
    fs.createReadStream(file).pipe(res);
  } catch (e) {
    const code = e.status || 500;
    if (code === 500) console.error('Server error:', e);
    if (!res.headersSent) send(res, code, { error: code === 500 ? 'Server error. Check the terminal for details.' : e.message });
  }
});

server.listen(PORT, () => {
  console.log('FITCORE AI is running at http://localhost:' + PORT);
  const prov = providerName();
  console.log(prov ? 'AI provider: ' + prov + ' (' + (prov === 'ollama' ? CFG.ollama.model : prov === 'openai' ? CFG.openai.model : CFG.anthropic.model) + ')' : 'AI provider: none. Add a key to .env for chat and photo analysis. Everything else works.');
});
sweepAll();
setInterval(sweepAll, 60 * 60 * 1000);
