// src/index-worker.ts
import { parentPort, workerData } from "node:worker_threads";

// src/embedder.ts
var DEFAULTS = {
  openai: { model: "text-embedding-3-small", dimensions: 512, baseUrl: "https://api.openai.com", sendDimensions: true },
  bedrock: {
    model: "amazon.titan-embed-text-v2:0",
    region: "us-east-1",
    profile: "default",
    dimensions: 512
  },
  ollama: { model: "nomic-embed-text", url: "http://localhost:11434" },
  mistral: { model: "mistral-embed", dimensions: 1024, baseUrl: "https://api.mistral.ai", sendDimensions: false },
  "openai-compatible": { model: "text-embedding-3-small", dimensions: 512, sendDimensions: false }
};
function createEmbedder(config) {
  const defaults = DEFAULTS[config.type] ?? {};
  const merged = { ...defaults, ...config };
  switch (merged.type) {
    case "openai":
      return new OpenAICompatibleEmbedder(
        merged.apiKey || process.env.OPENAI_API_KEY || "",
        merged.model,
        merged.dimensions,
        merged.baseUrl || "https://api.openai.com",
        merged.sendDimensions ?? true
      );
    case "mistral":
      return new OpenAICompatibleEmbedder(
        merged.apiKey || process.env.MISTRAL_API_KEY || "",
        merged.model,
        merged.dimensions,
        merged.baseUrl || "https://api.mistral.ai",
        merged.sendDimensions ?? false
      );
    case "openai-compatible": {
      if (!merged.baseUrl) throw new Error("openai-compatible requires baseUrl");
      return new OpenAICompatibleEmbedder(
        merged.apiKey || "",
        merged.model,
        merged.dimensions,
        merged.baseUrl,
        merged.sendDimensions ?? false
      );
    }
    case "bedrock":
      return new BedrockEmbedder(
        merged.profile,
        merged.region,
        merged.model,
        merged.dimensions
      );
    case "ollama":
      return new OllamaEmbedder(merged.url, merged.model);
    default:
      throw new Error(`Unknown embedder type: ${merged.type}`);
  }
}
function truncate(text, maxChars = 12e3) {
  return text.length > maxChars ? text.slice(0, maxChars) : text;
}
async function parallelMap(items, fn, concurrency, signal) {
  const results = new Array(items.length);
  let cursor = 0;
  const worker = async () => {
    while (cursor < items.length) {
      if (signal?.aborted) throw new Error("Aborted");
      const idx = cursor++;
      results[idx] = await fn(items[idx]);
    }
  };
  await Promise.all(
    Array.from({ length: Math.min(concurrency, items.length) }, () => worker())
  );
  return results;
}
var OpenAICompatibleEmbedder = class {
  constructor(apiKey, model, dimensions, baseUrl, sendDimensions) {
    this.apiKey = apiKey;
    this.model = model;
    this.dimensions = dimensions;
    this.sendDimensions = sendDimensions;
    this.endpoint = `${baseUrl.replace(/\/$/, "")}/v1/embeddings`;
  }
  apiKey;
  model;
  dimensions;
  sendDimensions;
  endpoint;
  async embed(text, signal) {
    const [result] = await this.embedBatch([text], signal);
    if (!result) throw new Error("Embedding failed");
    return result;
  }
  async embedBatch(texts, signal) {
    const BATCH = 100;
    const results = new Array(texts.length).fill(null);
    for (let i = 0; i < texts.length; i += BATCH) {
      if (signal?.aborted) throw new Error("Aborted");
      const batch = texts.slice(i, i + BATCH).map((t) => truncate(t));
      const body = {
        input: batch,
        model: this.model
      };
      if (this.dimensions && this.sendDimensions) {
        body.dimensions = this.dimensions;
      }
      const res = await fetch(this.endpoint, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${this.apiKey}`,
          "Content-Type": "application/json"
        },
        body: JSON.stringify(body),
        signal
      });
      if (!res.ok) {
        const errBody = await res.text();
        throw new Error(`Embeddings API ${res.status}: ${errBody.slice(0, 200)}`);
      }
      const json = await res.json();
      for (let k = 0; k < json.data.length; k++) {
        const item = json.data[k];
        results[i + (item.index ?? k)] = item.embedding;
      }
    }
    return results;
  }
};
var BedrockEmbedder = class {
  constructor(profile, region, model, dimensions) {
    this.model = model;
    this.dimensions = dimensions;
    this.clientPromise = (async () => {
      const { BedrockRuntimeClient } = await import("@aws-sdk/client-bedrock-runtime");
      const { fromIni } = await import("@aws-sdk/credential-providers");
      return new BedrockRuntimeClient({
        region,
        credentials: fromIni({ profile })
      });
    })();
  }
  model;
  dimensions;
  clientPromise;
  async embed(text, signal) {
    const [result] = await this.embedBatch([text], signal);
    if (!result) throw new Error("Embedding failed");
    return result;
  }
  async embedBatch(texts, signal) {
    const client = await this.clientPromise;
    return parallelMap(
      texts,
      async (text) => {
        const { InvokeModelCommand } = await import("@aws-sdk/client-bedrock-runtime");
        const body = JSON.stringify({
          inputText: truncate(text),
          dimensions: this.dimensions,
          normalize: true
        });
        const cmd = new InvokeModelCommand({
          modelId: this.model,
          contentType: "application/json",
          accept: "application/json",
          body: new TextEncoder().encode(body)
        });
        const res = await client.send(cmd);
        const parsed = JSON.parse(new TextDecoder().decode(res.body));
        if (!parsed.embedding) throw new Error("No embedding in response");
        return parsed.embedding;
      },
      10,
      signal
    );
  }
};
var OllamaEmbedder = class {
  constructor(url, model) {
    this.url = url;
    this.model = model;
    this.url = url.replace(/\/$/, "");
  }
  url;
  model;
  async embed(text, signal) {
    const res = await fetch(`${this.url}/api/embed`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: this.model, input: truncate(text) }),
      signal
    });
    if (!res.ok) {
      const body = await res.text();
      throw new Error(`Ollama ${res.status}: ${body.slice(0, 200)}`);
    }
    const json = await res.json();
    return json.embeddings[0];
  }
  async embedBatch(texts, signal) {
    return parallelMap(
      texts,
      async (text) => {
        try {
          return await this.embed(text, signal);
        } catch {
          return null;
        }
      },
      4,
      signal
    );
  }
};

// src/fts-index.ts
import { DatabaseSync as DatabaseSync3 } from "node:sqlite";
import { mkdirSync, statSync as statSync2 } from "node:fs";
import { join as join3 } from "node:path";

// src/parser.ts
import { readFileSync as readFileSync2, readdirSync as readdirSync2, existsSync as existsSync2, openSync, readSync, closeSync } from "node:fs";
import { join as join2, basename as basename2, dirname as dirname2 } from "node:path";

// src/sources/agy.ts
import {
  existsSync,
  readdirSync,
  readFileSync,
  statSync
} from "node:fs";
import { homedir } from "node:os";
import { basename, delimiter, dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";

// src/utils.ts
function createYielder(budgetMs = 8) {
  let last = performance.now();
  return {
    due: () => performance.now() - last >= budgetMs,
    async yield() {
      await new Promise((r) => setImmediate(r));
      last = performance.now();
    }
  };
}
function truncate2(s, max) {
  return s.length <= max ? s : s.slice(0, max) + "\u2026";
}
function slugToProject(slug) {
  if (!slug.startsWith("--") || !slug.endsWith("--")) return slug;
  return slug.slice(2, -2).replace(/-/g, "/");
}
function cwdToProjectSlug(cwd) {
  const trimmed = cwd.trim();
  if (!trimmed) return "unknown";
  const normalized = trimmed.length > 1 ? trimmed.replace(/[/\\]+$/, "") : trimmed;
  return `--${normalized.replace(/^[/\\]/, "").replace(/[/\\:]/g, "-")}--`;
}
function buildSummary(s) {
  const lines = [];
  const name = s.name || truncate2(s.firstUserMessage, 80);
  const date = s.startedAt.split("T")[0];
  const project = slugToProject(s.projectSlug);
  lines.push(`**${name}** (${date})`);
  lines.push(`Project: ${project} | CWD: ${s.cwd}`);
  lines.push(
    `Messages: ${s.userMessageCount} user, ${s.assistantMessageCount} assistant`
  );
  if (s.models?.length) {
    lines.push(`Models: ${s.models.join(", ")}`);
  }
  if (s.toolCalls?.length) {
    const top = s.toolCalls.slice(0, 5).map((t) => `${t.name}(${t.count})`).join(", ");
    lines.push(`Tools: ${top}`);
  }
  if (s.filesModified?.length) {
    lines.push(`Modified: ${s.filesModified.slice(0, 10).join(", ")}`);
  }
  if (s.compactionSummaries?.length) {
    lines.push(`
Compaction summaries:`);
    for (const cs of s.compactionSummaries) {
      lines.push(truncate2(cs, 500));
    }
  }
  if (s.archived) {
    lines.push(`(archived)`);
  }
  return lines.join("\n");
}

// src/sources/agy.ts
var MAX_ASSISTANT_TEXT = 5e4;
var AGY_ENTRY_TYPES = /* @__PURE__ */ new Set([
  "USER_INPUT",
  "PLANNER_RESPONSE",
  "CHECKPOINT",
  "GENERIC",
  "SYSTEM_MESSAGE"
]);
function currentHome() {
  return process.env.HOME || homedir();
}
function expandHome(p) {
  const home = currentHome();
  if (p === "~") return home;
  if (p.startsWith("~/")) return join(home, p.slice(2));
  return p;
}
function cleanLine(line) {
  return line.replace(/^\uFEFF/, "").trim();
}
function getDefaultAntigravityDirs() {
  const home = currentHome();
  return [
    join(home, ".gemini", "antigravity-cli", "brain"),
    join(home, ".gemini", "antigravity", "brain")
  ];
}
function resolveAntigravityDirs(options) {
  if (options?.antigravityEnabled === false) return [];
  let rawDirs;
  if (options?.antigravityDirs !== void 0) {
    rawDirs = options.antigravityDirs;
  } else if (process.env.ANTIGRAVITY_BRAIN_DIRS) {
    const envDirs = process.env.ANTIGRAVITY_BRAIN_DIRS.split(delimiter).map((s) => s.trim()).filter(Boolean);
    if (envDirs.length > 0) rawDirs = envDirs;
  }
  if (rawDirs === void 0) {
    if (options?.sessionDir !== void 0 || Boolean(process.env.PI_SESSION_DIR)) {
      return [];
    }
    rawDirs = getDefaultAntigravityDirs();
  }
  const seen = /* @__PURE__ */ new Set();
  const resolved = [];
  for (const dir of rawDirs) {
    const trimmed = dir.trim();
    if (!trimmed) continue;
    const abs = resolve(expandHome(trimmed));
    if (seen.has(abs)) continue;
    seen.add(abs);
    resolved.push(abs);
  }
  return resolved;
}
function isAgyTranscriptPath(file) {
  const logsDir = dirname(file);
  const sysGenDir = dirname(logsDir);
  return basename(file) === "transcript.jsonl" && basename(logsDir) === "logs" && basename(sysGenDir) === ".system_generated";
}
function agySessionIdFromPath(file) {
  if (!isAgyTranscriptPath(file)) return null;
  const id = basename(dirname(dirname(dirname(file))));
  if (!id || id === "." || id === "/") return null;
  return id;
}
function isAgyTranscriptContent(entries) {
  for (const entry of entries) {
    if (!entry || typeof entry !== "object") continue;
    const rec = entry;
    if (typeof rec.type === "string" && AGY_ENTRY_TYPES.has(rec.type)) return true;
    if (typeof rec.step_index === "number" && typeof rec.created_at === "string") return true;
  }
  return false;
}
var META_SELECT_COLS = "conversation_id, title, workspace_uris, agent_name, parent_conversation_id, nesting_depth";
function parseWorkspaceUris(raw) {
  if (typeof raw !== "string" || !raw.trim()) return [];
  try {
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      return parsed.filter((u) => typeof u === "string" && u.trim().length > 0);
    }
  } catch {
  }
  return [];
}
function rowToMeta(r) {
  return {
    conversationId: String(r.conversation_id ?? ""),
    title: typeof r.title === "string" ? r.title : String(r.title ?? ""),
    workspaceUris: parseWorkspaceUris(r.workspace_uris),
    agentName: typeof r.agent_name === "string" ? r.agent_name : String(r.agent_name ?? ""),
    parentConversationId: typeof r.parent_conversation_id === "string" ? r.parent_conversation_id : String(r.parent_conversation_id ?? ""),
    nestingDepth: Number(r.nesting_depth ?? 0) || 0
  };
}
function queryMetaRows(db, whereId) {
  const suffix = whereId !== void 0 ? " WHERE conversation_id = ? LIMIT 1" : "";
  for (const table of ["conversation_summaries", "conversations"]) {
    try {
      const stmt = db.prepare(`SELECT ${META_SELECT_COLS} FROM ${table}${suffix}`);
      return whereId !== void 0 ? stmt.all(whereId) : stmt.all();
    } catch {
    }
  }
  return [];
}
function loadAgyMetadataMap(brainRoot) {
  const out = /* @__PURE__ */ new Map();
  const dbPath = join(dirname(resolve(brainRoot)), "conversation_summaries.db");
  if (!existsSync(dbPath)) return out;
  let db;
  try {
    db = new DatabaseSync(dbPath, { readOnly: true });
    db.exec("PRAGMA busy_timeout = 2000");
    for (const row of queryMetaRows(db)) {
      const meta = rowToMeta(row);
      if (meta.conversationId) out.set(meta.conversationId, meta);
    }
  } catch {
  } finally {
    try {
      db?.close();
    } catch {
    }
  }
  return out;
}
function loadAgyMetadataForFile(file) {
  const id = agySessionIdFromPath(file);
  if (!id) return null;
  const brainRoot = dirname(dirname(dirname(dirname(resolve(file)))));
  const dbPath = join(dirname(brainRoot), "conversation_summaries.db");
  if (!existsSync(dbPath)) return null;
  let db;
  try {
    db = new DatabaseSync(dbPath, { readOnly: true });
    db.exec("PRAGMA busy_timeout = 2000");
    const rows = queryMetaRows(db, id);
    return rows.length > 0 ? rowToMeta(rows[0]) : null;
  } catch {
    return null;
  } finally {
    try {
      db?.close();
    } catch {
    }
  }
}
function discoverAgySessionFiles(options) {
  const roots = resolveAntigravityDirs(options);
  if (roots.length === 0) return [];
  const includeSubagents = options?.includeSubagents ?? false;
  const results = [];
  for (const brainRoot of roots) {
    if (!existsSync(brainRoot)) continue;
    const candidates = [];
    try {
      for (const entry of readdirSync(brainRoot, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const transcriptPath = join(
          brainRoot,
          entry.name,
          ".system_generated",
          "logs",
          "transcript.jsonl"
        );
        if (existsSync(transcriptPath)) {
          candidates.push({ id: entry.name, file: transcriptPath });
        }
      }
    } catch {
      continue;
    }
    if (candidates.length === 0) continue;
    const metaMap = loadAgyMetadataMap(brainRoot);
    for (const { id, file } of candidates) {
      const meta = metaMap.get(id) ?? null;
      const isSubagent = meta ? meta.nestingDepth > 0 || meta.parentConversationId !== "" : false;
      if (isSubagent && !includeSubagents) continue;
      results.push({
        file,
        archived: false,
        source: "agy",
        agyMeta: meta,
        hasAgyMeta: true
      });
    }
  }
  return results;
}
function unwrapAgyArg(val) {
  if (typeof val !== "string") return val;
  try {
    return JSON.parse(val);
  } catch {
    return val;
  }
}
function stripMetadataTags(text) {
  return text.replace(/<ADDITIONAL_METADATA>[\s\S]*?<\/ADDITIONAL_METADATA>/gi, "").replace(/<SKILL>[\s\S]*?<\/SKILL>/gi, "").replace(/<USER_SETTINGS_CHANGE>[\s\S]*?<\/USER_SETTINGS_CHANGE>/gi, "");
}
function extractAgyUserRequest(content) {
  if (typeof content !== "string") return "";
  const matches = [];
  const re = /<USER_REQUEST>([\s\S]*?)<\/USER_REQUEST>/gi;
  let m;
  while ((m = re.exec(content)) !== null) {
    const cleaned = stripMetadataTags(m[1]).trim();
    if (cleaned) matches.push(cleaned);
  }
  if (matches.length > 0) return matches.join("\n");
  return stripMetadataTags(content).replace(/<\/?USER_REQUEST>/gi, "").trim();
}
function extractAgySystemPrompt(content) {
  if (typeof content !== "string") return "";
  const match = /<SYSTEM_MESSAGE>([\s\S]*?)<\/SYSTEM_MESSAGE>/i.exec(content);
  const body = (match ? match[1] : content).trim();
  const contentIdx = body.indexOf("content=");
  if (body.startsWith("[Message]") && contentIdx !== -1) {
    return body.slice(contentIdx + "content=".length).trim();
  }
  return body;
}
function uriToPath(uri) {
  const trimmed = uri.trim();
  if (!trimmed) return "";
  let p = "";
  if (trimmed.startsWith("file://")) {
    try {
      p = fileURLToPath(trimmed);
    } catch {
      const stripped = trimmed.slice("file://".length);
      p = stripped.startsWith("/") ? stripped : "";
    }
  } else if (trimmed.startsWith("/")) {
    p = trimmed;
  }
  if (p.length > 1) p = p.replace(/\/+$/, "");
  return p;
}
function longestCommonDir(paths) {
  const dirs = paths.filter((p) => typeof p === "string" && p.startsWith("/")).map((p) => {
    const d = dirname(p);
    return d.length > 1 ? d.replace(/\/+$/, "") : d;
  });
  if (dirs.length === 0) return "";
  const splitDirs = dirs.map((d) => d.split("/").filter(Boolean));
  let prefix = splitDirs[0];
  for (let i = 1; i < splitDirs.length; i++) {
    const segs = splitDirs[i];
    let j = 0;
    while (j < prefix.length && j < segs.length && prefix[j] === segs[j]) {
      j++;
    }
    prefix = prefix.slice(0, j);
    if (prefix.length === 0) return "";
  }
  return prefix.length > 0 ? "/" + prefix.join("/") : "";
}
function resolveAgyCwd(meta, filesRead, filesModified) {
  if (meta?.workspaceUris?.length) {
    for (const uri of meta.workspaceUris) {
      const p = uriToPath(uri);
      if (p) return p;
    }
  }
  return longestCommonDir([...filesRead, ...filesModified]);
}
function unwrapArgsObject(rawArgs) {
  const unwrapped = unwrapAgyArg(rawArgs);
  if (!unwrapped || typeof unwrapped !== "object" || Array.isArray(unwrapped)) return null;
  return unwrapped;
}
function readToolStringArg(args, keys) {
  if (!args) return null;
  for (const key of keys) {
    if (!(key in args)) continue;
    const unwrapped = unwrapAgyArg(args[key]);
    if (typeof unwrapped === "string" && unwrapped.trim()) {
      return unwrapped.trim();
    }
  }
  return null;
}
function parseAgyLines(raw) {
  const entries = [];
  for (const line of raw.split("\n")) {
    const cleaned = cleanLine(line);
    if (!cleaned) continue;
    try {
      const obj = JSON.parse(cleaned);
      if (obj && typeof obj === "object" && !Array.isArray(obj)) {
        entries.push(obj);
      }
    } catch {
    }
  }
  return entries;
}
function parseAgySession(file, options) {
  let raw;
  try {
    raw = readFileSync(file, "utf8");
  } catch {
    return null;
  }
  const entries = parseAgyLines(raw);
  if (entries.length === 0 || !isAgyTranscriptContent(entries)) return null;
  const meta = options?.hasAgyMeta ? options.agyMeta ?? null : options?.agyMeta !== void 0 ? options.agyMeta : loadAgyMetadataForFile(file);
  const id = agySessionIdFromPath(file) ?? (meta?.conversationId || basename(dirname(file)) || basename(file));
  const models = /* @__PURE__ */ new Set();
  const toolCallMap = /* @__PURE__ */ new Map();
  const filesRead = /* @__PURE__ */ new Set();
  const filesModified = /* @__PURE__ */ new Set();
  const userMessages = [];
  const compactionSummaries = [];
  let assistantText = "";
  let firstTimestamp = "";
  let lastTimestamp = "";
  let totalTokens = 0;
  let userMsgCount = 0;
  let assistantMsgCount = 0;
  let firstSystemKickoff = "";
  for (const entry of entries) {
    if (typeof entry.created_at === "string" && entry.created_at) {
      if (!firstTimestamp) firstTimestamp = entry.created_at;
      lastTimestamp = entry.created_at;
    }
    switch (entry.type) {
      case "USER_INPUT": {
        userMsgCount++;
        const text = extractAgyUserRequest(entry.content ?? "");
        if (text) userMessages.push(text);
        break;
      }
      case "SYSTEM_MESSAGE": {
        if (!firstSystemKickoff && typeof entry.content === "string") {
          const prompt = extractAgySystemPrompt(entry.content);
          if (prompt) firstSystemKickoff = prompt;
        }
        break;
      }
      case "PLANNER_RESPONSE": {
        assistantMsgCount++;
        if (typeof entry.model === "string" && entry.model.trim()) {
          models.add(entry.model.trim());
        }
        const inTok = typeof entry.input_tokens === "number" ? entry.input_tokens : 0;
        const outTok = typeof entry.output_tokens === "number" ? entry.output_tokens : 0;
        totalTokens += inTok + outTok;
        if (typeof entry.content === "string" && entry.content.length > 0 && assistantText.length < MAX_ASSISTANT_TEXT) {
          assistantText += entry.content + "\n";
        }
        if (Array.isArray(entry.tool_calls)) {
          for (const tc of entry.tool_calls) {
            if (!tc || typeof tc !== "object") continue;
            const toolName = typeof tc.name === "string" ? tc.name : "";
            if (!toolName) continue;
            toolCallMap.set(toolName, (toolCallMap.get(toolName) ?? 0) + 1);
            const args = unwrapArgsObject(tc.args);
            if (toolName === "read_file") {
              const path = readToolStringArg(args, ["Path"]);
              if (path) filesRead.add(path);
            } else if (toolName === "edit_file" || toolName === "write_file") {
              const path = readToolStringArg(args, ["Path", "TargetFile"]);
              if (path) filesModified.add(path);
            }
          }
        }
        break;
      }
      case "CHECKPOINT": {
        if (typeof entry.content === "string" && entry.content.trim()) {
          compactionSummaries.push(entry.content);
        }
        break;
      }
    }
  }
  if (userMsgCount === 0 && options?.includeSubagents && firstSystemKickoff) {
    userMsgCount = 1;
    userMessages.push(firstSystemKickoff);
  }
  if (!firstTimestamp) {
    try {
      firstTimestamp = statSync(file).mtime.toISOString();
    } catch {
      firstTimestamp = "";
    }
  }
  if (!lastTimestamp) lastTimestamp = firstTimestamp;
  const filesReadList = Array.from(filesRead).slice(0, 100);
  const filesModifiedList = Array.from(filesModified).slice(0, 100);
  const cwd = resolveAgyCwd(meta, filesReadList, filesModifiedList);
  const projectSlug = cwd ? cwdToProjectSlug(cwd) : "unknown";
  const name = meta?.title?.trim() ? meta.title.trim() : void 0;
  const toolCalls = Array.from(toolCallMap.entries()).map(([tName, count]) => ({ name: tName, count })).sort((a, b) => b.count - a.count);
  return {
    file,
    id,
    source: "agy",
    startedAt: firstTimestamp,
    endedAt: lastTimestamp,
    cwd,
    name,
    archived: false,
    projectSlug,
    models: Array.from(models),
    userMessageCount: userMsgCount,
    assistantMessageCount: assistantMsgCount,
    toolCalls,
    filesRead: filesReadList,
    filesModified: filesModifiedList,
    firstUserMessage: userMessages[0] ?? "",
    userMessages,
    assistantText: assistantText.slice(0, MAX_ASSISTANT_TEXT),
    compactionSummaries,
    branchSummaries: [],
    totalCost: 0,
    totalTokens
  };
}

// src/parser.ts
function getDefaultSessionDir() {
  return process.env.PI_SESSION_DIR || join2(process.env.HOME || "~", ".pi", "agent", "sessions");
}
function getDefaultArchiveDir() {
  return process.env.PI_SESSION_ARCHIVE_DIR || join2(process.env.HOME || "~", ".pi", "agent", "sessions-archive");
}
function discoverSessionFiles(extraSessionDirs = [], extraArchiveDirs = [], sessionDir, archiveDir, sourceOptions) {
  const sDirs = [sessionDir ?? getDefaultSessionDir(), ...extraSessionDirs];
  const aDirs = [archiveDir ?? getDefaultArchiveDir(), ...extraArchiveDirs];
  const results = [];
  for (const dir of sDirs) {
    if (!existsSync2(dir)) continue;
    for (const entry of walkJsonl(dir)) {
      results.push({ file: entry, archived: false, source: "pi" });
    }
  }
  for (const dir of aDirs) {
    if (!existsSync2(dir)) continue;
    for (const entry of walkJsonl(dir)) {
      results.push({ file: entry, archived: true, source: "pi" });
    }
  }
  for (const agyFile of discoverAgySessionFiles({
    ...sourceOptions,
    sessionDir
  })) {
    results.push(agyFile);
  }
  return results;
}
function walkJsonl(dir) {
  const files = [];
  try {
    for (const entry of readdirSync2(dir, { withFileTypes: true })) {
      const full = join2(dir, entry.name);
      if (entry.isDirectory()) {
        files.push(...walkJsonl(full));
      } else if (entry.name.endsWith(".jsonl") && entry.name !== "pins.json" && entry.name !== "active-sessions.json") {
        files.push(full);
      }
    }
  } catch {
  }
  return files;
}
function readSessionId(file) {
  if (isAgyTranscriptPath(file)) {
    return agySessionIdFromPath(file);
  }
  try {
    const fd = openSync(file, "r");
    try {
      const buf = Buffer.alloc(1024);
      const bytesRead = readSync(fd, buf, 0, 1024, 0);
      const firstLine = buf.toString("utf8", 0, bytesRead).split("\n")[0];
      if (!firstLine) return null;
      const obj = JSON.parse(firstLine.replace(/^\uFEFF/, "").trim());
      return obj.type === "session" ? obj.id : null;
    } finally {
      closeSync(fd);
    }
  } catch {
    return null;
  }
}
var MAX_ASSISTANT_TEXT2 = 5e4;
function cleanLine2(line) {
  return line.replace(/^\uFEFF/, "").trim();
}
function parseSession(file, archived, options) {
  if (isAgyTranscriptPath(file)) {
    return parseAgySession(file, options);
  }
  let raw;
  try {
    raw = readFileSync2(file, "utf8");
  } catch {
    return null;
  }
  const lines = raw.trim().split("\n");
  if (lines.length === 0) return null;
  let header = null;
  const entries = [];
  for (const line of lines) {
    const cleaned = cleanLine2(line);
    if (!cleaned) continue;
    try {
      const obj = JSON.parse(cleaned);
      if (obj.type === "session") {
        header = obj;
      } else {
        entries.push(obj);
      }
    } catch {
    }
  }
  if (!header) {
    if (isAgyTranscriptContent(entries)) {
      return parseAgySession(file, options);
    }
    return null;
  }
  const parentDir = basename2(dirname2(file));
  const projectSlug = parentDir.startsWith("--") ? parentDir : "unknown";
  const models = /* @__PURE__ */ new Set();
  const toolCallMap = /* @__PURE__ */ new Map();
  const filesRead = /* @__PURE__ */ new Set();
  const filesModified = /* @__PURE__ */ new Set();
  const userMessages = [];
  const compactionSummaries = [];
  const branchSummaries = [];
  let assistantText = "";
  let name;
  let lastTimestamp = header.timestamp;
  let totalCost = 0;
  let totalTokens = 0;
  let userMsgCount = 0;
  let assistantMsgCount = 0;
  for (const entry of entries) {
    if (entry.timestamp) lastTimestamp = entry.timestamp;
    switch (entry.type) {
      case "message": {
        const msg = entry.message;
        if (!msg) break;
        if (msg.role === "user") {
          userMsgCount++;
          const text = extractTextContent(msg.content);
          if (text) userMessages.push(text);
        }
        if (msg.role === "assistant") {
          assistantMsgCount++;
          if (msg.provider && msg.model) {
            models.add(`${msg.provider}/${msg.model}`);
          }
          if (msg.usage) {
            totalCost += msg.usage.cost?.total ?? 0;
            totalTokens += msg.usage.totalTokens ?? 0;
          }
          if (Array.isArray(msg.content)) {
            for (const block of msg.content) {
              if (block.type === "text" && assistantText.length < MAX_ASSISTANT_TEXT2) {
                assistantText += block.text + "\n";
              }
              if (block.type === "toolCall") {
                const name2 = block.name;
                toolCallMap.set(name2, (toolCallMap.get(name2) ?? 0) + 1);
              }
            }
          }
        }
        if (msg.role === "toolResult") {
          const tn = msg.toolName;
          if (tn === "read" || tn === "lsp_hover" || tn === "lsp_definition") {
            const path = extractPathFromToolResult(entry, msg);
            if (path) filesRead.add(path);
          }
          if (tn === "write" || tn === "edit") {
            const path = extractPathFromToolResult(entry, msg);
            if (path) filesModified.add(path);
          }
        }
        break;
      }
      case "model_change":
        if (entry.provider && entry.modelId) {
          models.add(`${entry.provider}/${entry.modelId}`);
        }
        break;
      case "compaction":
        if (entry.summary) compactionSummaries.push(entry.summary);
        break;
      case "branch_summary":
        if (entry.summary) branchSummaries.push(entry.summary);
        break;
      case "session_info":
        if (entry.name) name = entry.name;
        break;
    }
  }
  const toolCalls = Array.from(toolCallMap.entries()).map(([name2, count]) => ({ name: name2, count })).sort((a, b) => b.count - a.count);
  return {
    file,
    id: header.id,
    source: "pi",
    startedAt: header.timestamp,
    endedAt: lastTimestamp,
    cwd: header.cwd,
    name,
    archived,
    projectSlug,
    models: Array.from(models),
    userMessageCount: userMsgCount,
    assistantMessageCount: assistantMsgCount,
    toolCalls,
    filesRead: Array.from(filesRead).slice(0, 100),
    filesModified: Array.from(filesModified).slice(0, 100),
    firstUserMessage: userMessages[0] ?? "",
    userMessages,
    assistantText: assistantText.slice(0, MAX_ASSISTANT_TEXT2),
    compactionSummaries,
    branchSummaries,
    totalCost,
    totalTokens
  };
}
function extractTextContent(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.filter((b) => b.type === "text").map((b) => b.text).join("\n");
  }
  return "";
}
function extractPathFromToolResult(_entry, msg) {
  if (msg.details?.path) return msg.details.path;
  if (msg.details?.diff) {
    const match = msg.details.diff?.match?.(/^  \d+ (.*)/m);
    if (match) return match[1];
  }
  if (msg.toolName === "read" && msg.content?.[0]?.text) {
  }
  return null;
}

// src/fts5-probe.ts
import { DatabaseSync as DatabaseSync2 } from "node:sqlite";
var cached = null;
function assertFts5Available() {
  if (cached === true) return;
  if (cached === false) throw new Error(fts5ErrorMessage());
  const db = new DatabaseSync2(":memory:");
  try {
    db.exec("CREATE VIRTUAL TABLE _fts5_probe USING fts5(x)");
    cached = true;
  } catch {
    cached = false;
    throw new Error(fts5ErrorMessage());
  } finally {
    try {
      db.close();
    } catch {
    }
  }
}
function fts5ErrorMessage() {
  return `SQLite FTS5 is not available in this Node runtime. pi-session-search requires Node 22.19+ or 24+ (where node:sqlite ships with FTS5 compiled in). Current: Node ${process.versions.node}. Upgrade Node and restart pi.`;
}

// src/session-meta.ts
var MAX_RECONCILE_PASSES = 3;
function createMetaTable(db) {
  db.exec(`
    CREATE TABLE IF NOT EXISTS session_meta (
      id TEXT PRIMARY KEY NOT NULL,
      file TEXT NOT NULL,
      archived INTEGER NOT NULL,
      mtimeMs REAL NOT NULL,
      sizeBytes INTEGER NOT NULL,
      ftsRowid INTEGER,
      ftsDocsize BLOB
    )
  `);
}
function dropMetaTable(db) {
  db.exec("DROP TABLE IF EXISTS session_meta");
}
var SessionMeta = class {
  constructor(db) {
    this.db = db;
  }
  db;
  readAll() {
    const rows = this.db.prepare("SELECT id, file, archived, mtimeMs, sizeBytes, ftsRowid, ftsDocsize FROM session_meta").all();
    const out = /* @__PURE__ */ new Map();
    for (const r of rows) {
      out.set(String(r.id), {
        id: String(r.id),
        file: String(r.file),
        archived: Number(r.archived) === 1,
        mtimeMs: Number(r.mtimeMs),
        sizeBytes: Number(r.sizeBytes),
        ftsRowid: r.ftsRowid === null ? null : Number(r.ftsRowid),
        ftsDocsize: r.ftsDocsize === null ? null : hex(r.ftsDocsize)
      });
    }
    return out;
  }
  upsert(row) {
    this.db.prepare(
      `INSERT OR REPLACE INTO session_meta (id, file, archived, mtimeMs, sizeBytes, ftsRowid, ftsDocsize)
         VALUES (?, ?, ?, ?, ?, ?, ?)`
    ).run(
      row.id,
      row.file,
      row.archived ? 1 : 0,
      row.mtimeMs,
      row.sizeBytes,
      row.ftsRowid,
      row.ftsDocsize === null ? null : Buffer.from(row.ftsDocsize, "hex")
    );
  }
  /** Hex docsize of one FTS row (a primary-key lookup); null if the row is gone. */
  docsizeOf(rowid) {
    const r = this.db.prepare("SELECT sz FROM sessions_docsize WHERE id = ?").get(rowid);
    return r ? hex(r.sz) : null;
  }
  delete(id) {
    this.db.prepare("DELETE FROM session_meta WHERE id = ?").run(id);
  }
  clear() {
    this.db.exec("DELETE FROM session_meta");
  }
  /** rowid → hex docsize of every FTS row, from the docsize shadow table (one small row each). */
  ftsDocsizes() {
    const rows = this.db.prepare("SELECT id, sz FROM sessions_docsize").all();
    return new Map(rows.map((r) => [Number(r.id), hex(r.sz)]));
  }
  /** True when every FTS row is recorded in session_meta and nothing more. */
  matchesFts() {
    this.db.exec("BEGIN");
    try {
      return diff(this.ftsDocsizes(), this.readAll()).inSync;
    } finally {
      this.db.exec("COMMIT");
    }
  }
  /**
   * Bring session_meta in line with the FTS rows. Cheap when they already
   * match (two small reads, no write lock). Otherwise, under the write lock:
   * drop meta rows whose FTS row is gone or rewritten, and read the metadata
   * of each FTS row meta does not know (by rowid, so only those rows are
   * read). Two FTS rows for one id are deduplicated. Returns how many FTS
   * rows it read.
   */
  reconcile(dropDuplicates) {
    let ftsRowsRead = 0;
    let deduped = false;
    if (this.matchesFts()) return { ftsRowsRead, deduped };
    this.db.exec("BEGIN IMMEDIATE");
    try {
      const byRowid = this.db.prepare(
        "SELECT rowid, id, file, archived, mtimeMs, sizeBytes FROM sessions WHERE rowid = ?"
      );
      const dropStale = this.db.prepare("DELETE FROM session_meta WHERE id = ? AND ftsRowid = ?");
      for (let pass = 0; pass < MAX_RECONCILE_PASSES; pass++) {
        const meta = this.readAll();
        const fts = this.ftsDocsizes();
        const d = diff(fts, meta);
        if (d.inSync) break;
        for (const m of d.missing) {
          dropStale.run(m.id, m.ftsRowid);
          meta.delete(m.id);
        }
        let duplicate = false;
        for (const rowid of d.extra) {
          const r = byRowid.get(rowid);
          ftsRowsRead++;
          if (!r) continue;
          const id = String(r.id);
          const known = meta.get(id);
          if (known && known.ftsRowid !== null) {
            duplicate = true;
            continue;
          }
          const row = {
            id,
            file: String(r.file),
            archived: Number(r.archived) === 1,
            mtimeMs: Number(r.mtimeMs),
            sizeBytes: Number(r.sizeBytes ?? 0),
            ftsRowid: rowid,
            ftsDocsize: fts.get(rowid) ?? null
          };
          this.upsert(row);
          meta.set(id, row);
        }
        if (!duplicate) break;
        dropDuplicates();
        deduped = true;
      }
      this.db.exec("COMMIT");
    } catch (err) {
      if (this.db.isTransaction) this.db.exec("ROLLBACK");
      throw err;
    }
    return { ftsRowsRead, deduped };
  }
};
function diff(fts, meta) {
  const known = /* @__PURE__ */ new Set();
  const missing = [];
  for (const m of meta.values()) {
    if (m.ftsRowid === null) continue;
    if (fts.get(m.ftsRowid) === m.ftsDocsize) known.add(m.ftsRowid);
    else missing.push(m);
  }
  const extra = [...fts.keys()].filter((r) => !known.has(r));
  return { inSync: missing.length === 0 && extra.length === 0, missing, extra };
}
function hex(blob) {
  return Buffer.from(blob).toString("hex");
}

// src/fts-index.ts
var BUSY_TIMEOUT_MS = 5e3;
var HEALED_USER_VERSION = 1;
var FtsSessionIndex = class {
  db;
  meta;
  /**
   * Session id of discovered files that have no session_meta row (no header,
   * or a duplicate id), by path, so an unchanged one is not read every sync.
   */
  headerCache = /* @__PURE__ */ new Map();
  stats = { headerReads: 0, ftsRowsRead: 0, ftsScans: 0 };
  dbPath;
  indexDir;
  extraSessionDirs;
  extraArchiveDirs;
  sessionDir;
  archiveDir;
  sourceOptions;
  constructor(indexDir, extraSessionDirs = [], extraArchiveDirs = [], sessionDir, archiveDir, sourceOptions = {}) {
    this.indexDir = indexDir;
    this.extraSessionDirs = extraSessionDirs;
    this.extraArchiveDirs = extraArchiveDirs;
    this.sessionDir = sessionDir;
    this.archiveDir = archiveDir;
    this.sourceOptions = sourceOptions;
    mkdirSync(indexDir, { recursive: true });
    this.dbPath = join3(indexDir, "sessions-fts.db");
  }
  async load() {
    assertFts5Available();
    this.db = new DatabaseSync3(this.dbPath);
    this.db.exec(`PRAGMA busy_timeout = ${BUSY_TIMEOUT_MS}`);
    try {
      this.db.exec("PRAGMA journal_mode = WAL;");
    } catch {
    }
    let hasSizeBytes = false;
    try {
      this.db.prepare("SELECT sizeBytes FROM sessions LIMIT 0").all();
      hasSizeBytes = true;
    } catch {
    }
    if (!hasSizeBytes) {
      this.db.exec("DROP TABLE IF EXISTS sessions");
      dropMetaTable(this.db);
    }
    this.db.exec(`
      CREATE VIRTUAL TABLE IF NOT EXISTS sessions USING fts5(
        id UNINDEXED,
        file UNINDEXED,
        archived UNINDEXED,
        startedAt UNINDEXED,
        projectSlug UNINDEXED,
        cwd UNINDEXED,
        mtimeMs UNINDEXED,
        sizeBytes UNINDEXED,
        json UNINDEXED,
        summary UNINDEXED,
        name,
        content,
        tokenize='porter unicode61'
      );
    `);
    createMetaTable(this.db);
    this.meta = new SessionMeta(this.db);
    this.dropOldDuplicatesOnce();
  }
  /**
   * FTS5 has no unique constraint, and releases before 1.6.0 could index one
   * id twice when two pi processes synced at once. Scan for that once per DB;
   * sync() handles later races. Best-effort: while another connection holds
   * the write lock it is skipped, and the next open or adding sync heals.
   */
  dropOldDuplicatesOnce() {
    const { user_version } = this.db.prepare("PRAGMA user_version").get();
    if (user_version >= HEALED_USER_VERSION) return;
    try {
      this.db.exec("PRAGMA busy_timeout = 0");
      try {
        this.db.exec("BEGIN IMMEDIATE");
      } finally {
        this.db.exec(`PRAGMA busy_timeout = ${BUSY_TIMEOUT_MS}`);
      }
      dropDuplicateRows(this.db);
      this.db.exec(`PRAGMA user_version = ${HEALED_USER_VERSION}`);
      this.db.exec("COMMIT");
    } catch {
      if (this.db.isTransaction) this.db.exec("ROLLBACK");
    }
  }
  save() {
  }
  /** Counted on the docsize shadow table (one small row per FTS row), not the content rows. */
  size() {
    const row = this.db.prepare("SELECT COUNT(*) AS n FROM sessions_docsize").get();
    return Number(row?.n ?? 0);
  }
  /** What the last sync read to find the changes. */
  lastSyncStats() {
    return { ...this.stats };
  }
  async sync(onProgress, _onError) {
    try {
      return await this.applyChanges(onProgress);
    } catch (err) {
      if (this.db.isTransaction) this.db.exec("ROLLBACK");
      throw err;
    }
  }
  async applyChanges(onProgress) {
    const stats = { headerReads: 0, ftsRowsRead: 0, ftsScans: 0 };
    this.stats = stats;
    this.reconcileMeta(stats);
    const discovered = discoverSessionFiles(
      this.extraSessionDirs,
      this.extraArchiveDirs,
      this.sessionDir,
      this.archiveDir,
      this.sourceOptions
    );
    let added = 0, updated = 0, removed = 0, moved = 0;
    const pause = createYielder();
    const current = this.meta.readAll();
    const currentByFile = /* @__PURE__ */ new Map();
    for (const m of current.values()) currentByFile.set(m.file, m);
    const idToFile = /* @__PURE__ */ new Map();
    const seenFiles = /* @__PURE__ */ new Set();
    for (const { file, archived, agyMeta, hasAgyMeta } of discovered) {
      if (pause.due()) await pause.yield();
      let mtimeMs;
      let sizeBytes;
      try {
        const st = statSync2(file);
        mtimeMs = st.mtimeMs;
        sizeBytes = st.size;
      } catch {
        continue;
      }
      seenFiles.add(file);
      const id = this.sessionIdOf(file, sizeBytes, currentByFile.get(file), stats);
      if (!id) continue;
      const existing = idToFile.get(id);
      if (!existing || mtimeMs > existing.mtimeMs) {
        idToFile.set(id, { file, archived, mtimeMs, sizeBytes, agyMeta, hasAgyMeta });
      }
    }
    for (const file of this.headerCache.keys()) {
      if (!seenFiles.has(file)) this.headerCache.delete(file);
    }
    const toIngest = [];
    const movedUpdates = [];
    for (const [id, disc] of idToFile.entries()) {
      const cur = current.get(id);
      if (!cur) {
        toIngest.push({ id, ...disc });
      } else if (cur.sizeBytes !== disc.sizeBytes) {
        toIngest.push({ id, ...disc });
      } else if (cur.file !== disc.file) {
        movedUpdates.push({ id, ...disc });
      }
    }
    const moveByRowid = this.db.prepare(
      "UPDATE sessions SET file = ?, archived = ?, mtimeMs = ?, sizeBytes = ? WHERE rowid = ? AND id = ?"
    );
    const moveById = this.db.prepare(
      "UPDATE sessions SET file = ?, archived = ?, mtimeMs = ?, sizeBytes = ? WHERE id = ?"
    );
    this.db.exec("BEGIN");
    for (const cur of current.values()) {
      if (idToFile.has(cur.id)) continue;
      this.deleteFtsRow(cur, stats);
      this.meta.delete(cur.id);
      if (cur.ftsRowid !== null) removed++;
    }
    for (const m of movedUpdates) {
      const cur = current.get(m.id);
      if (cur.ftsRowid !== null) {
        const args = [m.file, m.archived ? 1 : 0, m.mtimeMs, m.sizeBytes];
        if (Number(moveByRowid.run(...args, cur.ftsRowid, m.id).changes) === 0) {
          stats.ftsScans++;
          moveById.run(...args, m.id);
        }
        moved++;
      }
      this.meta.upsert({ ...m, ftsRowid: cur.ftsRowid, ftsDocsize: cur.ftsDocsize });
    }
    this.db.exec("COMMIT");
    if (toIngest.length > 0) onProgress?.(`Indexing ${toIngest.length} sessions...`);
    const insertStmt = this.db.prepare(`
      INSERT INTO sessions (id, file, archived, startedAt, projectSlug, cwd, mtimeMs, sizeBytes, json, summary, name, content)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    this.db.exec("BEGIN");
    let done = 0;
    for (const item of toIngest) {
      if (pause.due()) {
        this.db.exec("COMMIT");
        await pause.yield();
        this.db.exec("BEGIN");
      }
      const session = parseSession(item.file, item.archived, {
        agyMeta: item.agyMeta,
        hasAgyMeta: item.hasAgyMeta,
        includeSubagents: this.sourceOptions.includeSubagents
      });
      if (!session) {
        done++;
        continue;
      }
      const cur = current.get(item.id);
      const isUpdate = cur !== void 0 && cur.ftsRowid !== null;
      if (session.userMessageCount === 0) {
        if (!isUpdate) this.meta.upsert({ ...item, ftsRowid: null, ftsDocsize: null });
        done++;
        continue;
      }
      const content = buildContent(session);
      const summary = buildSummary(session);
      if (isUpdate) this.deleteFtsRow(cur, stats);
      const { lastInsertRowid } = insertStmt.run(
        session.id,
        session.file,
        session.archived ? 1 : 0,
        session.startedAt,
        session.projectSlug,
        session.cwd,
        item.mtimeMs,
        item.sizeBytes,
        JSON.stringify(session),
        summary,
        session.name ?? "",
        content
      );
      const ftsRowid = Number(lastInsertRowid);
      this.meta.upsert({ ...item, id: session.id, ftsRowid, ftsDocsize: this.meta.docsizeOf(ftsRowid) });
      if (isUpdate) updated++;
      else added++;
      done++;
      if (done % 25 === 0) onProgress?.(`Indexed ${done}/${toIngest.length}...`);
    }
    this.db.exec("COMMIT");
    if (added + updated > 0) this.reconcileMeta(stats);
    return { added, updated, removed, moved };
  }
  /**
   * A file's session id. Reuses the session_meta row (or the cached header)
   * when the path and size are unchanged; reads the header otherwise.
   */
  sessionIdOf(file, sizeBytes, known, stats) {
    if (known && known.sizeBytes === sizeBytes) return known.id;
    const cached2 = this.headerCache.get(file);
    if (cached2 && cached2.sizeBytes === sizeBytes) return cached2.id;
    stats.headerReads++;
    const id = readSessionId(file);
    if (known) this.headerCache.delete(file);
    else this.headerCache.set(file, { sizeBytes, id });
    return id;
  }
  /**
   * Delete a session's FTS row by its recorded rowid. The id check guards
   * against a stale rowid an older release reused for another session; then
   * it falls back to a scan by id.
   */
  deleteFtsRow(cur, stats) {
    if (cur.ftsRowid === null) return;
    const res = this.db.prepare("DELETE FROM sessions WHERE rowid = ? AND id = ?").run(cur.ftsRowid, cur.id);
    if (Number(res.changes) > 0) return;
    stats.ftsScans++;
    this.db.prepare("DELETE FROM sessions WHERE id = ?").run(cur.id);
  }
  reconcileMeta(stats) {
    const r = this.meta.reconcile(() => {
      stats.ftsScans++;
      dropDuplicateRows(this.db);
    });
    stats.ftsRowsRead += r.ftsRowsRead;
  }
  async rebuild(onProgress, onError) {
    this.db.exec("BEGIN");
    try {
      this.db.exec("DELETE FROM sessions");
      this.meta.clear();
      this.db.exec("COMMIT");
    } catch (err) {
      if (this.db.isTransaction) this.db.exec("ROLLBACK");
      throw err;
    }
    this.headerCache.clear();
    await this.sync(onProgress, onError);
  }
  async search(query, limit = 10, _signal, project, source) {
    const fts = toFtsQuery(query);
    if (!fts) return [];
    const clauses = ["sessions MATCH ?"];
    const args = [fts];
    if (project) {
      clauses.push("(lower(projectSlug) LIKE ? OR lower(cwd) LIKE ?)");
      const p = `%${project.toLowerCase()}%`;
      args.push(p, p);
    }
    const srcClause = sourceFilterClause(source);
    if (srcClause) clauses.push(srcClause);
    const sql = `SELECT json, summary, bm25(sessions) AS score FROM sessions WHERE ${clauses.join(" AND ")} ORDER BY score LIMIT ?`;
    const rows = this.db.prepare(sql).all(...args, limit);
    return rows.map((r) => {
      const session = JSON.parse(String(r.json));
      const raw = Number(r.score);
      const score = 1 / (1 + Math.abs(raw));
      return { session, summary: String(r.summary ?? ""), score };
    });
  }
  list(filters) {
    const clauses = [];
    const args = [];
    if (filters?.project) {
      clauses.push("(lower(projectSlug) LIKE ? OR lower(cwd) LIKE ?)");
      const p = `%${filters.project.toLowerCase()}%`;
      args.push(p, p);
    }
    if (filters?.after) {
      clauses.push("startedAt >= ?");
      args.push(filters.after);
    }
    if (filters?.before) {
      clauses.push("startedAt <= ?");
      args.push(filters.before);
    }
    if (filters?.archived !== void 0) {
      clauses.push("archived = ?");
      args.push(filters.archived ? 1 : 0);
    }
    const srcClause = sourceFilterClause(filters?.source);
    if (srcClause) clauses.push(srcClause);
    const where = clauses.length ? `WHERE ${clauses.join(" AND ")}` : "";
    const limit = filters?.limit ?? 1e3;
    const sql = `SELECT json FROM sessions ${where} ORDER BY startedAt DESC LIMIT ?`;
    const rows = this.db.prepare(sql).all(...args, limit);
    return rows.map((r) => JSON.parse(String(r.json)));
  }
  get(fileOrId) {
    const row = this.db.prepare("SELECT json, summary FROM sessions WHERE id = ? OR file = ? LIMIT 1").get(fileOrId, fileOrId);
    if (!row) return void 0;
    return {
      session: JSON.parse(String(row.json)),
      summary: String(row.summary ?? "")
    };
  }
  getAll() {
    const rows = this.db.prepare("SELECT json, summary FROM sessions").all();
    return rows.map((r) => ({
      session: JSON.parse(String(r.json)),
      summary: String(r.summary ?? "")
    }));
  }
  close() {
    this.db.close();
  }
};
function sourceFilterClause(source) {
  if (source === "pi") {
    return "(json_extract(json, '$.source') IS NULL OR json_extract(json, '$.source') = 'pi')";
  }
  if (source === "agy") {
    return "json_extract(json, '$.source') = 'agy'";
  }
  return null;
}
function dropDuplicateRows(db) {
  db.exec(`
    DELETE FROM sessions WHERE rowid IN (
      SELECT rowid FROM (
        SELECT rowid, row_number() OVER (
          PARTITION BY id ORDER BY CAST(mtimeMs AS REAL) DESC, rowid DESC
        ) AS rank FROM sessions
      ) WHERE rank > 1
    )
  `);
}
function buildContent(s) {
  const parts = [];
  if (s.name) parts.push(s.name);
  parts.push(s.userMessages.join("\n"));
  if (s.compactionSummaries?.length) parts.push(s.compactionSummaries.join("\n"));
  if (s.branchSummaries?.length) parts.push(s.branchSummaries.join("\n"));
  if (s.filesModified?.length) parts.push(s.filesModified.join(" "));
  return parts.join("\n\n");
}
function toFtsQuery(q) {
  const terms = q.replace(/[\"^*():{}\[\]]/g, " ").split(/\s+/).map((t) => t.trim()).filter((t) => t.length > 0).map((t) => `"${t}"`);
  return terms.join(" OR ");
}

// src/session-index.ts
import { readFileSync as readFileSync3, writeFileSync, existsSync as existsSync3, mkdirSync as mkdirSync2, renameSync, statSync as statSync3 } from "node:fs";
import { join as join4 } from "node:path";
import { DatabaseSync as DatabaseSync4 } from "node:sqlite";
var FtsSide = class {
  db;
  constructor(indexDir) {
    assertFts5Available();
    this.db = new DatabaseSync4(join4(indexDir, "hybrid-fts.db"));
    this.db.exec("PRAGMA busy_timeout = 5000;");
    try {
      this.db.exec("PRAGMA journal_mode = WAL;");
    } catch {
    }
    this.db.exec(
      "CREATE VIRTUAL TABLE IF NOT EXISTS s USING fts5(id UNINDEXED, name, content, tokenize='porter unicode61')"
    );
  }
  upsert(id, name, content) {
    this.db.exec("BEGIN");
    this.db.prepare("DELETE FROM s WHERE id = ?").run(id);
    this.db.prepare("INSERT INTO s (id, name, content) VALUES (?, ?, ?)").run(id, name, content);
    this.db.exec("COMMIT");
  }
  delete(id) {
    this.db.prepare("DELETE FROM s WHERE id = ?").run(id);
  }
  clear() {
    this.db.exec("DELETE FROM s");
  }
  close() {
    this.db.close();
  }
  count() {
    return this.db.prepare("SELECT count(*) as c FROM s").get().c;
  }
  /**
   * Returns id→rank map (rank starts at 1, best first).
   *
   * When `allowedIds` is provided, non-matching IDs are skipped and the rank
   * is assigned from the filtered subset. A larger pool is pulled from SQLite
   * to compensate for the filtering.
   */
  searchRanks(q, limit, allowedIds) {
    const fts = toFtsQuery(q);
    const out = /* @__PURE__ */ new Map();
    if (!fts) return out;
    const pullLimit = allowedIds ? Math.max(limit * 5, 500) : limit;
    const rows = this.db.prepare("SELECT id FROM s WHERE s MATCH ? ORDER BY bm25(s) LIMIT ?").all(fts, pullLimit);
    let rank = 1;
    for (const r of rows) {
      const id = String(r.id);
      if (allowedIds && !allowedIds.has(id)) continue;
      out.set(id, rank++);
      if (out.size >= limit) break;
    }
    return out;
  }
};
var INDEX_VERSION = 3;
function encodeEmbedding(vec) {
  const buf = Buffer.from(new Float32Array(vec).buffer);
  return buf.toString("base64");
}
function decodeEmbedding(stored) {
  if (Array.isArray(stored)) return stored;
  const buf = Buffer.from(stored, "base64");
  return Array.from(new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4));
}
function stripHeavyFields(session) {
  return {
    ...session,
    userMessages: [],
    assistantText: "",
    firstUserMessage: session.firstUserMessage.slice(0, 200),
    compactionSummaries: session.compactionSummaries.map((s) => s.slice(0, 300)),
    branchSummaries: session.branchSummaries.map((s) => s.slice(0, 200))
  };
}
var SessionIndex = class {
  constructor(embedder, indexDir, extraSessionDirs = [], extraArchiveDirs = [], sessionDir, archiveDir, fusion = "rrf", sourceOptions = {}) {
    this.embedder = embedder;
    this.indexDir = indexDir;
    this.extraSessionDirs = extraSessionDirs;
    this.extraArchiveDirs = extraArchiveDirs;
    this.sessionDir = sessionDir;
    this.archiveDir = archiveDir;
    this.fusion = fusion;
    this.sourceOptions = sourceOptions;
    mkdirSync2(indexDir, { recursive: true });
    this.indexPath = join4(indexDir, "session-index.json");
    this.fts = new FtsSide(indexDir);
  }
  embedder;
  indexDir;
  extraSessionDirs;
  extraArchiveDirs;
  sessionDir;
  archiveDir;
  fusion;
  sourceOptions;
  data = { version: INDEX_VERSION, sessions: {} };
  indexPath;
  fts;
  /** Load existing index from disk. */
  async load() {
    if (!existsSync3(this.indexPath)) return;
    try {
      const raw = readFileSync3(this.indexPath, "utf8");
      const parsed = JSON.parse(raw);
      if (parsed.version === INDEX_VERSION) {
        this.data = parsed;
      } else if (parsed.version === 2) {
        for (const entry of Object.values(parsed.sessions)) {
          if (Array.isArray(entry.embedding)) {
            entry.embedding = encodeEmbedding(entry.embedding);
          }
          entry.session = stripHeavyFields(entry.session);
        }
        parsed.version = INDEX_VERSION;
        this.data = parsed;
        this.save();
      }
    } catch {
      this.data = { version: INDEX_VERSION, sessions: {} };
    }
    const sessionCount = Object.keys(this.data.sessions).length;
    if (sessionCount > 0 && this.fts.count() === 0) {
      this.populateFtsFromIndex();
    }
  }
  /**
   * Populate the FTS side-car from existing index data.
   * Used when the JSON index is loaded but the FTS DB is empty (e.g. first
   * run after upgrade, or if the .db file was deleted).
   */
  populateFtsFromIndex() {
    for (const [id, entry] of Object.entries(this.data.sessions)) {
      const s = entry.session;
      const parts = [];
      if (s.name) parts.push(s.name);
      if (s.firstUserMessage) parts.push(s.firstUserMessage);
      if (s.compactionSummaries?.length) parts.push(s.compactionSummaries.join("\n"));
      if (s.branchSummaries?.length) parts.push(s.branchSummaries.join("\n"));
      if (s.filesModified?.length) parts.push(s.filesModified.join(" "));
      const content = parts.join("\n\n");
      this.fts.upsert(id, s.name ?? "", content);
    }
  }
  /** Save index to disk. */
  save() {
    const tmp = `${this.indexPath}.${process.pid}.tmp`;
    writeFileSync(tmp, JSON.stringify(this.data), "utf8");
    renameSync(tmp, this.indexPath);
  }
  /** Number of indexed sessions. */
  size() {
    return Object.keys(this.data.sessions).length;
  }
  /**
   * Sync: discover sessions, parse new/changed ones, handle moves, remove
   * sessions whose files no longer exist anywhere.
   */
  async sync(onProgress, onError) {
    await new Promise((r) => setImmediate(r));
    const __syncStartedAt = process.hrtime.bigint();
    try {
      const discovered = discoverSessionFiles(
        this.extraSessionDirs,
        this.extraArchiveDirs,
        this.sessionDir,
        this.archiveDir,
        this.sourceOptions
      );
      let added = 0;
      let updated = 0;
      let removed = 0;
      let moved = 0;
      let reportedEmbeddingFailure = false;
      const pause = createYielder();
      const fileToId = /* @__PURE__ */ new Map();
      const idToFile = /* @__PURE__ */ new Map();
      const indexedFileToId = /* @__PURE__ */ new Map();
      for (const [id, entry] of Object.entries(this.data.sessions)) {
        indexedFileToId.set(entry.session.file, id);
      }
      for (const { file, archived, agyMeta, hasAgyMeta } of discovered) {
        if (pause.due()) await pause.yield();
        let mtimeMs;
        let sizeBytes;
        try {
          const st = statSync3(file);
          mtimeMs = st.mtimeMs;
          sizeBytes = st.size;
        } catch {
          continue;
        }
        let sessionId = indexedFileToId.get(file) ?? null;
        if (!sessionId) {
          sessionId = readSessionId(file);
        }
        if (!sessionId) continue;
        fileToId.set(file, sessionId);
        const existing = idToFile.get(sessionId);
        if (!existing || mtimeMs > existing.mtimeMs) {
          idToFile.set(sessionId, { file, archived, mtimeMs, sizeBytes, agyMeta, hasAgyMeta });
        }
      }
      const discoveredIds = new Set(idToFile.keys());
      for (const id of Object.keys(this.data.sessions)) {
        if (!discoveredIds.has(id)) {
          delete this.data.sessions[id];
          this.fts.delete(id);
          removed++;
        }
      }
      const toEmbed = [];
      for (const [id, disc] of idToFile.entries()) {
        const existing = this.data.sessions[id];
        if (existing) {
          const pathChanged = existing.session.file !== disc.file;
          const sizeChanged = (existing.sizeBytes ?? 0) !== disc.sizeBytes;
          if (pathChanged && !sizeChanged) {
            existing.session.file = disc.file;
            existing.session.archived = disc.archived;
            existing.mtimeMs = disc.mtimeMs;
            existing.sizeBytes = disc.sizeBytes;
            existing.summary = buildSummary(existing.session);
            moved++;
          } else if (sizeChanged) {
            toEmbed.push({ id, ...disc });
          }
        } else {
          toEmbed.push({ id, ...disc });
        }
      }
      if (toEmbed.length === 0) {
        if (moved > 0 || removed > 0) this.save();
        return { added, updated, removed, moved };
      }
      onProgress?.(`Indexing ${toEmbed.length} sessions...`);
      const BATCH_SIZE = 20;
      for (let i = 0; i < toEmbed.length; i += BATCH_SIZE) {
        const batch = toEmbed.slice(i, i + BATCH_SIZE);
        const parsed = [];
        for (const item of batch) {
          if (pause.due()) await pause.yield();
          const session = parseSession(item.file, item.archived, {
            agyMeta: item.agyMeta,
            hasAgyMeta: item.hasAgyMeta,
            includeSubagents: this.sourceOptions.includeSubagents
          });
          if (session && session.userMessageCount > 0) {
            parsed.push({ item, session });
          }
        }
        if (parsed.length === 0) continue;
        const texts = parsed.map(({ session }) => buildEmbeddingText(session));
        try {
          const embeddings = await this.embedder.embedBatch(texts);
          for (let j = 0; j < parsed.length; j++) {
            const { item, session } = parsed[j];
            const embedding = embeddings[j];
            if (!embedding) continue;
            const isUpdate = !!this.data.sessions[item.id];
            this.data.sessions[item.id] = {
              session: stripHeavyFields(session),
              summary: buildSummary(session),
              embedding: encodeEmbedding(embedding),
              mtimeMs: item.mtimeMs,
              sizeBytes: item.sizeBytes
            };
            this.fts.upsert(item.id, session.name ?? "", buildContent(session));
            if (isUpdate) updated++;
            else added++;
          }
        } catch (err) {
          const msg = `Embedding batch failed: ${err.message}`;
          if (!reportedEmbeddingFailure) {
            onError?.(msg);
            reportedEmbeddingFailure = true;
          }
          onProgress?.(msg);
        }
        onProgress?.(
          `Indexed ${Math.min(i + BATCH_SIZE, toEmbed.length)}/${toEmbed.length}...`
        );
      }
      this.save();
      return { added, updated, removed, moved };
    } finally {
      const __syncElapsedMs = Number(process.hrtime.bigint() - __syncStartedAt) / 1e6;
      if (__syncElapsedMs > 2e3) {
        onProgress?.(
          `sync took ${__syncElapsedMs.toFixed(0)}ms \u2014 investigate`
        );
      }
    }
  }
  /** Full rebuild — clear and re-index everything. */
  async rebuild(onProgress, onError) {
    this.data = { version: INDEX_VERSION, sessions: {} };
    this.fts.clear();
    await this.sync(onProgress, onError);
  }
  /**
   * Hybrid search: cosine embeddings + FTS5 BM25, fused via Reciprocal Rank
   * Fusion (k=60). Falls back to pure semantic if FTS side-car is empty.
   *
   * Optional `project` filter matches the same way as `list()`: case-insensitive
   * substring match against projectSlug or cwd.
   */
  async search(query, limit = 10, signal, project, source) {
    let entries = Object.values(this.data.sessions);
    if (entries.length === 0) return [];
    if (project) {
      const slug = project.toLowerCase();
      entries = entries.filter(
        (e) => e.session.projectSlug.toLowerCase().includes(slug) || e.session.cwd.toLowerCase().includes(slug)
      );
    }
    if (source) {
      entries = entries.filter((e) => (e.session.source ?? "pi") === source);
    }
    if (entries.length === 0) return [];
    const allowedIds = project || source ? new Set(entries.map((e) => e.session.id)) : void 0;
    const queryEmbedding = await this.embedder.embed(query);
    if (signal?.aborted) return [];
    const cosineScored = entries.map((entry) => ({
      entry,
      score: cosineSimilarity(queryEmbedding, decodeEmbedding(entry.embedding))
    })).sort((a, b) => b.score - a.score);
    const poolSize = Math.max(limit * 5, 100);
    const cosineRanks = /* @__PURE__ */ new Map();
    cosineScored.slice(0, poolSize).forEach((s, i) => {
      cosineRanks.set(s.entry.session.id, i + 1);
    });
    const ftsRanks = this.fts.searchRanks(query, poolSize, allowedIds);
    let sorted;
    if (this.fusion === "vector-primary") {
      const ids = cosineScored.slice(0, limit).map((s) => s.entry.session.id);
      const ftsAppendLimit = 5;
      let appended = 0;
      for (const [id] of ftsRanks) {
        if (appended >= ftsAppendLimit) break;
        if (!ids.includes(id)) {
          ids.push(id);
          appended++;
        }
      }
      sorted = ids.slice(0, limit).map((id, rank) => [id, 1 / (60 + rank + 1)]);
    } else {
      const K = 60;
      const fused = /* @__PURE__ */ new Map();
      for (const [id, r] of cosineRanks) fused.set(id, (fused.get(id) ?? 0) + 1 / (K + r));
      for (const [id, r] of ftsRanks) fused.set(id, (fused.get(id) ?? 0) + 1 / (K + r));
      sorted = [...fused.entries()].sort((a, b) => b[1] - a[1]).slice(0, limit);
    }
    return sorted.map(([id, score]) => {
      const entry = this.data.sessions[id];
      if (!entry) return null;
      return { session: entry.session, summary: entry.summary, score };
    }).filter((r) => r !== null);
  }
  /**
   * List sessions with optional filters.
   */
  list(filters) {
    let sessions = Object.values(this.data.sessions).map((e) => e.session);
    if (filters?.project) {
      const slug = filters.project.toLowerCase();
      sessions = sessions.filter(
        (s) => s.projectSlug.toLowerCase().includes(slug) || s.cwd.toLowerCase().includes(slug)
      );
    }
    if (filters?.after) {
      sessions = sessions.filter((s) => s.startedAt >= filters.after);
    }
    if (filters?.before) {
      sessions = sessions.filter((s) => s.startedAt <= filters.before);
    }
    if (filters?.archived !== void 0) {
      sessions = sessions.filter((s) => s.archived === filters.archived);
    }
    if (filters?.source) {
      sessions = sessions.filter((s) => (s.source ?? "pi") === filters.source);
    }
    sessions.sort((a, b) => b.startedAt.localeCompare(a.startedAt));
    if (filters?.limit) {
      sessions = sessions.slice(0, filters.limit);
    }
    return sessions;
  }
  /**
   * Get a specific session by file path or session ID.
   */
  get(fileOrId) {
    if (this.data.sessions[fileOrId]) {
      return this.data.sessions[fileOrId];
    }
    return Object.values(this.data.sessions).find(
      (e) => e.session.file === fileOrId
    );
  }
  /** Get all indexed session objects. */
  getAll() {
    return Object.values(this.data.sessions);
  }
  close() {
    this.fts.close();
  }
};
function cosineSimilarity(a, b) {
  if (a.length !== b.length) return 0;
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}
function buildEmbeddingText(s) {
  const parts = [];
  if (s.name) parts.push(s.name);
  const userText = s.userMessages.join("\n").slice(0, 6e3);
  parts.push(userText);
  if (s.assistantText) {
    const assistantBudget = 3e3;
    const truncatedAssistant = s.assistantText.slice(0, assistantBudget);
    parts.push(`Assistant:
${truncatedAssistant}`);
  }
  if (s.compactionSummaries.length > 0) {
    parts.push(s.compactionSummaries.join("\n").slice(0, 4e3));
  }
  if (s.branchSummaries.length > 0) {
    parts.push(s.branchSummaries.join("\n").slice(0, 2e3));
  }
  parts.push(`Project: ${slugToProject(s.projectSlug)}`);
  parts.push(`CWD: ${s.cwd}`);
  if (s.filesModified.length > 0) {
    parts.push(`Files modified: ${s.filesModified.join(", ")}`);
  }
  return parts.join("\n\n").slice(0, 16e3);
}

// src/index-service.ts
function createIndexService(options) {
  let index = null;
  let inflightSync = null;
  let writerTail = Promise.resolve();
  const open = () => {
    if (!index) throw new Error("session index is not loaded");
    return index;
  };
  const exclusive = (fn) => {
    const run = writerTail.then(fn);
    writerTail = run.catch(() => {
    });
    return run;
  };
  return {
    async load() {
      const sourceOptions = {
        antigravityDirs: options.antigravityDirs,
        antigravityEnabled: options.antigravityEnabled,
        includeSubagents: options.includeSubagents
      };
      index ??= options.embedder ? new SessionIndex(
        createEmbedder(options.embedder),
        options.indexDir,
        options.extraSessionDirs,
        options.extraArchiveDirs,
        options.sessionDir,
        options.archiveDir,
        options.fusion,
        sourceOptions
      ) : new FtsSessionIndex(
        options.indexDir,
        options.extraSessionDirs,
        options.extraArchiveDirs,
        options.sessionDir,
        options.archiveDir,
        sourceOptions
      );
      await index.load();
      return index.size();
    },
    sync(callbacks) {
      inflightSync ??= exclusive(
        () => open().sync(callbacks?.onProgress, callbacks?.onError)
      ).finally(() => {
        inflightSync = null;
      });
      return inflightSync;
    },
    rebuild(callbacks) {
      return exclusive(() => open().rebuild(callbacks?.onProgress, callbacks?.onError));
    },
    // Results drop the raw message text: the tools never show it, and it is
    // the bulk of what would otherwise be cloned across the thread boundary.
    async search(query, limit, project, source) {
      const results = await open().search(query, limit, void 0, project, source);
      return results.map((r) => ({ ...r, session: stripHeavyFields(r.session) }));
    },
    async list(filters) {
      return open().list(filters).map(stripHeavyFields);
    },
    async get(fileOrId) {
      const entry = open().get(fileOrId);
      return entry && { session: stripHeavyFields(entry.session), summary: entry.summary };
    },
    async size() {
      return index?.size() ?? 0;
    },
    async close() {
      index?.close();
      index = null;
    }
  };
}
async function handleWorkerRequest(service2, req, post) {
  const callbacks = {
    onProgress: (msg) => post({ id: req.id, type: "progress", msg }),
    onError: (msg) => post({ id: req.id, type: "notice", msg })
  };
  const [a, b, c, d] = req.args;
  try {
    const value = await {
      load: () => service2.load(),
      sync: () => service2.sync(callbacks),
      rebuild: () => service2.rebuild(callbacks),
      search: () => service2.search(a, b, c, d),
      list: () => service2.list(a),
      get: () => service2.get(a),
      size: () => service2.size(),
      close: () => service2.close()
    }[req.op]();
    post({ id: req.id, type: "result", value });
  } catch (err) {
    post({ id: req.id, type: "failure", message: err?.message ?? String(err) });
  }
}

// src/index-worker.ts
var port = parentPort;
if (!port) throw new Error("index-worker must run as a worker thread");
var service = createIndexService(workerData);
port.on("message", (req) => {
  void handleWorkerRequest(service, req, (reply) => port.postMessage(reply));
});
//# sourceMappingURL=index-worker.js.map
