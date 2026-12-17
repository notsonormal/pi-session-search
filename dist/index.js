// src/index.ts
import { Type } from "typebox";

// src/config.ts
import { readFileSync, writeFileSync, existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { join, dirname } from "node:path";
var DEFAULT_STALE_AFTER_MS = 60 * 1e3;
var ON_DEMAND_WAIT_MS = 10 * 1e3;
var DEFAULT_INITIAL_DELAY_MS = 0;
function globalConfigDir() {
  return join(homedir(), ".pi", "session-search");
}
function globalConfigFile() {
  return join(globalConfigDir(), "config.json");
}
function globalIndexDir() {
  return join(globalConfigDir(), "index");
}
function warnUnknownKeys(block, blockName, knownKeys) {
  if (!block || typeof block !== "object") return;
  const unknown = Object.keys(block).filter((k) => !knownKeys.includes(k));
  if (unknown.length === 0) return;
  console.error(
    `pi-session-search: ignoring unknown key(s) in settings.json "${blockName}" block: ${unknown.join(", ")} (expected: ${knownKeys.join(", ")})`
  );
}
var PI_SESSION_SEARCH_SETTINGS_KEYS = ["localPath"];
var PI_TOTAL_RECALL_KNOWN_KEYS = ["localPath"];
function resolveLocalBase(cwd) {
  if (!cwd) return null;
  try {
    const raw = readFileSync(join(cwd, ".pi", "settings.json"), "utf-8");
    const settings = JSON.parse(raw) ?? {};
    const ss = settings["pi-session-search"];
    warnUnknownKeys(ss, "pi-session-search", PI_SESSION_SEARCH_SETTINGS_KEYS);
    if (ss && typeof ss === "object" && typeof ss.localPath === "string" && ss.localPath) {
      return ss.localPath;
    }
    const tr = settings["pi-total-recall"];
    warnUnknownKeys(tr, "pi-total-recall", PI_TOTAL_RECALL_KNOWN_KEYS);
    if (tr && typeof tr === "object" && typeof tr.localPath === "string" && tr.localPath) {
      return join(tr.localPath, "session-search");
    }
  } catch {
  }
  return null;
}
function getConfigPath(cwd) {
  const base = resolveLocalBase(cwd);
  if (base) return join(base, "config.json");
  return globalConfigFile();
}
function getIndexDir(cwd) {
  const base = resolveLocalBase(cwd);
  if (base) return join(base, "index");
  return globalIndexDir();
}
function loadConfig(cwd) {
  const configFile = getConfigPath(cwd);
  if (!existsSync(configFile)) return null;
  const raw = readFileSync(configFile, "utf8");
  let file;
  try {
    file = JSON.parse(raw);
  } catch {
    return null;
  }
  const rawInterval = file.sync?.interval;
  const rawInitialDelay = file.sync?.initialDelay;
  const rawStaleAfter = file.sync?.staleAfter;
  const rawDisableForChild = file.sync?.disableForChild;
  let syncCfg;
  const syncFields = {};
  if (typeof rawInterval === "number") syncFields.interval = rawInterval;
  if (typeof rawInitialDelay === "number") syncFields.initialDelay = rawInitialDelay;
  if (typeof rawStaleAfter === "number") syncFields.staleAfter = rawStaleAfter;
  if (typeof rawDisableForChild === "boolean") syncFields.disableForChild = rawDisableForChild;
  if (Object.keys(syncFields).length > 0) syncCfg = syncFields;
  const antigravityDirs = Array.isArray(file.antigravityDirs) ? file.antigravityDirs.filter((d) => typeof d === "string" && d.trim().length > 0).map((d) => d.trim()) : void 0;
  const antigravityEnabled = typeof file.antigravityEnabled === "boolean" ? file.antigravityEnabled : void 0;
  const includeSubagents = typeof file.includeSubagents === "boolean" ? file.includeSubagents : void 0;
  return {
    extraSessionDirs: file.extraSessionDirs ?? [],
    extraArchiveDirs: file.extraArchiveDirs ?? [],
    sessionDir: typeof file.sessionDir === "string" && file.sessionDir ? file.sessionDir : void 0,
    archiveDir: typeof file.archiveDir === "string" && file.archiveDir ? file.archiveDir : void 0,
    antigravityDirs,
    antigravityEnabled,
    includeSubagents,
    sync: syncCfg,
    primer: file.primer,
    embedder: file.embedder,
    fusion: file.fusion === "vector-primary" ? "vector-primary" : "rrf"
  };
}
function saveConfig(file, cwd) {
  const configFile = getConfigPath(cwd);
  mkdirSync(dirname(configFile), { recursive: true });
  writeFileSync(configFile, JSON.stringify(file, null, 2), "utf8");
}
function resolveSyncAction(rawInterval) {
  if (rawInterval === void 0) return { mode: "on-demand" };
  if (rawInterval === -1) return { mode: "disabled" };
  if (rawInterval <= 0) return { mode: "on-demand", fallback: true };
  return { mode: "timer", intervalMs: rawInterval };
}
function resolveStaleAfter(raw) {
  if (raw === void 0) return { staleAfterMs: DEFAULT_STALE_AFTER_MS };
  if (raw < 0) return { staleAfterMs: DEFAULT_STALE_AFTER_MS, fallback: true };
  return { staleAfterMs: raw };
}
function resolveInitialSyncAction(rawDelay) {
  if (rawDelay === void 0)
    return { skip: false, delayMs: DEFAULT_INITIAL_DELAY_MS };
  if (rawDelay === -1) return { skip: true };
  if (rawDelay < 0) {
    return { skip: false, delayMs: DEFAULT_INITIAL_DELAY_MS, fallback: true };
  }
  return { skip: false, delayMs: rawDelay };
}

// src/index-service.ts
import { Worker } from "node:worker_threads";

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
import { mkdirSync as mkdirSync2, statSync as statSync2 } from "node:fs";
import { join as join4 } from "node:path";

// src/parser.ts
import { readFileSync as readFileSync3, readdirSync as readdirSync2, existsSync as existsSync3, openSync, readSync, closeSync } from "node:fs";
import { join as join3, basename as basename2, dirname as dirname3 } from "node:path";

// src/sources/agy.ts
import {
  existsSync as existsSync2,
  readdirSync,
  readFileSync as readFileSync2,
  statSync
} from "node:fs";
import { homedir as homedir3 } from "node:os";
import { basename, delimiter, dirname as dirname2, join as join2, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { fileURLToPath } from "node:url";

// src/utils.ts
import { homedir as homedir2 } from "node:os";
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
function formatRelativeDate(iso) {
  const then = new Date(iso).getTime();
  const now = Date.now();
  const diffMs = now - then;
  if (diffMs < 0) return "just now";
  const minutes = Math.floor(diffMs / 6e4);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  if (days === 1) return "1d ago";
  if (days < 7) return `${days}d ago`;
  if (days < 14) return "last week";
  const weeks = Math.floor(days / 7);
  if (weeks < 5) return `${weeks}w ago`;
  const months = Math.floor(days / 30);
  return months <= 1 ? "last month" : `${months}mo ago`;
}
function pathToSlug(cwd) {
  const home = homedir2();
  const rel = cwd.startsWith(home) ? cwd.slice(home.length + 1) : cwd;
  return rel.replace(/\//g, "-");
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
  return process.env.HOME || homedir3();
}
function expandHome(p) {
  const home = currentHome();
  if (p === "~") return home;
  if (p.startsWith("~/")) return join2(home, p.slice(2));
  return p;
}
function cleanLine(line) {
  return line.replace(/^\uFEFF/, "").trim();
}
function getDefaultAntigravityDirs() {
  const home = currentHome();
  return [
    join2(home, ".gemini", "antigravity-cli", "brain"),
    join2(home, ".gemini", "antigravity", "brain")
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
  const logsDir = dirname2(file);
  const sysGenDir = dirname2(logsDir);
  return basename(file) === "transcript.jsonl" && basename(logsDir) === "logs" && basename(sysGenDir) === ".system_generated";
}
function agySessionIdFromPath(file) {
  if (!isAgyTranscriptPath(file)) return null;
  const id = basename(dirname2(dirname2(dirname2(file))));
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
  const dbPath = join2(dirname2(resolve(brainRoot)), "conversation_summaries.db");
  if (!existsSync2(dbPath)) return out;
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
  const brainRoot = dirname2(dirname2(dirname2(dirname2(resolve(file)))));
  const dbPath = join2(dirname2(brainRoot), "conversation_summaries.db");
  if (!existsSync2(dbPath)) return null;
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
    if (!existsSync2(brainRoot)) continue;
    const candidates = [];
    try {
      for (const entry of readdirSync(brainRoot, { withFileTypes: true })) {
        if (!entry.isDirectory()) continue;
        const transcriptPath = join2(
          brainRoot,
          entry.name,
          ".system_generated",
          "logs",
          "transcript.jsonl"
        );
        if (existsSync2(transcriptPath)) {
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
    const d = dirname2(p);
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
    raw = readFileSync2(file, "utf8");
  } catch {
    return null;
  }
  const entries = parseAgyLines(raw);
  if (entries.length === 0 || !isAgyTranscriptContent(entries)) return null;
  const meta = options?.hasAgyMeta ? options.agyMeta ?? null : options?.agyMeta !== void 0 ? options.agyMeta : loadAgyMetadataForFile(file);
  const id = agySessionIdFromPath(file) ?? (meta?.conversationId || basename(dirname2(file)) || basename(file));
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
var PRIORITY_ARG_KEYS = [
  "Path",
  "TargetFile",
  "CommandLine",
  "query",
  "Action",
  "Prompt",
  "Recipient",
  "Message"
];
function summarizeAgyArgs(rawArgs) {
  const args = unwrapArgsObject(rawArgs);
  if (!args) return "";
  const entries = Object.entries(args).sort(([a], [b]) => {
    const ai = PRIORITY_ARG_KEYS.indexOf(a);
    const bi = PRIORITY_ARG_KEYS.indexOf(b);
    if (ai !== -1 && bi !== -1) return ai - bi;
    if (ai !== -1) return -1;
    if (bi !== -1) return 1;
    return 0;
  });
  const parts = [];
  for (const [key, rawVal] of entries) {
    const val = unwrapAgyArg(rawVal);
    if (typeof val === "string") {
      parts.push(`${key}="${val.length > 60 ? val.slice(0, 60) + "\u2026" : val}"`);
    } else {
      parts.push(`${key}=${JSON.stringify(val)?.slice(0, 40)}`);
    }
  }
  return parts.join(", ");
}
function readAgyConversation(file, options) {
  const offset = options?.offset ?? 0;
  const limit = options?.limit ?? 50;
  const includeTools = options?.includeTools ?? false;
  let raw;
  try {
    raw = readFileSync2(file, "utf8");
  } catch (err) {
    return `Error reading session: ${err.message}`;
  }
  const entries = parseAgyLines(raw);
  const meta = loadAgyMetadataForFile(file);
  const id = agySessionIdFromPath(file) ?? (meta?.conversationId || basename(file));
  let firstTimestamp = "";
  const seenFiles = [];
  for (const entry of entries) {
    if (!firstTimestamp && typeof entry.created_at === "string" && entry.created_at) {
      firstTimestamp = entry.created_at;
    }
    if (entry.type === "PLANNER_RESPONSE" && Array.isArray(entry.tool_calls)) {
      for (const tc of entry.tool_calls) {
        if (!tc || typeof tc !== "object") continue;
        if (tc.name === "read_file" || tc.name === "edit_file" || tc.name === "write_file") {
          const p = readToolStringArg(unwrapArgsObject(tc.args), ["Path", "TargetFile"]);
          if (p) seenFiles.push(p);
        }
      }
    }
  }
  const cwd = resolveAgyCwd(meta, seenFiles, []);
  const name = meta?.title?.trim() ? meta.title.trim() : "";
  const conversationEntries = entries.filter((e) => {
    if (e.type === "USER_INPUT" || e.type === "PLANNER_RESPONSE" || e.type === "CHECKPOINT") {
      return true;
    }
    if (includeTools && (e.type === "GENERIC" || e.type === "SYSTEM_MESSAGE")) {
      return true;
    }
    return false;
  });
  const total = conversationEntries.length;
  const page = conversationEntries.slice(offset, offset + limit);
  const output = [];
  output.push(
    [
      `Session: ${id}${name ? ` (${name})` : ""}`,
      `Source: agy`,
      `Started: ${firstTimestamp}`,
      `CWD: ${cwd}`,
      `Total entries: ${total} (showing ${total === 0 ? 0 : offset + 1}-${Math.min(offset + limit, total)})`,
      "---"
    ].join("\n")
  );
  for (const entry of page) {
    const ts = entry.created_at ? new Date(entry.created_at).toLocaleString() : "";
    switch (entry.type) {
      case "USER_INPUT": {
        const text = extractAgyUserRequest(entry.content ?? "");
        output.push(`
**User** (${ts}):
${text}`);
        break;
      }
      case "PLANNER_RESPONSE": {
        const text = typeof entry.content === "string" ? entry.content : "";
        const model = entry.model ? ` [${entry.model}]` : "";
        output.push(`
**Assistant**${model} (${ts}):${text ? `
${text}` : ""}`);
        if (Array.isArray(entry.tool_calls) && entry.tool_calls.length > 0) {
          const callList = entry.tool_calls.filter((c) => c && typeof c.name === "string" && c.name).map((c) => `  \u2192 ${c.name}(${summarizeAgyArgs(c.args)})`).join("\n");
          if (callList) output.push(callList);
        }
        break;
      }
      case "CHECKPOINT": {
        const summary = typeof entry.content === "string" && entry.content ? entry.content.slice(0, 1e3) : "(no summary)";
        output.push(`
--- [Compaction Summary] (${ts}) ---
${summary}`);
        break;
      }
      case "GENERIC": {
        if (!includeTools) break;
        const text = typeof entry.content === "string" ? entry.content : "";
        const truncated = text.length > 500 ? text.slice(0, 500) + "\u2026" : text;
        output.push(`
  **Tool Output** (${ts}):
  ${truncated}`);
        break;
      }
      case "SYSTEM_MESSAGE": {
        if (!includeTools) break;
        const text = typeof entry.content === "string" ? entry.content : "";
        const truncated = text.length > 1e3 ? text.slice(0, 1e3) + "\u2026" : text;
        output.push(`
**System** (${ts}):
${truncated}`);
        break;
      }
    }
  }
  if (offset + limit < total) {
    output.push(
      `
--- ${total - offset - limit} more entries. Use offset=${offset + limit} to continue. ---`
    );
  }
  return output.join("\n");
}

// src/parser.ts
function getDefaultSessionDir() {
  return process.env.PI_SESSION_DIR || join3(process.env.HOME || "~", ".pi", "agent", "sessions");
}
function getDefaultArchiveDir() {
  return process.env.PI_SESSION_ARCHIVE_DIR || join3(process.env.HOME || "~", ".pi", "agent", "sessions-archive");
}
function discoverSessionFiles(extraSessionDirs = [], extraArchiveDirs = [], sessionDir, archiveDir, sourceOptions) {
  const sDirs = [sessionDir ?? getDefaultSessionDir(), ...extraSessionDirs];
  const aDirs = [archiveDir ?? getDefaultArchiveDir(), ...extraArchiveDirs];
  const results = [];
  for (const dir of sDirs) {
    if (!existsSync3(dir)) continue;
    for (const entry of walkJsonl(dir)) {
      results.push({ file: entry, archived: false, source: "pi" });
    }
  }
  for (const dir of aDirs) {
    if (!existsSync3(dir)) continue;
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
      const full = join3(dir, entry.name);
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
    raw = readFileSync3(file, "utf8");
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
  const parentDir = basename2(dirname3(file));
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
    mkdirSync2(indexDir, { recursive: true });
    this.dbPath = join4(indexDir, "sessions-fts.db");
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
import { readFileSync as readFileSync4, writeFileSync as writeFileSync2, existsSync as existsSync4, mkdirSync as mkdirSync3, renameSync, statSync as statSync3 } from "node:fs";
import { join as join5 } from "node:path";
import { DatabaseSync as DatabaseSync4 } from "node:sqlite";
var FtsSide = class {
  db;
  constructor(indexDir) {
    assertFts5Available();
    this.db = new DatabaseSync4(join5(indexDir, "hybrid-fts.db"));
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
    mkdirSync3(indexDir, { recursive: true });
    this.indexPath = join5(indexDir, "session-index.json");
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
    if (!existsSync4(this.indexPath)) return;
    try {
      const raw = readFileSync4(this.indexPath, "utf8");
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
    writeFileSync2(tmp, JSON.stringify(this.data), "utf8");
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
function spawnIndexWorker(workerFile, options, onCrash) {
  const worker = new Worker(workerFile, { workerData: options, stdout: true, stderr: true });
  worker.stdout.resume();
  let stderrTail = "";
  worker.stderr.on("data", (chunk) => {
    stderrTail = (stderrTail + chunk.toString()).slice(-1e3);
  });
  let nextId = 1;
  let dead = null;
  let closing = false;
  const pending = /* @__PURE__ */ new Map();
  const die = (err) => {
    if (dead) return;
    dead = err;
    for (const p of pending.values()) p.reject(err);
    pending.clear();
    if (!closing) onCrash(err);
  };
  worker.on("message", (reply) => {
    const p = pending.get(reply.id);
    if (!p) return;
    if (reply.type === "progress") p.callbacks?.onProgress?.(reply.msg);
    else if (reply.type === "notice") p.callbacks?.onError?.(reply.msg);
    else {
      pending.delete(reply.id);
      if (reply.type === "result") p.resolve(reply.value);
      else p.reject(new Error(reply.message));
    }
  });
  worker.on("error", die);
  worker.on("exit", (code) => {
    const detail = stderrTail.trim().split("\n").filter(Boolean).pop();
    die(new Error(`index worker exited with code ${code}${detail ? `: ${detail}` : ""}`));
  });
  const call = (op, args = [], callbacks) => new Promise((resolve3, reject) => {
    if (dead) return reject(dead);
    const id = nextId++;
    pending.set(id, { resolve: resolve3, reject, callbacks });
    worker.postMessage({ id, op, args });
  });
  return {
    load: () => call("load"),
    sync: (callbacks) => call("sync", [], callbacks),
    rebuild: (callbacks) => call("rebuild", [], callbacks),
    search: (query, limit, project, source) => call("search", [query, limit, project, source]),
    list: (filters) => call("list", [filters]),
    get: (fileOrId) => call("get", [fileOrId]),
    size: () => call("size"),
    async close() {
      closing = true;
      await worker.terminate();
    }
  };
}

// src/refresher.ts
var Refresher = class {
  constructor(sync, now = Date.now) {
    this.sync = sync;
    this.now = now;
  }
  sync;
  now;
  inflight = null;
  /** Start time of the last successful sync; null before the first one. */
  lastSuccessAt = null;
  /** Run a sync, or join the one in flight. */
  run(callbacks) {
    if (this.inflight) return this.inflight;
    const startedAt = this.now();
    const run = this.sync(callbacks).then((result) => {
      this.lastSuccessAt = startedAt;
      return result;
    });
    this.inflight = run;
    run.then(
      () => this.clear(run),
      () => this.clear(run)
    );
    return run;
  }
  isStale(maxAgeMs) {
    return this.lastSuccessAt === null || this.now() - this.lastSuccessAt >= maxAgeMs;
  }
  /**
   * Refresh when the last successful sync is at least `maxAgeMs` old. Waits
   * at most `waitCapMs`; on "timeout" the sync keeps running in the
   * background and the caller answers from the index as it is.
   */
  async refreshIfStale(maxAgeMs, waitCapMs) {
    if (!this.isStale(maxAgeMs)) return "fresh";
    let timer;
    const cap = new Promise((resolve3) => {
      timer = setTimeout(() => resolve3("timeout"), waitCapMs);
    });
    try {
      return await Promise.race([
        this.run().then(
          () => "refreshed",
          () => "failed"
        ),
        cap
      ]);
    } finally {
      clearTimeout(timer);
    }
  }
  clear(run) {
    if (this.inflight === run) this.inflight = null;
  }
};

// src/tools.ts
import { realpathSync } from "node:fs";
import { homedir as homedir4 } from "node:os";
import { join as join6, resolve as resolve2, sep } from "node:path";

// src/reader.ts
import { readFileSync as readFileSync5 } from "node:fs";
function readSessionConversation(file, options) {
  if (isAgyTranscriptPath(file)) {
    return readAgyConversation(file, options);
  }
  const offset = options?.offset ?? 0;
  const limit = options?.limit ?? 50;
  const includeTools = options?.includeTools ?? false;
  let raw;
  try {
    raw = readFileSync5(file, "utf8");
  } catch (err) {
    return `Error reading session: ${err.message}`;
  }
  const lines = raw.trim().split("\n");
  const entries = [];
  let header = null;
  for (const line of lines) {
    const cleaned = line.replace(/^\uFEFF/, "").trim();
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
  if (!header && isAgyTranscriptContent(entries)) {
    return readAgyConversation(file, options);
  }
  const conversationEntries = entries.filter((e) => {
    if (e.type === "message") {
      const role = e.message?.role;
      if (role === "user") return true;
      if (role === "assistant") return true;
      if (role === "toolResult" && includeTools) return true;
      return false;
    }
    if (e.type === "compaction") return true;
    if (e.type === "branch_summary") return true;
    if (e.type === "session_info") return true;
    if (e.type === "model_change") return true;
    return false;
  });
  const total = conversationEntries.length;
  const page = conversationEntries.slice(offset, offset + limit);
  const output = [];
  if (header) {
    output.push(
      `Session: ${header.id}
Started: ${header.timestamp}
CWD: ${header.cwd}`
    );
    output.push(`Total entries: ${total} (showing ${offset + 1}-${Math.min(offset + limit, total)})`);
    output.push("---");
  }
  for (const entry of page) {
    const ts = entry.timestamp ? new Date(entry.timestamp).toLocaleString() : "";
    switch (entry.type) {
      case "message": {
        const msg = entry.message;
        if (msg.role === "user") {
          const text = extractText(msg.content);
          output.push(`
**User** (${ts}):
${text}`);
        } else if (msg.role === "assistant") {
          const text = extractAssistantText(msg.content);
          const model = msg.model ? ` [${msg.provider}/${msg.model}]` : "";
          output.push(`
**Assistant**${model} (${ts}):
${text}`);
          if (Array.isArray(msg.content)) {
            const calls = msg.content.filter(
              (b) => b.type === "toolCall"
            );
            if (calls.length > 0) {
              const callList = calls.map(
                (c) => `  \u2192 ${c.name}(${summarizeArgs(c.arguments)})`
              ).join("\n");
              output.push(callList);
            }
          }
        } else if (msg.role === "toolResult" && includeTools) {
          const text = extractText(msg.content);
          const truncated = text.length > 500 ? text.slice(0, 500) + "\u2026" : text;
          const err = msg.isError ? " \u274C" : "";
          output.push(
            `
  **${msg.toolName}** result${err} (${ts}):
  ${truncated}`
          );
        }
        break;
      }
      case "compaction":
        output.push(
          `
--- Compaction (${ts}) ---
${entry.summary?.slice(0, 1e3) ?? "(no summary)"}`
        );
        break;
      case "branch_summary":
        output.push(
          `
--- Branch Summary (${ts}) ---
${entry.summary?.slice(0, 500) ?? "(no summary)"}`
        );
        break;
      case "model_change":
        output.push(
          `
*Model changed to ${entry.provider}/${entry.modelId}* (${ts})`
        );
        break;
      case "session_info":
        output.push(`
*Session renamed to: ${entry.name}* (${ts})`);
        break;
    }
  }
  if (offset + limit < total) {
    output.push(
      `
--- ${total - offset - limit} more entries. Use offset=${offset + limit} to continue. ---`
    );
  }
  return output.join("\n");
}
function extractText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content.filter((b) => b.type === "text").map((b) => b.text).join("\n");
  }
  return "";
}
function extractAssistantText(content) {
  if (!Array.isArray(content)) return String(content ?? "");
  return content.filter((b) => b.type === "text").map((b) => b.text).join("\n");
}
function summarizeArgs(args) {
  if (!args) return "";
  const parts = [];
  for (const [key, val] of Object.entries(args)) {
    if (typeof val === "string") {
      parts.push(`${key}="${val.length > 60 ? val.slice(0, 60) + "\u2026" : val}"`);
    } else {
      parts.push(`${key}=${JSON.stringify(val)?.slice(0, 40)}`);
    }
  }
  return parts.join(", ");
}

// src/tools.ts
var WARMING_NOTE = "Note: session index warming (initial sync still running), so results may be incomplete.";
var REFRESH_PENDING_NOTE = "Note: session index refresh still running, so the newest sessions may be missing.";
function currentHome2() {
  return process.env.HOME || homedir4();
}
function expandHome2(p) {
  const home = currentHome2();
  if (p === "~") return home;
  if (p.startsWith("~/")) return join6(home, p.slice(2));
  return p;
}
function formatDisplayPath(filePath) {
  const home = process.env.HOME || "";
  if (home && filePath.startsWith(home)) {
    return "~" + filePath.slice(home.length);
  }
  return filePath;
}
function textResult(text, details = {}, isError = false) {
  const out = {
    content: [{ type: "text", text }],
    details
  };
  if (isError) out.isError = true;
  return out;
}
function parseOptionalSource(raw) {
  if (raw === void 0) return { ok: true, value: void 0 };
  if (raw === "pi" || raw === "agy") return { ok: true, value: raw };
  return { ok: false, message: `Invalid source "${String(raw)}": expected "pi" or "agy".` };
}
function clampInt(raw, fallback, min, max) {
  if (typeof raw !== "number" || !Number.isFinite(raw)) return fallback;
  return Math.max(min, Math.min(Math.floor(raw), max));
}
function getAllowedSessionRoots(config) {
  const home = currentHome2();
  const candidates = [
    join6(home, ".pi", "agent", "sessions"),
    join6(home, ".pi", "agent", "sessions-archive"),
    ...process.env.PI_SESSION_DIR ? [process.env.PI_SESSION_DIR] : [],
    ...process.env.PI_SESSION_ARCHIVE_DIR ? [process.env.PI_SESSION_ARCHIVE_DIR] : [],
    ...config?.sessionDir ? [config.sessionDir] : [],
    ...config?.archiveDir ? [config.archiveDir] : [],
    ...config?.extraSessionDirs ?? [],
    ...config?.extraArchiveDirs ?? [],
    ...resolveAntigravityDirs({
      antigravityDirs: config?.antigravityDirs,
      antigravityEnabled: config?.antigravityEnabled,
      sessionDir: config?.sessionDir
    })
  ];
  const seen = /* @__PURE__ */ new Set();
  const roots = [];
  for (const dir of candidates) {
    const trimmed = dir.trim();
    if (!trimmed) continue;
    const abs = resolve2(expandHome2(trimmed));
    if (seen.has(abs)) continue;
    seen.add(abs);
    roots.push(abs);
  }
  return roots;
}
function isWithinDir(target, root) {
  if (target === root) return true;
  const prefix = root.endsWith(sep) ? root : root + sep;
  return target.startsWith(prefix);
}
function isPathWithinAllowedRoots(filePath, allowedRoots) {
  const resolvedRoots = allowedRoots.map((r) => resolve2(r));
  const realRoots = resolvedRoots.map((r) => {
    try {
      return realpathSync(r);
    } catch {
      return r;
    }
  });
  const resolvedPath = resolve2(filePath);
  try {
    const realPath = realpathSync(resolvedPath);
    return realRoots.some((root) => isWithinDir(realPath, root));
  } catch {
    return resolvedRoots.some((root) => isWithinDir(resolvedPath, root));
  }
}
async function executeSessionSearch(params, ctx) {
  if (typeof params.query !== "string" || !params.query.trim()) {
    return textResult("Invalid arguments: `query` must be a non-empty string.", {}, true);
  }
  if (params.project !== void 0 && typeof params.project !== "string") {
    return textResult("Invalid arguments: `project` must be a string.", {}, true);
  }
  const sourceRes = parseOptionalSource(params.source);
  if (!sourceRes.ok) return textResult(sourceRes.message, {}, true);
  const index = ctx.getUsableIndex();
  if (typeof index === "string") {
    return textResult(index, {}, index.startsWith("Session index unavailable"));
  }
  const refreshNote = await ctx.refreshBeforeAnswer();
  const warming = ctx.isWarming();
  const note = warming ? `${WARMING_NOTE}

` : refreshNote;
  const limit = clampInt(params.limit, 10, 1, 25);
  const query = params.query;
  const project = params.project;
  const source = sourceRes.value;
  const indexSize = await index.size();
  if (indexSize === 0) {
    return textResult(
      warming ? "Session index warming: no sessions indexed yet. Try again in a moment." : "Session index is empty."
    );
  }
  const results = await index.search(query, limit, project, source);
  if (results.length === 0) {
    const scopeParts2 = [
      project ? `project "${project}"` : "",
      source ? `source "${source}"` : ""
    ].filter(Boolean);
    const scope = scopeParts2.length > 0 ? ` in ${scopeParts2.join(", ")}` : "";
    return textResult(`${note}No relevant sessions found for: "${query}"${scope}`);
  }
  const output = results.map((r, i) => {
    const sSource = r.session.source ?? "pi";
    const score = (r.score * 100).toFixed(1);
    const displayFile = formatDisplayPath(r.session.file);
    return [
      `### ${i + 1}. [${sSource}] ${r.session.name || truncate2(r.session.firstUserMessage, 80)} (${score}% match)`,
      `File: ${displayFile}`,
      `ID: ${r.session.id}`,
      `Source: ${sSource}`,
      `Date: ${r.session.startedAt.split("T")[0]} | CWD: ${r.session.cwd}`,
      r.summary
    ].join("\n");
  }).join("\n\n---\n\n");
  const scopeParts = [
    project ? `scoped to "${project}"` : "",
    source ? `source=${source}` : ""
  ].filter(Boolean);
  const scopeNote = scopeParts.length > 0 ? ` ${scopeParts.join(" ")}` : "";
  const header = `${note}Found ${results.length} sessions for "${query}"${scopeNote} (${indexSize} sessions indexed):

`;
  return textResult(header + output, {
    resultCount: results.length,
    indexSize,
    project,
    source,
    warming
  });
}
async function executeSessionList(params, ctx) {
  if (params.project !== void 0 && typeof params.project !== "string") {
    return textResult("Invalid arguments: `project` must be a string.", {}, true);
  }
  if (params.after !== void 0 && typeof params.after !== "string") {
    return textResult("Invalid arguments: `after` must be an ISO date string.", {}, true);
  }
  if (params.before !== void 0 && typeof params.before !== "string") {
    return textResult("Invalid arguments: `before` must be an ISO date string.", {}, true);
  }
  if (params.archived !== void 0 && typeof params.archived !== "boolean") {
    return textResult("Invalid arguments: `archived` must be a boolean.", {}, true);
  }
  const sourceRes = parseOptionalSource(params.source);
  if (!sourceRes.ok) return textResult(sourceRes.message, {}, true);
  const index = ctx.getUsableIndex();
  if (typeof index === "string") {
    return textResult(index, {}, index.startsWith("Session index unavailable"));
  }
  const refreshNote = await ctx.refreshBeforeAnswer();
  const warming = ctx.isWarming();
  const note = warming ? `${WARMING_NOTE}

` : refreshNote;
  const indexSize = await index.size();
  if (indexSize === 0) {
    return textResult(
      warming ? "Session index warming: no sessions indexed yet. Try again in a moment." : "Session index is empty."
    );
  }
  const limit = clampInt(params.limit, 20, 1, 50);
  const sessions = await index.list({
    project: params.project,
    after: params.after,
    before: params.before,
    archived: params.archived,
    source: sourceRes.value,
    limit
  });
  if (sessions.length === 0) {
    return textResult(`${note}No sessions match the filters.`);
  }
  const output = sessions.map((s, i) => {
    const sSource = s.source ?? "pi";
    const name = s.name || truncate2(s.firstUserMessage, 60);
    const date = s.startedAt.split("T")[0];
    const tools = s.toolCalls.slice(0, 3).map((t) => t.name).join(", ");
    const arch = s.archived ? " (archived)" : "";
    const displayFile = formatDisplayPath(s.file);
    return `${i + 1}. [${sSource}] **${name}** \u2014 ${date}${arch}
   ID: ${s.id} | CWD: ${s.cwd} | ${s.userMessageCount} msgs | Tools: ${tools}
   File: ${displayFile}`;
  }).join("\n\n");
  const header = `${note}${sessions.length} sessions (${indexSize} total indexed):

`;
  return textResult(header + output, { resultCount: sessions.length, warming });
}
async function executeSessionRead(params, ctx) {
  if (typeof params.session !== "string" || !params.session.trim()) {
    return textResult("Invalid arguments: `session` must be a non-empty string.", {}, true);
  }
  if (params.include_tools !== void 0 && typeof params.include_tools !== "boolean") {
    return textResult("Invalid arguments: `include_tools` must be a boolean.", {}, true);
  }
  let filePath = params.session;
  if (!filePath.endsWith(".jsonl") && !filePath.includes("/") && !filePath.includes("\\")) {
    const index = ctx.getUsableIndex();
    if (typeof index === "string") {
      return textResult(index, {}, index.startsWith("Session index unavailable"));
    }
    const refreshNote = await ctx.refreshBeforeAnswer();
    const entry = await index.get(filePath);
    if (entry) {
      filePath = entry.session.file;
    } else {
      const pending = ctx.isWarming() ? WARMING_NOTE : refreshNote.trim();
      const note = pending ? `

${pending}` : "";
      return textResult(
        `Session not found: "${params.session}". Use session_search or session_list to find the session file path.${note}`,
        {},
        true
      );
    }
  }
  filePath = expandHome2(filePath);
  const allowedRoots = ctx.getAllowedRoots();
  if (!isPathWithinAllowedRoots(filePath, allowedRoots)) {
    return textResult(
      `Access denied: path "${filePath}" is outside the allowed session directories.`,
      {},
      true
    );
  }
  const offset = clampInt(params.offset, 0, 0, Number.MAX_SAFE_INTEGER);
  const limit = clampInt(params.limit, 50, 1, 100);
  const includeTools = params.include_tools ?? false;
  const output = readSessionConversation(filePath, {
    offset,
    limit,
    includeTools
  });
  return textResult(output, { file: filePath }, output.startsWith("Error reading session:"));
}

// src/subagent-share.ts
var SUBAGENT_SESSION_IDS = /* @__PURE__ */ Symbol.for("pi.subagentSessionIds");
var MAIN_TOOL_CONTEXT = /* @__PURE__ */ Symbol.for("pi-session-search.mainToolContext");
var slots = () => globalThis;
function isSubagentSession(sessionId) {
  return sessionId !== void 0 && slots()[SUBAGENT_SESSION_IDS]?.has(sessionId) === true;
}
function publishMainToolContext(context) {
  slots()[MAIN_TOOL_CONTEXT] = context;
  return () => {
    if (slots()[MAIN_TOOL_CONTEXT] === context) delete slots()[MAIN_TOOL_CONTEXT];
  };
}
function mainToolContext() {
  return slots()[MAIN_TOOL_CONTEXT];
}
var NO_MAIN_INDEX = "Session index unavailable: the main session has no open index.";
function forwardingToolContext() {
  return {
    getUsableIndex: () => mainToolContext()?.getUsableIndex() ?? NO_MAIN_INDEX,
    isWarming: () => mainToolContext()?.isWarming() ?? false,
    refreshBeforeAnswer: async () => await mainToolContext()?.refreshBeforeAnswer() ?? "",
    getAllowedRoots: () => mainToolContext()?.getAllowedRoots() ?? []
  };
}

// src/index.ts
import { existsSync as existsSync5 } from "node:fs";
import { fileURLToPath as fileURLToPath2 } from "node:url";
var INDEX_WORKER_FILE = fileURLToPath2(new URL("../dist/index-worker.js", import.meta.url));
var PRIMER_WAIT_MS = 1e3;
var useIndexWorker = true;
var indexWorkerFile = INDEX_WORKER_FILE;
function _setIndexWorkerEnabled(enabled, file = INDEX_WORKER_FILE) {
  useIndexWorker = enabled;
  indexWorkerFile = file;
}
function withReloadHint(cause) {
  return `${cause.replace(/\.$/, "")}. Run /reload to restart indexing.`;
}
function isChildProcess() {
  const depth = Number(process.env.PI_SUBAGENT_DEPTH);
  if (depth > 0) return true;
  if (!process.stdin.isTTY) return true;
  return false;
}
function index_default(pi) {
  let sessionIndex = null;
  let indexState = "off";
  let indexError = "";
  let currentConfig = null;
  let syncTimer = null;
  let sessionCwd;
  let refresher = null;
  let syncMode = "on-demand";
  let staleAfterMs = DEFAULT_STALE_AFTER_MS;
  let withdrawToolContext = null;
  const pendingTimers = /* @__PURE__ */ new Set();
  let shuttingDown = false;
  function scheduleTimer(fn, ms) {
    const handle = setTimeout(() => {
      pendingTimers.delete(handle);
      if (!shuttingDown) fn();
    }, ms);
    pendingTimers.add(handle);
    return handle;
  }
  function ctxLive(ctx) {
    if (shuttingDown) return false;
    try {
      void ctx.hasUI;
      return true;
    } catch {
      void shutdown();
      return false;
    }
  }
  function backgroundUi(ctx, call) {
    if (!ctxLive(ctx)) return;
    try {
      call(ctx.ui);
    } catch {
    }
  }
  function backgroundStatus(ctx, text) {
    backgroundUi(ctx, (u) => u.setStatus("session-search", text));
  }
  function backgroundNotify(ctx, message, level) {
    backgroundUi(ctx, (u) => u.notify(message, level));
  }
  function usableIndex() {
    if (indexState === "failed") return `Session index unavailable: ${indexError}`;
    if (!sessionIndex || indexState === "off" || indexState === "loading") {
      return "Session index warming (loading the saved index). Try again in a moment.";
    }
    return sessionIndex;
  }
  async function refreshBeforeAnswer() {
    if (syncMode !== "on-demand" || !refresher || indexState !== "ready") return "";
    const outcome = await refresher.refreshIfStale(staleAfterMs, ON_DEMAND_WAIT_MS);
    return outcome === "timeout" ? `${REFRESH_PENDING_NOTE}

` : "";
  }
  async function injectPrimer(index, ctx) {
    try {
      const alreadyInjected = ctx.sessionManager.getEntries().some(
        (e) => e.type === "custom_message" && e.customType === "pi-session-search-primer"
      );
      if (alreadyInjected) return;
      const cwd = sessionCwd || "";
      const projectSlug = cwd ? pathToSlug(cwd) : void 0;
      let sessions = await index.list({ project: projectSlug, limit: 5 });
      if (sessions.length === 0 && projectSlug) {
        sessions = await index.list({ limit: 5 });
      }
      if (sessions.length === 0 || shuttingDown) return;
      const lines = sessions.map((s) => {
        const name = s.name || truncate2(s.firstUserMessage, 80);
        const date = s.startedAt.split("T")[0];
        const rel = formatRelativeDate(s.startedAt);
        const displayCwd = s.cwd.replace(process.env.HOME || "", "~").slice(0, 60);
        const msgs = `${s.userMessageCount} user, ${s.assistantMessageCount} assistant`;
        const mode = s.models[0] ? ` Mode: ${s.models[0].split("/").pop()}` : "";
        return `- **${rel}**: **${name}** (${date}) Project: ${s.projectSlug} | CWD: ${displayCwd} Messages: ${msgs}${mode}`;
      });
      const primer = `## Recent Sessions (this project)
${lines.join("\n")}
`;
      const trimmed = primer.length > 1500 ? primer.slice(0, 1500) + "\n" : primer;
      pi.sendMessage(
        {
          customType: "pi-session-search-primer",
          content: trimmed,
          display: false,
          details: { sessionCount: sessions.length }
        },
        { triggerTurn: false }
      );
    } catch {
    }
  }
  pi.on("session_start", async (_event, ctx) => {
    if (isSubagentSession(ctx.sessionManager.getSessionId?.())) {
      toolCtx = forwardingToolContext();
      return;
    }
    sessionCwd = ctx.cwd;
    try {
      currentConfig = loadConfig(sessionCwd);
    } catch (err) {
      ctx.ui.notify(`session-search: ${err.message}`, "warning");
    }
    let syncAction = resolveSyncAction(currentConfig?.sync?.interval);
    const staleAction = resolveStaleAfter(currentConfig?.sync?.staleAfter);
    staleAfterMs = staleAction.staleAfterMs;
    if (staleAction.fallback) {
      ctx.ui.notify(
        `session-search: invalid sync.staleAfter, falling back to ${DEFAULT_STALE_AFTER_MS / 1e3}s`,
        "warning"
      );
    }
    let initialAction = resolveInitialSyncAction(currentConfig?.sync?.initialDelay);
    if (currentConfig?.sync?.disableForChild && isChildProcess()) {
      syncAction = { mode: "disabled" };
      initialAction = { skip: true };
      ctx.ui.notify("session-search: sync auto-disabled (child process detected)", "info");
    }
    withdrawToolContext = publishMainToolContext(ownToolCtx);
    const primerDone = startIndex(currentConfig, ctx, syncAction, initialAction);
    if (currentConfig?.primer?.enabled === false) return;
    await Promise.race([
      primerDone,
      new Promise((r) => setTimeout(r, PRIMER_WAIT_MS).unref())
    ]);
  });
  function notifySyncError(ctx) {
    return (msg) => backgroundNotify(ctx, `session-search: ${msg}`, "warning");
  }
  function formatChanges(r, movedLabel = " moved") {
    const parts = [];
    if (r.added) parts.push(`+${r.added}`);
    if (r.updated) parts.push(`~${r.updated}`);
    if (r.removed) parts.push(`-${r.removed}`);
    if (r.moved) parts.push(`\u2197${r.moved}${movedLabel}`);
    return parts.join(" ");
  }
  function openIndex(options, ctx) {
    if (!useIndexWorker || !existsSync5(indexWorkerFile)) return createIndexService(options);
    return spawnIndexWorker(indexWorkerFile, options, (err) => {
      indexState = "failed";
      indexError = withReloadHint(err.message);
      if (syncTimer) clearInterval(syncTimer);
      syncTimer = null;
      backgroundNotify(ctx, `session-search: ${indexError}`, "error");
    });
  }
  async function startIndex(config, ctx, syncAction, initialAction) {
    try {
      indexState = "loading";
      const index = openIndex(
        {
          indexDir: getIndexDir(sessionCwd),
          extraSessionDirs: config?.extraSessionDirs ?? [],
          extraArchiveDirs: config?.extraArchiveDirs ?? [],
          sessionDir: config?.sessionDir,
          archiveDir: config?.archiveDir,
          antigravityDirs: config?.antigravityDirs,
          antigravityEnabled: config?.antigravityEnabled,
          includeSubagents: config?.includeSubagents,
          embedder: config?.embedder,
          fusion: config?.fusion
        },
        ctx
      );
      sessionIndex = index;
      const sync = new Refresher((callbacks) => index.sync(callbacks));
      refresher = sync;
      await new Promise((r) => setImmediate(r));
      if (shuttingDown) return;
      await index.load();
      if (shuttingDown) return;
      indexState = "warming";
      if (config?.primer?.enabled !== false) {
        await injectPrimer(index, ctx);
      }
      if (shuttingDown) return;
      scheduleSyncs(index, sync, ctx, syncAction, initialAction);
    } catch (err) {
      if (indexState !== "failed") {
        indexState = "failed";
        indexError = err.message;
        backgroundNotify(ctx, `session-search init failed: ${err.message}`, "error");
      }
      void sessionIndex?.close().catch(() => {
      });
      sessionIndex = null;
      refresher = null;
    }
  }
  function scheduleSyncs(index, sync, ctx, syncAction, initialAction) {
    const initAction = initialAction ?? resolveInitialSyncAction(DEFAULT_INITIAL_DELAY_MS);
    if (initAction.skip) {
      indexState = "ready";
      backgroundNotify(ctx, "session-search: initial sync skipped (set sync.initialDelay >= 0 to enable)", "info");
    } else if (initAction.fallback) {
      backgroundNotify(ctx, "session-search: invalid sync.initialDelay, falling back to immediate", "warning");
    }
    if (!initAction.skip) {
      const SYNC_TIMEOUT_MS = 6e5;
      const delayMs = initAction.delayMs ?? DEFAULT_INITIAL_DELAY_MS;
      const runSync = () => Promise.race([
        sync.run({
          onProgress: (msg) => backgroundStatus(ctx, msg),
          onError: notifySyncError(ctx)
        }),
        new Promise(
          (resolve3) => scheduleTimer(() => resolve3(null), SYNC_TIMEOUT_MS)
        )
      ]);
      const initialSync = async () => {
        try {
          const syncResult = await runSync();
          if (shuttingDown) return;
          if (syncResult === null) {
            backgroundNotify(ctx, "session-search: sync timed out (index may be stale)", "warning");
            backgroundStatus(ctx, "");
          } else {
            const changes = formatChanges(syncResult);
            if (changes) {
              const total = await index.size();
              backgroundStatus(ctx, `Sessions: ${changes} (${total} total)`);
              scheduleTimer(() => backgroundStatus(ctx, ""), 5e3);
            }
          }
        } catch (err) {
          if (shuttingDown) return;
          if (indexState !== "failed") {
            backgroundNotify(ctx, `session-search: initial sync failed: ${err.message}`, "warning");
          }
          backgroundStatus(ctx, "");
        } finally {
          if (indexState === "warming") indexState = "ready";
        }
      };
      if (delayMs > 0) scheduleTimer(() => void initialSync(), delayMs);
      else setImmediate(() => void initialSync());
    }
    const action = syncAction ?? resolveSyncAction(void 0);
    syncMode = action.mode;
    if (action.mode === "disabled") {
      backgroundNotify(
        ctx,
        "session-search: auto-sync disabled (remove sync.interval for on-demand refresh, or set it > 0 for a timer)",
        "info"
      );
    } else if (action.mode === "on-demand" && action.fallback) {
      backgroundNotify(ctx, "session-search: invalid sync.interval, falling back to on-demand refresh", "warning");
    }
    if (action.mode === "timer") {
      syncTimer = setInterval(async () => {
        if (!ctxLive(ctx) || indexState === "failed") return;
        try {
          const result = await sync.run();
          if (shuttingDown) return;
          const changes = formatChanges(result);
          if (changes) {
            const total = await index.size();
            backgroundStatus(ctx, `Sessions synced: ${changes} (${total} total)`);
            scheduleTimer(() => backgroundStatus(ctx, ""), 5e3);
          }
        } catch {
        }
      }, action.intervalMs);
    }
  }
  pi.on("session_shutdown", () => shutdown());
  async function shutdown() {
    if (shuttingDown) return;
    shuttingDown = true;
    withdrawToolContext?.();
    withdrawToolContext = null;
    if (syncTimer) {
      clearInterval(syncTimer);
      syncTimer = null;
    }
    for (const handle of pendingTimers) {
      clearTimeout(handle);
    }
    pendingTimers.clear();
    const index = sessionIndex;
    sessionIndex = null;
    refresher = null;
    await index?.close().catch(() => {
    });
  }
  pi.registerCommand("session-embeddings-setup", {
    description: "Enable semantic embeddings for hybrid search (FTS5 is always on)",
    handler: async (_args, ctx) => {
      const providerChoice = await ctx.ui.select("Embedding provider:", [
        "openai \u2014 OpenAI API (text-embedding-3-small)",
        "mistral \u2014 Mistral API (mistral-embed)",
        "bedrock \u2014 AWS Bedrock (Titan Embeddings v2)",
        "ollama \u2014 Local Ollama (nomic-embed-text)",
        "openai-compatible \u2014 Any OpenAI-compatible API"
      ]);
      if (!providerChoice) {
        ctx.ui.notify("Setup cancelled.", "info");
        return;
      }
      const providerType = providerChoice.split(" ")[0];
      let embedder;
      switch (providerType) {
        case "openai": {
          const apiKey = await ctx.ui.input(
            "OpenAI API key (or env var name):",
            process.env.OPENAI_API_KEY ? "(using OPENAI_API_KEY from env)" : ""
          );
          const model = await ctx.ui.input(
            "Model:",
            "text-embedding-3-small"
          );
          embedder = {
            type: "openai",
            apiKey: apiKey?.startsWith("(") ? void 0 : apiKey || void 0,
            model: model || "text-embedding-3-small",
            dimensions: 512
          };
          break;
        }
        case "mistral": {
          const apiKey = await ctx.ui.input(
            "Mistral API key:",
            process.env.MISTRAL_API_KEY ? "(using MISTRAL_API_KEY from env)" : ""
          );
          const model = await ctx.ui.input(
            "Model:",
            "mistral-embed"
          );
          embedder = {
            type: "mistral",
            apiKey: apiKey?.startsWith("(") ? void 0 : apiKey || void 0,
            model: model || "mistral-embed",
            dimensions: 1024
          };
          break;
        }
        case "bedrock": {
          const profile = await ctx.ui.input("AWS profile:", "default");
          const region = await ctx.ui.input("AWS region:", "us-east-1");
          const model = await ctx.ui.input(
            "Model:",
            "amazon.titan-embed-text-v2:0"
          );
          embedder = {
            type: "bedrock",
            profile: profile || "default",
            region: region || "us-east-1",
            model: model || "amazon.titan-embed-text-v2:0",
            dimensions: 512
          };
          break;
        }
        case "ollama": {
          const url = await ctx.ui.input(
            "Ollama URL:",
            "http://localhost:11434"
          );
          const model = await ctx.ui.input("Model:", "nomic-embed-text");
          embedder = {
            type: "ollama",
            url: url || "http://localhost:11434",
            model: model || "nomic-embed-text"
          };
          break;
        }
        case "openai-compatible": {
          const baseUrl = await ctx.ui.input(
            "Base URL (e.g. https://api.together.xyz):",
            ""
          );
          if (!baseUrl) {
            ctx.ui.notify("Base URL is required for openai-compatible.", "warning");
            return;
          }
          const apiKey = await ctx.ui.input("API key:", "");
          const model = await ctx.ui.input("Model:", "");
          const dims = await ctx.ui.input("Dimensions (e.g. 512, 1024):", "512");
          const sendDims = await ctx.ui.input(
            "Send dimensions parameter? (true only for models that support it):",
            "false"
          );
          embedder = {
            type: "openai-compatible",
            baseUrl: baseUrl.replace(/\/$/, ""),
            apiKey: apiKey || void 0,
            model: model || void 0,
            dimensions: parseInt(dims || "512", 10),
            sendDimensions: sendDims?.toLowerCase() === "true"
          };
          break;
        }
      }
      const extraDirs = await ctx.ui.input(
        "Extra session directories (comma-separated, optional):",
        ""
      );
      const extraArchive = await ctx.ui.input(
        "Extra archive directories (comma-separated, optional):",
        ""
      );
      saveConfig({
        embedder,
        extraSessionDirs: extraDirs ? extraDirs.split(",").map((d) => d.trim()).filter(Boolean) : void 0,
        extraArchiveDirs: extraArchive ? extraArchive.split(",").map((d) => d.trim()).filter(Boolean) : void 0
      }, sessionCwd);
      ctx.ui.notify(
        `Config saved to ${getConfigPath(sessionCwd)}. Run /reload to activate.`,
        "info"
      );
    }
  });
  pi.registerCommand("session-sync", {
    description: "Force an immediate incremental re-sync of session index",
    handler: async (_args, ctx) => {
      const index = usableIndex();
      if (typeof index === "string" || !refresher) {
        ctx.ui.notify(typeof index === "string" ? index : "Session index is not open.", "warning");
        return;
      }
      try {
        const r = await refresher.run({
          onProgress: (msg) => backgroundStatus(ctx, msg),
          onError: notifySyncError(ctx)
        });
        ctx.ui.notify(
          `Synced: ${formatChanges(r, "") || "no changes"} (${await index.size()} total)`,
          "info"
        );
        ctx.ui.setStatus("session-search", "");
      } catch (err) {
        ctx.ui.notify(`Sync failed: ${err.message}`, "error");
      }
    }
  });
  pi.registerCommand("session-reindex", {
    description: "Force full re-index of all session files",
    handler: async (_args, ctx) => {
      const index = usableIndex();
      if (typeof index === "string") {
        ctx.ui.notify(index, "warning");
        return;
      }
      ctx.ui.notify("Re-indexing sessions...", "info");
      try {
        await index.rebuild({
          onProgress: (msg) => backgroundStatus(ctx, msg),
          onError: notifySyncError(ctx)
        });
        ctx.ui.notify(
          `Re-indexed: ${await index.size()} sessions`,
          "info"
        );
        ctx.ui.setStatus("session-search", "");
      } catch (err) {
        ctx.ui.notify(`Re-index failed: ${err.message}`, "error");
      }
    }
  });
  const ownToolCtx = {
    getUsableIndex: usableIndex,
    isWarming: () => indexState === "warming",
    refreshBeforeAnswer,
    getAllowedRoots: () => getAllowedSessionRoots(currentConfig)
  };
  let toolCtx = ownToolCtx;
  pi.registerTool({
    name: "session_search",
    label: "Session Search",
    description: "Semantic and keyword search over past pi and Antigravity (agy) coding sessions. Returns summaries of the most relevant sessions for a natural language query. Use to find previous work, decisions, debugging sessions, or code changes.",
    promptSnippet: "Semantic search over past pi and Antigravity sessions \u2014 find previous work, decisions, and context by topic.",
    promptGuidelines: [
      "Use session_search to find past coding sessions relevant to the current task (e.g. 'when did we refactor the auth module', 'previous work on Lambda timeouts').",
      "Pass the optional `project` parameter to limit search to a single project \u2014 use a substring of the project path or slug (e.g. 'pi-session-search').",
      "Pass the optional `source` parameter ('pi' or 'agy') to filter by session source.",
      "Use session_list for browsing by date/project. Use session_read to dive into a specific session."
    ],
    parameters: Type.Object({
      query: Type.String({ description: "Natural language search query" }),
      project: Type.Optional(
        Type.String({
          description: "Filter by project name or path substring (matches projectSlug or cwd, same semantics as session_list)"
        })
      ),
      source: Type.Optional(
        Type.Union([Type.Literal("pi"), Type.Literal("agy")], {
          description: 'Filter by session source: "pi" or "agy"'
        })
      ),
      limit: Type.Optional(
        Type.Number({
          description: "Max results to return (default 10, max 25)"
        })
      )
    }),
    async execute(_toolCallId, params) {
      try {
        const res = await executeSessionSearch(params, toolCtx);
        return { content: res.content, details: res.details };
      } catch (err) {
        throw new Error(`session-search failed: ${err.message}`);
      }
    }
  });
  pi.registerTool({
    name: "session_list",
    label: "Session List",
    description: "List past pi and Antigravity (agy) sessions with optional filters by project, source, date range, or archive status. Returns session metadata and summaries.",
    promptSnippet: "List/filter past pi and Antigravity sessions by project, source, date, or archive status.",
    parameters: Type.Object({
      project: Type.Optional(
        Type.String({ description: "Filter by project name or path substring" })
      ),
      source: Type.Optional(
        Type.Union([Type.Literal("pi"), Type.Literal("agy")], {
          description: 'Filter by session source: "pi" or "agy"'
        })
      ),
      after: Type.Optional(
        Type.String({
          description: "Only sessions after this date (ISO format, e.g. 2026-03-01)"
        })
      ),
      before: Type.Optional(
        Type.String({
          description: "Only sessions before this date (ISO format)"
        })
      ),
      archived: Type.Optional(
        Type.Boolean({ description: "Filter by archived status" })
      ),
      limit: Type.Optional(
        Type.Number({ description: "Max results (default 20, max 50)" })
      )
    }),
    async execute(_toolCallId, params) {
      const res = await executeSessionList(params, toolCtx);
      return { content: res.content, details: res.details };
    }
  });
  pi.registerTool({
    name: "session_read",
    label: "Session Read",
    description: "Read the full conversation from a past pi or Antigravity (agy) session. Provide the session file path or session ID. Supports pagination for large sessions.",
    promptSnippet: "Read the full conversation from a specific past pi or Antigravity session by file path or ID.",
    parameters: Type.Object({
      session: Type.String({
        description: "Session file path (from session_search/session_list results) or session UUID"
      }),
      offset: Type.Optional(
        Type.Number({
          description: "Start from this entry index (for pagination, default 0)"
        })
      ),
      limit: Type.Optional(
        Type.Number({
          description: "Max entries to return (default 50, max 100)"
        })
      ),
      include_tools: Type.Optional(
        Type.Boolean({
          description: "Include tool results in output (default false, verbose)"
        })
      )
    }),
    async execute(_toolCallId, params) {
      const res = await executeSessionRead(params, toolCtx);
      return { content: res.content, details: res.details };
    }
  });
}
export {
  _setIndexWorkerEnabled,
  buildContent,
  buildSummary,
  index_default as default,
  formatRelativeDate,
  isChildProcess,
  loadConfig,
  parseSession,
  pathToSlug,
  resolveInitialSyncAction,
  resolveStaleAfter,
  resolveSyncAction,
  slugToProject,
  toFtsQuery,
  truncate2 as truncate
};
//# sourceMappingURL=index.js.map
