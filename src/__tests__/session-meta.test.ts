/**
 * The change check of a sync reads session_meta, not the FTS table: an
 * unchanged corpus costs no FTS row reads and no header reads. session_meta
 * must stay equal to the FTS rows through every write path, fill itself from
 * a DB an older release wrote, and survive an older release (1.6.1) writing
 * the FTS table behind its back without wrong, missing or duplicate results.
 */
import { afterEach, beforeEach, describe, it } from "node:test";
import assert from "node:assert/strict";
import { DatabaseSync } from "node:sqlite";
import { mkdirSync, renameSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { FtsSessionIndex } from "../fts-index";
import { FtsSessionIndex as FtsSessionIndex161 } from "./helpers/fts-index-1.6.1";
import { writeSession } from "./helpers/fake-pi";

const ROOT = join(import.meta.dirname, "__tmp_session_meta__");
const SESSIONS = join(ROOT, "sessions");
const ARCHIVE = join(ROOT, "archive");
const PROJECT = join(SESSIONS, "--tmp-proj--");
const ARCHIVED_PROJECT = join(ARCHIVE, "--tmp-proj--");
const INDEX_DIR = join(ROOT, "index");

function openIndex(): FtsSessionIndex {
  return new FtsSessionIndex(INDEX_DIR, [], [], SESSIONS, ARCHIVE);
}

function openOldIndex(): FtsSessionIndex161 {
  return new FtsSessionIndex161(INDEX_DIR, [], [], SESSIONS, ARCHIVE);
}

function withDb<T>(fn: (db: DatabaseSync) => T): T {
  const db = new DatabaseSync(join(INDEX_DIR, "sessions-fts.db"));
  try {
    return fn(db);
  } finally {
    db.close();
  }
}

/** One line per FTS row: rowid, id, file, archived, mtimeMs, sizeBytes. */
function ftsRows(): string[] {
  return withDb((db) =>
    (db.prepare("SELECT rowid, id, file, archived, mtimeMs, sizeBytes FROM sessions ORDER BY id").all() as any[]).map(
      (r) => `${r.rowid} ${r.id} ${r.file} ${Number(r.archived)} ${Number(r.mtimeMs)} ${Number(r.sizeBytes)}`,
    ),
  );
}

/** The same line per session_meta row that points at an FTS row. */
function metaRows(): string[] {
  return withDb((db) =>
    (
      db
        .prepare(
          "SELECT ftsRowid, id, file, archived, mtimeMs, sizeBytes FROM session_meta WHERE ftsRowid IS NOT NULL ORDER BY id",
        )
        .all() as any[]
    ).map((r) => `${r.ftsRowid} ${r.id} ${r.file} ${Number(r.archived)} ${Number(r.mtimeMs)} ${Number(r.sizeBytes)}`),
  );
}

function assertMetaMatchesFts(): void {
  assert.deepEqual(metaRows(), ftsRows());
}

/** The FTS file column (a move updates it; the stored session JSON keeps the old path, as in 1.6.1). */
function fileColumn(id: string): string {
  return withDb((db) => String((db.prepare("SELECT file FROM sessions WHERE id = ?").get(id) as any).file));
}

function ids(): string[] {
  return withDb((db) => (db.prepare("SELECT id FROM sessions ORDER BY id").all() as any[]).map((r) => String(r.id)));
}

const NO_READS = { headerReads: 0, ftsRowsRead: 0, ftsScans: 0 };
const NO_CHANGES = { added: 0, updated: 0, removed: 0, moved: 0 };

/** A session file with a header and no user message (parsed, never indexed). */
function writeHeaderOnly(id: string): void {
  mkdirSync(PROJECT, { recursive: true });
  writeFileSync(
    join(PROJECT, `${id}.jsonl`),
    JSON.stringify({ type: "session", version: 1, id, timestamp: "2026-01-15T10:00:00Z", cwd: "/tmp/proj" }),
  );
}

/** Append a user message, so the file grows (a content change). */
function grow(id: string, text: string, dir = PROJECT): void {
  writeSession(dir, id, `topic ${id}`, [
    JSON.stringify({
      type: "message",
      id: "m2",
      parentId: "m1",
      timestamp: "2026-01-15T10:00:02Z",
      message: { role: "user", content: [{ type: "text", text }] },
    }),
  ]);
}

describe("session_meta change check", () => {
  beforeEach(() => rmSync(ROOT, { recursive: true, force: true }));
  afterEach(() => rmSync(ROOT, { recursive: true, force: true }));

  it("a no-change sync reads no FTS rows and no session headers", async () => {
    for (let i = 0; i < 5; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    // A file without a session header, a session with no user message, and
    // an older copy of s0 under another name: none is indexed, and none may
    // cost a read on later syncs.
    writeFileSync(join(PROJECT, "junk.jsonl"), '{"type":"message"}\n');
    writeHeaderOnly("empty");
    writeSession(PROJECT, "s0-copy", "older copy");
    writeFileSync(
      join(PROJECT, "s0-copy.jsonl"),
      JSON.stringify({ type: "session", version: 1, id: "s0", timestamp: "2026-01-15T10:00:00Z", cwd: "/tmp/proj" }),
    );
    utimesSync(join(PROJECT, "s0-copy.jsonl"), new Date(2020, 0, 1), new Date(2020, 0, 1));
    const idx = openIndex();
    await idx.load();
    await idx.sync();
    const first = idx.lastSyncStats();
    assert.equal(first.headerReads, 8, "first sync reads each new header");
    assert.equal(idx.size(), 5);

    const again = await idx.sync();
    assert.deepEqual(again, NO_CHANGES);
    assert.deepEqual(idx.lastSyncStats(), NO_READS);
    idx.close();

    // A fresh process on the same DB reads no FTS rows, and headers only of
    // the two files that have no session_meta row (junk, s0-copy); the
    // in-memory header cache then covers them.
    const other = openIndex();
    await other.load();
    assert.deepEqual(await other.sync(), NO_CHANGES);
    assert.deepEqual(other.lastSyncStats(), { ...NO_READS, headerReads: 2 });
    await other.sync();
    assert.deepEqual(other.lastSyncStats(), NO_READS);
    other.close();
  });

  it("decides from session_meta, not the FTS metadata columns", async () => {
    for (let i = 0; i < 3; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    const idx = openIndex();
    await idx.load();
    await idx.sync();
    // Corrupt the FTS copy only (an FTS5 UPDATE keeps the rowid). A change
    // check that read the FTS table would see a size change and re-ingest.
    withDb((db) => db.exec("UPDATE sessions SET sizeBytes = -1"));
    assert.deepEqual(await idx.sync(), NO_CHANGES);
    assert.deepEqual(idx.lastSyncStats(), NO_READS);
    idx.close();
  });

  it("does not reparse a session with no user message until it changes", async () => {
    writeSession(PROJECT, "a", "alpha");
    writeHeaderOnly("quiet");
    const idx = openIndex();
    await idx.load();
    await idx.sync();
    assert.deepEqual(ids(), ["a"]);
    await idx.sync();
    assert.deepEqual(idx.lastSyncStats(), NO_READS);
    // Once it gains a user message it is indexed as an add.
    writeSession(PROJECT, "quiet", "now with a message");
    assert.deepEqual(await idx.sync(), { ...NO_CHANGES, added: 1 });
    assert.deepEqual(ids(), ["a", "quiet"]);
    assertMetaMatchesFts();
    idx.close();
  });

  it("keeps session_meta equal to the FTS rows through add, update, move, delete and rebuild", async () => {
    for (let i = 0; i < 4; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    const idx = openIndex();
    await idx.load();
    assert.deepEqual(await idx.sync(), { ...NO_CHANGES, added: 4 });
    assertMetaMatchesFts();

    writeSession(PROJECT, "s4", "topic 4");
    grow("s1", "more about the parser");
    mkdirSync(ARCHIVED_PROJECT, { recursive: true });
    renameSync(join(PROJECT, "s2.jsonl"), join(ARCHIVED_PROJECT, "s2.jsonl"));
    rmSync(join(PROJECT, "s3.jsonl"));
    assert.deepEqual(await idx.sync(), { added: 1, updated: 1, removed: 1, moved: 1 });
    assertMetaMatchesFts();
    assert.deepEqual(ids(), ["s0", "s1", "s2", "s4"]);
    // Updates and moves found the row by its recorded rowid: no table scans.
    assert.equal(idx.lastSyncStats().ftsScans, 0);
    assert.equal(fileColumn("s2"), join(ARCHIVED_PROJECT, "s2.jsonl"));
    assert.equal((await idx.search("parser"))[0]?.session.id, "s1");

    await idx.rebuild();
    assertMetaMatchesFts();
    assert.deepEqual(ids(), ["s0", "s1", "s2", "s4"]);
    assert.deepEqual(await idx.sync(), NO_CHANGES);
    assert.deepEqual(idx.lastSyncStats(), NO_READS);
    idx.close();
  });

  it("size() counts the FTS rows", async () => {
    for (let i = 0; i < 3; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    const idx = openIndex();
    await idx.load();
    assert.equal(idx.size(), 0);
    await idx.sync();
    assert.equal(idx.size(), 3);
    idx.close();
  });
});

describe("session_meta migration and older releases on the same DB", () => {
  beforeEach(() => rmSync(ROOT, { recursive: true, force: true }));
  afterEach(() => rmSync(ROOT, { recursive: true, force: true }));

  it("fills session_meta once from a DB that 1.6.1 wrote, without re-ingesting", async () => {
    for (let i = 0; i < 4; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    const old = openOldIndex();
    await old.load();
    await old.sync();
    old.close();
    const tables = withDb((db) => db.prepare("SELECT name FROM sqlite_master WHERE name = 'session_meta'").all());
    assert.equal(tables.length, 0);

    const idx = openIndex();
    await idx.load();
    assert.deepEqual(await idx.sync(), NO_CHANGES);
    // One-time cost: each FTS row read once by rowid; headers were not needed.
    assert.deepEqual(idx.lastSyncStats(), { headerReads: 0, ftsRowsRead: 4, ftsScans: 0 });
    assertMetaMatchesFts();
    assert.deepEqual(await idx.sync(), NO_CHANGES);
    assert.deepEqual(idx.lastSyncStats(), NO_READS);
    idx.close();
  });

  it("1.6.1 keeps working on a DB with session_meta", async () => {
    for (let i = 0; i < 3; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    const idx = openIndex();
    await idx.load();
    await idx.sync();
    idx.close();

    writeSession(PROJECT, "s3", "topic 3");
    const old = openOldIndex();
    await old.load();
    assert.deepEqual(await old.sync(), { ...NO_CHANGES, added: 1 });
    assert.equal(old.size(), 4);
    assert.equal((await old.search("topic"))[0] !== undefined, true);
    old.close();
  });

  it("repairs session_meta after 1.6.1 adds, updates, moves and deletes sessions", async () => {
    for (let i = 0; i < 4; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    const idx = openIndex();
    await idx.load();
    await idx.sync();

    writeSession(PROJECT, "s4", "topic 4");
    grow("s1", "more about the parser");
    mkdirSync(ARCHIVED_PROJECT, { recursive: true });
    renameSync(join(PROJECT, "s2.jsonl"), join(ARCHIVED_PROJECT, "s2.jsonl"));
    rmSync(join(PROJECT, "s3.jsonl"));
    const old = openOldIndex();
    await old.load();
    assert.deepEqual(await old.sync(), { added: 1, updated: 1, removed: 1, moved: 1 });
    old.close();

    // The FTS rows are already right; the new code must not duplicate, drop
    // or re-ingest them. The move is redone (metadata only, harmless).
    assert.deepEqual(await idx.sync(), { ...NO_CHANGES, moved: 1 });
    assert.deepEqual(ids(), ["s0", "s1", "s2", "s4"]);
    assertMetaMatchesFts();
    assert.equal(fileColumn("s2"), join(ARCHIVED_PROJECT, "s2.jsonl"));
    assert.equal((await idx.search("parser"))[0]?.session.id, "s1");
    assert.deepEqual(await idx.sync(), NO_CHANGES);
    assert.deepEqual(idx.lastSyncStats(), NO_READS);
    idx.close();
  });

  it("never duplicates when 1.6.1 indexed the same new session (race)", async () => {
    writeSession(PROJECT, "s0", "topic 0");
    const idx = openIndex();
    await idx.load();
    await idx.sync();

    // Both processes discover s1; 1.6.1 inserts it first, without meta.
    writeSession(PROJECT, "s1", "topic 1");
    const old = openOldIndex();
    await old.load();
    await old.sync();
    old.close();
    // Hide 1.6.1's row from the up-front reconcile, as if it landed after
    // this sync read session_meta: the new code then inserts s1 as well.
    withDb((db) =>
      db.exec(
        "INSERT INTO session_meta SELECT 's1-ghost', 'x', 0, 0, 0, id, sz FROM sessions_docsize ORDER BY id DESC LIMIT 1",
      ),
    );
    await idx.sync();
    assert.deepEqual(ids(), ["s0", "s1"]);
    // The ghost row (no file on disk) is dropped as a removed session.
    assertMetaMatchesFts();
    assert.deepEqual(await idx.sync(), NO_CHANGES);
    idx.close();
  });

  it("recovers after 1.6.1 rebuilds the index (all rowids reused)", async () => {
    for (let i = 0; i < 3; i++) writeSession(PROJECT, `s${i}`, `topic ${i}`);
    const idx = openIndex();
    await idx.load();
    await idx.sync();

    const old = openOldIndex();
    await old.load();
    await old.rebuild();
    old.close();

    // Rowids may now pair with other ids; updates must still hit the right row.
    grow("s0", "after the rebuild");
    rmSync(join(PROJECT, "s1.jsonl"));
    await idx.sync();
    assert.deepEqual(ids(), ["s0", "s2"]);
    assertMetaMatchesFts();
    assert.equal((await idx.search("rebuild"))[0]?.session.id, "s0");
    assert.deepEqual(await idx.sync(), NO_CHANGES);
    idx.close();
  });
});
