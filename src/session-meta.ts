/**
 * Per-session metadata for the FTS index, kept in an ordinary SQLite table.
 *
 * The change check of a sync needs only id, file, archived, mtimeMs and
 * sizeBytes. In the FTS5 table those sit in the content rows next to the full
 * session text, so reading them reads almost the whole DB. `session_meta`
 * holds a copy, keyed by id, plus the rowid of the session's FTS row
 * (`ftsRowid`, NULL for a session that was parsed but not indexed because it
 * has no user message) and that row's entry in the FTS5 `sessions_docsize`
 * shadow table (`ftsDocsize`, the token counts of the indexed columns).
 *
 * Writers of this release update both tables in the same transaction. Older
 * releases sharing the DB write only the FTS table, so `reconcile` compares
 * the (rowid, docsize) pairs of `sessions_docsize` (a few bytes per row) with
 * those in `session_meta` and repairs the meta rows of any FTS row added,
 * removed or rewritten behind its back. The docsize half catches a rowid that
 * SQLite reused for another session after deleting the highest one. The same
 * comparison builds the table the first time (every FTS row is "added").
 */
import type { DatabaseSync } from "node:sqlite";

export interface MetaRow {
  id: string;
  file: string;
  archived: boolean;
  mtimeMs: number;
  sizeBytes: number;
  /** rowid of the session's row in the FTS table; null when not indexed. */
  ftsRowid: number | null;
  /** Hex of that row's sessions_docsize.sz; null when not indexed. */
  ftsDocsize: string | null;
}

/** Most repair passes one reconcile runs (a pass after a dedupe converges). */
const MAX_RECONCILE_PASSES = 3;

export function createMetaTable(db: DatabaseSync): void {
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

export function dropMetaTable(db: DatabaseSync): void {
  db.exec("DROP TABLE IF EXISTS session_meta");
}

export class SessionMeta {
  constructor(private readonly db: DatabaseSync) {}

  readAll(): Map<string, MetaRow> {
    const rows = this.db
      .prepare("SELECT id, file, archived, mtimeMs, sizeBytes, ftsRowid, ftsDocsize FROM session_meta")
      .all() as any[];
    const out = new Map<string, MetaRow>();
    for (const r of rows) {
      out.set(String(r.id), {
        id: String(r.id),
        file: String(r.file),
        archived: Number(r.archived) === 1,
        mtimeMs: Number(r.mtimeMs),
        sizeBytes: Number(r.sizeBytes),
        ftsRowid: r.ftsRowid === null ? null : Number(r.ftsRowid),
        ftsDocsize: r.ftsDocsize === null ? null : hex(r.ftsDocsize),
      });
    }
    return out;
  }

  upsert(row: MetaRow): void {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO session_meta (id, file, archived, mtimeMs, sizeBytes, ftsRowid, ftsDocsize)
         VALUES (?, ?, ?, ?, ?, ?, ?)`,
      )
      .run(
        row.id,
        row.file,
        row.archived ? 1 : 0,
        row.mtimeMs,
        row.sizeBytes,
        row.ftsRowid,
        row.ftsDocsize === null ? null : Buffer.from(row.ftsDocsize, "hex"),
      );
  }

  /** Hex docsize of one FTS row (a primary-key lookup); null if the row is gone. */
  docsizeOf(rowid: number): string | null {
    const r = this.db.prepare("SELECT sz FROM sessions_docsize WHERE id = ?").get(rowid) as any;
    return r ? hex(r.sz) : null;
  }

  delete(id: string): void {
    this.db.prepare("DELETE FROM session_meta WHERE id = ?").run(id);
  }

  clear(): void {
    this.db.exec("DELETE FROM session_meta");
  }

  /** rowid → hex docsize of every FTS row, from the docsize shadow table (one small row each). */
  ftsDocsizes(): Map<number, string> {
    const rows = this.db.prepare("SELECT id, sz FROM sessions_docsize").all() as any[];
    return new Map(rows.map((r) => [Number(r.id), hex(r.sz)]));
  }

  /** True when every FTS row is recorded in session_meta and nothing more. */
  matchesFts(): boolean {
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
  reconcile(dropDuplicates: () => void): { ftsRowsRead: number; deduped: boolean } {
    let ftsRowsRead = 0;
    let deduped = false;
    if (this.matchesFts()) return { ftsRowsRead, deduped };

    this.db.exec("BEGIN IMMEDIATE");
    try {
      const byRowid = this.db.prepare(
        "SELECT rowid, id, file, archived, mtimeMs, sizeBytes FROM sessions WHERE rowid = ?",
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
          const r = byRowid.get(rowid) as any;
          ftsRowsRead++;
          if (!r) continue;
          const id = String(r.id);
          const known = meta.get(id);
          if (known && known.ftsRowid !== null) {
            duplicate = true;
            continue;
          }
          const row: MetaRow = {
            id,
            file: String(r.file),
            archived: Number(r.archived) === 1,
            mtimeMs: Number(r.mtimeMs),
            sizeBytes: Number(r.sizeBytes ?? 0),
            ftsRowid: rowid,
            ftsDocsize: fts.get(rowid) ?? null,
          };
          this.upsert(row);
          meta.set(id, row);
        }
        if (!duplicate) break;
        // Keep each id's newest row; the next pass re-points meta at it.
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
}

function diff(
  fts: Map<number, string>,
  meta: Map<string, MetaRow>,
): { inSync: boolean; missing: MetaRow[]; extra: number[] } {
  const known = new Set<number>();
  const missing: MetaRow[] = [];
  for (const m of meta.values()) {
    if (m.ftsRowid === null) continue;
    if (fts.get(m.ftsRowid) === m.ftsDocsize) known.add(m.ftsRowid);
    else missing.push(m);
  }
  const extra = [...fts.keys()].filter((r) => !known.has(r));
  return { inSync: missing.length === 0 && extra.length === 0, missing, extra };
}

function hex(blob: unknown): string {
  return Buffer.from(blob as Uint8Array).toString("hex");
}
