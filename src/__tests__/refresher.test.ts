/**
 * Refresher: one sync in flight, a staleness threshold measured from the
 * start of the last successful sync, and a cap on how long a caller waits.
 */
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { Refresher } from "../refresher";
import type { SyncResult } from "../index-service";

const ZERO: SyncResult = { added: 0, updated: 0, removed: 0, moved: 0 };

/** A sync the test settles by hand, counting how often it was started. */
function controlledSync() {
  let calls = 0;
  let settle: { resolve: (r: SyncResult) => void; reject: (e: Error) => void } | null = null;
  const sync = () => {
    calls++;
    return new Promise<SyncResult>((resolve, reject) => {
      settle = { resolve, reject };
    });
  };
  return {
    sync,
    calls: () => calls,
    resolve: () => settle!.resolve(ZERO),
    reject: () => settle!.reject(new Error("boom")),
  };
}

describe("Refresher", () => {
  it("is stale before the first sync and fresh until the threshold passes", async () => {
    let now = 1_000;
    const r = new Refresher(async () => ZERO, () => now);
    assert.equal(r.isStale(60_000), true);
    assert.equal(await r.refreshIfStale(60_000, 1_000), "refreshed");
    now += 59_999;
    assert.equal(await r.refreshIfStale(60_000, 1_000), "fresh");
    now += 1;
    assert.equal(r.isStale(60_000), true);
  });

  it("measures freshness from the start of the sync", async () => {
    let now = 0;
    const c = controlledSync();
    const r = new Refresher(c.sync, () => now);
    const p = r.run();
    now = 50_000; // the sync took 50 s
    c.resolve();
    await p;
    now = 60_000;
    assert.equal(r.isStale(60_000), true);
  });

  it("shares one sync between concurrent callers (single flight)", async () => {
    const c = controlledSync();
    const r = new Refresher(c.sync);
    const a = r.refreshIfStale(0, 5_000);
    const b = r.refreshIfStale(0, 5_000);
    const d = r.run();
    assert.equal(c.calls(), 1);
    c.resolve();
    assert.deepEqual(await Promise.all([a, b, d]), ["refreshed", "refreshed", ZERO]);
    // The next stale call starts a new sync.
    const e = r.refreshIfStale(0, 5_000);
    assert.equal(c.calls(), 2);
    c.resolve();
    assert.equal(await e, "refreshed");
  });

  it("stops waiting at the cap; the sync keeps running and still counts", async () => {
    let now = 0;
    const c = controlledSync();
    const r = new Refresher(c.sync, () => now);
    assert.equal(await r.refreshIfStale(60_000, 20), "timeout");
    assert.equal(r.isStale(60_000), true);
    // A caller during the same sync joins it instead of starting another.
    const again = r.refreshIfStale(60_000, 20);
    assert.equal(c.calls(), 1);
    assert.equal(await again, "timeout");
    c.resolve();
    await new Promise((res) => setImmediate(res));
    assert.equal(r.isStale(60_000), false);
  });

  it("reports a failed sync and stays stale", async () => {
    const c = controlledSync();
    const r = new Refresher(c.sync);
    const p = r.refreshIfStale(60_000, 5_000);
    c.reject();
    assert.equal(await p, "failed");
    assert.equal(r.isStale(60_000), true);
    await assert.rejects(() => {
      const q = r.run();
      c.reject();
      return q;
    }, /boom/);
  });
});
