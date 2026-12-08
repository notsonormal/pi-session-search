/**
 * One entry point for every sync of an index: the startup sync, the optional
 * periodic timer, /session-sync and the on-demand refresh before a tool
 * answers. It keeps one sync in flight (concurrent callers share it) and
 * remembers when the last successful sync started, so a tool call can skip
 * the refresh while the index is fresh.
 */
import type { SyncCallbacks, SyncResult } from "./index-service";

export type RefreshOutcome = "fresh" | "refreshed" | "timeout" | "failed";

export class Refresher {
  private inflight: Promise<SyncResult> | null = null;
  /** Start time of the last successful sync; null before the first one. */
  private lastSuccessAt: number | null = null;

  constructor(
    private readonly sync: (callbacks?: SyncCallbacks) => Promise<SyncResult>,
    private readonly now: () => number = Date.now,
  ) {}

  /** Run a sync, or join the one in flight. */
  run(callbacks?: SyncCallbacks): Promise<SyncResult> {
    if (this.inflight) return this.inflight;
    const startedAt = this.now();
    const run = this.sync(callbacks).then((result) => {
      this.lastSuccessAt = startedAt;
      return result;
    });
    this.inflight = run;
    // Clear on settle without leaving a rejected promise unhandled here.
    run.then(
      () => this.clear(run),
      () => this.clear(run),
    );
    return run;
  }

  isStale(maxAgeMs: number): boolean {
    return this.lastSuccessAt === null || this.now() - this.lastSuccessAt >= maxAgeMs;
  }

  /**
   * Refresh when the last successful sync is at least `maxAgeMs` old. Waits
   * at most `waitCapMs`; on "timeout" the sync keeps running in the
   * background and the caller answers from the index as it is.
   */
  async refreshIfStale(maxAgeMs: number, waitCapMs: number): Promise<RefreshOutcome> {
    if (!this.isStale(maxAgeMs)) return "fresh";
    let timer: ReturnType<typeof setTimeout> | undefined;
    const cap = new Promise<"timeout">((resolve) => {
      timer = setTimeout(() => resolve("timeout"), waitCapMs);
    });
    try {
      return await Promise.race([
        this.run().then(
          () => "refreshed" as const,
          () => "failed" as const,
        ),
        cap,
      ]);
    } finally {
      clearTimeout(timer);
    }
  }

  private clear(run: Promise<SyncResult>): void {
    if (this.inflight === run) this.inflight = null;
  }
}
