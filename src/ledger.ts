import { closeSync, openSync } from 'node:fs';
import { DatabaseSync } from 'node:sqlite';
import type { KeyPolicy } from './keys.js';

export interface KeyState {
  id: string;
  created: number;
  policy: KeyPolicy;
  generated: boolean;
  spend: number;
  requests: number;
  total_tokens: number;
  unmetered: number;
}

// One gateway owns the in-memory counters for the lifetime of this connection.
export class Ledger {
  private readonly db: DatabaseSync;
  private readonly put;
  constructor(path: string) {
    closeSync(openSync(path, 'a', 0o600));
    this.db = new DatabaseSync(path);
    try {
      this.db.exec(`
        PRAGMA locking_mode=EXCLUSIVE;
        BEGIN EXCLUSIVE;
        CREATE TABLE IF NOT EXISTS litellm_keys (digest TEXT PRIMARY KEY, state TEXT);
        COMMIT;
      `);
      this.put = this.db.prepare(
        'INSERT INTO litellm_keys(digest,state) VALUES(?,?) ON CONFLICT(digest) DO UPDATE SET state=excluded.state',
      );
    } catch (err) {
      this.db.close();
      throw err;
    }
  }
  *read(): Generator<[string, KeyState | null]> {
    for (const row of this.db.prepare('SELECT digest,state FROM litellm_keys').all()) {
      yield [String(row.digest), row.state === null ? null : (JSON.parse(String(row.state)) as KeyState)];
    }
  }
  save(digest: string, state: KeyState | null) {
    this.put.run(digest, state === null ? null : JSON.stringify(state));
  }
  close() {
    this.db.close();
  }
}
