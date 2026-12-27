import { createHash } from 'node:crypto';
import type { ModelRequest, ModelResult, Operation } from './types.js';

export function cacheKey(op: Operation, req: ModelRequest, scope: string) {
  const { signal, timeout, num_retries, fetch, ...body } = req;
  return createHash('sha256')
    .update(
      JSON.stringify([op, scope, body], (_key, value) =>
        value && typeof value === 'object' && !Array.isArray(value)
          ? Object.fromEntries(
              Object.keys(value)
                .sort()
                .map((k) => [k, value[k]]),
            )
          : value,
      ),
    )
    .digest('hex');
}

export class ResponseCache {
  private entries = new Map<string, { expires: number; value: ModelResult }>();
  constructor(
    private maxSize: number,
    private ttl: number,
  ) {}
  get(key: string) {
    const entry = this.entries.get(key);
    if (!entry) return;
    this.entries.delete(key);
    if (entry.expires <= Date.now()) return;
    this.entries.set(key, entry);
    return structuredClone(entry.value);
  }
  set(key: string, value: ModelResult) {
    this.entries.delete(key);
    this.entries.set(key, { expires: Date.now() + this.ttl * 1000, value: structuredClone(value) });
    if (this.entries.size > this.maxSize) this.entries.delete(this.entries.keys().next().value!);
  }
  clear() {
    this.entries.clear();
  }
}
