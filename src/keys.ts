import { createHash, randomBytes, randomUUID } from 'node:crypto';
import { AuthenticationError, check, isObject, PermissionDeniedError, RateLimitError } from './errors.js';
import { nonempty } from './validation.js';
import { UsageWindow } from './usage.js';
import type { Router, RoutingEvent } from './router.js';
import type { KeyState, Ledger } from './ledger.js';

export interface KeyPolicy {
  key_alias?: string;
  models?: readonly string[];
  max_budget?: number;
  rpm_limit?: number;
  tpm_limit?: number;
  max_parallel_requests?: number;
  /** Duration from key creation, for example 30m, 12h, or 7d. */
  duration?: string;
}
export interface VirtualKey extends KeyPolicy {
  key: string;
}

function hash(key: string) {
  return createHash('sha256').update(key).digest('hex');
}
function expiry(created: number, value?: string) {
  if (value === undefined) return;
  const match = typeof value === 'string' && /^(\d+)([smhd])$/.exec(value);
  check(match && Number(match[1]) > 0, 'Use a positive duration such as 30m or 7d.');
  const factor = { s: 1, m: 60, h: 3600, d: 86400 }[match[2]!]!;
  const time = created + Number(match[1]) * factor * 1000;
  check(Number.isFinite(new Date(time).getTime()), 'Duration is too long.');
  return time;
}

export class Account {
  readonly id: string;
  private readonly created: number;
  private readonly window = new UsageWindow();
  private readonly expires;
  private spend = 0;
  private active = 0;
  private total = 0;
  private tokens = 0;
  private unmetered = 0;
  constructor(
    readonly policy: KeyPolicy,
    readonly master = false,
    private readonly generated = false,
    state?: KeyState,
  ) {
    this.id = state?.id ?? randomUUID();
    this.created = state?.created ?? Date.now();
    this.expires = expiry(this.created, policy.duration);
    if (state) {
      this.spend = state.spend;
      this.total = state.requests;
      this.tokens = state.total_tokens;
      this.unmetered = state.unmetered;
    }
  }
  snapshot(): KeyState {
    return {
      id: this.id,
      created: this.created,
      policy: this.policy,
      generated: this.generated,
      spend: this.spend,
      requests: this.total,
      total_tokens: this.tokens,
      unmetered: this.unmetered,
    };
  }
  get expired() {
    return this.expires !== undefined && this.expires <= Date.now();
  }
  allows = (model: string) => !this.policy.models?.length || this.policy.models.includes(model);
  private get budgeted() {
    return this.policy.max_budget !== undefined;
  }
  info() {
    return {
      id: this.id,
      key_alias: this.policy.key_alias,
      models: this.policy.models ?? [],
      max_budget: this.policy.max_budget,
      rpm_limit: this.policy.rpm_limit,
      tpm_limit: this.policy.tpm_limit,
      max_parallel_requests: this.policy.max_parallel_requests,
      expires: this.expires ? new Date(this.expires).toISOString() : null,
      spend: this.spend,
      requests: this.total,
      total_tokens: this.tokens,
      active: this.active,
      unmetered: this.unmetered,
    };
  }
  begin() {
    const policy = this.policy;
    if (this.budgeted && (this.spend >= policy.max_budget! || this.unmetered))
      throw new PermissionDeniedError('Spend limit reached or usage unavailable.');
    if (this.window.blocked(policy.rpm_limit, policy.tpm_limit))
      throw new RateLimitError('Key rate limit reached.', this.window.remainingMs);
    if (this.active >= (policy.max_parallel_requests ?? Infinity))
      throw new RateLimitError('Key concurrency limit reached.');
    this.window.begin();
    this.active++;
    this.total++;
  }
  record = (event: RoutingEvent) => {
    this.spend += event.cost ?? 0;
    this.tokens += event.usage?.total_tokens ?? 0;
    this.window.add(event.usage?.total_tokens ?? 0);
    if (this.budgeted && (event.outcome === 'success' || event.delivered) && event.cost === undefined)
      this.unmetered++;
  };
  end() {
    this.active--;
  }
}

export class KeyStore {
  private readonly accounts = new Map<string, Account>();
  private readonly digests = new WeakMap<Account, string>();
  private ledger?: Ledger;
  private readonly local = new Account({ key_alias: 'local' });
  private readonly secured;
  constructor(
    private readonly router: Router,
    masterKey?: string,
    keys: readonly VirtualKey[] = [],
  ) {
    check(Array.isArray(keys), 'virtual_keys must be an array.');
    if (masterKey !== undefined) {
      check(nonempty(masterKey), 'Use a nonempty master_key.');
      this.accounts.set(hash(masterKey), new Account({ key_alias: 'master' }, true));
    }
    this.secured = !!masterKey || keys.length > 0;
    for (const item of keys) {
      check(isObject(item), 'Expected a virtual key definition.');
      const { key, ...policy } = item;
      check(nonempty(key), 'Use a nonempty virtual key.');
      this.add(hash(key), policy, false);
    }
  }
  get requiresKey() {
    return this.secured;
  }
  async open(path: string) {
    const { Ledger } = await import('./ledger.js');
    const ledger = new Ledger(path);
    try {
      for (const [digest, state] of ledger.read()) {
        const configured = this.accounts.get(digest);
        check(!configured?.master, 'Choose a master key distinct from virtual keys.');
        if (!state) {
          this.accounts.delete(digest);
          continue;
        }
        if (configured) {
          this.accounts.delete(digest);
          this.add(digest, configured.policy, false, state);
        } else if (state.generated) this.add(digest, state.policy, true, state);
      }
      this.ledger = ledger;
      for (const account of this.accounts.values()) this.persist(account);
    } catch (error) {
      this.ledger = undefined;
      ledger.close();
      throw error;
    }
  }
  close() {
    this.ledger?.close();
    this.ledger = undefined;
  }
  persist(account: Account) {
    const digest = this.digests.get(account);
    if (this.ledger && digest && this.accounts.get(digest) === account)
      this.ledger.save(digest, account.snapshot());
  }
  private add(digest: string, policy: KeyPolicy, generated: boolean, state?: KeyState) {
    check(!this.accounts.has(digest), 'Each key must be unique.');
    const fields = [
      'key_alias',
      'models',
      'max_budget',
      'rpm_limit',
      'tpm_limit',
      'max_parallel_requests',
      'duration',
    ];
    check(
      Object.keys(policy).every((k) => fields.includes(k)),
      'Unknown key setting.',
    );
    if (policy.key_alias !== undefined) check(nonempty(policy.key_alias), 'Expected a key alias.');
    if (policy.models !== undefined)
      check(
        Array.isArray(policy.models) && policy.models.every((n) => this.router.getModelList().includes(n)),
        'Unknown model in key policy.',
      );
    for (const v of [policy.rpm_limit, policy.tpm_limit, policy.max_parallel_requests])
      check(v === undefined || (Number.isSafeInteger(v) && v > 0), 'Key limits must be positive integers.');
    if (policy.max_budget !== undefined) {
      check(Number.isFinite(policy.max_budget) && policy.max_budget >= 0, 'Expected a nonnegative budget.');
      const names = policy.models?.length ? policy.models : this.router.getModelList();
      check(
        names.every((n) => this.router.hasPricing(n)),
        'Set input and output token prices on every model available to a budgeted key.',
      );
    }
    const account = new Account(structuredClone(policy), false, generated, state);
    this.accounts.set(digest, account);
    this.digests.set(account, digest);
    return account;
  }
  authenticate(header?: string) {
    if (!this.secured) return this.local;
    const match = /^Bearer (\S+)$/i.exec(header ?? '');
    const account = match ? this.accounts.get(hash(match[1]!)) : undefined;
    if (!account || account.expired) throw new AuthenticationError();
    return account;
  }
  generate(policy: KeyPolicy) {
    const key = 'sk-' + randomBytes(32).toString('base64url');
    const digest = hash(key);
    const account = this.add(digest, policy, true);
    try {
      this.persist(account);
    } catch (error) {
      this.accounts.delete(digest);
      throw error;
    }
    return { key, ...account.info() };
  }
  delete(keys: unknown) {
    check(Array.isArray(keys) && keys.length && keys.every(nonempty), 'Supply keys to revoke.');
    let deleted = 0;
    for (const key of keys) {
      const digest = hash(key);
      if (this.accounts.get(digest)?.master === false) {
        this.ledger?.save(digest, null);
        this.accounts.delete(digest);
        deleted++;
      }
    }
    return { deleted_keys: deleted };
  }
  report() {
    return [...this.accounts.values()].filter((a) => !a.master).map((a) => a.info());
  }
}
