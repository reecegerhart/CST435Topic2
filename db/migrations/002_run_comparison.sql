-- 002_run_comparison.sql
-- Views that generate the README / dashboard comparison tables in SQL.
-- Apply AFTER 001_init.sql: Supabase dashboard -> SQL Editor -> paste -> Run.
-- Safe to re-run (create or replace).

-- Every run, with the controls (seed, epochs, batch size, ...) shown beside the metrics.
create or replace view run_comparison as
select
    id                          as run_id,
    name,
    hidden_sizes,
    activation,
    dropout,
    lr,
    weight_decay,
    batch_size,
    epochs,
    (config->>'seed')::int      as seed,
    best_epoch,
    accuracy, precision, recall, f1, roc_auc, brier, ece, ece_uncalibrated,
    created_at
from runs;

-- The controlled activation experiment: the latest run per activation among runs
-- that match the baseline-relu run in EVERYTHING except the activation
-- (architecture, dropout, lr, weight decay, batch size, epochs, seed).
create or replace view activation_comparison as
with baseline as (
    select hidden_sizes, dropout, lr, weight_decay, batch_size, epochs,
           (config->>'seed')::int as seed
    from runs
    where name = 'baseline-relu'
    order by id desc
    limit 1
)
select distinct on (r.activation)
    r.id                        as run_id,
    r.name,
    r.activation,
    r.hidden_sizes,
    r.dropout,
    r.epochs,
    (r.config->>'seed')::int    as seed,
    r.best_epoch,
    r.accuracy, r.precision, r.recall, r.f1, r.roc_auc, r.ece
from runs r
join baseline b
  on  r.hidden_sizes = b.hidden_sizes
  and r.dropout      = b.dropout
  and r.lr           = b.lr
  and r.weight_decay = b.weight_decay
  and r.batch_size   = b.batch_size
  and r.epochs       = b.epochs
  and (r.config->>'seed')::int = b.seed
order by r.activation, r.id desc;

-- Aggregates of already-public data (runs is anon-readable), so safe for the anon key.
grant select on run_comparison        to anon;
grant select on activation_comparison to anon;
