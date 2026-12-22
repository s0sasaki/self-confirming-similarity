#!/usr/bin/env python3
"""Write one CSV per Experiment 1 run: one row per stranger, columns type,group.

type  = mean of the partner's per-call logprob probability of A (q_logprob) over
        all of its own successful calls.
group = the partner's full configuration: model | pinned provider | sampling
        settings | temperature | system-prompt hash (config_key, a hash of model,
        system prompt and temperature). Provider and sampling are set per model in
        each run's config.yaml; the provider is also checked against every call.

Usage: python make_pool_csv.py RUN_DIR OUT.csv
"""
import csv, json, sys
from collections import defaultdict
import yaml

run, out = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(f"{run}/config.yaml"))
models = cfg.get("models") or {}
pop = json.load(open(f"{run}/population.json"))
strangers = {p["id"]: p for p in pop if p["kind"] != "copy"}

q = defaultdict(list); prov = defaultdict(set); bad = 0
for line in open(f"{run}/rounds.jsonl"):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        bad += 1; continue
    if r.get("kind") != "partner" or r.get("error") or r.get("q_logprob") is None:
        continue
    pid = r["partner_id"]
    if pid in strangers:
        q[pid].append(r["q_logprob"]); prov[r["model"]].add(r.get("provider"))

def sampling(model):
    m = models.get(model) or {}
    s = m.get("sampling") or cfg.get("sampling") or {}
    return ",".join(f"{k}={v}" for k, v in sorted(s.items())) or "provider-default"

def pinned(model):
    m = models.get(model) or {}
    return ",".join((m.get("provider") or {}).get("order") or ["?"])

rows, missing = [], []
for pid, p in sorted(strangers.items()):
    if not q[pid]:
        missing.append(pid); continue
    g = (f"{p['model']}|{pinned(p['model'])}|{sampling(p['model'])}"
         f"|t={p['temperature']:.2f}|{p['config_key']}")
    rows.append({"type": f"{sum(q[pid]) / len(q[pid]):.10f}", "group": g})

with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["type", "group"]); w.writeheader(); w.writerows(rows)

ncalls = [len(q[pid]) for pid in strangers if q[pid]]
print(f"{run}: {len(rows)} strangers, {len({r['group'] for r in rows})} distinct groups, "
      f"calls per stranger {min(ncalls)}-{max(ncalls)}, missing {len(missing)}, broken lines {bad}")
for m, ps in prov.items():
    print(f"  {m}: providers seen {sorted(ps)}; pinned {pinned(m)}; sampling {sampling(m)}")
