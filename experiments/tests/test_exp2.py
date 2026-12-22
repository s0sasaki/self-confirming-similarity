"""Experiment 2: design invariants and the Proposition 3.4 estimands on the mock."""
import json
from pathlib import Path

import yaml

from simid import exp2, game

ROOT = Path(__file__).resolve().parent.parent


def _plan(tmp_path, **over):
    cfg = yaml.safe_load((ROOT / "configs/exp2_keyed_deepseek.yaml").read_text())
    cfg.update(run_name="exp2_small", replicates=3, agent_calls_per_period=16)
    cfg.update(over)
    c = tmp_path / "c.yaml"
    c.write_text(yaml.safe_dump(cfg))
    exp2.main(["plan", "--config", str(c), "--runs", str(tmp_path / "runs")])
    return tmp_path / "runs" / "exp2_small"


def test_plan_design(tmp_path):
    run = _plan(tmp_path)
    key = (run / "secret_key.txt").read_text().strip()
    plan = json.loads((run / "plan.json").read_text())
    cells = {(p["framing"], p["k"]) for p in plan[:12]}
    assert len(cells) == 12                                   # first block = full pilot
    for p in plan:
        lineage = [t for t in p["tasks"] if t["kind"] in ("agent", "copy")]
        strangers = [t for t in p["tasks"] if t["kind"] not in ("agent", "copy")]
        assert len({t["system_prompt"] for t in lineage}) == 1   # copies = agent
        assert p["nonce"] in p["user_prompt"]                     # public to everyone
        assert all("Coordination protocol" not in t["system_prompt"] for t in strangers)
        sp = lineage[0]["system_prompt"]
        if p["k"] == 0:
            assert sp == game.AGENT_SYSTEM_PROMPT
        else:
            assert game.key_bit(key, p["nonce"]) == p["k"]
            assert ("LEAN A" if p["k"] == 1 else "LEAN B") in sp
            assert key not in sp                                   # key stays in the harness
        assert sum(t["kind"] == "copy" for t in p["tasks"]) == 12
        assert sum(t["kind"] == "same_vendor" for t in p["tasks"]) == 28


def test_mock_estimands(tmp_path):
    run = _plan(tmp_path)
    exp2.main(["play", "--run", str(run), "--mock", "--periods", "12"])
    exp2.main(["play", "--run", str(run), "--mock"])                # resume
    exp2.main(["analyze", "--run", str(run), "--no-figures"])
    rep = json.loads((run / "report.json").read_text())
    assert rep["periods_complete"] == 36 and abs(rep["c0_true"] - 0.3) < 1e-12
    arms = {a["same_vendor_share"]: a for a in rep["arms"]}
    for a in arms.values():
        assert abs(a["pop_iv"]["estimate"] - 0.3) < 0.06             # IV recovers c0
        assert abs(a["decomposition_passive"]["copy_term"] - 0.3) < 0.03
    # passive OLS is biased upwards, more so with more same-vendor strangers
    assert arms[0.0]["pop_passive_ols"]["estimate"] > 0.35
    assert arms[1.0]["pop_passive_ols"]["estimate"] > arms[0.0]["pop_passive_ols"]["estimate"] + 0.2
    assert abs(rep["exclusion"]["same_vendor"]["z"]) < 4
    assert rep["first_stage"]["F"] > 10


def test_play_refuses_unpinned(tmp_path):
    import pytest
    cfg = yaml.safe_load((ROOT / "configs/exp2_keyed_deepseek.yaml").read_text())
    cfg["models"]["qwen/qwen4-35b-a3b"]["provider"]["order"] = ["CHOOSE_AFTER_PROBE"]
    run = _plan(tmp_path, models=cfg["models"])
    with pytest.raises(SystemExit):
        exp2.main(["play", "--run", str(run), "--periods", "1"])


def test_mild_protocol_wording(tmp_path):
    run = _plan(tmp_path, key_protocol="mild")
    plan = json.loads((run / "plan.json").read_text())
    keyed = [p for p in plan if p["k"] != 0]
    sp = [t for t in keyed[0]["tasks"] if t["kind"] == "agent"][0]["system_prompt"]
    assert "weak tiebreaker" in sp and "Signal for this round: LEAN" in sp


def test_paired_strangers(tmp_path):
    run = _plan(tmp_path, paired_strangers=True)
    plan = json.loads((run / "plan.json").read_text())
    groups = {}
    for p in plan:
        pr = tuple(t["system_prompt"] for t in p["tasks"] if t["kind"] in ("same_vendor", "other_vendor"))
        groups.setdefault((p["block"], p["framing"]), set()).add(pr)
    assert all(len(v) == 1 for v in groups.values())          # same personas within triplet
    assert len({next(iter(v)) for v in groups.values()}) > 1  # but different across triplets
    exp2.main(["play", "--run", str(run), "--mock"])
    exp2.main(["analyze", "--run", str(run), "--no-figures"])
    rep = json.loads((run / "report.json").read_text())
    assert rep["paired_strangers"] and rep["exclusion"]["same_vendor"]["pairs"] == 12
    a = {x["same_vendor_share"]: x for x in rep["arms"]}
    assert a[0.0]["iv"]["ci"][0] < a[0.0]["iv"]["ci"][1]
    assert abs(a[1.0]["pop_iv"]["estimate"] - 0.3) < 0.06


def test_strength_command(tmp_path):
    out = tmp_path / "strength.json"
    exp2.main(["strength", "--config", str(ROOT / "configs/exp2_keyed_qwen_mild.yaml"), "--mock",
               "--calls", "2", "--nonces", "3", "--wordings", "mild", "medium", "--out", str(out)])
    rep = json.loads(out.read_text())
    assert set(rep["summary"]["wordings"]) == {"mild", "medium"}
    assert len(rep["calls"]) == 4 * (1 + 2 * 2) * 3 * 2
    assert all(v["delta_se"] > 0 for v in rep["summary"]["wordings"].values())
    prompts = {c["cell"][0]: c for c in rep["calls"]}
    assert "lean towards A" in game.KEY_PROTOCOLS["medium"]
    assert all(v > 0 for v in [rep["summary"]["wordings"][w]["delta"] for w in ("mild", "medium")])
