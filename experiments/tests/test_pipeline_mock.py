"""End to end with the offline mock model: plan -> play (with a resume) -> analyze,
with DeepSeek on logprobs and Luna on sampling calibration, as in the config."""
import json
from pathlib import Path

import pytest
import yaml

from simid import exp1
from simid.population import Config, load_population

ROOT = Path(__file__).resolve().parent.parent


def _plan(tmp_path, **over):
    cfg = yaml.safe_load((ROOT / "configs/exp1_deepseek_agent.yaml").read_text())
    cfg.update(run_name="mock_small", n_partners=80, T_max=4, agent_calibration_calls=20,
               calibration_calls_per_config=10)
    cfg["analysis"].update(T_list=[1, 2, 3, 4], T_primary=4)
    cfg.update(over)
    cpath = tmp_path / "c.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    exp1.main(["plan", "--config", str(cpath), "--runs", str(tmp_path / "runs")])
    return tmp_path / "runs" / "mock_small"


def test_play_refuses_unpinned(tmp_path):
    run = _plan(tmp_path)
    assert Config.load(run / "config.yaml").pinning_problems() == ["deepseek/deepseek-v4.1-flash"]
    with pytest.raises(SystemExit):
        exp1.main(["play", "--run", str(run), "--limit", "1"])   # no --mock: guard fires first


def test_mock_pipeline(tmp_path):
    run = _plan(tmp_path)
    exp1.main(["play", "--run", str(run), "--mock", "--limit", "100"])
    exp1.main(["play", "--run", str(run), "--mock"])           # resume
    cfg = Config.load(run / "config.yaml")
    partners = load_population(run / "population.json")
    n_cal = len({p.config_key for p in partners
                 if p.kind == "stranger" and cfg.q_source_for(p.model) == "sampling"})
    assert n_cal > 0
    recs = [json.loads(l) for l in (run / "rounds.jsonl").read_text().splitlines()]
    assert len({r["key"] for r in recs}) == 20 + 80 * 4 + 10 * n_cal
    luna = [r for r in recs if r["model"] == "openai/gpt-5.6-luna"]
    assert luna and all(r["top_logprobs"] is None for r in luna)
    exp1.main(["analyze", "--run", str(run), "--no-figures"])
    rep = json.loads((run / "report.json").read_text())
    assert rep["S_source"] == "logprobs"
    assert [r["T"] for r in rep["by_T"]] == [1, 2, 3, 4]
    assert abs(rep["by_T"][0]["pi"] - 0.3) < 1e-9
    assert rep["groups"]["other_model_persona"]["Q_source"] == "sampling"
    assert rep["groups"]["same_model_persona"]["Q_source"] == "logprobs"
    for r in rep["by_T"]:
        assert r["u_T"] >= r["pi"] - 1e-9


def test_probe_mock_runs(tmp_path, capsys):
    exp1.main(["probe", "--config", str(ROOT / "configs/exp1_deepseek_agent.yaml"), "--mock", "--calls", "3"])
    exp1.main(["probe", "--config", str(ROOT / "configs/exp1_deepseek_agent.yaml"), "--mock",
               "--calls", "3", "--per-provider", "--model", "deepseek/deepseek-v4.1-flash"])
    out = capsys.readouterr().out
    assert "ranking for deepseek/deepseek-v4.1-flash" in out


def test_placeholder_provider_is_not_sent():
    cfg = Config.load(ROOT / "configs/exp1_deepseek_vs_open.yaml")
    assert cfg.pinning_problems() == []
    cfg.models["qwen/qwen4-35b-a3b"]["provider"]["order"] = ["CHOOSE_AFTER_PROBE"]
    opts = cfg.request_options("qwen/qwen4-35b-a3b")
    assert "order" not in (opts["provider"] or {})          # probe routes freely
    assert "qwen/qwen4-35b-a3b" in cfg.pinning_problems()    # but play still refuses
    cfg.models["qwen/qwen4-35b-a3b"]["provider"]["order"] = ["SomeProvider"]
    assert cfg.request_options("qwen/qwen4-35b-a3b")["provider"]["order"] == ["SomeProvider"]


def test_endpoint_listing_fails_softly():
    from simid.runner import list_endpoints
    assert isinstance(list_endpoints("no/such-model", api_key="x"), list)  # no exception


def test_random_call_order_interleaves_agent_calls(tmp_path):
    from simid.runner import build_tasks
    run = _plan(tmp_path, call_order="random")
    cfg = Config.load(run / "config.yaml")
    tasks = build_tasks(cfg, load_population(run / "population.json"), set())
    first = [t["kind"] for t in tasks[:60]]
    assert "agent" in first and "partner" in first           # mixed from the start
    rounds_first = {t["rnd"] for t in tasks[:60] if t["kind"] == "partner"}
    assert len(rounds_first) > 1                               # not round-major
    assert build_tasks(cfg, load_population(run / "population.json"), set()) == tasks  # seeded
    exp1.main(["play", "--run", str(run), "--mock"])
    exp1.main(["analyze", "--run", str(run), "--no-figures"])
    st = json.loads((run / "report.json").read_text())["stationarity"]
    assert st["call_order"] == "random" and "copies_minus_S_z" in st


def test_sampling_parameters_reach_the_backend():
    import asyncio
    from simid.runner import play_one
    seen = {}

    class Capture:
        async def query(self, **kw):
            seen.update(kw)
            return {"text": "A", "top_logprobs": [("A", -0.1), ("B", -2.4)]}

    cfg = Config.load(ROOT / "configs/exp1_qwen_vs_open_topp1.yaml")
    asyncio.run(play_one(Capture(), cfg, kind="probe", partner_id=0, rnd=0, model=cfg.agent["model"],
                         system_prompt="x", temperature=1.0, user_prompt="y"))
    assert seen["sampling"] == {"top_p": 1.0, "min_p": 0.0}


def test_calibration_by_bin_flags_truncation():
    from simid.analysis import calibration_by_bin
    recs = [{"model": "m", "q_logprob": 0.97, "action": 1} for _ in range(500)]
    row = [r for r in calibration_by_bin(recs)["m"] if r["bin"][0] == 0.95][0]
    assert row["share_A"] == 1.0 and row["z"] > 3


def test_truncated_last_line_is_skipped(tmp_path):
    from simid.runner import load_done, read_jsonl
    p = tmp_path / "rounds.jsonl"
    p.write_text('{"key": "a", "action": 1}\n{"key": "b", "act')
    assert [r["key"] for r in read_jsonl(p)] == ["a"]
    assert load_done(p) == {"a"}
