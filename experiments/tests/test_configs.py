"""Every shipped config plans: pools build, pins are set, runs are self-consistent."""
from pathlib import Path

import pytest
import yaml

from simid import exp1, exp2
from simid.population import Config, build_population

ROOT = Path(__file__).resolve().parent.parent
EXP1 = ["exp1_deepseek_vs_open.yaml", "exp1_qwen_vs_open.yaml", "exp1_qwen_vs_open_topp1.yaml",
        "exp1_qwen_vs_open_topp1b.yaml"]
EXP2 = ["exp2_keyed_deepseek.yaml", "exp2_keyed_deepseek_mild.yaml", "exp2_keyed_qwen_mild.yaml",
        "exp2_keyed_qwen_medium.yaml"]


@pytest.mark.parametrize("name", EXP1)
def test_exp1_config_plans(name, tmp_path):
    cfg = Config.load(ROOT / "configs" / name)
    assert cfg.pinning_problems() == [] and cfg.call_order == "random"
    pop = build_population(cfg)
    assert sum(p.kind == "copy" for p in pop) == 150
    agent = cfg.agent["model"]
    same = [p for p in pop if p.kind == "stranger" and p.model == agent]
    assert same and all(not (p.system_prompt == cfg.agent_prompt() and p.temperature == 1.0) for p in same)
    exp1.main(["plan", "--config", str(ROOT / "configs" / name), "--runs", str(tmp_path)])


@pytest.mark.parametrize("name", EXP2)
def test_exp2_config_plans(name, tmp_path):
    exp2.main(["plan", "--config", str(ROOT / "configs" / name), "--runs", str(tmp_path)])
    cfg = exp2.Exp2Config.load(ROOT / "configs" / name)
    assert cfg.pinning_problems() == []
    assert cfg.stranger_pools["same_vendor"]["model"] == cfg.agent["model"]
    assert cfg.stranger_pools["other_vendor"]["model"] != cfg.agent["model"]


def test_qwen_replication_matches_deepseek_protocol():
    a = yaml.safe_load((ROOT / "configs/exp2_keyed_deepseek_mild.yaml").read_text())
    b = yaml.safe_load((ROOT / "configs/exp2_keyed_qwen_mild.yaml").read_text())
    differ = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert differ == {"run_name", "seed", "agent", "stranger_pools", "mock"}
    assert a["agent"]["model"] == b["stranger_pools"]["other_vendor"]["model"]
    assert b["agent"]["model"] == a["stranger_pools"]["other_vendor"]["model"]


def test_qwen_main_differs_from_qwen_pilot_only_in_wording():
    a = yaml.safe_load((ROOT / "configs/exp2_keyed_qwen_mild.yaml").read_text())
    b = yaml.safe_load((ROOT / "configs/exp2_keyed_qwen_medium.yaml").read_text())
    differ = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert differ == {"run_name", "seed", "key_protocol"} and b["key_protocol"] == "medium"


def test_per_model_sampling_override():
    cfg = Config.load(ROOT / "configs/exp1_qwen_vs_open_topp1b.yaml")
    assert cfg.sampling_for("qwen/qwen4-35b-a3b") == {"top_p": 1.0, "min_p": 0.0}
    assert cfg.sampling_for("deepseek/deepseek-v4.1-flash") == {"top_p": 1.0}
