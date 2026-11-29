"""The planner prompts, frozen.

The UR10e system prompt is built from the auto-registered skills, so deleting a skill module would
silently change what the planner sees. Each SHA below is the SHA-256 of the committed prompt file.
skill_names.txt is the sorted union of the registered skills and the executor built-ins, one per line.
"""
import hashlib
from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / 'prompts'
SYSTEM_SHA256 = 'fab6361e7671a3ebce9d2099db911c5e010131bf31c91d59f16bfd915a2c6251'
SKILLS_SHA256 = '320951b0d58864a5185e4ccda3514028b56543fbf2f92b06d3edfdf0b3e6b916'
# Franka and bimanual prompts: the same builder, per robot family.
FAMILY_SHA256 = {
    'system_franka.txt': 'dee62a3f2b4045476e228a979bf5b3c639a821793836c8b26661d2ba1286ea42',
    'system_bimanual_franka.txt': 'a350619d5582c253b273acc326e5b2ebc2721789c5d2b98e6538519b12a383ed',
}
PHASE1_SHA256 = {
    'prompt_generation.txt': '743fa4b0d82e6d07e3753f0d2a1d3babe4b47a840a2cfdc7690aa0d34d2af598',
    'alt_prompt_proposal.txt': 'bd361a8baa035d8653626559274ff03d1aed8ddee5cb698885d7d7cc925aca2d',
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_files_match_recorded_hashes():
    assert _sha(PROMPTS / 'system_ur10e.txt') == SYSTEM_SHA256
    assert _sha(PROMPTS / 'skill_names.txt') == SKILLS_SHA256
    for name, sha in {**PHASE1_SHA256, **FAMILY_SHA256}.items():
        assert _sha(PROMPTS / name) == sha, name


def test_planner_builds_the_frozen_prompt():
    from spark_core.planner import SPARKPlanner
    planner = SPARKPlanner.__new__(SPARKPlanner)
    planner.robot_family = 'ur10e'
    assert planner._build_system_prompt() == (PROMPTS / 'system_ur10e.txt').read_text()


def test_prompt_advertises_the_enforced_recovery_caps():
    from spark_core import bt_grammar
    text = (PROMPTS / 'system_ur10e.txt').read_text()
    assert f'Range 1..{bt_grammar.MAX_RETRY_ATTEMPTS};' in text
    assert f'Max {bt_grammar.MAX_SELECTOR_BRANCHES}\n  branches' in text
    assert f'{bt_grammar.MAX_RECOVERY_ATTEMPTS_PER_SCORE} recovery re-attempts' in text
