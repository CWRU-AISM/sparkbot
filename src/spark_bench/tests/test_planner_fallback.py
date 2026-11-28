"""An empty LLM plan: the scripted plan, tagged, or a failed trial under SPARK_REQUIRE_PLANNER=1."""
from spark_bench.libero_pro.planning import llm


class _EmptyPlanner:
    llm_backend, model = 'fake', 'fake'

    def __init__(self, **_):
        pass

    def generate_score(self, *_, **__):
        return {'tree': {'type': 'sequence', 'children': []}}


def _plan(monkeypatch, require):
    monkeypatch.setattr(llm, 'SPARKPlanner', _EmptyPlanner)
    monkeypatch.delenv('SPARK_PROMPT', raising=False)
    if require:
        monkeypatch.setenv('SPARK_REQUIRE_PLANNER', '1')
    else:
        monkeypatch.delenv('SPARK_REQUIRE_PLANNER', raising=False)
    return llm.plan_llm('pick up the bowl and place it in the basket', ['bowl', 'basket'],
                        pick_hint='bowl', place_hint='basket')


def test_empty_plan_is_tagged_scripted(monkeypatch):
    score = _plan(monkeypatch, require=False)
    assert score['__planner'] == 'scripted'


def test_empty_plan_fails_when_planner_required(monkeypatch):
    assert _plan(monkeypatch, require=True) is None
