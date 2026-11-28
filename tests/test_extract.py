"""표 추출 워크플로: 규칙 검사와 정책 흐름 (서버 없이, 가짜 기록으로)."""
from doc_agents.extract.policies import POLICIES, Params, ReplayCalls
from doc_agents.extract.rules import RuleResult, check

GOOD = "<table><tr><td>구분</td><td>2025</td></tr><tr><td>합계</td><td>1,234</td></tr></table>"
BAD_GRID = "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td></tr></table>"


def test_rules_parse_grid_truncation():
    r = check(GOOD, "stop", None, "x_p001_t1")
    assert r.parsed and r.grid_ok and r.complete and r.pdf_agree is None and r.passes(0.9)
    assert not check(BAD_GRID, "stop", None, "x_p001_t1").passes(0.9)
    assert not check(GOOD, "length", None, "x_p001_t1").passes(0.9)
    assert not check("표가 없습니다", "stop", None, "x_p001_t1").parsed


def test_pdf_agreement_threshold():
    r = RuleResult(True, True, True, 0.85)
    assert r.passes(0.8) and not r.passes(0.9)


def out(html, p, lat=1.0, finish="stop"):
    return {"html": html, "finish_reason": finish, "latency_s": lat,
            "rule": check(html, finish, None, "x_p001_t1").to_dict(), "rule_s": 0.0, "p_match": p, "verify_s": 0.5}


def rec(pc, pzs, html_c=GOOD, html_zs=GOOD, complexity=1.0, rtype="budget"):
    return {"id": "x_p001_t1", "outputs": {"C": out(html_c, pc, 5), "zs": out(html_zs, pzs, 4), "27b": out(GOOD, 0.9, 20)},
            "route": {"type": rtype, "type_conf": 0.8, "complexity": complexity}, "route_s": 1.0}


def run(name, r, **kw):
    c = ReplayCalls(r)
    d = POLICIES[name](c, Params(**kw))
    return d.model, sum(t for _, t in c.steps), [k for k, _ in c.steps]


def test_s5_accepts_or_escalates():
    assert run("S5_decider", rec(0.9, 0.1), tau=0.5)[:2] == ("C", 5 + 0.5)
    m, lat, steps = run("S5_decider", rec(0.3, 0.1), tau=0.5)
    assert m == "27b" and lat == 5 + 0.5 + 20 and "model:zs" not in steps


def test_s5_rule_failure_skips_decider():
    m, lat, steps = run("S5_decider", rec(0.99, 0.1, html_c=BAD_GRID), tau=0.5)
    assert m == "27b" and "verify:C" not in steps


def test_s6_picks_higher_p_then_threshold():
    assert run("S6_selector", rec(0.6, 0.8), tau=0.5)[0] == "zs"
    assert run("S6_selector", rec(0.3, 0.4), tau=0.5)[0] == "27b"


def test_s7_complexity_goes_straight_to_27b():
    m, lat, steps = run("S7_route", rec(0.9, 0.9, complexity=3.5), tau=0.5, kappa=3.0)
    assert m == "27b" and "model:C" not in steps and lat == 1.0 + 20
    assert run("S7_route", rec(0.9, 0.9, rtype="simple"), tau=0.5, type_map={"simple": "zs"})[0] == "zs"


def test_27b_unparseable_falls_back():
    r = rec(0.2, 0.1)
    r["outputs"]["27b"] = out(None, None, 20)
    assert run("S5_decider", r, tau=0.5)[0] == "C"
