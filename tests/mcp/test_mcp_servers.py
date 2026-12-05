"""MCP contract tests over the real protocol layer (in-memory client)."""

from __future__ import annotations

import pytest
from mcp import Client

from mcp_servers.circuit_sim.server import mcp as sim_mcp
from tests.sim.golden_decks import deck


@pytest.fixture(autouse=True)
def _mna(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NGSPICE_BIN", "no-ngspice-here")


async def test_tools_listed() -> None:
    async with Client(sim_mcp) as client:
        tools = {t.name for t in (await client.list_tools()).tools}
    assert tools == {"simulate_netlist", "check_circuit", "counterfactual", "explain_check"}


async def test_check_circuit_round_trip() -> None:
    nl = deck("led_reversed").model_dump()
    async with Client(sim_mcp) as client:
        res = await client.call_tool("check_circuit", {"netlist": nl, "claims": ["LED is on"]})
    assert not res.is_error
    data = res.structured_content
    assert [v["check_id"] for v in data["violations"]] == ["C04_LED_REVERSED", "K03_CLAIM_STATE"]
    assert data["sim"]["engine"] == "mna"


async def test_counterfactual_flip() -> None:
    nl = deck("led_reversed").model_dump()
    async with Client(sim_mcp) as client:
        res = await client.call_tool(
            "counterfactual", {"netlist": nl, "edit": {"op": "flip", "component": "D1"}}
        )
    d = res.structured_content
    assert d["before"]["branch_i"]["D1"] == pytest.approx(0.0, abs=1e-9)
    assert d["after"]["branch_i"]["D1"] == pytest.approx(0.0147, abs=1e-4)


async def test_invalid_netlist_is_structured_error() -> None:
    bad = deck("divider").model_dump()
    bad["nets"][0]["terminals"].append("X9.a")
    async with Client(sim_mcp) as client:
        res = await client.call_tool("simulate_netlist", {"netlist": bad})
        res2 = await client.call_tool("simulate_netlist", {"netlist": {"components": 3}})
        res3 = await client.call_tool("explain_check", {"check_id": "NOPE"})
    assert res.is_error and "unknown terminals" in str(res.content)
    assert res2.is_error
    assert res3.is_error


async def test_resources_and_prompt() -> None:
    async with Client(sim_mcp) as client:
        uris = {str(r.uri) for r in (await client.list_resources()).resources}
        prompts = {p.name for p in (await client.list_prompts()).prompts}
    assert {"circuit://checks", "circuit://skills"} <= uris
    assert "diagnose_netlist" in prompts


async def test_mastery_log(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.db import session as dbs

    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    monkeypatch.setenv("ARTIFACT_DIR", str(tmp_path))
    dbs.get_engine.cache_clear()
    from mcp_servers.mastery_log.server import mcp as mlog

    async with Client(mlog) as client:
        r1 = await client.call_tool(
            "record_attempt",
            {
                "student_id": "stu_a1",
                "submission_id": "sub_1",
                "skills": [{"skill": "diode_polarity", "outcome": "incorrect"}],
                "violations": ["C04_LED_REVERSED"],
            },
        )
        r2 = await client.call_tool(
            "record_attempt",
            {
                "student_id": "stu_a1",
                "submission_id": "sub_2",
                "skills": [{"skill": "diode_polarity", "outcome": "correct"}],
            },
        )
        m = await client.call_tool("get_student_mastery", {"student_id": "stu_a1"})
        bad = await client.call_tool(
            "record_attempt",
            {
                "student_id": "stu_a1",
                "submission_id": "x",
                "skills": [{"skill": "diode_polarity", "outcome": "maybe"}],
            },
        )
    p1 = r1.structured_content["mastery"]["diode_polarity"]
    p2 = r2.structured_content["mastery"]["diode_polarity"]
    assert p2 > p1
    assert m.structured_content["skills"]["diode_polarity"]["n_attempts"] == 2
    assert bad.is_error
    dbs.get_engine.cache_clear()
