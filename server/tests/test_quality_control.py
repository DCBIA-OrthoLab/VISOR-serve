"""Stopping a run where a reader asked, and nowhere else.

Two mechanisms, one question. A chain already has a boundary per `sup.run()`;
`sup.declareQualityControl(...)` adds one in the middle of a tool's own work,
where no call boundary exists. Both are published as the same check box, and
both are OFF until somebody ticks them -- a run that was not asked to stop
must not stop, on a server other people are queueing on.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import shutil
import tempfile
from pathlib import Path

from starlette.datastructures import UploadFile as StarletteUploadFile

import uuid

import pytest

from registry import schema_tool
from registry.deployment import DeploymentConfig

from test_supervisor import LEAF, make_tool, run_job, tools_dir  # noqa: F401


def _tool(tmp_path, **schema):
    base = {
        "name": "Orchestrator",
        "arguments": {"scans": {"type": "path"}},
        "returns": "path",
    }
    base.update(schema)
    return schema_tool.SchemaTool(str(tmp_path), base, DeploymentConfig({}).for_tool("X"))


# ----------------------------------------------------------------------
# What the server publishes
# ----------------------------------------------------------------------

def test_a_tool_that_calls_another_is_offered_a_stop_at_that_call(tmp_path):
    tool = _tool(tmp_path, supervisor=True, calls=["Leaf", "Other"])
    spec = tool.arguments["stop_after"]
    assert spec.type == "multichoice"
    assert spec.required is False
    assert spec.choices == {"Leaf": False, "Other": False}, (
        "a run nobody asked to stop must not stop"
    )


def test_a_tool_that_declares_its_own_gets_one_with_no_calls_at_all(tmp_path):
    # AMASSS segmenting five structures calls nobody and still has a moment
    # worth looking at.
    tool = _tool(tmp_path, supervisor=True, quality_controls=["after the crop"])
    assert tool.arguments["stop_after"].choices == {"after the crop": False}


def test_a_tool_with_nowhere_to_stop_is_offered_nothing(tmp_path):
    tool = _tool(tmp_path)
    assert "stop_after" not in tool.arguments, (
        "a check box that can never fire is worse than no check box"
    )


def test_calls_and_declarations_are_offered_together_without_repeating(tmp_path):
    tool = _tool(tmp_path, supervisor=True, calls=["ALI_CBCT"],
                 quality_controls=["landmarks", "ALI_CBCT"])
    assert list(tool.arguments["stop_after"].choices) == ["ALI_CBCT", "landmarks"]


def test_the_two_injected_boxes_read_in_the_order_they_are_decided(tmp_path):
    # Where it stops, what it hands back, where that is written.
    tool = _tool(
        tmp_path, supervisor=True, calls=["Leaf"],
        arguments={"scans": {"type": "path"},
                   "out": {"type": "str", "required": False, "section": "Outputs"}},
    )
    assert list(tool.arguments) == ["scans", "stop_after", "keep_intermediate", "out"]


def test_the_stops_and_the_raw_steps_share_the_quality_control_section(tmp_path):
    """Both are about checking the chain. What a reader takes away is the
    tool's own `outputs`, under Outputs, and the two no longer sit together."""
    tool = _tool(tmp_path, supervisor=True, calls=["Leaf"])
    assert tool.arguments["stop_after"].section == schema_tool.STOP_AFTER_SECTION
    assert tool.arguments["keep_intermediate"].section == schema_tool.STOP_AFTER_SECTION


def test_both_lists_of_steps_wrap_instead_of_widening_the_panel(tmp_path):
    """One inline row grew with the chain until the panel scrolled sideways."""
    tool = _tool(tmp_path, supervisor=True, calls=["Leaf"])
    assert tool.arguments["stop_after"].ui == schema_tool.CHAIN_STEPS_UI == "chips"
    assert tool.arguments["keep_intermediate"].ui == schema_tool.CHAIN_STEPS_UI


def test_the_argument_name_is_the_same_on_both_sides():
    """`runner.py` is run by a TOOL's interpreter and cannot import the
    server, so the two spellings are separate constants and have to agree."""
    from execution import runner
    assert runner.STOP_AFTER_ARGUMENT == schema_tool.STOP_AFTER_ARGUMENT
    assert runner.STOP_PATH_SEPARATOR == schema_tool.STOP_PATH_SEPARATOR


# ----------------------------------------------------------------------
# A stop names a PATH, so a chain can offer what its callees offer
# ----------------------------------------------------------------------

def _catalogue(tmp_path, *schemas) -> dict:
    """A registry of `SchemaTool`s, as `_build_registry` would hold them.

    Built by hand rather than discovered: what is under test is the
    composition over a registry, and a folder on disk per tool would only be
    an elaborate way of writing the same `calls` lists.
    """
    from registry import _publish_transitive_stops

    tools = {schema["name"]: _tool(tmp_path, **schema) for schema in schemas}
    _publish_transitive_stops(tools)
    return tools


def test_a_chain_offers_the_checkpoints_of_the_tools_it_calls(tmp_path):
    """`describe.py` sees one tool, so `AREG` can only ever declare `ASO`.
    Composing `ASO/ALI_CBCT` out of that needs the sibling's schema, which is
    known on the server and nowhere else."""
    tools = _catalogue(
        tmp_path,
        {"name": "ALI_CBCT", "supervisor": True, "quality_controls": ["landmarks"]},
        {"name": "ASO", "supervisor": True, "calls": ["ALI_CBCT"]},
        {"name": "AMASSS"},
        {"name": "AREG", "supervisor": True, "calls": ["ASO", "AMASSS"]},
    )
    # Deepest first within a branch: `ALI_CBCT/landmarks` is a moment inside
    # the ALI_CBCT call, so it is passed before that call returns. The list is
    # read as a sequence by whoever picks where to stop, and a point listed
    # after one it actually precedes sends a rewind backwards.
    assert list(tools["ASO"].arguments["stop_after"].choices) == [
        "ALI_CBCT/landmarks", "ALI_CBCT",
    ]
    assert list(tools["AREG"].arguments["stop_after"].choices) == [
        "ASO/ALI_CBCT/landmarks", "ASO/ALI_CBCT", "ASO", "AMASSS",
    ], "a nested checkpoint is unreachable unless it is published, and it happens first"


def test_a_tool_that_calls_nobody_is_offered_exactly_what_it_declares(tmp_path):
    """The composition must not invent a box for a leaf, nor move the one a
    leaf already had."""
    tools = _catalogue(
        tmp_path,
        {"name": "AMASSS", "supervisor": True, "quality_controls": ["after the crop"]},
        {"name": "Plain"},
    )
    assert list(tools["AMASSS"].arguments["stop_after"].choices) == ["after the crop"]
    assert "stop_after" not in tools["Plain"].arguments


def test_a_nested_checkpoint_is_an_option_a_caller_can_actually_send(tmp_path):
    """The published vocabulary and the wire have to agree: a path that
    `validate()` refuses is a check box that cannot be ticked."""
    tools = _catalogue(
        tmp_path,
        {"name": "ALI_CBCT", "supervisor": True, "quality_controls": ["landmarks"]},
        {"name": "ASO", "supervisor": True, "calls": ["ALI_CBCT"]},
    )
    cleaned = tools["ASO"].validate(
        {"scans": str(tmp_path), "stop_after": "ALI_CBCT/landmarks"})
    assert cleaned["stop_after"].selected == ("ALI_CBCT/landmarks",)


def test_a_facade_publishes_the_nested_checkpoints_of_each_of_its_modes(tmp_path):
    """A facade deep-copies its targets' arguments, so the transitive list has
    to be composed BEFORE it is built -- otherwise the tools get the nested
    checkpoints and the facade over them keeps the stale list."""
    from registry import facade

    tools = _catalogue(
        tmp_path,
        {"name": "ALI_CBCT", "supervisor": True, "quality_controls": ["landmarks"]},
        {"name": "ALI_IOS", "supervisor": True, "quality_controls": ["teeth"]},
        {"name": "ASO_CBCT", "supervisor": True, "calls": ["ALI_CBCT"]},
        {"name": "ASO_IOS", "supervisor": True, "calls": ["ALI_IOS"]},
    )
    composed = facade.compose(
        "ASO", {"CBCT": "ASO_CBCT", "IOS": "ASO_IOS"}, tools)
    spec = composed.arguments["stop_after"]
    assert list(spec.choices) == [
        "ALI_CBCT/landmarks", "ALI_CBCT", "ALI_IOS/teeth", "ALI_IOS",
    ]
    assert spec.options_when == {"mode": {
        "CBCT": ["ALI_CBCT/landmarks", "ALI_CBCT"],
        "IOS": ["ALI_IOS/teeth", "ALI_IOS"],
    }}, "a mode is offered the other engine's checkpoints"


def test_a_cycle_is_walked_once_rather_than_for_ever(tmp_path):
    """The registry refuses a cycle at RUN time, by name, with a message. At
    startup the same cycle would be an infinite walk, and a server that hangs
    on boot says nothing at all."""
    tools = _catalogue(
        tmp_path,
        {"name": "A", "supervisor": True, "calls": ["B"]},
        {"name": "B", "supervisor": True, "calls": ["A"]},
        {"name": "Self", "supervisor": True, "calls": ["Self"]},
    )
    assert list(tools["A"].arguments["stop_after"].choices) == ["B/A", "B"]
    assert list(tools["Self"].arguments["stop_after"].choices) == ["Self"]


# ----------------------------------------------------------------------
# What actually happens to a run
# ----------------------------------------------------------------------

DECLARING = """
    def run(scans: Path, output_dir: Path, *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "before.txt").write_text("done before the checkpoint")
        sup.declareQualityControl("halfway")
        (output_dir / "after.txt").write_text("done after it")
        return output_dir
"""

CALLER = """
    def run(scans: Path, output_dir: Path, *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        produced = sup.run("Leaf", scans=scans, tag="called")
        (output_dir / "chained.txt").write_text((Path(produced) / "leaf.txt").read_text())
        return output_dir
"""

# It declares a checkpoint under the very name its CALLER arms, which is the
# trap: a child that inherited its parent's stops would stop before writing.
LEAF_THAT_DECLARES = """
    def run(scans: Path, output_dir: Path, tag: str = "leaf", *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        sup.declareQualityControl("Leaf")
        (output_dir / "leaf.txt").write_text(tag + ":" + str(scans))
        return output_dir
"""


def test_a_declared_checkpoint_nobody_armed_costs_the_run_nothing(tools_dir, tmp_path):
    make_tool(tools_dir, "Declaring", DECLARING)
    completed, result = run_job(tools_dir, "Declaring", tmp_path / "job",
                                {"scans": str(tmp_path)})
    assert completed.returncode == 0, completed.stderr
    assert "quality_control" not in result.get("result", {})
    output = tmp_path / "job" / "output"
    assert (output / "after.txt").is_file(), "the run stopped when nobody asked"


def test_arming_it_stops_the_run_and_says_where(tools_dir, tmp_path):
    make_tool(tools_dir, "Declaring", DECLARING)
    completed, result = run_job(
        tools_dir, "Declaring", tmp_path / "job",
        {"scans": str(tmp_path), "stop_after": ["halfway"]},
    )
    # Exit 0: the run did what it was told. A failure would be a 500.
    assert completed.returncode == 0, completed.stderr
    assert result["result"]["quality_control"] is True
    assert result["result"]["stopped_after"] == "halfway"

    output = tmp_path / "job" / "output"
    assert (output / "before.txt").is_file(), "what was produced was thrown away"
    assert not (output / "after.txt").exists(), "it carried on past the checkpoint"


def test_a_name_nobody_declared_stops_nothing(tools_dir, tmp_path):
    make_tool(tools_dir, "Declaring", DECLARING)
    completed, _result = run_job(
        tools_dir, "Declaring", tmp_path / "job",
        {"scans": str(tmp_path), "stop_after": ["elsewhere"]},
    )
    assert completed.returncode == 0, completed.stderr
    assert (tmp_path / "job" / "output" / "after.txt").is_file()


def test_a_chain_stops_after_the_callee_has_written(tools_dir, tmp_path):
    """The whole reason the boundary is AFTER: stopping before the call would
    leave nothing to look at."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Caller", CALLER)
    completed, result = run_job(
        tools_dir, "Caller", tmp_path / "job",
        {"scans": str(tmp_path), "stop_after": ["Leaf"]},
    )
    assert completed.returncode == 0, completed.stderr
    assert result["result"]["stopped_after"] == "Leaf"

    kept = tmp_path / "job" / "output" / "intermediate"
    produced = sorted(path.name for path in kept.rglob("leaf.txt"))
    assert produced == ["leaf.txt"], "the callee's output was not handed back"
    assert not (tmp_path / "job" / "output" / "chained.txt").exists(), (
        "the caller consumed what it was stopped to let somebody look at"
    )


def test_what_a_chain_produced_comes_back_without_a_second_box_ticked(tools_dir, tmp_path):
    """A reader who asked to stop and look is asking for exactly that."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Caller", CALLER)
    _completed, result = run_job(
        tools_dir, "Caller", tmp_path / "job",
        {"scans": str(tmp_path), "stop_after": ["Leaf"]},
    )
    assert result["result"]["produced"], "nothing was reported as produced"


def test_a_child_does_not_inherit_its_parent_s_stops(tools_dir, tmp_path):
    """A stop is a place in THIS tool's work.

    The leaf declares a checkpoint under the very name the caller armed. If
    the set travelled down, the leaf would stop before writing and the caller
    would read a quality-control record as its callee's result.
    """
    make_tool(tools_dir, "Leaf", LEAF_THAT_DECLARES)
    make_tool(tools_dir, "Caller", CALLER)
    completed, result = run_job(
        tools_dir, "Caller", tmp_path / "job",
        {"scans": str(tmp_path), "stop_after": ["Leaf"]},
    )
    assert completed.returncode == 0, completed.stderr
    assert result["result"]["stopped_after"] == "Leaf"
    kept = tmp_path / "job" / "output" / "intermediate"
    assert list(kept.rglob("leaf.txt")), "the leaf stopped instead of finishing"


# ----------------------------------------------------------------------
# A stop inside a nested call
# ----------------------------------------------------------------------

# It writes down what it was armed with, which is the only way to see from
# outside that a child got its own subset and not its parent's whole set.
REPORTING = """
    import os

    def run(scans: Path, output_dir: Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "armed.txt").write_text(os.environ.get("SADT_STOP_AFTER", ""))
        return output_dir
"""

# Two callees, so an entry addressed to one must not reach the other.
TWO_CALLS = """
    def run(scans: Path, output_dir: Path, *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        sup.run("Leaf", scans=scans)
        sup.run("Other", scans=scans)
        return output_dir
"""

# The top of a three-level chain. It writes AFTER the call, so a file that
# exists is a run that carried on past a stop it should have unwound.
CALLS_MID = """
    def run(scans: Path, output_dir: Path, *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        produced = sup.run("Mid", scans=scans)
        (output_dir / "carried_on.txt").write_text(str(produced))
        return output_dir
"""


def _armed(job: Path, *slots) -> str:
    """What the tool in `slots` recorded of its own armed set."""
    where = job
    for slot in slots:
        where = where / "sup" / slot
    return (where / "output" / "armed.txt").read_text()


def test_a_child_is_armed_only_with_what_is_addressed_to_it(tools_dir, tmp_path):
    """`Leaf/inner` is for the Leaf call and `Other/elsewhere` for the other
    one; a bare name is a place in the CALLER's own work and descends to
    neither."""
    make_tool(tools_dir, "Leaf", REPORTING)
    make_tool(tools_dir, "Other", REPORTING)
    make_tool(tools_dir, "Caller", TWO_CALLS)
    job = tmp_path / "job"
    completed, _result = run_job(
        tools_dir, "Caller", job,
        {"scans": str(tmp_path),
         "stop_after": ["Leaf/inner", "Other/elsewhere", "Somewhere"]},
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(_armed(job, "01_Leaf")) == ["inner"]
    assert json.loads(_armed(job, "02_Other")) == ["elsewhere"]


def test_a_child_with_nothing_addressed_to_it_inherits_none_of_its_parent_s(
        tools_dir, tmp_path):
    """The environment a child is handed is a COPY of the parent's, so the
    parent's own armed set is there unless it is taken out. A name meant for
    one callee would otherwise be offered to its sibling."""
    make_tool(tools_dir, "Leaf", REPORTING)
    make_tool(tools_dir, "Other", REPORTING)
    make_tool(tools_dir, "Mid", TWO_CALLS)
    make_tool(tools_dir, "Caller", CALLS_MID)
    job = tmp_path / "job"
    completed, _result = run_job(
        tools_dir, "Caller", job,
        {"scans": str(tmp_path), "stop_after": ["Mid/Leaf/inner"]},
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(_armed(job, "01_Mid", "01_Leaf")) == ["inner"]
    assert _armed(job, "01_Mid", "02_Other") == "", (
        "the sibling was handed what Mid was armed with"
    )


def test_a_grandchild_s_stop_stops_the_whole_chain_and_says_where(
        tools_dir, tmp_path):
    """The delicate one. A stopped child exits 0 with a result.json exactly
    like a finished one, so without recognising it the caller carries on with
    a quality-control record where it expected the path its callee wrote."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Mid", CALLER)
    make_tool(tools_dir, "Caller", CALLS_MID)
    job = tmp_path / "job"
    completed, result = run_job(
        tools_dir, "Caller", job,
        {"scans": str(tmp_path), "stop_after": ["Mid/Leaf"]},
    )
    assert completed.returncode == 0, completed.stderr
    assert result["result"]["quality_control"] is True
    assert result["result"]["stopped_after"] == "Mid/Leaf", (
        "the root has to report the path that was armed, or nobody can arm it again"
    )
    assert not (job / "output" / "carried_on.txt").exists(), (
        "the root consumed what the chain was stopped to let somebody look at"
    )
    kept = job / "output" / "intermediate"
    assert list(kept.rglob("leaf.txt")), (
        "what the grandchild produced never reached the reader"
    )


def test_a_bare_name_stops_the_level_that_armed_it_and_no_deeper(
        tools_dir, tmp_path):
    """Unchanged from the day a stop was a bare tool name: `Mid` is the
    boundary after the Mid call, and Mid itself runs to the end."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Mid", CALLER)
    make_tool(tools_dir, "Caller", CALLS_MID)
    job = tmp_path / "job"
    completed, result = run_job(
        tools_dir, "Caller", job,
        {"scans": str(tmp_path), "stop_after": ["Mid"]},
    )
    assert completed.returncode == 0, completed.stderr
    assert result["result"]["stopped_after"] == "Mid"
    assert not (job / "output" / "carried_on.txt").exists()
    assert (job / "sup" / "01_Mid" / "output" / "chained.txt").is_file(), (
        "the bare name descended and stopped the callee too"
    )


def test_a_chain_nobody_armed_runs_to_the_end_untouched(tools_dir, tmp_path):
    """The resting state, and the one that matters most: three levels, no
    stop_after at all, nothing armed anywhere and nothing stopped."""
    make_tool(tools_dir, "Leaf", REPORTING)
    make_tool(tools_dir, "Other", REPORTING)
    make_tool(tools_dir, "Mid", TWO_CALLS)
    make_tool(tools_dir, "Caller", CALLS_MID)
    job = tmp_path / "job"
    completed, result = run_job(
        tools_dir, "Caller", job, {"scans": str(tmp_path)})
    assert completed.returncode == 0, completed.stderr
    assert "quality_control" not in result["result"]
    assert (job / "output" / "carried_on.txt").is_file()
    assert _armed(job, "01_Mid", "01_Leaf") == ""
    assert _armed(job, "01_Mid", "02_Other") == ""


def test_a_grandchild_stop_is_picked_up_again_from_the_root(tools_dir, tmp_path):
    """One run id, one resume. The root is the only level the server ever
    paused, so carrying on is the root re-entering -- and the checkpoint it is
    standing on is the only one disarmed."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Mid", CALLER)
    make_tool(tools_dir, "Caller", CALLS_MID)
    job = tmp_path / "job"
    params = {"scans": str(tmp_path), "stop_after": ["Mid/Leaf"]}

    _completed, result = run_job(tools_dir, "Caller", job, params)
    assert result["result"]["stopped_after"] == "Mid/Leaf"

    completed, result = _resume(tools_dir, "Caller", job, params)
    assert completed.returncode == 0, completed.stderr
    assert "quality_control" not in result["result"], "it stopped on the same breath"
    assert (job / "output" / "carried_on.txt").is_file(), "the chain did not finish"


# ----------------------------------------------------------------------
# Picking a stopped run up again
# ----------------------------------------------------------------------

COUNTING = """
    def run(scans: Path, output_dir: Path, *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        marks = Path(scans) / "ran.txt"
        marks.write_text(marks.read_text() + "x" if marks.exists() else "x")
        produced = sup.run("Leaf", scans=scans, tag="called")
        (output_dir / "chained.txt").write_text((Path(produced) / "leaf.txt").read_text())
        return output_dir
"""


def _resume(tools_dir, name, job_dir, params):
    return run_job(tools_dir, name, job_dir, params, env={"SADT_RESUME": "1"})


def test_a_resumed_chain_does_not_run_the_call_it_already_made(tools_dir, tmp_path):
    """The whole mechanism. Nothing preserves a Python stack across a process
    that exited, so the tool re-enters from the top -- and every call it
    already made answers from its slot instead of launching."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Caller", COUNTING)
    scans = tmp_path / "in"
    scans.mkdir()
    job = tmp_path / "job"
    params = {"scans": str(scans), "stop_after": ["Leaf"]}

    _completed, result = run_job(tools_dir, "Caller", job, params)
    assert result["result"]["stopped_after"] == "Leaf"
    leaf = job / "sup" / "01_Leaf" / "output" / "leaf.txt"
    assert leaf.is_file(), "the slot was moved away and the memo points at nothing"
    written_once = leaf.stat().st_mtime_ns

    completed, result = _resume(tools_dir, "Caller", job, params)
    assert completed.returncode == 0, completed.stderr
    assert "quality_control" not in result["result"], "it stopped on the same breath"
    assert (job / "output" / "chained.txt").is_file(), "the chain did not finish"
    assert leaf.stat().st_mtime_ns == written_once, "the callee ran a second time"
    # The caller DID re-enter -- that is the design, not an accident.
    assert (scans / "ran.txt").read_text() == "xx"


def test_what_the_reader_corrected_is_what_the_chain_carries_on_with(tools_dir, tmp_path):
    """The files a reader edited came off THEIR disk. A resume that trusted
    the server's copy would carry on with exactly the data they rejected."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Caller", COUNTING)
    scans = tmp_path / "in"
    scans.mkdir()
    job = tmp_path / "job"
    params = {"scans": str(scans), "stop_after": ["Leaf"]}

    run_job(tools_dir, "Caller", job, params)

    staged = job / "resume" / "01_Leaf"
    staged.mkdir(parents=True)
    (staged / "leaf.txt").write_text("corrected by a human")

    _completed, _result = _resume(tools_dir, "Caller", job, params)
    assert (job / "output" / "chained.txt").read_text() == "corrected by a human"


def test_a_second_checkpoint_still_stops_the_resumed_run(tools_dir, tmp_path):
    """Only the checkpoint it is standing on is disarmed."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Second", DECLARING.replace(
        'sup.declareQualityControl("halfway")',
        'sup.run("Leaf", scans=scans, tag="called")\n'
        '        sup.declareQualityControl("halfway")'))
    job = tmp_path / "job"
    params = {"scans": str(tmp_path), "stop_after": ["Leaf", "halfway"]}

    _completed, result = run_job(tools_dir, "Second", job, params)
    assert result["result"]["stopped_after"] == "Leaf"

    _completed, result = _resume(tools_dir, "Second", job, params)
    assert result["result"]["stopped_after"] == "halfway", (
        "continuing past the first stop skipped the second"
    )


def test_a_chain_that_took_another_path_is_not_handed_a_neighbour_s_answer(
        tools_dir, tmp_path):
    """A correction can change an earlier decision. Once the sequence
    differs, every later slot is suspect: they were numbered by a run that
    went another way."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Other", LEAF.replace("leaf.txt", "other.txt"))
    make_tool(tools_dir, "Caller", COUNTING)
    job = tmp_path / "job"
    run_job(tools_dir, "Caller", job, {"scans": str(tmp_path), "stop_after": ["Leaf"]})

    # The same slot, recorded for a different tool.
    memo = job / "sup" / "01_Leaf" / "memo.json"
    memo.write_text(json.dumps({"tool": "Other", "result": "nowhere"}))

    completed, _result = _resume(tools_dir, "Caller", job,
                                 {"scans": str(tmp_path), "stop_after": []})
    assert completed.returncode == 0, completed.stderr
    assert "running the rest for real" in completed.stderr
    assert (job / "output" / "chained.txt").is_file(), "it used the wrong answer"


def test_an_ordinary_run_reads_no_memo_at_all(tools_dir, tmp_path):
    """Without the resume flag a slot's record is inert, so a job directory
    that survived for any other reason cannot short-circuit a fresh run."""
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Caller", COUNTING)
    job = tmp_path / "job"
    params = {"scans": str(tmp_path), "stop_after": ["Leaf"]}
    run_job(tools_dir, "Caller", job, params)
    (job / "sup" / "01_Leaf" / "output" / "leaf.txt").write_text("stale")

    _completed, _result = run_job(tools_dir, "Caller", job,
                                  {"scans": str(tmp_path)})
    assert (job / "output" / "chained.txt").read_text() != "stale"


# ----------------------------------------------------------------------
# Over HTTP
# ----------------------------------------------------------------------

def test_the_two_sides_agree_on_what_a_resume_is_called():
    """Three names cross the process boundary, and `runner.py` is executed by
    a TOOL's interpreter so it cannot import the server."""
    from execution import dispatch, runner
    assert dispatch.RESUME_ENV == runner.RESUME_ENV
    assert dispatch.RESUME_DIRNAME == runner.RESUME_DIRNAME
    assert dispatch.SUP_DIRNAME == runner.SUP_DIRNAME


def test_resuming_a_run_that_never_stopped_is_a_404():
    """A run that finished, failed or expired cannot be carried on, and the
    answer says which of those it is rather than a bare 404."""
    from fastapi.testclient import TestClient
    import main

    # NOT as a context manager: entering one runs the app's lifespan and
    # leaving it runs the SHUTDOWN, which tears down state the rest of the
    # suite is still using. `test_security` builds its client the same way
    # and for the same reason.
    client = TestClient(main.app)
    response = client.post(
        "/runs/deadbeefdeadbeefdeadbeef/resume",
        headers={"Authorization": "Bearer " + main.settings.API_TOKEN},
    )
    assert response.status_code == 404
    assert "not stopped at a checkpoint" in response.json()["detail"]


def _state_of(run_id):
    from wire import runs
    events = runs.read_events(run_id)
    return events[-1].get("phase") if events else None


def test_a_resumed_run_reaches_a_terminal_state(tmp_path):
    """It did not, and nothing noticed for weeks. `resume_run` called
    `_run_tool` directly and wrote no terminal event at all, so a resumed run
    stayed `running / packaging` in the registry for ever -- eight of them on
    the status page hours after the archives had been delivered, and never a
    terminal event for a watcher waiting on one."""
    import anyio, main
    from wire import runs

    run_id = runs.register(uuid.uuid4().hex, tool="ASO")

    async def finished():
        return "the archive"

    answer = anyio.run(main._tracked_run, run_id, "/runs/resume",
                       _Background(), finished)
    assert answer == "the archive"
    assert _state_of(run_id) == runs.PHASE_DONE


def test_a_resume_that_stops_again_is_not_marked_finished(tmp_path):
    """A second checkpoint is a PAUSE, not an ending: the run directory is
    what the next resume looks the work up through."""
    import anyio, main
    from wire import runs

    run_id = runs.register(uuid.uuid4().hex, tool="ASO")

    async def stops_again():
        runs.pause(run_id, str(tmp_path), "ALI_CBCT")
        return "stopped"

    anyio.run(main._tracked_run, run_id, "/runs/resume", _Background(), stops_again)
    assert runs.paused_at(run_id) is not None
    assert _state_of(run_id) != runs.PHASE_DONE


def test_a_resume_that_fails_says_so_rather_than_running_for_ever(monkeypatch):
    """The terminal event is asserted through a spy rather than by reading it
    back: the failure path DISCARDS the run, so by the time the call returns
    there is no directory left to read the event out of."""
    import anyio, main
    from wire import runs

    run_id = runs.register(uuid.uuid4().hex, tool="ASO")
    said = []
    monkeypatch.setattr(runs, "finish",
                        lambda rid, phase, **kw: said.append((rid, phase)))

    async def blows_up():
        raise RuntimeError("the tool died")

    with pytest.raises(RuntimeError):
        anyio.run(main._tracked_run, run_id, "/runs/resume", _Background(), blows_up)
    assert said == [(run_id, runs.PHASE_FAILED)]


def test_the_resume_endpoint_marks_the_run_finished(tmp_path, monkeypatch):
    """The wiring, not the helper. The three tests above pass even when
    `resume_run` bypasses `_tracked_run` entirely -- which is exactly the
    shape the defect had, so only driving the endpoint pins it."""
    from fastapi.testclient import TestClient
    import main
    from wire import runs

    job = _ran(tmp_path, "01_ALI_CBCT")
    with open(os.path.join(job, "job.json"), "w", encoding="utf-8") as handle:
        json.dump({"tool": "Test_Tool"}, handle)
    run_id = runs.register(uuid.uuid4().hex, tool="Test_Tool")
    runs.pause(run_id, job, "ALI_CBCT")

    async def carried_on(tool_name, request, background_tasks, resume_from=None):
        assert resume_from == job
        return {"carried": "on"}

    monkeypatch.setattr(main, "_run_tool", carried_on)
    # Through a spy, not by reading the event back: the TestClient runs the
    # background tasks before it hands the response over, and one of them is
    # the `discard` that takes the run directory down.
    said = []
    real_finish = runs.finish
    monkeypatch.setattr(runs, "finish",
                        lambda rid, phase, **kw: said.append((rid, phase)))

    client = TestClient(main.app)
    response = client.post(
        f"/runs/{run_id}/resume",
        headers={"Authorization": "Bearer " + main.settings.API_TOKEN},
    )
    assert response.status_code == 200
    assert said == [(run_id, runs.PHASE_DONE)], (
        "the resumed run never reached a terminal state"
    )
    real_finish(run_id, runs.PHASE_DONE)


def test_a_run_resumed_after_a_restart_is_listed_under_its_tool(tmp_path, monkeypatch):
    """The ledger lives in memory and keeps finished runs only, so a server
    restarted while a run waited at its checkpoint resumed it with no record:
    the admin panel then listed the run as "(unnamed)"."""
    from fastapi.testclient import TestClient
    import main
    import telemetry
    from wire import runs

    job = _ran(tmp_path, "01_ALI_CBCT")
    with open(os.path.join(job, "job.json"), "w", encoding="utf-8") as handle:
        json.dump({"tool": "Test_Tool"}, handle)
    run_id = runs.register(uuid.uuid4().hex, tool="Test_Tool", client="a-workstation")
    runs.pause(run_id, job, "ALI_CBCT")
    telemetry.reset()  # the restart

    async def carried_on(tool_name, request, background_tasks, resume_from=None):
        return {"carried": "on"}

    monkeypatch.setattr(main, "_run_tool", carried_on)
    real_finish = runs.finish
    monkeypatch.setattr(runs, "finish", lambda rid, phase, **kw: None)

    client = TestClient(main.app)
    response = client.post(
        f"/runs/{run_id}/resume",
        headers={"Authorization": "Bearer " + main.settings.API_TOKEN},
    )
    assert response.status_code == 200
    record = telemetry.ledger_record(run_id)
    assert record is not None
    assert (record["tool"], record["client"]) == ("Test_Tool", "a-workstation")
    real_finish(run_id, runs.PHASE_DONE)


class _Background:
    """Enough of BackgroundTasks to record what was queued."""

    def __init__(self):
        self.queued = []

    def add_task(self, func, *args, **kwargs):
        self.queued.append((func, args, kwargs))


class _AnyTool:
    """Enough of a tool for the extension check: it declares no argument, so
    the global ALLOWED_EXTENSIONS applies -- which is the fallback a real
    tool takes for a field name that is a SLOT rather than one of its own."""

    name = "Orchestrator"
    arguments: dict = {}


def _ran(tmp_path, *slots, produced=("points.mrk.json",)):
    """A job directory that got through `slots`, each having written
    `produced` -- which is what a correction is checked against."""
    for slot in slots:
        output = tmp_path / "sup" / slot / "output"
        output.mkdir(parents=True)
        for name in produced:
            (output / name).write_text("x")
    return str(tmp_path)


def test_a_correction_named_after_nothing_is_refused(tmp_path):
    """The slot becomes a directory, so it is matched before a path is built
    from it -- the discipline every id that arrives over HTTP follows here."""
    import main
    with pytest.raises(main.HTTPException) as raised:
        main._stage_corrections(_AnyTool(), _ran(tmp_path, "01_ALI_CBCT"),
                                _Form([("../etc", _Upload("x.mrk.json"))]))
    assert raised.value.status_code == 400


def test_a_correction_for_a_step_the_run_never_reached_is_refused(tmp_path):
    """A typo silently accepted is a resume the reader believes carries their
    work and does not."""
    import main
    with pytest.raises(main.HTTPException) as raised:
        main._stage_corrections(_AnyTool(), _ran(tmp_path, "01_ALI_CBCT"),
                                _Form([("02_ASO", _Upload("x.mrk.json"))]))
    assert raised.value.status_code == 400
    assert "01_ALI_CBCT" in raised.value.detail, "it does not say what DID run"


def test_a_correction_that_is_not_what_the_step_produced_is_refused(tmp_path):
    """Compared against that step's OWN output, not against the server's
    input whitelist -- which on this deployment is `.nii` and `.nii.gz`, and
    would have refused the very landmark file the reader was handed."""
    import main
    with pytest.raises(main.HTTPException) as raised:
        main._stage_corrections(_AnyTool(), _ran(tmp_path, "01_ALI_CBCT"),
                                _Form([("01_ALI_CBCT", _Upload("points.exe"))]))
    assert raised.value.status_code == 400
    assert ".mrk.json" in raised.value.detail, "it does not say what WAS produced"


def test_a_zip_is_always_allowed_because_a_folder_cannot_travel_otherwise(tmp_path):
    import main
    import zipfile, io as _io
    packed = _io.BytesIO()
    with zipfile.ZipFile(packed, "w") as archive:
        archive.writestr("points.mrk.json", "corrected")
    packed.seek(0)
    upload = _Upload("folder.zip")
    upload.file = packed
    assert main._stage_corrections(
        _AnyTool(), _ran(tmp_path, "01_ALI_CBCT"),
        _Form([("01_ALI_CBCT", upload)])) == ["01_ALI_CBCT"]
    assert (tmp_path / "resume" / "01_ALI_CBCT" / "points.mrk.json").is_file()


def test_an_empty_correction_is_refused(tmp_path):
    """An empty replacement would put NOTHING where the step's output was."""
    import main
    import zipfile, io as _io
    empty = _io.BytesIO()
    zipfile.ZipFile(empty, "w").close()
    empty.seek(0)
    upload = _Upload("nothing.zip")
    upload.file = empty
    with pytest.raises(main.HTTPException) as raised:
        main._stage_corrections(_AnyTool(), _ran(tmp_path, "01_ALI_CBCT"),
                                _Form([("01_ALI_CBCT", upload)]))
    assert raised.value.status_code == 400
    assert not (tmp_path / "resume" / "01_ALI_CBCT").exists(), "it left the hole"


def test_a_correction_is_staged_where_the_resume_reads_it(tmp_path):
    import main
    staged = main._stage_corrections(
        _AnyTool(), _ran(tmp_path, "01_ALI_CBCT"),
        _Form([("01_ALI_CBCT", _Upload("points.mrk.json"))]))
    assert staged == ["01_ALI_CBCT"]
    landed = tmp_path / "resume" / "01_ALI_CBCT" / "points.mrk.json"
    assert landed.read_bytes() == b"corrected"


def test_two_armed_checkpoints_both_clear_and_the_run_finishes(tools_dir, tmp_path):
    """A reader may arm two, and carrying on past the first must still stop
    at the second -- and then FINISH.

    A resume disarmed only the checkpoint it was standing on, so the first
    one stayed armed: its memo hit raised the stop again and the run bounced
    between them. Measured before the fix: Leaf, Other, Leaf, for ever, and a
    reader who ticked two boxes could never complete a run.
    """
    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Other", LEAF)
    make_tool(tools_dir, "Mid", TWO_CALLS)
    job = tmp_path / "job"
    scans = tmp_path / "in"
    scans.mkdir()
    params = {"scans": str(scans), "stop_after": ["Leaf", "Other"]}

    _done, first = run_job(tools_dir, "Mid", job, params)
    assert first["result"]["stopped_after"] == "Leaf"
    _done, second = _resume(tools_dir, "Mid", job, params)
    assert second["result"]["stopped_after"] == "Other"
    _done, third = _resume(tools_dir, "Mid", job, params)
    assert "stopped_after" not in third["result"], (
        "the run went back to a checkpoint it had already cleared"
    )


def test_going_back_arms_a_checkpoint_the_run_already_cleared(tools_dir, tmp_path):
    """Which is the whole of what a rewind is.

    Nothing is re-run to get there and no memo is dropped: the step's result
    is on disk and is exactly what the reader asked to look at again.
    """
    from execution import runner

    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Other", LEAF)
    make_tool(tools_dir, "Mid", TWO_CALLS)
    job = tmp_path / "job"
    scans = tmp_path / "in"
    scans.mkdir()
    params = {"scans": str(scans), "stop_after": ["Leaf", "Other"]}

    run_job(tools_dir, "Mid", job, params)
    _resume(tools_dir, "Mid", job, params)          # now standing on Other

    assert runner.rewind_to(str(job), "Leaf") is True
    _done, again = _resume(tools_dir, "Mid", job, params)
    assert again["result"]["stopped_after"] == "Leaf", (
        "the reader was not taken back to the step they asked for"
    )
    assert (job / "sup" / "01_Leaf" / "output" / "leaf.txt").is_file(), (
        "the result the reader was sent back to LOOK at was thrown away"
    )


def test_going_back_somewhere_the_run_never_was_is_refused(tools_dir, tmp_path):
    """A silent no-op would leave a reader waiting at a checkpoint that will
    never come."""
    from execution import runner

    make_tool(tools_dir, "Leaf", LEAF)
    make_tool(tools_dir, "Other", LEAF)
    make_tool(tools_dir, "Mid", TWO_CALLS)
    job = tmp_path / "job"
    scans = tmp_path / "in"
    scans.mkdir()
    run_job(tools_dir, "Mid", job,
            {"scans": str(scans), "stop_after": ["Leaf"]})

    assert runner.rewind_to(str(job), "Other") is False
    assert runner.rewind_to(str(job), "Leaf") is True


def test_a_stop_says_what_a_reader_may_do_there(tools_dir):
    """Which is what decides whether a reader can come BACK to it.

    A stop that is a CALL carries no kind of its own: the boundary is "the
    callee has just written its output", and the caller did not write it. So
    the kind is read off the CALLEE -- ALI produces landmarks wherever it is
    called from -- and a qualified point is answered by its last segment.
    """
    from registry import _stop_kinds

    class _Tool:
        def __init__(self, kind="view", declared=None):
            self.review_kind = kind
            self.checkpoint_kinds = declared or {}

    registry = {
        "ASO": _Tool(declared={"after the crop": "registration"}),
        "ALI_CBCT": _Tool("landmarks"),
        "Crown_Seg": _Tool(),
    }
    kinds = _stop_kinds("ASO", registry,
                        ["ALI_CBCT", "ASO/ALI_CBCT", "Crown_Seg", "after the crop"])

    assert kinds["ALI_CBCT"] == "landmarks", "read off the tool that wrote it"
    assert kinds["ASO/ALI_CBCT"] == "landmarks", "answered by its last segment"
    assert kinds["Crown_Seg"] == "view", "a tool that says nothing is not a way back"
    assert kinds["after the crop"] == "registration", "declared on the spot"


def test_a_checkpoint_list_from_an_older_generator_still_loads(tmp_path):
    """The schema is the seam between two repositories. `quality_controls`
    used to be a list of names and is now a list of {name, kind}; a server
    that refused the first shape would refuse every tool built before the
    change."""
    from registry.schema_tool import _declared_checkpoints

    kinds, names = _declared_checkpoints(["landmarks"])
    assert names == ("landmarks",) and kinds == {"landmarks": "view"}

    kinds, names = _declared_checkpoints(
        [{"name": "landmarks", "kind": "landmarks"}])
    assert names == ("landmarks",) and kinds == {"landmarks": "landmarks"}


def test_a_correction_for_a_callee_s_own_step_is_staged_where_that_callee_reads(tmp_path):
    """A chain nests, and so do the staging directories.

    The root supervisor works in `<job>` and stages what came back for its
    own calls in `<job>/resume/<step>`. The one inside `01_Mid` works in
    `<job>/sup/01_Mid` and looks in `<job>/sup/01_Mid/resume/<step>`. So a
    correction for a step MID made has to land there, not under the root --
    and before this it could not be sent at all: the slot pattern refused a
    path, and only the first level was listed as a step of the run.
    """
    import main
    job = _ran(tmp_path, "01_Mid")
    nested = tmp_path / "sup" / "01_Mid" / "sup" / "01_Leaf" / "output"
    nested.mkdir(parents=True)
    (nested / "points.mrk.json").write_text("what the reader was given")

    staged = main._stage_corrections(
        _AnyTool(), job,
        _Form([("01_Mid/01_Leaf", _Upload("points.mrk.json"))]))

    assert staged == ["01_Mid/01_Leaf"]
    landed = tmp_path / "sup" / "01_Mid" / "resume" / "01_Leaf" / "points.mrk.json"
    assert landed.read_bytes() == b"corrected", (
        "the correction did not land where the supervisor that re-runs Mid looks"
    )


class _ZipUpload(StarletteUploadFile):
    """A real UploadFile holding a zip of `{member: text}`, as a panel sends it."""

    def __init__(self, filename, members):
        import zipfile
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as handle:
            for member, text in members.items():
                handle.writestr(member, text)
        buffer.seek(0)
        super().__init__(file=buffer, filename=filename)


def test_what_a_reader_corrected_inside_a_callee_goes_to_the_callee_s_own_staging(tmp_path):
    """The panel sends ONE zip per step the run stopped after (`01_ASO`), and the
    landmarks of `ASO/ALI_CBCT` are in it as `intermediate/01_ALI_CBCT/...`.
    Laid over ASO's own output they landed where nothing reads them, and the
    run carried on with the points the reader had moved -- without a word."""
    import main
    job = _ran(tmp_path, "01_ASO")
    callee = tmp_path / "sup" / "01_ASO" / "sup" / "01_ALI_CBCT" / "output"
    callee.mkdir(parents=True)
    (callee / "points.mrk.json").write_text("as produced")

    staged = main._stage_corrections(
        _AnyTool(), job,
        _Form([("01_ASO", _ZipUpload("01_ASO.zip", {
            "intermediate/01_ALI_CBCT/points.mrk.json": "moved"}))]))

    assert staged == ["01_ASO"]
    landed = tmp_path / "sup" / "01_ASO" / "resume" / "01_ALI_CBCT" / "points.mrk.json"
    assert landed.read_text() == "moved", "the correction did not reach the callee's staging"
    assert not (tmp_path / "resume" / "01_ASO" / "intermediate").exists(), (
        "it was also left where it can only be mistaken for a file of the step itself")


def test_a_correction_two_callees_deep_reaches_the_innermost_one(tmp_path):
    import main
    job = _ran(tmp_path, "01_TMJ_Crop")
    inner = tmp_path / "sup" / "01_TMJ_Crop" / "sup" / "01_ASO" / "sup" / "01_ALI_CBCT" / "output"
    inner.mkdir(parents=True)
    (inner / "points.mrk.json").write_text("as produced")

    main._stage_corrections(
        _AnyTool(), job,
        _Form([("01_TMJ_Crop", _ZipUpload("01_TMJ_Crop.zip", {
            "intermediate/01_ASO/intermediate/01_ALI_CBCT/points.mrk.json": "moved"}))]))

    landed = (tmp_path / "sup" / "01_TMJ_Crop" / "sup" / "01_ASO" / "resume"
              / "01_ALI_CBCT" / "points.mrk.json")
    assert landed.read_text() == "moved"


def test_a_file_of_the_step_itself_stays_with_the_step_beside_a_callee_s(tmp_path):
    import main
    job = _ran(tmp_path, "01_ASO")
    callee = tmp_path / "sup" / "01_ASO" / "sup" / "01_ALI_CBCT" / "output"
    callee.mkdir(parents=True)
    (callee / "points.mrk.json").write_text("as produced")

    main._stage_corrections(
        _AnyTool(), job,
        _Form([("01_ASO", _ZipUpload("01_ASO.zip", {
            "points.mrk.json": "own",
            "intermediate/01_ALI_CBCT/points.mrk.json": "moved"}))]))

    assert (tmp_path / "resume" / "01_ASO" / "points.mrk.json").read_text() == "own"
    assert (tmp_path / "sup" / "01_ASO" / "resume" / "01_ALI_CBCT"
            / "points.mrk.json").read_text() == "moved"


def test_a_folder_that_is_not_a_step_of_the_run_is_left_where_it_was(tmp_path):
    import main
    job = _ran(tmp_path, "01_ASO")

    main._stage_corrections(
        _AnyTool(), job,
        _Form([("01_ASO", _ZipUpload("01_ASO.zip", {
            "intermediate/01_Elsewhere/points.mrk.json": "moved"}))]))

    assert (tmp_path / "resume" / "01_ASO" / "intermediate" / "01_Elsewhere"
            / "points.mrk.json").read_text() == "moved"


def test_a_step_no_callee_ever_ran_is_refused(tmp_path):
    """And the message says what the run DID run, nested steps included, so a
    reader who mistyped one can see the name they meant."""
    import main
    job = _ran(tmp_path, "01_Mid")
    with pytest.raises(main.HTTPException) as refusal:
        main._stage_corrections(
            _AnyTool(), job,
            _Form([("01_Mid/01_Absent", _Upload("points.mrk.json"))]))
    assert refusal.value.status_code == 400
    assert "01_Mid" in refusal.value.detail


def test_a_slot_path_deeper_than_a_chain_goes_is_refused(tmp_path):
    """The name arrives over HTTP and becomes a directory, so it is bounded
    before any path is built from it -- the discipline every id in `wire/`
    follows."""
    import main
    job = _ran(tmp_path, "01_Mid")
    with pytest.raises(main.HTTPException) as refusal:
        main._stage_corrections(
            _AnyTool(), job,
            _Form([("01_A/01_B/01_C/01_D/01_E", _Upload("points.mrk.json"))]))
    assert refusal.value.status_code == 400
    assert "is not a step of that run" in refusal.value.detail


def test_a_scalar_field_is_not_mistaken_for_a_correction(tmp_path):
    import main
    assert main._stage_corrections(
        _AnyTool(), _ran(tmp_path, "01_ALI_CBCT"),
        _Form([("note", "looks fine")])) == []


class _Upload(StarletteUploadFile):
    """A real UploadFile: the staging isinstance-checks against that class,
    and a stand-in would make the test pass while the endpoint ignored it."""

    def __init__(self, filename):
        super().__init__(file=io.BytesIO(b"corrected"), filename=filename)


class _Form:
    def __init__(self, items):
        self._items = items

    def multi_items(self):
        return list(self._items)


def test_a_detached_stop_puts_its_result_where_a_watcher_can_reach_it():
    """The `paused` event has to carry the reference, because nothing else
    can.

    A detached run's answer normally rides its TERMINAL event -- the response
    was sent as a 202 minutes earlier. A stopped run writes no terminal
    event, on purpose: one would tell the client to stop watching a run it is
    about to resume. So the reference to what the checkpoint produced lived
    in `_detached_run`'s local `response` and nowhere else, and a watcher sat
    until the stream was reaped. Found by reading the client against it, not
    by any test here.
    """
    import main
    from wire import runs

    appended = []
    original = runs.append
    runs.append = lambda run_id, **kwargs: appended.append(kwargs)
    try:
        main.runs.append("r", phase=runs.PHASE_PAUSED,
                         result=main._collectable(
                             main.JSONResponse({"quality_control": True,
                                                "result_ref": {"result_id": "abc"}})))
    finally:
        runs.append = original

    assert appended and appended[0]["phase"] == runs.PHASE_PAUSED
    assert appended[0]["result"]["result_ref"]["result_id"] == "abc", (
        "a watcher cannot collect what the checkpoint produced"
    )


TWO_FILES = """
    def run(scans: Path, output_dir: Path, tag: str = "leaf", *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "leaf.txt").write_text(tag + ":" + str(scans))
        (output_dir / "heavy.bin").write_text("hundreds of megabytes, pretend")
        return output_dir
"""

READS_BOTH = """
    def run(scans: Path, output_dir: Path, *, sup=None) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        produced = Path(sup.run("Leaf", scans=scans, tag="called"))
        (output_dir / "seen.txt").write_text(
            (produced / "leaf.txt").read_text() + "|" + (produced / "heavy.bin").read_text()
        )
        return output_dir
"""


def test_only_the_file_that_changed_has_to_come_back(tools_dir, tmp_path):
    """A step is hundreds of megabytes and the landmark file a reader moved a
    point in is eight kilobytes. Replacing the directory wholesale meant
    uploading the hundreds of megabytes back, or losing them."""
    make_tool(tools_dir, "Leaf", TWO_FILES)
    make_tool(tools_dir, "Caller", READS_BOTH)
    job = tmp_path / "job"
    params = {"scans": str(tmp_path), "stop_after": ["Leaf"]}
    run_job(tools_dir, "Caller", job, params)

    staged = job / "resume" / "01_Leaf"
    staged.mkdir(parents=True)
    (staged / "leaf.txt").write_text("corrected by a human")

    _completed, _result = _resume(tools_dir, "Caller", job, params)
    seen = (job / "output" / "seen.txt").read_text()
    assert seen.startswith("corrected by a human"), "the correction was ignored"
    assert seen.endswith("hundreds of megabytes, pretend"), (
        "the rest of the step was thrown away with the replacement"
    )


def test_a_correction_in_a_subfolder_lands_at_its_own_path(tools_dir, tmp_path):
    make_tool(tools_dir, "Leaf", TWO_FILES)
    make_tool(tools_dir, "Caller", READS_BOTH)
    job = tmp_path / "job"
    params = {"scans": str(tmp_path), "stop_after": ["Leaf"]}
    run_job(tools_dir, "Caller", job, params)

    nested = job / "resume" / "01_Leaf" / "deeper"
    nested.mkdir(parents=True)
    (nested / "extra.txt").write_text("added")

    _resume(tools_dir, "Caller", job, params)
    assert (job / "sup" / "01_Leaf" / "output" / "deeper" / "extra.txt").is_file()
    assert (job / "sup" / "01_Leaf" / "output" / "leaf.txt").is_file()


def test_the_staging_folder_is_not_left_behind(tools_dir, tmp_path):
    """Or a second resume would lay the first one's corrections down again."""
    make_tool(tools_dir, "Leaf", TWO_FILES)
    make_tool(tools_dir, "Caller", READS_BOTH)
    job = tmp_path / "job"
    params = {"scans": str(tmp_path), "stop_after": ["Leaf"]}
    run_job(tools_dir, "Caller", job, params)
    staged = job / "resume" / "01_Leaf"
    staged.mkdir(parents=True)
    (staged / "leaf.txt").write_text("corrected")
    _resume(tools_dir, "Caller", job, params)
    assert not staged.exists()


# ---------------------------------------------------------------------------
# Replaying only the cases a reader marked
# ---------------------------------------------------------------------------

def test_the_rewind_endpoint_narrows_from_what_came_back(tmp_path, monkeypatch):
    """The endpoint, not its parts.

    Every piece below was covered on its own and the wiring between them was
    not: `_located_step` returns a PAIR and the endpoint read it as a path,
    which no unit test could see and every real rewind died on.
    """
    from fastapi.testclient import TestClient
    import main
    from execution import dispatch, runner
    from wire import runs

    job = tmp_path / "job"
    step = job / "sup" / "01_ALI_CBCT" / "output"
    step.mkdir(parents=True)
    (step / "p1_lm_Pred.mrk.json").write_text("{}")
    with open(step / "run_report.json", "w", encoding="utf-8") as handle:
        json.dump({"cases": {"p1.nii.gz": {"input": "p1.nii.gz",
                                           "produced": ["p1_lm_Pred.mrk.json"]}}},
                  handle)
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    for name in ("p1.nii.gz", "p2.nii.gz"):
        (cohort / name).write_text(name)
    with open(job / dispatch.JOB_FILE, "w", encoding="utf-8") as handle:
        json.dump({"job_id": "j", "tool": "Test_Tool", "job_dir": str(job),
                   "params": {"scans": str(cohort)}}, handle)
    runner._record_stop(str(job), "ALI_CBCT")

    run_id = runs.register(uuid.uuid4().hex, tool="Test_Tool")
    runs.pause(run_id, str(job), "ALI_CBCT")

    narrowed = []
    monkeypatch.setattr(dispatch, "narrow_to_cases",
                        lambda job_dir, tool, keep: narrowed.extend(keep) or "")

    async def carried_on(tool_name, request, background_tasks, resume_from=None):
        return {"carried": "on"}

    monkeypatch.setattr(main, "_run_tool", carried_on)
    monkeypatch.setattr(runs, "finish", lambda rid, phase, **kw: None)

    client = TestClient(main.app)
    response = client.post(
        f"/runs/{run_id}/rewind",
        headers={"Authorization": "Bearer " + main.settings.API_TOKEN},
        data={"to": "ALI_CBCT"},
        files={"01_ALI_CBCT": ("p1_lm_Pred.mrk.json", b"corrected")},
    )

    assert response.status_code == 200, response.text
    assert narrowed == ["p1.nii.gz"], (
        "the case the corrected file belongs to, read out of the step's report"
    )


class _NarrowingTool:
    name = "Narrows"
    arguments: dict = {}

    def __init__(self, case_input="scans"):
        self.case_input = case_input


def _job_with_cohort(tmp_path, names):
    """A job directory whose request points at a folder of cases."""
    from execution import dispatch
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    for name in names:
        (cohort / name).write_text(name)
    job = tmp_path / "job"
    job.mkdir()
    with open(job / dispatch.JOB_FILE, "w", encoding="utf-8") as handle:
        json.dump({"job_id": "j", "tool": "Narrows", "job_dir": str(job),
                   "params": {"scans": str(cohort)}}, handle)
    return str(job), cohort


def test_only_the_marked_cases_are_handed_to_the_replay(tmp_path):
    """A reader who marked three of forty wants three done again, and the
    other thirty-seven left with the results they already have."""
    from execution import dispatch
    job, _cohort = _job_with_cohort(
        tmp_path, ["a.nii.gz", "b.nii.gz", "c.nii.gz"])

    written = dispatch.narrow_to_cases(job, _NarrowingTool(), ["a.nii.gz", "c.nii.gz"])

    assert written
    with open(written, encoding="utf-8") as handle:
        narrowed = json.load(handle)["params"]["scans"]
    assert sorted(os.listdir(narrowed)) == ["a.nii.gz", "c.nii.gz"]


def test_the_request_itself_is_never_rewritten(tmp_path):
    """`job.json` is what the reader asked for. Asking for three of forty is
    not a change to that, and the next resume must still see the cohort."""
    from execution import dispatch
    job, cohort = _job_with_cohort(tmp_path, ["a.nii.gz", "b.nii.gz"])

    dispatch.narrow_to_cases(job, _NarrowingTool(), ["a.nii.gz"])

    with open(os.path.join(job, dispatch.JOB_FILE), encoding="utf-8") as handle:
        assert json.load(handle)["params"]["scans"] == str(cohort)


def test_the_narrowed_inputs_are_links_not_copies(tmp_path):
    """A cohort is gigabytes and this is one filesystem."""
    from execution import dispatch
    job, cohort = _job_with_cohort(tmp_path, ["a.nii.gz"])

    written = dispatch.narrow_to_cases(job, _NarrowingTool(), ["a.nii.gz"])
    with open(written, encoding="utf-8") as handle:
        narrowed = json.load(handle)["params"]["scans"]
    assert (os.stat(os.path.join(narrowed, "a.nii.gz")).st_ino
            == os.stat(str(cohort / "a.nii.gz")).st_ino)


@pytest.mark.parametrize("tool, keep, why", [
    (_NarrowingTool(case_input=""), ["a.nii.gz"], "the tool declares no case argument"),
    (_NarrowingTool(), [], "nothing was marked"),
    (_NarrowingTool(), ["absent.nii.gz"], "a case the request does not hold"),
    (_NarrowingTool(case_input="nowhere"), ["a.nii.gz"], "an argument that is not there"),
])
def test_anything_uncertain_replays_the_whole_cohort(tmp_path, tool, keep, why):
    """Which is slower and never wrong. Narrowing on a guess would silently
    drop patients from a clinician's run, so every doubt fails towards doing
    MORE work."""
    from execution import dispatch
    job, _cohort = _job_with_cohort(tmp_path, ["a.nii.gz", "b.nii.gz"])

    assert dispatch.narrow_to_cases(job, tool, keep) == "", why
    assert not os.path.isfile(os.path.join(job, dispatch.REPLAY_JOB_FILE)), (
        "a refused narrowing must leave no half-written request behind"
    )


# ---------------------------------------------------------------------------
# What a paused run has to hold on to
# ---------------------------------------------------------------------------

def test_a_paused_run_keeps_the_inputs_it_was_given(tmp_path):
    """A request deletes everything it staged once its response has streamed.
    That is right for confidential imaging and wrong for exactly one case: a
    resume runs the tool AGAIN and hands it the same inputs.

    It never showed in testing because every test used a hosted test file,
    which resolves to a path in `DATA/` that no request owns. Every UPLOAD --
    which is every clinical use -- lost its input the moment the run paused,
    and the resume answered `Path not found`.
    """
    from wire import runs

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "patient.nii.gz").write_text("a scan")
    job = tmp_path / "job"
    job.mkdir()
    run_id = runs.register(uuid.uuid4().hex, tool="ASO")
    runs.pause(run_id, str(job), "ALI_CBCT", keep=[str(staged)])

    assert runs.paused_at(run_id)["keep"] == [str(staged)]
    assert staged.is_dir(), "the inputs a resume needs were deleted"


def test_what_a_paused_run_kept_goes_when_the_run_does(tmp_path):
    """Bounded like everything else here: the run ends, or the reaper takes
    it from a reader who never came back."""
    from wire import runs

    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "patient.nii.gz").write_text("a scan")
    job = tmp_path / "job"
    job.mkdir()
    run_id = runs.register(uuid.uuid4().hex, tool="ASO")
    runs.pause(run_id, str(job), "ALI_CBCT", keep=[str(staged)])

    runs.discard(run_id)

    assert not staged.exists(), "a finished run left a patient's scan behind"


def test_more_can_be_kept_once_the_response_is_built(tmp_path):
    """What the REQUEST staged is only fully known when its answer is packed,
    which is after the pause was recorded."""
    from wire import runs

    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    job = tmp_path / "job"
    job.mkdir()
    run_id = runs.register(uuid.uuid4().hex, tool="ASO")
    runs.pause(run_id, str(job), "ALI_CBCT", keep=[str(first)])

    runs.keep_while_paused(run_id, [str(second), str(first)])

    assert runs.paused_at(run_id)["keep"] == [str(first), str(second)], (
        "the same directory must not be recorded twice"
    )


def test_keeping_something_for_a_run_that_is_not_paused_is_silent(tmp_path):
    """A finished run has nothing to hold, and raising here would turn a
    tidy-up into a failed request."""
    from wire import runs

    runs.keep_while_paused(uuid.uuid4().hex, [str(tmp_path)])
    runs.keep_while_paused(None, [str(tmp_path)])


# ----------------------------------------------------------------------
# Narrowing a tool that takes SEVERAL paired inputs
# ----------------------------------------------------------------------

class _PairedTool:
    """A registration tool: a baseline and a follow-up, narrowed together."""
    name = "Pairs"
    case_input = ("t1", "t2")


def _paired_job(tmp_path, patients, report=True):
    """A job whose request points at two folders, and a report pairing them.

    The names differ per timepoint on purpose -- `P1_T1.nii.gz` against
    `P1_T2.nii.gz` -- because that is the shape that makes the case id
    useless as a file name and the report necessary.
    """
    from execution import dispatch
    for argument, token in (("t1", "T1"), ("t2", "T2")):
        folder = tmp_path / argument
        folder.mkdir()
        for patient in patients:
            (folder / f"{patient}_{token}.nii.gz").write_text(patient)
    job = tmp_path / "job"
    job.mkdir()
    with open(job / dispatch.JOB_FILE, "w", encoding="utf-8") as handle:
        json.dump({"job_id": "j", "tool": "Pairs", "job_dir": str(job),
                   "params": {"t1": str(tmp_path / "t1"),
                              "t2": str(tmp_path / "t2")}}, handle)
    output = job / dispatch.JOB_OUTPUT_DIRNAME
    output.mkdir()
    if report:
        with open(output / "Pairs_report.json", "w", encoding="utf-8") as handle:
            json.dump({"cases": {
                patient: {"produced": [],
                          "inputs": {"t1": f"{patient}_T1.nii.gz",
                                     "t2": f"{patient}_T2.nii.gz"}}
                for patient in patients}}, handle)
    return str(job)


def test_both_paired_inputs_are_narrowed_to_the_marked_cases(tmp_path):
    """Narrowing one and not the other is the failure this guards.

    It would hand the tool three baselines and forty follow-ups, and what its
    own pairing then makes of that is not anything the server intended.
    """
    from execution import dispatch
    job = _paired_job(tmp_path, ["P1", "P2", "P3"])

    written = dispatch.narrow_to_cases(job, _PairedTool(), ["P1", "P3"])

    assert written
    with open(written, encoding="utf-8") as handle:
        params = json.load(handle)["params"]
    assert sorted(os.listdir(params["t1"])) == ["P1_T1.nii.gz", "P3_T1.nii.gz"]
    assert sorted(os.listdir(params["t2"])) == ["P1_T2.nii.gz", "P3_T2.nii.gz"]


def test_a_paired_tool_whose_report_says_nothing_is_not_narrowed(tmp_path):
    """The case id is not a file name here, so there is nothing to guess from.

    Refused rather than attempted: `P1` is under neither folder, so narrowing
    on the id would keep nothing and the run would register no one.
    """
    from execution import dispatch
    job = _paired_job(tmp_path, ["P1", "P2"], report=False)

    assert dispatch.narrow_to_cases(job, _PairedTool(), ["P1"]) == ""


def test_one_argument_that_cannot_be_narrowed_undoes_the_other(tmp_path):
    """Half a narrowing is worse than none, so the first folder is undone.

    Left behind, the replay would read a narrowed `t1` beside a whole `t2`
    from a job file that was never rewritten -- the exact asymmetry this
    refuses.
    """
    from execution import dispatch
    job = _paired_job(tmp_path, ["P1", "P2"])
    os.remove(os.path.join(tmp_path, "t2", "P1_T2.nii.gz"))

    assert dispatch.narrow_to_cases(job, _PairedTool(), ["P1"]) == ""
    assert not os.path.isdir(os.path.join(job, dispatch.REPLAY_DIRNAME, "t1"))


# ----------------------------------------------------------------------
# What the reader SAID, beside what they changed
# ----------------------------------------------------------------------

class _Form(dict):
    """A form, as starlette hands one over: multi_items() and get()."""

    def multi_items(self):
        return list(self.items())


def test_the_cases_a_reader_marked_are_read_off_the_request():
    """The one thing the corrections cannot say.

    A reader who sees a registration land two millimetres off marks the
    patient and changes no file -- the landmarks that caused it are two steps
    back. Before this, the only evidence was the corrections, so a reader who
    marked three of forty and edited nothing replayed all forty.
    """
    import main

    named = main._declared_cases(_Form({"to": "01_ALI_CBCT",
                                        "case_0": "P1", "case_1": "P2"}))

    assert named == ["P1", "P2"]


def test_a_case_named_twice_travels_once():
    import main

    assert main._declared_cases(
        _Form({"case_0": "P1", "case_1": "P1"})) == ["P1"]


def test_blanks_and_other_fields_are_not_cases():
    """`to` is the step, and a blank field is a client sending nothing."""
    import main

    assert main._declared_cases(
        _Form({"to": "01_ASO", "case_0": "  ", "case_1": "P1",
               "01_ASO": "a zip, not a case"})) == ["P1"]


def test_a_patient_whose_name_holds_a_comma_survives():
    """Which is why this is one field per case and not a joined string: any
    separator picked here is one that turns up inside a folder name."""
    import main

    assert main._declared_cases(
        _Form({"case_0": "Doe, John"})) == ["Doe, John"]


# ----------------------------------------------------------------------
# What a request can make the narrowing do
# ----------------------------------------------------------------------
#
# `wanted` reaches `narrow_to_cases` from the REQUEST since a reader began
# naming the cases they marked. Before that it was derived from a tool's own
# report, so a case name was as trustworthy as the tool; now it is untrusted
# input and every one of these was reachable.


def _escape_job(tmp_path, names=("a.nii.gz",)):
    """A job whose cohort has a sibling the caller never offered."""
    from execution import dispatch
    cohort = tmp_path / "cohort"
    cohort.mkdir()
    for name in names:
        (cohort / name).write_text(name)
    (tmp_path / "secret.txt").write_text("a scan from another study")
    job = tmp_path / "job"
    job.mkdir()
    (job / dispatch.JOB_OUTPUT_DIRNAME).mkdir()
    with open(job / dispatch.JOB_FILE, "w", encoding="utf-8") as handle:
        json.dump({"job_id": "j", "tool": "Narrows", "job_dir": str(job),
                   "params": {"scans": str(cohort)}}, handle)
    return str(job), cohort


def test_a_case_name_cannot_reach_outside_the_cohort(tmp_path):
    """Measured before the check: `case_0=../secret.txt` hardlinked a file
    from outside the cohort into the job directory -- whose outputs are zipped
    and returned -- and left the tool an empty folder to register nobody
    from."""
    from execution import dispatch
    job, _cohort = _escape_job(tmp_path)

    assert dispatch.narrow_to_cases(job, _NarrowingTool(), ["../secret.txt"]) == ""
    assert not os.path.exists(os.path.join(job, dispatch.REPLAY_DIRNAME))


def test_an_absolute_case_name_is_refused(tmp_path):
    """`os.path.join(folder, "/etc/passwd")` IS `/etc/passwd`."""
    from execution import dispatch
    job, _cohort = _escape_job(tmp_path)

    assert dispatch.narrow_to_cases(
        job, _NarrowingTool(), [str(tmp_path / "secret.txt")]) == ""


def test_a_symlink_out_of_the_cohort_is_refused(tmp_path):
    """A name that IS under the folder and resolves somewhere else. This is
    why the check resolves before it compares."""
    from execution import dispatch
    job, cohort = _escape_job(tmp_path)
    try:
        os.symlink(tmp_path / "secret.txt", cohort / "b.nii.gz")
    except (OSError, NotImplementedError):
        pytest.skip("this filesystem does not do symlinks")

    assert dispatch.narrow_to_cases(job, _NarrowingTool(), ["b.nii.gz"]) == ""


def test_a_sibling_folder_with_the_same_prefix_is_not_inside(tmp_path):
    """`/data/cohort2` starts with `/data/cohort` and is another cohort, which
    is why this compares paths rather than strings."""
    from execution import dispatch
    job, cohort = _escape_job(tmp_path)
    other = tmp_path / "cohort2"
    other.mkdir()
    (other / "c.nii.gz").write_text("another study")

    assert dispatch.narrow_to_cases(
        job, _NarrowingTool(), ["../cohort2/c.nii.gz"]) == ""


def test_a_case_nobody_has_replays_the_whole_cohort(tmp_path):
    """The ordinary mistake -- a stale panel, a renamed folder. Refused rather
    than narrowed to nothing: an empty input folder is a run that registers
    nobody and says it worked."""
    from execution import dispatch
    job, _cohort = _escape_job(tmp_path)

    assert dispatch.narrow_to_cases(job, _NarrowingTool(), ["P99"]) == ""


def test_naming_every_case_still_narrows_to_every_case(tmp_path):
    """A reader who marked the lot. Equivalent to no narrowing, and it must
    not be mistaken for the refusals above."""
    from execution import dispatch
    job, _cohort = _escape_job(tmp_path, names=("a.nii.gz", "b.nii.gz"))

    written = dispatch.narrow_to_cases(
        job, _NarrowingTool(), ["a.nii.gz", "b.nii.gz"])

    assert written
    with open(written, encoding="utf-8") as handle:
        assert sorted(os.listdir(json.load(handle)["params"]["scans"])) == [
            "a.nii.gz", "b.nii.gz"]


def test_a_paired_tool_with_one_argument_stated_is_refused(tmp_path):
    """Half a pairing. Narrowing `t1` and not `t2` hands a registration tool
    three baselines and forty follow-ups, and what its own pairing makes of
    that is not anything the server intended."""
    from execution import dispatch
    job = _paired_job(tmp_path, ["P1"])
    with open(os.path.join(job, dispatch.JOB_OUTPUT_DIRNAME,
                           "Pairs_report.json"), "w", encoding="utf-8") as handle:
        json.dump({"cases": {"P1": {"produced": [],
                                    "inputs": {"t1": "P1_T1.nii.gz"}}}}, handle)

    assert dispatch.narrow_to_cases(job, _PairedTool(), ["P1"]) == ""


def test_a_stated_input_that_leaves_its_argument_is_refused(tmp_path):
    """The report is the TOOL's word and still not taken on trust: a tool that
    names `../` has a bug, and the failure must not be a file leaving the
    cohort."""
    from execution import dispatch
    job = _paired_job(tmp_path, ["P1"])
    with open(os.path.join(job, dispatch.JOB_OUTPUT_DIRNAME,
                           "Pairs_report.json"), "w", encoding="utf-8") as handle:
        json.dump({"cases": {"P1": {"produced": [], "inputs": {
            "t1": "../t2/P1_T2.nii.gz", "t2": "P1_T2.nii.gz"}}}}, handle)

    assert dispatch.narrow_to_cases(job, _PairedTool(), ["P1"]) == ""


def test_an_unreadable_report_narrows_nothing_rather_than_raising(tmp_path):
    """A truncated write, a disk that filled. The replay is the cohort."""
    from execution import dispatch
    job = _paired_job(tmp_path, ["P1"])
    with open(os.path.join(job, dispatch.JOB_OUTPUT_DIRNAME,
                           "Pairs_report.json"), "w", encoding="utf-8") as handle:
        handle.write('{"cases": {"P1": ')

    assert dispatch.narrow_to_cases(job, _PairedTool(), ["P1"]) == ""


def test_a_report_writing_cases_as_a_list_narrows_nothing(tmp_path):
    """AMASSS's shape. Read as the mapping the contract states, every mask
    would key to the wrong patient -- so it is not read at all."""
    from execution import dispatch
    job = _paired_job(tmp_path, ["P1"])
    with open(os.path.join(job, dispatch.JOB_OUTPUT_DIRNAME,
                           "Pairs_report.json"), "w", encoding="utf-8") as handle:
        json.dump({"cases": [{"case_id": "p_000", "produced": []}]}, handle)

    assert dispatch.narrow_to_cases(job, _PairedTool(), ["P1"]) == ""


def test_no_declaration_at_all_narrows_nothing(tmp_path):
    """A tool that never said which argument holds its cases. Every tool but
    two, today."""
    from execution import dispatch
    job, _cohort = _escape_job(tmp_path)

    class Silent:
        name = "Silent"

    assert dispatch.narrow_to_cases(job, Silent(), ["a.nii.gz"]) == ""


def test_an_empty_list_of_cases_narrows_nothing(tmp_path):
    """A reader who marked nobody and pressed the button anyway."""
    from execution import dispatch
    job, _cohort = _escape_job(tmp_path)

    assert dispatch.narrow_to_cases(job, _NarrowingTool(), []) == ""
    assert dispatch.narrow_to_cases(job, _NarrowingTool(), ["", "  "]) == ""


def test_a_case_that_is_a_directory_is_not_a_file(tmp_path):
    """A patient folder rather than a scan. `isfile` is what says so, and the
    refusal is the whole cohort rather than a folder hardlinked as a file."""
    from execution import dispatch
    job, cohort = _escape_job(tmp_path)
    (cohort / "P1").mkdir()

    assert dispatch.narrow_to_cases(job, _NarrowingTool(), ["P1"]) == ""


def test_a_stopped_run_s_outputs_are_accepted_from_the_job_directory_it_holds(tmp_path):
    """Every stop answered 500 once outputs were confined to the request's
    directories. The pause takes the job directory OFF the request's scratch
    list, so the request's cleanup leaves it to the resume -- and that list is
    what the confinement read, so everything the checkpoint produced, which
    lies in that job directory, was refused as "outside its own directories".
    """
    import anyio, main
    from wire import runs

    job = tempfile.mkdtemp(dir=main.settings.TEMP_DIR)
    produced = os.path.join(job, "01_ALI_CBCT")
    os.makedirs(produced)
    with open(os.path.join(produced, "landmarks.mrk.json"), "w", encoding="utf-8") as handle:
        handle.write("{}")
    run_id = runs.register(uuid.uuid4().hex, tool="ASO")
    runs.pause(run_id, job, "ALI_CBCT")
    record = {"quality_control": True, "stopped_after": "ALI_CBCT",
              "produced": ["01_ALI_CBCT"], "outputs": {"01_ALI_CBCT": produced}}

    async def deliver():
        token = runs.CURRENT_RUN.set(run_id)
        try:
            return await main._finish_stopped_run(
                None, "ASO", 0.0, _Background(), None, [], record, 0)
        finally:
            runs.CURRENT_RUN.reset(token)

    try:
        response = anyio.run(deliver)
        body = json.loads(response.body)
        assert body["stopped_after"] == "ALI_CBCT"
        assert body["result_ref"], "what the checkpoint produced was not delivered"
    finally:
        runs.finish(run_id, runs.PHASE_DONE)
        shutil.rmtree(job, ignore_errors=True)


# ---------------------------------------------------------------------------
# An uploaded input outlives the request that paused on it
# ---------------------------------------------------------------------------

def test_an_uploaded_input_is_still_there_when_the_run_is_resumed(monkeypatch):
    """The request's `finally` deleted every uploaded input once the tool
    returned. For a run that PAUSED that is the one moment it must not: the
    resume runs the tool again on the same paths and answered
    `FileNotFoundError: Input path not found`, minutes after a clinician had
    been shown the checkpoint. `keep_while_paused` protected the work
    directory, but the upload sits inside it and had already been unlinked.
    """
    import registry
    from base import ArgSpec, PATH_TYPE, Tool
    from fastapi.testclient import TestClient
    import main
    from wire import runs

    seen = {}

    class UploadProbe(Tool):
        name = "Pausing_Upload_Probe"
        arguments = {"scan": ArgSpec(type=PATH_TYPE, required=True)}
        output_kind = "text"

        def run(self, scan=None):
            return "unused"

    async def stops(call):
        # The path the tool was handed is the staged upload; the stop is
        # recorded the way dispatch records it.
        run_id = runs.CURRENT_RUN.get()
        job = tempfile.mkdtemp(dir=main.settings.TEMP_DIR)
        runs.pause(run_id, job, "ALI_CBCT")
        seen["job"] = job
        seen["run_id"] = run_id
        return {"quality_control": True, "stopped_after": "ALI_CBCT",
                "produced": [], "outputs": {}}

    staged = []
    original = main._staged_input_path

    def spy(work_dir, field_name, filename, extension):
        path = original(work_dir, field_name, filename, extension)
        staged.append(path)
        return path

    monkeypatch.setitem(registry.TOOLS, UploadProbe.name, UploadProbe())
    monkeypatch.setattr(main, "_run_tool_call", stops)
    monkeypatch.setattr(main, "_staged_input_path", spy)

    run_id = uuid.uuid4().hex
    client = TestClient(main.app)
    try:
        response = client.post(
            "/run/" + UploadProbe.name,
            headers={"Authorization": "Bearer " + main.settings.API_TOKEN,
                     "X-Run-Id": run_id},
            files={"scan": ("patient.nii.gz", io.BytesIO(gzip.compress(b"a scan")))},
        )
        assert response.status_code == 200, response.text
        assert runs.paused_at(run_id) is not None, "the run did not pause"
        assert staged and os.path.isfile(staged[0]), (
            "the uploaded input was deleted while the run waited at its checkpoint")
    finally:
        runs.finish(run_id, runs.PHASE_DONE)
        for path in staged:
            shutil.rmtree(os.path.dirname(os.path.dirname(path)), ignore_errors=True)
        shutil.rmtree(seen.get("job", ""), ignore_errors=True)
