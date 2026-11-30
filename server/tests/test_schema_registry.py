"""Tools declared by a `.schema.json`, which the server never imports.

Everything here is about the seam between this repo and the one that packages
the tools: the hash that says a schema still describes its source, the
translation of a narrow type vocabulary into what GET /tools publishes, and
deployment.toml, which is the server's half of the declaration and
deliberately not the tool's.
"""

import json
import os
import shutil
import sys

import pytest

os.environ.setdefault("API_TOKEN", "test-token")

from registry import deployment
import registry
from registry import schema_hash
from registry import schema_tool
from base import ArgSpec, LIST_TYPE, Tool, ToolArgumentError
from config import settings
import config
from execution import dispatch


def _schema_path(folder: str) -> str:
    return os.path.join(folder, schema_tool.SCHEMA_FILE)


def _rewrite(folder: str, **changes) -> None:
    with open(_schema_path(folder)) as handle:
        schema = json.load(handle)
    schema.update(changes)
    with open(_schema_path(folder), "w") as handle:
        json.dump(schema, handle)


# ----------------------------------------------------------------------
# source_hash
# ----------------------------------------------------------------------

def test_the_hash_is_stable_and_does_not_depend_on_where_the_tool_lives(make_tool_folder):
    """Two installs of the same source hash the same. If they did not, the
    check would fire on every deployment rather than on a stale schema."""
    first = make_tool_folder("tool_one")
    second = make_tool_folder("tool_two")

    assert schema_hash.hash_source_tree(
        os.path.join(first, "src")
    ) == schema_hash.hash_source_tree(os.path.join(second, "src"))


def test_editing_the_source_changes_the_hash(make_tool_folder):
    folder = make_tool_folder("edited")
    source = os.path.join(folder, "src", "_dispatch_probe.py")
    before = schema_hash.hash_source_tree(os.path.dirname(source))

    with open(source, "a") as handle:
        handle.write("\n# one more comment\n")

    assert schema_hash.hash_source_tree(os.path.dirname(source)) != before


def test_renaming_a_file_changes_the_hash(make_tool_folder):
    """The path is hashed as well as the content: a tool that moved run() into
    another module has a different signature even with identical bytes."""
    folder = make_tool_folder("renamed")
    src = os.path.join(folder, "src")
    before = schema_hash.hash_source_tree(src)

    os.rename(os.path.join(src, "_dispatch_probe.py"), os.path.join(src, "elsewhere.py"))

    assert schema_hash.hash_source_tree(src) != before


def test_compiled_python_does_not_count(make_tool_folder):
    """Importing a tool once would otherwise change its own hash."""
    folder = make_tool_folder("compiled")
    src = os.path.join(folder, "src")
    before = schema_hash.hash_source_tree(src)

    os.makedirs(os.path.join(src, "__pycache__"), exist_ok=True)
    with open(os.path.join(src, "__pycache__", "_dispatch_probe.cpython-311.pyc"), "wb") as handle:
        handle.write(b"\x00compiled")

    assert schema_hash.hash_source_tree(src) == before


def _fake_venv(folder: str) -> None:
    """A .venv whose python is this interpreter, so describe.py can be run."""
    bin_dir = os.path.join(folder, ".venv", "bin")
    os.makedirs(bin_dir, exist_ok=True)
    os.symlink(sys.executable, os.path.join(bin_dir, "python"))


def _stub_describe(tmp_path, schema: dict) -> str:
    """Stands in for SADT-VISOR's scripts/describe.py: prints a schema."""
    script = tmp_path / "describe.py"
    # The JSON is embedded as a STRING literal, not as a Python dict: `true`
    # is not a Python name.
    script.write_text("print({!r})".format(json.dumps(schema)))
    return str(script)


def test_a_stale_schema_is_regenerated_rather_than_served(make_tool_folder, monkeypatch, tmp_path):
    """The schema is a CACHE of what the source says, and `source_hash` is how
    the server notices the cache is behind. Regenerating is what it is for --
    refusing to start would be right for a schema a human wrote, and this one
    is derived."""
    folder = make_tool_folder("stale", source_hash="0" * 64)
    _fake_venv(folder)
    actual = schema_hash.hash_source_tree(os.path.join(folder, "src"))
    monkeypatch.setattr(
        settings,
        "DESCRIBE_PATH",
        _stub_describe(
            tmp_path,
            {
                "name": "stale",
                "description": "regenerated",
                "arguments": {"a": {"type": "int", "required": True}},
                "returns": "text",
                "source_hash": actual,
            },
        ),
    )

    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert tool.description == "regenerated"
    assert set(tool.arguments) == {"a"}


def test_a_regenerated_schema_is_cached_for_the_next_start(make_tool_folder, monkeypatch, tmp_path):
    folder = make_tool_folder("cached", source_hash="0" * 64)
    _fake_venv(folder)
    actual = schema_hash.hash_source_tree(os.path.join(folder, "src"))
    schema = {"name": "cached", "arguments": {}, "returns": "text", "source_hash": actual}
    monkeypatch.setattr(settings, "DESCRIBE_PATH", _stub_describe(tmp_path, schema))

    schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert os.path.isfile(os.path.join(settings.SCHEMA_CACHE_DIR, "cached.schema.json"))


def test_a_tool_that_cannot_describe_itself_is_skipped(make_tool_folder, monkeypatch):
    """describe.py exits 2 on anything it cannot represent rather than emitting
    a schema that is almost right, and a tool that cannot be described must not
    be served."""
    folder = make_tool_folder("undescribable", source_hash="0" * 64)

    with pytest.raises(schema_tool.SchemaError, match="cannot be generated"):
        schema_tool.load_tool(folder, deployment.DeploymentConfig({}))


def test_a_failing_generator_reports_what_it_printed(make_tool_folder, monkeypatch, tmp_path):
    folder = make_tool_folder("broken_generator", source_hash="0" * 64)
    _fake_venv(folder)
    script = tmp_path / "describe.py"
    script.write_text("import sys; print('torch is imported at module level', file=sys.stderr); sys.exit(2)")
    monkeypatch.setattr(settings, "DESCRIBE_PATH", str(script))

    with pytest.raises(schema_tool.SchemaError, match="module level"):
        schema_tool.load_tool(folder, deployment.DeploymentConfig({}))


# ----------------------------------------------------------------------
# The schema as a Tool
# ----------------------------------------------------------------------

def test_a_schema_tool_is_built_without_importing_it(make_tool_folder):
    folder = make_tool_folder("built")

    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert tool.name == "built"
    assert set(tool.arguments) == {"a", "b", "out_name", "fail", "tags"}
    assert tool.arguments["a"].required and tool.arguments["out_name"].required is False
    # The declared default is a client pre-fill hint, exactly as for a ported
    # tool: it is NOT applied server-side, so an omitted argument stays out of
    # job.json and the tool's own Python default remains the only one.
    assert tool.arguments["out_name"].initial == "probe.txt"


def test_validation_is_the_same_validation(make_tool_folder):
    tool = schema_tool.load_tool(make_tool_folder("validated"), deployment.DeploymentConfig({}))

    assert tool.validate({"a": "2", "b": "3"}) == {"a": 2, "b": 3}
    with pytest.raises(ToolArgumentError, match="Missing required argument 'b'"):
        tool.validate({"a": 1})
    with pytest.raises(ToolArgumentError, match="Unexpected argument"):
        tool.validate({"a": 1, "b": 2, "c": 3})


def test_a_list_argument_crosses_the_wire_both_ways(make_tool_folder):
    """The one shape the server had no type for. A form field carries the
    comma-separated shorthand, a JSON client the array."""
    tool = schema_tool.load_tool(make_tool_folder("listy"), deployment.DeploymentConfig({}))

    assert tool.arguments["tags"].types[0] == LIST_TYPE
    assert tool.validate({"a": 1, "b": 1, "tags": "one, two"})["tags"] == ["one", "two"]
    assert tool.validate({"a": 1, "b": 1, "tags": '["one","two"]'})["tags"] == ["one", "two"]
    assert tool.validate({"a": 1, "b": 1, "tags": ["one"]})["tags"] == ["one"]


def test_a_path_argument_is_published_as_a_generic_file(make_tool_folder):
    """A schema says an argument is a path and nothing about extensions, so the
    server falls back to ALLOWED_EXTENSIONS rather than inventing a
    restriction the tool never asked for."""
    folder = make_tool_folder(
        "pathy", arguments={"scan": {"type": "path", "required": True}}
    )

    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert tool.arguments["scan"].is_file
    assert tool.arguments["scan"].extensions is None


def test_a_path_argument_can_narrow_its_own_file_picker(make_tool_folder):
    """`extensions` is optional and not in the contract's example, but read if
    present: it is the only way a schema tool's file dialog can be as precise
    as an imported tool's, which declares a FILE_TYPES entry instead."""
    folder = make_tool_folder(
        "precise",
        arguments={
            "scan": {"type": "path", "required": True, "extensions": [".nii", ".nii.gz"]}
        },
    )

    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert tool.arguments["scan"].extensions == (".nii", ".nii.gz")


def test_extensions_on_something_that_is_not_a_path_is_refused(make_tool_folder):
    folder = make_tool_folder("odd", arguments={"a": {"type": "int", "extensions": [".nii"]}})

    with pytest.raises(schema_tool.SchemaError, match="extensions"):
        schema_tool.load_tool(folder, deployment.DeploymentConfig({}))


def test_returns_decides_how_the_response_is_built(make_tool_folder):
    """A packaged tool returns the output DIRECTORY it was given, or a
    dict[str, Path] of named files -- both of which are zipped."""
    for declared, expected in (
        ("path", "files"),
        ("dict[str, path]", "files"),
        ("text", "text"),
    ):
        folder = make_tool_folder(f"returns_{declared}", returns=declared)
        assert schema_tool.load_tool(folder, deployment.DeploymentConfig({})).output_kind == expected


def test_an_unknown_type_is_refused(make_tool_folder):
    folder = make_tool_folder("weird", arguments={"x": {"type": "complex"}})

    with pytest.raises(schema_tool.SchemaError, match="unknown type"):
        schema_tool.load_tool(folder, deployment.DeploymentConfig({}))


def test_an_unknown_key_is_warned_about_not_refused(make_tool_folder, caplog):
    """The seam between two repositories: a field one side adds must not stop
    the other from starting, and must not vanish silently either."""
    folder = make_tool_folder("forward", arguments={"a": {"type": "int", "units": "mm"}})

    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert "a" in tool.arguments
    assert "units" in caplog.text


def test_the_folder_must_be_named_after_the_tool(make_tool_folder):
    """dispatch.py looks the interpreter up at <TOOLS_DIR>/<tool name>/.venv,
    so a mismatch registers a tool that cannot be run."""
    folder = make_tool_folder("folder_name", name="another_name")

    with pytest.raises(schema_tool.SchemaError, match="must be named after the tool"):
        schema_tool.load_tool(folder, deployment.DeploymentConfig({}))


def test_a_schema_tool_never_runs_in_process(make_tool_folder):
    tool = schema_tool.load_tool(make_tool_folder("never"), deployment.DeploymentConfig({}))

    with pytest.raises(RuntimeError, match="no in-process implementation"):
        tool.run(a=1, b=1)


def test_a_schema_tool_runs_through_dispatch(probe_python, tracked_scratch_dirs):
    """End to end on the real thing: the probe's own .schema.json, its own
    interpreter, no import anywhere in this process."""
    folder = os.path.join(settings.TOOLS_DIR, "_dispatch_probe")

    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))
    result = tool.invoke({"a": "19", "b": "23", "tags": "a,b"})

    assert result["total"] == 42
    assert result["tags"] == ["a", "b"]
    assert os.path.realpath(result["executable"]) == os.path.realpath(probe_python)


# ----------------------------------------------------------------------
# Discovery
# ----------------------------------------------------------------------

def test_discovery_reads_schemas_and_imports_nothing(make_tool_folder):
    make_tool_folder("alpha")
    make_tool_folder("beta")

    discovered = registry._discover_schema_tools(make_tool_folder.root)

    assert sorted(name for name, _ in discovered) == ["alpha", "beta"]
    assert all(isinstance(tool, schema_tool.SchemaTool) for _, tool in discovered)


def test_an_underscored_folder_is_not_discovered(make_tool_folder):
    """How a fixture stays out of GET /tools."""
    make_tool_folder("_hidden")

    assert registry._discover_schema_tools(make_tool_folder.root) == []


def test_a_broken_schema_is_skipped_and_reported(make_tool_folder):
    make_tool_folder("fine")
    broken = make_tool_folder("broken")
    with open(_schema_path(broken), "w") as handle:
        handle.write("{not json")

    try:
        discovered = registry._discover_schema_tools(make_tool_folder.root)
        assert [name for name, _ in discovered] == ["fine"]
        assert "broken" in registry.FAILED_TOOLS
    finally:
        registry.FAILED_TOOLS.pop("broken", None)


def _declare(folder: str, **keys) -> None:
    """Give a fixture folder the `[tool.sadt]` section a packaged tool carries."""
    lines = ["[tool.sadt]", "tool = true", 'name = "{}"'.format(os.path.basename(folder))]
    lines += ["{} = {}".format(key, value) for key, value in keys.items()]
    with open(os.path.join(folder, registry.PYPROJECT), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def test_a_tool_declares_its_cost_epoch_in_tool_sadt(make_tool_folder):
    """What lets a tool's release say "what you learned about my memory no
    longer holds" -- and the absence of the key, which is every tool today,
    says the opposite."""
    _declare(make_tool_folder("alpha"), cost_epoch="3")
    _declare(make_tool_folder("beta"))
    make_tool_folder("gamma")  # no pyproject at all

    discovered = dict(registry._discover_schema_tools(make_tool_folder.root))

    assert discovered["alpha"].cost_epoch == 3
    assert discovered["beta"].cost_epoch == 0
    assert discovered["gamma"].cost_epoch == 0


def test_a_cost_epoch_that_is_not_an_integer_costs_nothing_but_is_said(
    make_tool_folder, monkeypatch, caplog
):
    """The tool still loads, and its learned figures are left exactly as they
    are: a typo in a cost knob is neither a reason to take a tool away from a
    clinic nor a statement that its memory changed. Said once per startup,
    though discovery walks the folders more than once."""
    _declare(make_tool_folder("alpha"), cost_epoch='"2"')
    _declare(make_tool_folder("beta"), cost_epoch="true")
    _declare(make_tool_folder("delta"), cost_epoch="1.5")
    monkeypatch.setattr(settings, "TOOLS_DIR", make_tool_folder.root)

    try:
        with caplog.at_level("WARNING", logger="inference_server"):
            built = registry._build_registry()
        for name in ("alpha", "beta", "delta"):
            assert built[name].cost_epoch is None
            assert name not in registry.FAILED_TOOLS
            said = [r for r in caplog.records
                    if "'{}'".format(name) in r.getMessage() and "cost_epoch" in r.getMessage()]
            assert len(said) == 1
    finally:
        for name in ("alpha", "beta", "delta"):
            registry.FAILED_TOOLS.pop(name, None)


def test_a_folder_with_a_schema_is_never_imported(make_tool_folder, monkeypatch):
    """Dropping a .schema.json is what moves a tool off the in-process path."""
    import tools as tools_package

    package_dir = tools_package.__path__[0]
    assert "Test_Tool" in [name for name, _ in registry._discover_tool_classes(package_dir)]

    monkeypatch.setattr(registry, "is_packaged", lambda folder: folder.endswith("Test_Tool"))

    assert "Test_Tool" not in [name for name, _ in registry._discover_tool_classes(package_dir)]


def test_a_schema_tool_is_published_in_the_shape_the_client_reads(make_tool_folder, monkeypatch):
    """A tool the server never imported has to arrive on the wire looking like
    any other. Every key here is one the Slicer client's form generator reads;
    the golden fixture pins the same shape for the imported ones."""
    from fastapi.testclient import TestClient

    from main import app

    folder = make_tool_folder(
        "published",
        arguments={
            "scan": {"type": "path", "required": True, "description": "A CBCT scan"},
            "structures": {"type": "list[str]", "required": False, "default": ["Mandible"]},
        },
        returns="paths",
    )
    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))
    monkeypatch.setitem(registry.TOOLS, tool.name, tool)

    entry = next(
        item for item in TestClient(app).get("/tools").json() if item["name"] == "published"
    )

    assert entry["output_kind"] == "files"
    assert entry["arguments"]["scan"] == {
        # "path", not "file": a .zip sent for one is unpacked before run() is
        # called, which a generic "file" argument must never be.
        "type": "path",
        "types": ["path"],
        "required": True,
        "description": "A CBCT scan",
        # By convention: a path argument that is not a model may be filled from
        # DATA/<tool>/testfiles/, and can still be uploaded.
        "server_selectable": "testfile",
        # Unscoped: this deployment does not point the argument at a subfolder
        # of DATA/<tool>/testfiles/, so it reads the whole folder as before.
        "selectable_scope": None,
        "choices": None,
        "initial": None,
        # null, so the client falls back to ALLOWED_EXTENSIONS: the schema
        # says "a path" and nothing about which extensions are acceptable.
        "extensions": {"path": None},
        # Derived, not null. A tool that declares no layout still gets a panel
        # someone can read: `conventions.label_for` writes the argument name
        # out, `conventions.section_for` puts a required path in Inputs. A tool
        # that DOES declare them is never second-guessed -- which is what makes
        # a layout.py an override rather than a restatement.
        "label": "Scan",
        "section": "Inputs",
        "visible_when": None,
        # Narrows a choice argument's own options; null on everything else.
        "options_when": None,
        # True for a technical argument (a CUDA device, a tile step size),
        # which the tool still declares and still defaults for.
        "hidden": False,
        "ui": None,
        "groups": None,
        # A vec2's two axes and their end labels. Null on every other type,
        # which is what lets a client that ignores them render unchanged.
        "x_range": None,
        "y_range": None,
        "x_labels": None,
        "y_labels": None,
        "section_columns": None,
        "cell": None,
        "x_label": None,
        "y_label": None,
    }
    structures = entry["arguments"]["structures"]
    assert structures["type"] == LIST_TYPE and structures["initial"] == ["Mandible"]


def test_the_registry_holds_both_kinds_at_once():
    """The migration state: tools this server imported, next to tools it never
    will. Nothing here has a schema yet, so all eight are imported ones."""
    assert set(registry.TOOLS) >= {"Test_Tool", "Example_Tool"}
    assert not any(isinstance(tool, schema_tool.SchemaTool) for tool in registry.TOOLS.values())


def test_a_packaged_path_argument_accepts_the_tool_s_own_formats(make_tool_folder, monkeypatch):
    """A schema can only say "a path", so falling back to ALLOWED_EXTENSIONS
    left every packaged tool accepting .nii alone: Surg_Mov_Pred could not be
    sent its own .csv, Crown_Seg not a .vtk, and no tool a .zip of a cohort."""
    import main

    folder = make_tool_folder("anyformat", arguments={"scan": {"type": "path", "required": True}})
    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    for filename in ("cohort.zip", "mesh.vtk", "measures.csv", "volume.nii.gz"):
        assert main._checked_extension(tool, "scan", filename), filename


# ---------------------------------------------------------------------------
# A supervised call must name a tool this server actually serves
# ---------------------------------------------------------------------------

def test_a_call_naming_a_missing_tool_stops_the_server(make_tool_folder, monkeypatch):
    """Fatal, like a stale source_hash, and for the same reason.

    Everything else discovery gets wrong costs one tool. This costs a tool that
    starts, accepts a request, runs for an hour and THEN fails on a name that
    was already wrong at deploy time -- which is what renaming ALI to
    ALI_CBCT/ALI_IOS did to its two callers.
    """
    make_tool_folder("Caller", supervisor=True, calls=["NoSuchTool"])
    monkeypatch.setattr(settings, "TOOLS_DIR", make_tool_folder.root)

    with pytest.raises(registry.UnknownSupervisedCall, match="NoSuchTool"):
        registry._build_registry()


def test_a_call_naming_a_served_tool_is_accepted(make_tool_folder, monkeypatch):
    """The other half: a chain whose members are all deployed starts."""
    make_tool_folder("Caller", supervisor=True, calls=["Callee"])
    make_tool_folder("Callee")
    monkeypatch.setattr(settings, "TOOLS_DIR", make_tool_folder.root)

    built = registry._build_registry()
    # A subset check, not equality: the in-process Test_Tool and Example_Tool
    # are always discovered too, and this test is about the chain.
    assert {"Caller", "Callee"} <= set(built)
    assert built["Caller"].calls == ("Callee",)


def test_a_tool_declaring_no_calls_is_unaffected(make_tool_folder, monkeypatch):
    """Absent is the normal case: most tools call nothing."""
    make_tool_folder("Solo")
    monkeypatch.setattr(settings, "TOOLS_DIR", make_tool_folder.root)

    built = registry._build_registry()
    assert built["Solo"].calls == ()


def test_the_server_refuses_to_start_when_every_packaged_tool_failed(
    make_tool_folder, monkeypatch
):
    """One tool failing costs one tool; ALL of them failing is the deployment.

    The shape that made this necessary: with DESCRIBE_PATH unset and no cached
    schemas, all eight packaged tools failed, the server started anyway, and it
    served Example_Tool and Test_Tool. A registry of 2 reads as a small
    deployment rather than a broken one, and a client asking for AMASSS got the
    same 404 it would get for a typo.
    """
    make_tool_folder("Broken", source_hash="0" * 64)  # never matches the source
    monkeypatch.setattr(settings, "TOOLS_DIR", make_tool_folder.root)

    with pytest.raises(registry.NoToolsLoaded, match="packaged tool"):
        registry._build_registry()


def test_some_tools_failing_still_starts(make_tool_folder, monkeypatch):
    """The other half: a broken tool beside a working one is skipped, not fatal."""
    make_tool_folder("Broken", source_hash="0" * 64)
    make_tool_folder("Fine")
    monkeypatch.setattr(settings, "TOOLS_DIR", make_tool_folder.root)

    built = registry._build_registry()
    assert "Fine" in built
    assert "Broken" not in built


# --- several catalogues ----------------------------------------------------
#
# TOOLS_DIR names one directory of tool folders, so serving a second catalogue
# should be a path and not a code change. These four tests are what makes that
# true: discovery, precedence, the builtin catalogue, and the interpreter
# lookup, which is the one that decides whether a tool can actually run.


def _second_catalogue(tmp_path, make_tool_folder, name, **overrides):
    """Install a tool, then move its folder into a catalogue of its own."""
    source = make_tool_folder(name, **overrides)
    other = tmp_path / "other-catalogue"
    other.mkdir(exist_ok=True)
    destination = other / name
    shutil.move(source, str(destination))
    return str(other)


def test_a_second_catalogue_is_served(tmp_path, make_tool_folder, monkeypatch):
    """Two directories, two tools, one catalogue on the wire."""
    make_tool_folder("FromFirst")
    other = _second_catalogue(tmp_path, make_tool_folder, "FromSecond")
    monkeypatch.setattr(
        settings, "TOOLS_DIR", os.pathsep.join([make_tool_folder.root, other])
    )

    built = registry._build_registry()

    assert {"FromFirst", "FromSecond"} <= set(built)


def test_the_builtin_catalogue_is_always_scanned(make_tool_folder, monkeypatch):
    """The deployment image points TOOLS_DIR at /tools, and a packaged tool
    dropped beside the imported ones must still be found."""
    monkeypatch.setattr(settings, "TOOLS_DIR", make_tool_folder.root)

    roots = settings.tool_roots()

    assert os.path.abspath(config.BUILTIN_TOOLS_DIR) in roots
    assert roots[0] == os.path.abspath(make_tool_folder.root)
    assert roots[-1] == os.path.abspath(config.BUILTIN_TOOLS_DIR)


def test_the_same_name_in_two_catalogues_is_refused_not_shadowed(
    tmp_path, make_tool_folder, monkeypatch
):
    """Directory order is not a decision anyone made, so the second one is
    reported rather than silently losing to the first."""
    first = make_tool_folder("Twice")
    other = tmp_path / "other-catalogue"
    other.mkdir(exist_ok=True)
    # Copied, not installed twice: the fixture keeps one root, and what is
    # being tested is the same tool folder present in two catalogues.
    shutil.copytree(first, other / "Twice")
    other = str(other)
    monkeypatch.setattr(
        settings, "TOOLS_DIR", os.pathsep.join([make_tool_folder.root, other])
    )
    registry.FAILED_TOOLS.clear()

    built = registry._build_registry()

    assert built["Twice"].folder == first
    duplicate = os.path.join(other, "Twice")
    assert duplicate in registry.FAILED_TOOLS
    assert "Duplicate" in registry.FAILED_TOOLS[duplicate]


def test_the_interpreter_is_found_in_a_later_catalogue(tmp_path, monkeypatch):
    """A tool the first catalogue does not carry still runs: the lookup walks
    every root, not only the first."""
    first = tmp_path / "first"
    first.mkdir()
    second = tmp_path / "second"
    interpreter = second / "Elsewhere" / ".venv" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text("")
    monkeypatch.setattr(
        dispatch.settings, "TOOLS_DIR", os.pathsep.join([str(first), str(second)])
    )

    assert dispatch.tool_interpreter("Elsewhere") == str(interpreter)
# ---------------------------------------------------------------------------
# vec2: two numbers, and the ranges are not presentation


def _vec2_declaration(**extra):
    declaration = {
        "type": "vec2",
        "required": False,
        "description": "Ratio and adjust of one corner.",
        "x_range": [0.0, 1.0],
        "y_range": [-5.0, 5.0],
        "ui": "joystick",
    }
    declaration.update(extra)
    return declaration


def test_a_vec2_carries_its_axis_ranges_into_the_spec():
    spec = schema_tool._argument_spec("T", "corner", _vec2_declaration(), deployment.ToolDeployment())

    assert spec.types[0] == "vec2"
    assert spec.x_range == (0.0, 1.0)
    assert spec.y_range == (-5.0, 5.0)


def test_the_ranges_are_tuples_so_a_reader_cannot_edit_them():
    """An ArgSpec is shared by every request for that tool."""
    spec = schema_tool._argument_spec("T", "corner", _vec2_declaration(), deployment.ToolDeployment())

    assert isinstance(spec.x_range, tuple)


def test_a_range_that_is_not_two_numbers_is_refused_at_startup():
    with pytest.raises(schema_tool.SchemaError, match="two numbers"):
        schema_tool._argument_spec(
            "T", "corner", _vec2_declaration(x_range=[0.0]), deployment.ToolDeployment()
        )


def test_a_value_outside_the_declared_range_is_refused_by_validate():
    """The one layout key that reaches validate(). A request that skips the
    panel would otherwise place a patch corner off the arch and be answered with
    a success."""
    spec = schema_tool._argument_spec("T", "corner", _vec2_declaration(), deployment.ToolDeployment())

    class _Probe(Tool):
        name = "Probe"
        output_kind = "text"
        arguments = {"corner": spec}

        def run(self, corner=None):
            return corner

    assert _Probe().invoke({"corner": "0.8,-3"}) == (0.8, -3.0)
    with pytest.raises(ToolArgumentError, match="outside the declared range"):
        _Probe().invoke({"corner": "0.8,9"})


def test_a_mirrored_axis_is_written_by_inverting_the_range():
    """`x_range: [15, -15]` puts 15 at the left end, which is how the client's
    pad declares a mirrored axis."""
    spec = schema_tool._argument_spec(
        "T", "corner", _vec2_declaration(x_range=[15.0, -15.0]), deployment.ToolDeployment()
    )

    class _Probe(Tool):
        name = "Probe"
        output_kind = "text"
        arguments = {"corner": spec}

        def run(self, corner=None):
            return corner

    assert _Probe().invoke({"corner": "-10,0"}) == (-10.0, 0.0)


def test_a_tool_declaring_a_vec2_passes_its_own_schema_check():
    """The whole load path, not just _argument_spec.

    `check_schema` keeps a second list of accepted types, and vec2 was added to
    the registry's and not to that one: every unit test here went through
    `_argument_spec` directly and passed, while a real tool declaring a pad
    failed to load with "unknown type 'vec2'". Found by starting a server, which
    is the only thing that walks both.
    """
    from base import VEC2_TYPE

    class _Probe(Tool):
        name = "Probe"
        output_kind = "text"
        arguments = {"corner": ArgSpec(type=VEC2_TYPE, x_range=(0.0, 1.0))}

        def run(self, corner=None):
            return corner

    _Probe().check_schema()  # must not raise


def test_a_tool_can_hide_its_own_argument():
    """The key was accepted and then dropped.

    `hidden` was read only from deployment.toml, so a tool declaring it in its
    own layout got no warning and no effect -- FlexReg's four tooth numbers kept
    rendering. A deployment can still hide more; neither side overrides the
    other.
    """
    spec = schema_tool._argument_spec(
        "T", "tooth", {"type": "int", "required": False, "hidden": True},
        deployment.ToolDeployment(),
    )

    assert spec.hidden is True


def test_a_declared_section_and_label_are_never_second_guessed(make_tool_folder):
    """The conventions fill in what the schema leaves out, per argument -- so a
    tool that says where an argument goes keeps saying it, and a tool that says
    nothing still gets a readable panel."""
    folder = make_tool_folder(
        "declares",
        arguments={
            "scan": {"type": "path", "required": True,
                     "section": "Patient data", "label": "CBCT volume"},
            "reference": {"type": "path", "required": False},
        },
    )
    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert tool.arguments["scan"].section == "Patient data"
    assert tool.arguments["scan"].label == "CBCT volume"
    # Silent, so derived: a `*_reference` is a model by name.
    assert tool.arguments["reference"].section == "Model"
    assert tool.arguments["reference"].label == "Reference"


def test_a_tool_that_declares_only_a_label_still_gets_a_section(make_tool_folder):
    """Half a declaration is the common case, and it must not disable the
    other half."""
    folder = make_tool_folder(
        "half",
        arguments={"tile_step_size": {"type": "float", "required": False, "label": "Overlap"}},
    )
    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))

    assert tool.arguments["tile_step_size"].label == "Overlap"
    assert tool.arguments["tile_step_size"].section == "Advanced"


# ---------------------------------------------------------------------------
# A number's bounds, for the slider a tool asks for


def _slider_spec(**extra):
    declaration = {
        "type": "int", "required": False, "default": 96, "description": "Width.",
        "ui": "slider", "min": 32, "max": 256, "step": 16,
    }
    declaration.update(extra)
    return schema_tool._argument_spec("T", "width", declaration, deployment.ToolDeployment())


def _checked(spec):
    class _Probe(Tool):
        name = "Probe"
        output_kind = "text"
        arguments = {"width": spec}

        def run(self, width=None):
            return width

    _Probe().check_schema()


def test_a_slider_carries_its_bounds_and_step_into_the_spec():
    spec = _slider_spec()

    assert (spec.ui, spec.min, spec.max, spec.step) == ("slider", 32, 256, 16)
    _checked(spec)


def test_the_bounds_reach_the_wire_only_where_declared(make_tool_folder, monkeypatch):
    """Every tool without a slider keeps its published shape byte for byte."""
    from fastapi.testclient import TestClient

    from main import app

    folder = make_tool_folder(
        "sliding",
        arguments={
            "width": {"type": "int", "required": False, "default": 96,
                      "ui": "slider", "min": 32, "max": 256, "step": 16},
            "plain": {"type": "int", "required": False, "default": 1},
        },
        returns="text",
    )
    tool = schema_tool.load_tool(folder, deployment.DeploymentConfig({}))
    monkeypatch.setitem(registry.TOOLS, tool.name, tool)

    arguments = next(
        item for item in TestClient(app).get("/tools").json() if item["name"] == "sliding"
    )["arguments"]

    assert (arguments["width"]["min"], arguments["width"]["max"], arguments["width"]["step"]) == (32, 256, 16)
    assert arguments["width"]["ui"] == "slider"
    assert not {"min", "max", "step"} & set(arguments["plain"])


@pytest.mark.parametrize("extra, message", [
    ({"min": None}, "needs both"),
    ({"min": 256}, "below"),
    ({"step": 0}, "positive"),
    ({"max": "big"}, "must be a number"),
    ({"max": 100.5}, "whole numbers"),
])
def test_bounds_a_slider_could_not_honour_are_refused_at_startup(extra, message):
    from base import ToolSchemaError

    with pytest.raises(ToolSchemaError, match=message):
        _checked(_slider_spec(**extra))


def test_a_slider_without_bounds_is_refused_and_so_are_bounds_on_a_text():
    from base import ToolSchemaError

    with pytest.raises(ToolSchemaError, match="needs"):
        _checked(_slider_spec(min=None, max=None, step=None))
    text = schema_tool._argument_spec(
        "T", "name", {"type": "str", "required": False, "min": 1}, deployment.ToolDeployment()
    )
    with pytest.raises(ToolSchemaError, match="only apply to an int or a float"):
        _checked(text)
