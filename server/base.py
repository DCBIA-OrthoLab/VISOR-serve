"""Tool base class: every tool declares a typed argument schema and a run()
method. Arguments are validated against the schema before run() is called,
so run() can always trust its inputs.

# TODO to add a new tool: create a folder tools/<name>/ with an __init__.py
# (can be empty) and a tools/<name>/<name>.py file (must match the folder
# name) subclassing Tool; set `name` and `arguments`, implement `run`.
# Nothing else needs to change -- see tools/Test_Tool/ for a minimal example
# and registry.py for how it gets picked up automatically.
"""

import os
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Union

# A file-typed argument declares a specific kind here rather than a generic
# "file", so both the extension check and the client know what is expected.
# "file" is the generic passthrough: None means "fall back to
# config.ALLOWED_EXTENSIONS". "folder" is the one type whose value reaches
# run() as a DIRECTORY -- HTTP has no notion of a folder, so the client sends
# a .zip and main.py extracts it first.
FILE_TYPES: dict = {
    "file": None,
    "folder": (".zip",),
    "zip_file": (".zip",),
    "csv_file": (".csv",),
    "xlsx_file": (".xlsx",),
    "ods_file": (".ods",),
    "nifti_file": (".nii", ".nii.gz"),
    # One volume OR a zip of a folder of them, since the schema cannot express
    # "exactly one of these two arguments". The tool dispatches on what it got.
    "volume_or_zip_file": (
        ".nii",
        ".nii.gz",
        ".nrrd",
        ".nrrd.gz",
        ".gipl",
        ".gipl.gz",
        ".zip",
    ),
    # A 3D surface mesh. Every extension listed is one a tool declaring this
    # type must be able to READ: advertising a format and then only handling
    # .vtk is what made ALI accept .stl files it never processed.
    "surface_file": (".vtk", ".vtp", ".stl", ".obj", ".off"),
    # One mesh or a zipped folder of them. Deliberately shorter than
    # surface_file: these are the formats ALI's discovery actually walks.
    "surface_or_zip_file": (".vtk", ".stl", ".zip"),
    # What a `.schema.json` argument of type "path" becomes. Any extension, and
    # a .zip sent for one is UNPACKED rather than handed over: a packaged tool
    # never sees an archive -- the server unpacks before run() is called and
    # passes a real file or directory, with the zip-bomb cap and the
    # single-root strip that used to live in each tool.
    "path": None,
}

# The type whose resolved path is a directory rather than a file.
FOLDER_TYPE = "folder"

# The one a schema-declared tool uses for every file or folder it takes.
PATH_TYPE = "path"

SCALAR_TYPES = (str, int, float, bool)

# Types picking from the fixed set of options declared in ArgSpec.choices. The
# client renders the right widget with no tool-specific code, and an
# out-of-range value is caught by validate() instead of reaching run():
#   "choice"      -> exactly one option    -> combo box   -> run() gets a str
#   "multichoice" -> any number of options -> check boxes -> run() gets a Selection
CHOICE_TYPE = "choice"
MULTICHOICE_TYPE = "multichoice"
CHOICE_TYPES = (CHOICE_TYPE, MULTICHOICE_TYPE)

# A list of strings with NO fixed set of options -- the one argument shape a
# .schema.json can declare that nothing here could express (see schema_tool.py).
# "multichoice" is not the same thing: it picks from a catalog the tool
# declares, and a client renders it as check boxes. This is free text, and a
# client renders it as a list the user adds to. Accepted on the wire as a JSON
# array or as the comma-separated shorthand, exactly like "multichoice".
LIST_TYPE = "list[str]"

# Two numbers set together, because they are one position rather than two
# settings. FlexReg's butterfly corners are the case it exists for: each has a
# medio-lateral ratio and an antero-posterior adjust in millimetres, and the
# client's pad reads both axes SPATIALLY -- the knob sits where the point sits
# on the arch. Two separate number fields state two numbers and cannot state
# that.
#
# Accepted on the wire as a JSON array or the comma-separated shorthand, like
# the list and multichoice types.
VEC2_TYPE = "vec2"

# How a client lays a "multichoice" argument's options out (ArgSpec.ui). None
# is the single-column stack.
#   "tabs"   -> one tab per `groups` entry, for a catalog too long to scroll.
#   "grid"   -> one ROW per `groups` entry, for options whose position carries
#               meaning (ASO's 32 teeth, upper arch above lower arch).
#   "inline" -> a single horizontal row, for a handful of short options.
#   "chips"  -> the tabbed layout's grid without the tabs: options as chips,
#               wrapped over as many lines as they need. For a handful too many
#               for one row and too few to hide behind a tab bar.
UI_LAYOUTS = ("tabs", "grid", "inline", "chips")

# How a "vec2" is offered. Without it the argument is two spin boxes, which is
# the same value; with it the client adds a 2D pad that writes into them, so a
# drag sets both at once and the knob sits where the point sits.
VEC2_LAYOUTS = ("joystick",)

# How a single "choice" is offered. Without it the argument is a drop-down;
# "segmented" draws every option as a row of segments, one pressed, for a two-
# or three-way decision that changes what the rest of the panel asks for --
# AREG's data organisation, one folder per type or one per patient.
CHOICE_LAYOUTS = ("segmented",)

# How a single int or float is offered. Without it the argument is a spin box;
# "slider" adds a slider next to it, which needs both `min` and `max`.
NUMBER_LAYOUTS = ("slider",)

# The layouts that are meaningless without ArgSpec.groups: a tab bar with no
# tabs and a chart with no rows are both nothing.
_GROUPED_LAYOUTS = ("tabs", "grid")

# The layouts groups may be given to. Wider than the pair above, because "chips"
# READS them without needing them: given groups it draws a heading and a grid
# per group, and given none it draws one grid. Two lists rather than one, so
# "may have groups" and "is nothing without groups" stay different questions.
_LAYOUTS_ACCEPTING_GROUPS = _GROUPED_LAYOUTS + ("chips",)


class Selection(dict):
    """What run() receives for a "multichoice" argument: every declared option
    mapped to True/False, in declaration order.

    Being a plain dict, `selection["mandible"]` always works and no option is
    ever missing, so a tool never needs `.get(name, False)`.
    """

    @property
    def selected(self) -> tuple:
        """The enabled option names, in declaration order."""
        return tuple(name for name, enabled in self.items() if enabled)


class ResolvedPath(str):
    """Local path handed to run() for a file/folder argument, tagged with the
    declared type it was resolved as.

    This is what makes a multi-type argument usable: a tool declaring
    `type=("csv_file", "folder")` branches on `input.kind` instead of guessing
    from the extension. It subclasses `str`, so it stays a plain path
    everywhere else and a single-type tool can ignore `.kind` entirely.
    """

    kind: str

    def __new__(cls, path: str, kind: str) -> "ResolvedPath":
        resolved = super().__new__(cls, path)
        resolved.kind = kind
        return resolved


@dataclass
class ArgSpec:
    # A scalar type (str, int, float, bool), one of FILE_TYPES's keys, or a
    # TUPLE of FILE_TYPES keys when the argument accepts several -- typically
    # ("csv_file", "folder") for "one file or a whole folder of them". run()
    # then reads `<arg>.kind` to know which it got (see ResolvedPath). Mixing a
    # scalar with a file type is rejected at startup by check_schema.
    type: Union[type, str, tuple]
    required: bool = True
    description: str = ""

    # Lets the caller pick a file already on the server (see data_store.py) by
    # sending its name as a plain form value. "model" ->
    # DATA_DIR/<tool>/models/, "testfile" -> DATA_DIR/<tool>/testfiles/. None
    # means upload-only. On a file-typed argument the caller may still upload
    # its own file; on a scalar argument the server-side file is the ONLY
    # option (main.py rejects uploads for non-file arguments). run() receives a
    # local path either way.
    server_selectable: Optional[str] = None
    # The SUBFOLDER of DATA/<tool>/<kind>/ this argument draws from, when a
    # deployment scopes it (`server_selectable = { t1 = "testfile:CBCT" }`).
    # Published so the client can offer this argument its own list instead of
    # the tool's whole catalogue -- AREG's CBCT baseline picker was listing the
    # intraoral meshes, which cannot be a baseline.
    selectable_scope: Optional[str] = None

    # Required by "choice"/"multichoice", forbidden elsewhere: the available
    # options, each mapped to whether it is on by default. One declaration
    # gives the client its widget AND supplies the value used when the caller
    # omits the argument, so defaults never live in two places. "choice"
    # declares exactly one True.
    choices: Optional[dict] = None

    # FILE arguments only: the exact extensions this argument accepts, when
    # they are not the ones its declared type carries. A tool declared by a
    # .schema.json can only say "path" -- the generic file type, whose fallback
    # is settings.ALLOWED_EXTENSIONS -- so this is how it narrows its own file
    # picker to .nii.gz without a FILE_TYPES entry being added for it. None
    # keeps the declared type's own list, which is every tool in this repo.
    accepts: Optional[tuple] = None

    # SCALAR arguments only: the value a client pre-fills its widget with, so a
    # spin box starts at the tool's default rather than at Qt's 0. Advisory and
    # NOT applied server-side -- an omitted optional argument still falls
    # through to run()'s own Python default, which stays the source of truth.
    # Keep the two equal. Forbidden on choice types, whose initial state is
    # already in `choices`.
    initial: Any = None

    # ------------------------------------------------------------------
    # Presentation hints
    # ------------------------------------------------------------------
    # Published through GET /tools and read by the client's form generator;
    # validate() and run() ignore every one of them. They exist because a
    # schema that only says WHAT an argument is produces an unusable panel past
    # a certain size: ASO declares 130 landmarks, 32 teeth, 8 landmark types
    # and 2 jaws, which a generic client renders as one column of ~180 check
    # boxes. Nothing here names an anatomical concept: `groups` says what to
    # group, `ui` how to lay it out, `visible_when` when it applies.

    # The field label. None means "prettify the argument name", which cannot
    # produce "Scan / Landmark Folder" from `input` and renders an acronym as
    # "Cbct landmarks". The words a user reads belong with the tool.
    label: Optional[str] = None

    # The collapsible box this argument is rendered in. None is the client's
    # default section.
    section: Optional[str] = None

    # Show this argument only while other arguments hold given values:
    # {"modality": "CBCT", "automation": "Fully-Automated"} -- every entry must
    # match, and a tuple/list of values means "any of these". The named
    # arguments must be "choice" arguments of the same tool, enforced by
    # check_schema so a typo fails at boot instead of hiding a field forever.
    #
    # Presentation only: a hidden argument is simply not sent, so its declared
    # default applies. It does NOT replace the tool's own cross-argument
    # validation, which still has to hold for a direct API call.
    visible_when: Optional[dict] = None

    # {other_arg: value(s)}, written like visible_when: the argument is
    # required whenever those hold. For an input needed in one shape of the
    # request and absent from another -- AREG's T1 and T2 with one folder per
    # type, its folder of patients with one per patient -- which `required`
    # cannot say, being one answer for every request. Presentation only, like
    # visible_when: the panel marks the field and holds Apply until it is
    # filled, and the tool's own check is still what refuses a direct call.
    required_when: Optional[dict] = None

    # Narrow this argument's own options instead of hiding it:
    # {other_arg: {its value: [option, ...]}}. `visible_when` can only show or
    # hide a whole field, and AREG needs neither -- its three automation modes
    # are all meaningful, but IOS has no "Oriented + Fully-Automated". Without
    # this the combo box offers it, and choosing it fails at the end of a run.
    #
    # Presentation only, exactly like visible_when: validate() still accepts
    # every option in `choices`, because a direct API call is not a panel and
    # the tool's own check is what decides.
    options_when: Optional[dict] = None

    # {other_arg: {its value: {group name: [option, ...]}}}. The same idea one
    # level up: `options_when` says WHICH options apply, this says how to lay
    # them out, because two engines behind one facade do not group the same
    # options the same way. ALI's four anatomical regions and its five intraoral
    # families are not two spellings of one grouping, and publishing whichever
    # engine composed first put intraoral landmarks under `Cranial base`.
    #
    # Presentation only. A client that ignores it renders `groups` and parks the
    # rest in a trailing "Other" tab, which is usable rather than wrong.
    groups_when: Optional[dict] = None

    # Not rendered by a client, at all. The value is still the tool's own
    # default, and the spec still exists here -- dispatch.uses_the_gpu() reads
    # `device` to decide whether a run takes the card, so removing it from the
    # schema would silently make every tool look CPU-only.
    #
    # For arguments a clinician has no business seeing: which device to run on,
    # nnUNet's tile step size, whether to resample on the GPU. They change the
    # result, they are recorded in the run report, and they are set by whoever
    # deploys the server -- not by the person segmenting a patient.
    # The two axes of a "vec2", low end first. Unlike every other field in this
    # block these are NOT presentation only: validate() refuses a value outside
    # them, because a request that skips the panel would otherwise place a patch
    # corner off the arch. A mirrored axis is written by inverting the range,
    # which is what the client's pad reads.
    x_range: Optional[tuple] = None
    y_range: Optional[tuple] = None
    # Names for the two ends of each axis, paired with the range by index.
    # Presentation, unlike the ranges above: "0.8" says nothing about where that
    # is in a mouth, and "mid"/"out" does.
    x_labels: Optional[list] = None
    y_labels: Optional[list] = None
    # What each of a vec2's two numbers IS. The client writes them beside the
    # boxes, so "Ratio (R-L)" and "Adjust (A-P)" read as measurements rather
    # than as the "X" and "Y" it falls back to.
    x_label: Optional[str] = None
    y_label: Optional[str] = None

    # How many columns this argument's SECTION is laid out in. Declared per
    # argument because that is where the schema hangs its hints, read back per
    # section by the client. FlexReg's four patch corners are a 2x2 mirroring
    # the arch -- left column one side, top row anterior -- so where a pad sits
    # on screen is where that corner sits in the mouth. Stacked one per row that
    # meaning is gone.
    section_columns: Optional[int] = None

    # Which grid cell this argument shares. Several arguments describing one
    # thing belong in one cell: FlexReg's anterior right corner is a tooth
    # number and a position along it, drawn together. Absent, an argument has a
    # cell of its own.
    cell: Optional[str] = None

    # A number's bounds and step, for the client's slider (`ui="slider"`) or
    # the range of its spin box. Presentation, like the rest of this block:
    # validate() ignores them, and the tool's own check is what refuses a value
    # outside them. Only on an int or a float, and a slider needs both ends.
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None

    hidden: bool = False

    # How a "multichoice" argument's check boxes are laid out (see UI_LAYOUTS).
    ui: Optional[str] = None

    # {group name: (option, ...)} for the layouts that need it. Every option
    # must exist in `choices`; options left out of every group are rendered
    # after the groups rather than dropped.
    groups: Optional[dict] = None

    # {option: one line saying what that option is}. For a catalogue whose
    # options are CODES rather than words -- ALI publishes `UR1MB` and `Ba` --
    # the label alone tells a clinician nothing, and the argument's own
    # description covers all of them at once. The words are the tool's, exactly
    # as `groups`' names are: this server knows the key and never a landmark.
    option_help: Optional[dict] = None
    # One short line drawn under the field's label, always visible. Not the
    # description, which stays the label's tooltip: this is for the one fact a
    # reader needs before ticking anything -- what is written whatever they
    # tick, where the rest lands -- and is kept to a line for that reason.
    note: Optional[str] = None
    # `{option: what a reader may do there}` -- "view", "landmarks",
    # "registration". Only `stop_after` carries it, and only so a panel can
    # tell a checkpoint a reader may come BACK to from one they may only look
    # at. Presentation in the sense the others are: `validate()` ignores it.
    option_kind: Optional[dict] = None

    # How few options a "multichoice" may be left with. Absent means none is a
    # meaningful answer -- ALI's empty `landmarks` says "let the regions decide"
    # -- which is why a client treats an empty multichoice as filled by default.
    # A tool that cannot run on nothing says so here instead, and both sides
    # then agree: validate() refuses it, and a panel can grey Apply out rather
    # than let a clinician send a request only to be told no.
    min_selected: Optional[int] = None

    # MULTICHOICE only: offer "select all" / "select none" above the options.
    # Presentation, and nothing else -- whatever a client does with it, what
    # arrives on the wire is the same {option: ticked} dict as always. A
    # catalogue of a hundred landmarks and a chain of four steps have the same
    # problem, so this is a property of the ARGUMENT rather than of one panel.
    select_all: bool = False

    @property
    def types(self) -> tuple:
        """The declared type(s), always as a tuple."""
        return self.type if isinstance(self.type, tuple) else (self.type,)

    @property
    def is_file(self) -> bool:
        """True when this argument's value reaches run() as a path."""
        return all(declared in FILE_TYPES for declared in self.types)

    @property
    def is_choice(self) -> bool:
        """True when this argument picks from the options in self.choices."""
        return self.types[0] in CHOICE_TYPES

    @property
    def default(self) -> Any:
        """Value handed to run() when an optional choice argument is absent."""
        if self.types[0] == MULTICHOICE_TYPE:
            return Selection(self.choices)
        return next(name for name, on in self.choices.items() if on)

    @property
    def extensions(self) -> Optional[tuple]:
        """Every extension accepted across the declared file types, in
        declaration order. None means "no specific type declared" -- fall back
        to config.ALLOWED_EXTENSIONS.
        """
        if self.accepts is not None:
            return tuple(self.accepts)
        accepted: list = []
        for declared in self.types:
            allowed = FILE_TYPES[declared]
            if allowed is None:  # generic "file" widens the argument to the whitelist
                return None
            accepted.extend(extension for extension in allowed if extension not in accepted)
        return tuple(accepted)

    def match_type(self, extension: str) -> str:
        """Which declared type an upload with this extension resolves to.

        Declaration order breaks ties: with ("zip_file", "folder") a .zip is
        handed over as an archive, with ("folder", "zip_file") it is extracted.
        """
        extension = extension.lower()
        for declared in self.types:
            allowed = FILE_TYPES[declared]
            if allowed is None or extension in allowed:
                return declared
        return self.types[0]

    # Do not declare a `default` FIELD here. `default` is the @property
    # above, which derives the value from `choices`; a field of the same name
    # silently shadows it, and every optional choice argument then reaches
    # run() as None instead of its declared default.


# The argument every GPU-capable tool declares, named here rather than in
# `execution/dispatch` because it belongs to the TOOL contract: this module is
# the one thing every tool imports, and two spellings of it in two files is a
# drift waiting to happen.
DEVICE_ARGUMENT = "device"


class ToolArgumentError(Exception):
    """Raised when arguments passed to a tool don't match its declared schema."""


class ToolUnavailableError(Exception):
    """Raised when this SERVER cannot perform an otherwise valid request --
    typically a dependency the deployment image does not carry (see the
    lazy-import rule in ADDING_A_TOOL.md 7).

    Distinct from a generic 500: a crash inside a tool is rightly opaque, but
    "this server has no pytorch3d" is the one thing the caller needs to be
    told, names nothing sensitive, and no retry will help. main.py maps it to
    501 Not Implemented with the message.
    """


class ToolSchemaError(Exception):
    """Raised at startup when a tool's own `arguments` declaration is invalid."""


class Tool(ABC):
    name: str = ""
    arguments: dict = {}
    # "text"                -> run() returns any JSON-serializable value
    # "file"/"segmentation" -> run() returns the path of ONE output file
    # "files"               -> run() returns a list of paths, or one directory
    #                          path; main.py zips them and streams the archive
    output_kind: str = "text"
    # {axis, max_mb, max_files}: how a client splits a cohort of inputs into
    # several runs, or None to send it in one. Set by the registry from the
    # schema and deployment.toml; an in-process tool declares none, and the
    # two demos have no folder argument to split anyway.
    batch: Optional[dict] = None
    # A tool whose inputs are paired publishes this instead: see
    # registry/conventions.paired_batch_plan.
    paired_batch: Optional[dict] = None
    # `[tool.sadt] cost_epoch`, set by the registry: moving it drops what this
    # deployment learned about the tool's memory (execution/costs.py). None
    # when the pyproject declares one that is not an integer, which leaves the
    # learned figures alone. An in-process tool declares nothing, and is 0.
    cost_epoch: Optional[int] = 0

    def check_schema(self) -> None:
        """Reject an invalid `arguments` declaration. Called by registry.py at
        startup, so a malformed tool fails on boot instead of on the first
        request that happens to hit it.
        """
        for arg_name, spec in self.arguments.items():
            where = f"Tool '{self.name}', argument '{arg_name}'"
            if not spec.types:
                raise ToolSchemaError(f"{where}: no type declared.")
            for declared in spec.types:
                if (
                    declared not in FILE_TYPES
                    and declared not in SCALAR_TYPES
                    and declared not in CHOICE_TYPES
                    and declared != LIST_TYPE
                    and declared != VEC2_TYPE
                ):
                    raise ToolSchemaError(
                        f"{where}: unknown type {declared!r}. Use a scalar type, {LIST_TYPE!r}, "
                        f"{VEC2_TYPE!r}, "
                        f"one of {sorted(FILE_TYPES)}, or one of {sorted(CHOICE_TYPES)}."
                    )
            if len(spec.types) > 1 and not spec.is_file:
                raise ToolSchemaError(
                    f"{where}: only file types can be combined, a scalar or choice type "
                    f"must stand alone (got {spec.types})."
                )
            self._check_choices(where, spec)
            self._check_accepts(where, spec)
            self._check_presentation(where, spec)

    @staticmethod
    def _check_accepts(where: str, spec: ArgSpec) -> None:
        if spec.accepts is None:
            return
        if not spec.is_file:
            raise ToolSchemaError(f"{where}: 'accepts' only applies to file arguments.")
        if not isinstance(spec.accepts, (tuple, list)) or not spec.accepts:
            raise ToolSchemaError(f"{where}: 'accepts' must be a non-empty list of extensions.")
        wrong = [
            extension
            for extension in spec.accepts
            if not isinstance(extension, str) or not extension.startswith(".")
        ]
        if wrong:
            raise ToolSchemaError(
                f"{where}: 'accepts' entries must be extensions starting with a dot, got {wrong}."
            )

    def _check_presentation(self, where: str, spec: ArgSpec) -> None:
        """Reject a presentation hint that cannot be honored.

        Checked at startup precisely BECAUSE these are cosmetic: a wrong
        `visible_when` hides a field for good, and a client cannot tell that
        from a field the tool never declared.
        """
        if spec.label is not None and (not isinstance(spec.label, str) or not spec.label.strip()):
            raise ToolSchemaError(
                f"{where}: 'label' must be a non-empty string, or None to let the client "
                f"fall back to the argument name."
            )

        if spec.ui is not None:
            # Three kinds of argument offer a choice of layout, and they do not
            # share a vocabulary: a multichoice arranges check boxes, a vec2
            # decides whether its two numbers also get a pad, a choice whether
            # it is a drop-down or a row of segments.
            if spec.types[0] == VEC2_TYPE:
                allowed = VEC2_LAYOUTS
            elif spec.types[0] == MULTICHOICE_TYPE:
                allowed = UI_LAYOUTS
            elif spec.types[0] == CHOICE_TYPE:
                allowed = CHOICE_LAYOUTS
            elif spec.types[0] in (int, float):
                allowed = NUMBER_LAYOUTS
            else:
                raise ToolSchemaError(
                    f"{where}: 'ui' lays out a multichoice's check boxes, a vec2's "
                    f"pad, a choice's segments or a number's slider, and this "
                    f"argument is a {spec.types[0]!r}."
                )
            if spec.ui not in allowed:
                raise ToolSchemaError(
                    f"{where}: unknown ui layout {spec.ui!r} for a "
                    f"{spec.types[0]!r}. Expected one of {sorted(allowed)}."
                )

        self._check_bounds(where, spec)

        if spec.groups is not None:
            if spec.ui not in _LAYOUTS_ACCEPTING_GROUPS:
                raise ToolSchemaError(
                    f"{where}: 'groups' only applies to the {sorted(_LAYOUTS_ACCEPTING_GROUPS)} "
                    f"layouts (ui={spec.ui!r})."
                )
            if not isinstance(spec.groups, dict) or not spec.groups:
                raise ToolSchemaError(f"{where}: 'groups' must be a non-empty dict.")
            for group_name, options in spec.groups.items():
                unknown = [option for option in options if option not in spec.choices]
                if unknown:
                    raise ToolSchemaError(
                        f"{where}: group '{group_name}' names {unknown}, which are not in "
                        f"this argument's choices."
                    )
        elif spec.ui in _GROUPED_LAYOUTS:
            raise ToolSchemaError(
                f"{where}: the {spec.ui!r} layout needs 'groups' to say what to group."
            )

        if spec.min_selected is not None:
            if spec.types[0] != MULTICHOICE_TYPE:
                raise ToolSchemaError(
                    f"{where}: 'min_selected' only applies to a "
                    f"{MULTICHOICE_TYPE!r}, not a {spec.types[0]!r}."
                )
            if not isinstance(spec.min_selected, int) or spec.min_selected < 1:
                raise ToolSchemaError(
                    f"{where}: 'min_selected' must be a positive whole number, "
                    f"got {spec.min_selected!r}."
                )
            if spec.choices and spec.min_selected > len(spec.choices):
                raise ToolSchemaError(
                    f"{where}: 'min_selected' is {spec.min_selected} but the "
                    f"argument offers only {len(spec.choices)} option(s), so no "
                    f"selection could ever satisfy it."
                )

        self._check_options_when(where, spec)
        self._check_condition(where, "visible_when", spec.visible_when)
        self._check_condition(where, "required_when", spec.required_when)

    @staticmethod
    def _check_bounds(where: str, spec: ArgSpec) -> None:
        """Reject bounds a slider or spin box could not honour."""
        declared = {"min": spec.min, "max": spec.max, "step": spec.step}
        given = {key: value for key, value in declared.items() if value is not None}
        if not given:
            if spec.ui == "slider" and spec.types[0] in (int, float):
                raise ToolSchemaError(
                    f"{where}: ui 'slider' needs 'min' and 'max' to say where it starts and ends."
                )
            return
        if spec.types[0] not in (int, float):
            raise ToolSchemaError(
                f"{where}: {sorted(given)} only apply to an int or a float, not a "
                f"{spec.types[0]!r}."
            )
        for key, value in given.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ToolSchemaError(f"{where}: '{key}' must be a number, got {value!r}.")
        if spec.step is not None and spec.step <= 0:
            raise ToolSchemaError(f"{where}: 'step' must be positive, got {spec.step!r}.")
        if spec.min is not None and spec.max is not None and spec.min >= spec.max:
            raise ToolSchemaError(
                f"{where}: 'min' ({spec.min!r}) must be below 'max' ({spec.max!r})."
            )
        if spec.ui == "slider" and (spec.min is None or spec.max is None):
            raise ToolSchemaError(f"{where}: ui 'slider' needs both 'min' and 'max'.")
        if spec.types[0] is int and any(
            isinstance(value, float) and not value.is_integer() for value in given.values()
        ):
            raise ToolSchemaError(f"{where}: an int argument's bounds must be whole numbers.")

    def _check_condition(self, where: str, key: str, conditions) -> None:
        """Reject a visible_when or required_when that can never hold.

        The two are written alike -- {choice argument: value(s)} -- and go
        wrong alike: a typo hides a field for good, or marks one required in a
        state the panel can never reach.
        """
        if conditions is None:
            return
        if not isinstance(conditions, dict) or not conditions:
            raise ToolSchemaError(f"{where}: '{key}' must be a non-empty dict.")
        for other_name, expected in conditions.items():
            other = self.arguments.get(other_name)
            if other is None:
                raise ToolSchemaError(
                    f"{where}: '{key}' refers to '{other_name}', which this tool "
                    f"does not declare."
                )
            if other.types[0] != CHOICE_TYPE:
                raise ToolSchemaError(
                    f"{where}: '{key}' can only test a 'choice' argument, and "
                    f"'{other_name}' is a {other.types[0]!r}. Only a choice argument has a "
                    f"fixed set of values to compare against."
                )
            wanted = expected if isinstance(expected, (tuple, list)) else (expected,)
            unknown = [value for value in wanted if value not in other.choices]
            if unknown:
                raise ToolSchemaError(
                    f"{where}: '{key}' expects '{other_name}' to be {unknown}, which "
                    f"is not among its choices ({sorted(other.choices)})."
                )

    def _check_options_when(self, where: str, spec: ArgSpec) -> None:
        """Reject an options_when that names something nobody declares.

        Every name here is checked because the failure is otherwise a combo box
        silently missing an option -- indistinguishable, to a clinician, from a
        mode the tool does not support.
        """
        if spec.options_when is None:
            return
        if not spec.is_choice:
            raise ToolSchemaError(
                f"{where}: 'options_when' narrows an argument's own options, and this "
                f"one is a {spec.types[0]!r} rather than a choice."
            )
        if not isinstance(spec.options_when, dict) or not spec.options_when:
            raise ToolSchemaError(f"{where}: 'options_when' must be a non-empty dict.")
        for other_name, by_value in spec.options_when.items():
            other = self.arguments.get(other_name)
            if other is None:
                raise ToolSchemaError(
                    f"{where}: 'options_when' refers to '{other_name}', which this tool "
                    f"does not declare."
                )
            if other.types[0] != CHOICE_TYPE:
                raise ToolSchemaError(
                    f"{where}: 'options_when' can only test a 'choice' argument, and "
                    f"'{other_name}' is a {other.types[0]!r}."
                )
            if not isinstance(by_value, dict) or not by_value:
                raise ToolSchemaError(
                    f"{where}: 'options_when[{other_name!r}]' must map each of its values "
                    f"to the options allowed then."
                )
            for value, allowed in by_value.items():
                if value not in other.choices:
                    raise ToolSchemaError(
                        f"{where}: 'options_when' expects '{other_name}' to be {value!r}, "
                        f"which is not among its choices ({sorted(other.choices)})."
                    )
                if not isinstance(allowed, (list, tuple)) or not allowed:
                    raise ToolSchemaError(
                        f"{where}: 'options_when[{other_name!r}][{value!r}]' must be a "
                        f"non-empty list of this argument's own options."
                    )
                unknown = [option for option in allowed if option not in spec.choices]
                if unknown:
                    raise ToolSchemaError(
                        f"{where}: 'options_when' allows {unknown}, which are not among "
                        f"this argument's choices ({sorted(spec.choices)})."
                    )

    @staticmethod
    def _check_choices(where: str, spec: ArgSpec) -> None:
        if not spec.is_choice:
            if spec.choices is not None:
                raise ToolSchemaError(
                    f"{where}: 'choices' only applies to {sorted(CHOICE_TYPES)} arguments."
                )
            if spec.initial is not None and spec.is_file:
                raise ToolSchemaError(
                    f"{where}: 'initial' only applies to scalar arguments, not file ones."
                )
            return

        # A choice argument's initial state is the True entry of `choices`; a
        # second declaration would put one default in two places.
        if spec.initial is not None:
            raise ToolSchemaError(
                f"{where}: 'initial' does not apply to {sorted(CHOICE_TYPES)} arguments -- "
                f"declare the initial state in 'choices' instead."
            )

        if not isinstance(spec.choices, dict) or not spec.choices:
            raise ToolSchemaError(
                f"{where}: a {spec.types[0]!r} argument must declare a non-empty "
                f"choices dict, e.g. choices={{'mandible': True, 'skull': False}}."
            )
        for name, enabled in spec.choices.items():
            if not isinstance(name, str) or not name:
                raise ToolSchemaError(f"{where}: choice names must be non-empty strings.")
            if not isinstance(enabled, bool):
                raise ToolSchemaError(
                    f"{where}: choice '{name}' must map to True or False, got {enabled!r}."
                )
        # A combo box has exactly one selected entry, which is also what run()
        # gets when the caller omits an optional argument.
        if spec.types[0] == CHOICE_TYPE and sum(spec.choices.values()) != 1:
            raise ToolSchemaError(
                f"{where}: a 'choice' argument declares exactly one option as True "
                f"(the default); use 'multichoice' for several."
            )

    def validate(self, args: dict) -> dict:
        """Check args against self.arguments; return cleaned/coerced args.

        Raises ToolArgumentError on missing required args, unknown args, or a
        type mismatch that can't be sensibly coerced.
        """
        unknown = set(args) - set(self.arguments)
        if unknown:
            raise ToolArgumentError(
                f"Unexpected argument(s) for tool '{self.name}': {', '.join(sorted(unknown))}"
            )

        cleaned: dict[str, Any] = {}
        for arg_name, spec in self.arguments.items():
            if arg_name not in args or args[arg_name] is None:
                if spec.required:
                    raise ToolArgumentError(
                        f"Missing required argument '{arg_name}' for tool '{self.name}'"
                    )
                # A choice argument already declared its default in `choices`,
                # so hand that over rather than making run()'s signature repeat
                # it, where the two would eventually drift.
                if spec.is_choice:
                    cleaned[arg_name] = spec.default
                continue
            cleaned[arg_name] = self._coerce(arg_name, args[arg_name], spec)

        return cleaned

    def _coerce(self, arg_name: str, value: Any, spec: ArgSpec) -> Any:
        if spec.is_file:
            # main.py already streamed the upload (or resolved the server-side
            # file) to disk and tagged the path with the type it matched. The
            # fallback only covers a tool invoked directly in a unit test.
            if isinstance(value, ResolvedPath):
                return value
            return ResolvedPath(value, spec.types[0])

        declared = spec.types[0]
        if declared == CHOICE_TYPE:
            return self._coerce_choice(arg_name, value, spec)
        if declared == MULTICHOICE_TYPE:
            return self._coerce_multichoice(arg_name, value, spec)
        if declared == LIST_TYPE:
            return self._coerce_list(arg_name, value)
        if declared == VEC2_TYPE:
            return self._coerce_vec2(arg_name, value, spec)
        if declared is str:
            # A ResolvedPath is a str, so a server-selectable scalar keeps its
            # .kind here instead of being flattened back to a plain string.
            if isinstance(value, str):
                return value
            raise ToolArgumentError(f"Argument '{arg_name}' must be a string")
        if declared is bool:
            return self._coerce_bool(arg_name, value)
        if declared in (int, float):
            try:
                return declared(value)
            except (TypeError, ValueError):
                raise ToolArgumentError(
                    f"Argument '{arg_name}' must be a {declared.__name__}"
                )
        return value

    @staticmethod
    def _coerce_vec2(arg_name: str, value: Any, spec: "ArgSpec") -> tuple:
        """Exactly two numbers, inside the ranges the schema declared.

        Shape and bounds are both checked because both can be wrong
        independently: one number is a bug in the caller, and a ratio of 1.4 on
        a 0-to-1 axis is a request that would place a patch corner off the arch
        and be answered with a success.
        """
        if isinstance(value, str):
            parts = [part.strip() for part in value.strip("[]() ").split(",") if part.strip()]
        elif isinstance(value, (list, tuple)):
            parts = list(value)
        else:
            raise ToolArgumentError(
                f"Argument '{arg_name}' must be two numbers, got {type(value).__name__}"
            )

        if len(parts) != 2:
            raise ToolArgumentError(
                f"Argument '{arg_name}' must be exactly two numbers, got {len(parts)}"
            )
        try:
            numbers = tuple(float(part) for part in parts)
        except (TypeError, ValueError):
            raise ToolArgumentError(f"Argument '{arg_name}' must be two numbers")

        for number, bounds, axis in zip(numbers, (spec.x_range, spec.y_range), ("x", "y")):
            if bounds is None:
                continue
            # Declared low-to-high or high-to-low: a mirrored axis is written by
            # inverting the range, which the client's pad already relies on.
            if not min(bounds) <= number <= max(bounds):
                raise ToolArgumentError(
                    f"Argument '{arg_name}': {axis} is {number}, outside the "
                    f"declared range [{bounds[0]}, {bounds[1]}]"
                )
        return numbers

    @staticmethod
    def _coerce_bool(arg_name: str, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false", "1", "0"):
            return value.lower() in ("true", "1")
        raise ToolArgumentError(f"Argument '{arg_name}' must be a boolean")

    @staticmethod
    def _coerce_list(arg_name: str, value: Any) -> list:
        """A list of strings, sent as a JSON array -- ["Mandible", "Maxilla"] --
        or as the comma-separated shorthand a form field can carry."""
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]
        if not isinstance(value, str):
            raise ToolArgumentError(f"Argument '{arg_name}' must be a list of strings")

        text = value.strip()
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ToolArgumentError(f"Argument '{arg_name}': invalid JSON ({exc})")
            if not isinstance(parsed, list):
                raise ToolArgumentError(f"Argument '{arg_name}': expected a JSON array of strings")
            return [str(item) for item in parsed]
        return [item.strip() for item in text.split(",") if item.strip()]

    @staticmethod
    def _coerce_choice(arg_name: str, value: Any, spec: ArgSpec) -> str:
        """One option name, sent as a plain form value."""
        if not isinstance(value, str):
            raise ToolArgumentError(f"Argument '{arg_name}' must be one option name")
        if value not in spec.choices:
            raise ToolArgumentError(
                f"Argument '{arg_name}': unknown option '{value}'. "
                f"Expected one of: {', '.join(spec.choices)}"
            )
        return value

    def _coerce_multichoice(self, arg_name: str, value: Any, spec: ArgSpec) -> Selection:
        """A subset of the declared options, sent either as a JSON object --
        {"mandible": true, "skull": false} -- or as the comma-separated
        shorthand of the enabled ones -- "mandible,maxilla".

        Whatever arrives is the COMPLETE selection: an option not mentioned is
        off, whatever `choices` declares. Omitting the argument entirely is
        what falls back to those defaults.
        """
        if isinstance(value, dict):
            provided = value
        elif isinstance(value, (list, tuple, set)):
            provided = {str(name): True for name in value}
        elif isinstance(value, str):
            text = value.strip()
            if text.startswith("{"):
                try:
                    provided = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise ToolArgumentError(f"Argument '{arg_name}': invalid JSON ({exc})")
                if not isinstance(provided, dict):
                    raise ToolArgumentError(
                        f"Argument '{arg_name}': expected a JSON object of option -> true/false"
                    )
            else:
                provided = {name.strip(): True for name in text.split(",") if name.strip()}
        else:
            raise ToolArgumentError(
                f"Argument '{arg_name}': expected an option -> true/false mapping"
            )

        unknown = [name for name in provided if name not in spec.choices]
        if unknown:
            raise ToolArgumentError(
                f"Argument '{arg_name}': unknown option(s) {', '.join(sorted(unknown))}. "
                f"Expected any of: {', '.join(spec.choices)}"
            )
        # Rebuilt from the declaration, so run() always sees every option in
        # declaration order and never has to guard a missing key.
        selection = Selection(
            (name, self._coerce_bool(arg_name, provided[name]) if name in provided else False)
            for name in spec.choices
        )
        if spec.min_selected is not None:
            chosen = sum(1 for on in selection.values() if on)
            if chosen < spec.min_selected:
                # Refused HERE rather than minutes into a run. The tool checks
                # this too, and keeps checking it -- a direct call reaches run()
                # without passing through here at all.
                raise ToolArgumentError(
                    f"Argument '{arg_name}': select at least "
                    f"{spec.min_selected} of {', '.join(spec.choices)}."
                    if spec.min_selected > 1 else
                    f"Argument '{arg_name}': select at least one of "
                    f"{', '.join(spec.choices)}."
                )
        return selection

    def invoke(self, args: dict):
        """Validate args, then run the tool. This is what the server calls.

        Validation happens HERE either way: whichever side of
        SADT_DISPATCH_MODE the run goes to, it gets arguments that already
        match the declared schema, and a bad request costs no process at all.
        """
        # BEFORE validate, and that is the whole of the fix.
        #
        # `validate` fills a choice argument's declared default when the caller
        # named none -- so by the time `dispatch.fill` asks "did anybody set
        # `device`?", the answer is always yes and `settings.DEVICE` never
        # reached a single tool that declares one. Measured on 2026-09-21:
        # DEVICE=cuda in the environment and in the container, and CNE ran on
        # the CPU for 67 s with a CUDA build installed that does the same note
        # in 3.35 s. A CPU-only deployment had the mirror image -- AMASSS and
        # Crown_Seg declare `cuda` and would have been asked for it.
        #
        # Here both facts exist at once: `args` is what the CALLER asked for,
        # and a tool's default is only a default. A caller who names a device
        # keeps it, which is what the schema promises.
        from config import settings as _settings
        if (
            DEVICE_ARGUMENT in self.arguments
            and DEVICE_ARGUMENT not in args
            and _settings.DEVICE
        ):
            args = {**args, DEVICE_ARGUMENT: _settings.DEVICE}

        cleaned = self.validate(args)
        # Imported here rather than at module level, and this is worth keeping:
        # base.py is the ONE server module every tool imports, and it depends on
        # nothing but the standard library. Importing config at the top would
        # make `import base` require API_TOKEN to be set, dispatch would drag
        # the rest of the server in behind it, and a tool's own unit tests would
        # need a configured server to run.
        from config import DISPATCH_SUBPROCESS, settings

        if settings.SADT_DISPATCH_MODE == DISPATCH_SUBPROCESS:
            from execution.dispatch import dispatch, tool_interpreter

            # ...but only when there is an out-of-process to dispatch TO. This
            # class is a tool the server IMPORTED: its code is right here and it
            # has no virtualenv of its own unless someone built one beside it,
            # which is exactly what the parity harness does. The flag used to be
            # read on its own, so a deployment running with
            # SADT_DISPATCH_MODE=subprocess answered 501 "not installed on this
            # server" for a tool sitting in its own process -- which is what the
            # shipped demos hit the moment they reached a real image.
            if os.path.isfile(tool_interpreter(self.name)):
                return dispatch(self, cleaned)
        return self.run(**cleaned)

    @abstractmethod
    def run(self, **kwargs):
        """Do the actual work. Can trust that kwargs already match the schema."""
        ...
