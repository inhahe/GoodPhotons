"""Loom — programmatic-first procedural animation / geometry toolkit.

See DESIGN.md for the architecture.  M1 (Foundation) exposes the modulation DAG,
N-D vector signals, periodic leaves, the three datasets and the three
interpolators.
"""

from .signals import (
    Signal, Clock, Cache, Const, TimeFn, Phase,
    Add, Sub, Mul, Div, Neg, Clamp, Rectify, Power, MapRange, Mix, RefSignal,
    Sin, Cos,
    as_signal, Number,
    SignalCycleError, detect_signal_cycle, walk,
    VecSignal, vec, lerp,
    Sine, Cosine, LoopNoise,
    Ramp, Ease,
    Retime, VecRetime, retime, retimed_clock, freeze, delay, warp,
)
from .data import PointPath, TrackedPath, Grid, Scatter
from .textvalue import expr, arr, TextValueError
from .color import (
    Color, rgb, hsv, hsl, hsv_to_rgb, rgb_to_hsv, hsl_to_rgb, rgb_to_hsl,
    parse_color, parse_color_list,
)
from .interp import (
    LoopCurve, TrackedCurve, Reparam, GridField, ScatterField,
    VecGridField, VecScatterField, RbfScatterField, VecRbfScatterField,
    FieldCurve, eval_curve,
)
from .mathnd import Mat, rotation, rotations, slice3, Affine, affine
from .scene import (
    Scene, Material, Texture, GridDecl, ScatterDecl, skin, ProcTexture, func_skin, Sphere, Beads, Raw,
    Light, Camera, CameraCurve, Element, Group,
    Pattern, SweptMesh, IsoMesh, ribbon, tube, blob, fan, Volume,
    Strand, strand, hair,
    NamedSpectrum, Upsample,
)
from .transform import Transform
from .deform import DeformedMesh, Handle, Falloff, Rbf, Elastic, Dynamics
from .ftsl_emit import Motion
from .mcubes import mesh_field
from .vdbio import (
    write_vdb, read_vdb, read_vdb_grids, bake_field, write_volume, VolumeGrid,
    VdbTransform, ReadGrid,
)
from .axes import (
    AxSignal, Ax, AConst, Lift, AFn, Sample, select, Reduce,
    CurveSample, RecordSample, sample,
    Binding, Target, combine, mod, pin, as_ax,
    Lower, LowerVec, lower,
    ADDITIVE, GAIN, BIPOLAR, AXIS_T, AXIS_S, AXIS_U, AXIS_V,
)
from .material import (
    FuncPattern, MixMaterial, PATTERNS,
    waves, checker, rings, blobs,
)
from .record import Record, RecordChannel, RecordStop
from .ladder import parse_ladder, emit_ladder, shape as ladder_shape
from .sweep import (
    rmf_frames, tangents, sweep_rings, skin_rings, circle_profile, line_profile,
    write_obj,
)
from .strands import closed_bspline_controls, strand_controls, sample_spine
from .iso import (
    Isosurface, Room, gyroid_surface, phase_drift, FIELDS,
    gyroid, schwarz_p, schwarz_d, neovius,
    SliceField, ND_FIELDS, nd_grad_bound,
    gyroid_n, schwarz_p_n, schwarz_d_n, neovius_n,
)
from .pov import (
    pov, PovFn, POV_FUNCS, POV_ND_GENERALIZABLE, POV_PARAMS, pov_params,
)
from .pov_nd import nd_field_expr, nd_field_eval, nd_grad_bound_xi
from .drive import (
    render_range, render_still, emit_frames, assemble_gif,
    assemble_gif_ffmpeg, assemble_gif_gifski, assemble_mp4, find_ftrace,
    find_gifski, stabilize_exposure,
)
from .preview import PreviewServer, preview_range
from .spatial import (
    SpatialExpr, Surface, Image, VolumeField, GridSample, ScatterSample, SigAt, sexpr,
    X, Y, Z, U, V, A, T,
    SPATIAL_PATTERNS,
    sin, cos, tan, sqrt, exp, log, floor, fract, sign, saturate, sabs,
    smin, smax, spow, atan2, step, clamp, mix, smoothstep,
)
from .canvas import (
    Canvas2D, Marker, Stroke, curve_points,
    render_canvas, render_canvas_still,
)
from .xvideo import Clip, spacetime_rotate, spacetime_shear
from .audio import SampleBuffer

__all__ = [
    "expr", "arr", "TextValueError",
    "Signal", "Clock", "Cache", "Const", "TimeFn", "Phase",
    "Add", "Sub", "Mul", "Div", "Neg", "Clamp", "Rectify", "Power",
    "MapRange", "Mix", "RefSignal", "Sin", "Cos",
    "as_signal", "Number",
    "SignalCycleError", "detect_signal_cycle", "walk",
    "VecSignal", "vec", "lerp",
    "Sine", "Cosine", "LoopNoise",
    "Ramp", "Ease",
    "Retime", "VecRetime", "retime", "retimed_clock", "freeze", "delay", "warp",
    "PointPath", "TrackedPath", "Grid", "Scatter",
    "Color", "rgb", "hsv", "hsl",
    "hsv_to_rgb", "rgb_to_hsv", "hsl_to_rgb", "rgb_to_hsl",
    "parse_color", "parse_color_list",
    "LoopCurve", "TrackedCurve", "Reparam", "GridField", "ScatterField",
    "VecGridField", "VecScatterField", "RbfScatterField", "VecRbfScatterField",
    "FieldCurve", "eval_curve",
    "Mat", "rotation", "rotations", "slice3", "Affine", "affine",
    "Scene", "Material", "Texture", "GridDecl", "ScatterDecl", "skin", "ProcTexture", "func_skin",
    "Sphere", "Beads", "Raw", "Light",
    "Camera", "CameraCurve", "Element", "Group", "Transform",
    "Pattern", "FuncPattern", "MixMaterial", "PATTERNS",
    "NamedSpectrum", "Upsample",
    "waves", "checker", "rings", "blobs",
    "Record", "RecordChannel", "RecordStop",
    "parse_ladder", "emit_ladder", "ladder_shape",
    "SweptMesh", "IsoMesh", "ribbon", "tube", "blob", "fan", "Volume",
    "DeformedMesh", "Handle", "Falloff", "Rbf", "Elastic", "Dynamics",
    "Strand", "strand", "hair",
    "mesh_field",
    "write_vdb", "read_vdb", "read_vdb_grids", "bake_field", "write_volume",
    "VolumeGrid", "VdbTransform", "ReadGrid",
    "AxSignal", "Ax", "AConst", "Lift", "AFn", "Sample", "select", "Reduce",
    "CurveSample", "RecordSample", "sample",
    "Binding", "Target", "combine", "mod", "pin", "as_ax",
    "Lower", "LowerVec", "lower",
    "ADDITIVE", "GAIN", "BIPOLAR", "AXIS_T", "AXIS_S", "AXIS_U", "AXIS_V",
    "CurveDrive", "ChannelBinding", "MODE_FLYBY", "MODE_ANIMATION",
    "Slot", "collect_slots", "SceneDriver", "LiveSession", "serve_live",
    "rmf_frames", "tangents", "sweep_rings", "skin_rings", "circle_profile",
    "line_profile", "write_obj",
    "closed_bspline_controls", "strand_controls", "sample_spine",
    "Isosurface", "Room", "gyroid_surface", "phase_drift", "FIELDS",
    "gyroid", "schwarz_p", "schwarz_d", "neovius",
    "SliceField", "ND_FIELDS", "nd_grad_bound",
    "gyroid_n", "schwarz_p_n", "schwarz_d_n", "neovius_n",
    "pov", "PovFn", "POV_FUNCS", "POV_ND_GENERALIZABLE", "POV_PARAMS", "pov_params",
    "nd_field_expr", "nd_field_eval", "nd_grad_bound_xi",
    "render_range", "render_still", "emit_frames", "assemble_gif", "Motion",
    "assemble_gif_ffmpeg", "assemble_gif_gifski", "assemble_mp4", "find_ftrace",
    "find_gifski", "stabilize_exposure",
    "PreviewServer", "preview_range",
    "load_build", "build_scene", "introspect", "ViewerModel",
    "SpatialExpr", "Surface", "Image", "VolumeField", "GridSample",
    "ScatterSample", "SigAt", "sexpr",
    "X", "Y", "Z", "U", "V", "A", "T",
    "SPATIAL_PATTERNS",
    "sin", "cos", "tan", "sqrt", "exp", "log", "floor", "fract", "sign",
    "saturate", "sabs", "smin", "smax", "spow", "atan2", "step", "clamp",
    "mix", "smoothstep",
    "Canvas2D", "Marker", "Stroke", "curve_points",
    "render_canvas", "render_canvas_still",
    "Clip", "spacetime_rotate", "spacetime_shear",
    "SampleBuffer",
]

# The animation driver's and the viewer's API, imported on first use rather than with the package.
# The native viewer's live channels run `python -m loom.anim` and `python -m loom.viewer`
# (src/loomlink.h), and `-m` imports the package first: a module the package had already imported
# is in sys.modules when runpy executes it, and runpy warns on stderr at every launch -- the stderr
# the native viewer shows the user.
_LAZY = {name: ".anim" for name in (
    "CurveDrive", "ChannelBinding", "MODE_FLYBY", "MODE_ANIMATION",
    "Slot", "collect_slots", "SceneDriver", "LiveSession", "serve_live")}
_LAZY.update({name: ".viewer" for name in ("load_build", "build_scene", "introspect", "ViewerModel")})


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    import importlib
    value = getattr(importlib.import_module(mod, __name__), name)
    globals()[name] = value
    return value
