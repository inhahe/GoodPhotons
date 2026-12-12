"""Regression check: the RT cores (-rtcores; GPU-RT-CORES) render what the CUDA walks render.

    D:/python314/python.exe -u tools/check_rtcores.py [--out png/check_rtcores] [--exe ftrace.exe] [--only CASES]

The OptiX render build (optix_render.h) runs the renderer's own device code with its walks traced on the RT
cores. The samples draw the same random numbers, so the two images differ only where a ray's hit came out
of the hardware's triangle test a rounding apart from the CUDA walk's -- a grazing ray, an edge -- and the
path went on differently: a few pixels, never the image's level.

  match     each scene below, mode R on the GPU with -rtcores on and with -rtcores off (same seed): the on
            run says it traced on the RT cores with the stack its case can reach (the split loops' for
            split alone, the hair code's for the hair cases alone: FTRACE_RTCORES_DEBUG=1 prints it), and
            the two HDR images agree -- the whole image's light
            within 0.2 %, and all but 0.5 % of the pixels within 1 % of the pixel -- at 64 spp. Times
            both (the render's own report), for the record.
              box    a quad cornell box, an area light, a glass torus mesh and instanced tori (an asset
                     under three placements, one glossy), with -heroc 4
              split  the box with -herosplit: a hero bundle splits at the glass (the split loops, which a
                     render without -herosplit sizes its stack without)
              split1 the same with -heroc 1: no bundle, so no split loop, and the smaller stack
              fog    the same box filled with a homogeneous scattering medium
              curv   scenes/pattern_curvature.ftsl: patterns of curvature on instanced tori
              meshes scenes/rtbench_meshes.ftsl at 320x180: 2.4 M triangles, glass, a textured glTF asset
              sphere the box with a glass sphere for the torus, and a turned diffuse one (custom primitives:
                     the CUDA walk's own sphere test in the intersection program)
              iso    the box with an isosurface (a noisy blob) for the torus (its record kept from the
                     intersection program, not traced again)
              glassiso a smooth glass blob before the back wall: rays that refract through it, each crossing
                     a root the march brackets alike on both routes, whatever the ray met first (an
                     intersection program run again for its primitive ended the march at its own root)
              gallery scenes/gallery.ftsl at 320x180: spheres, isosurfaces, glass, a mirror
              curve  the box with a diffuse curve for the torus
              endon  black fibres pointing at the camera before a lit wall, single 1 m segments and
                     8-segment strands: rays along a curve's axis (where OptiX's own curve test lost hits)
              hidden the box with a second light in view, `hide_camera on`: camera rays pass it (a
                     camera-hidden triangle's any-hit program), the rest meet it
              gel    the box with a gel and a half mirror before the tori (light-passing materials,
                     which only the forward modes' camera legs walk through)
              motion the box under a shutter, with a moving group -- a sphere, a quad, an instance, a
                     curve, an isosurface -- and a deforming mesh: the group's triangles and instance on OptiX's
                     motion transform, the mesh a motion geometry AS, the rest the movers' (their program, whose
                     frame the render's stack holds)
              motion2 the box under a shutter, a group turning unevenly (its keys on a finer even grid) holding a
                     quad, an instance, a mesh deforming within it and a camera-hidden light (MOTION2)
              motionsw the moving box with every set left to the movers' software test
                     (FTRACE_RTCORES_MOTION_SOFTWARE=1)
              motionfail MOTION2 with OptiX's motion failing half built (FTRACE_RTCORES_FAIL_MOTION=1): the build
                     warns and leaves everything that moves to the movers, the image the CUDA walk's
              motionflat a group whose last key flattens it (MOTIONFLAT): poses OptiX cannot invert, so the movers'
                     (a quad that stays as it was and an instance that flattens), the image the CUDA walk's
            Every case named for motion, in each family below too, must also say (FTRACE_RTCORES_DEBUG) that its
            build carried its motion so: its sets on transforms and none left to software, motion2's on a finer
            grid, motionsw's every one left to software (carried()).
              cammove the box under a shutter, its camera moving (a still scene: no movers' program)
              cavity the box with its glossy steel's roughness read from `cavity` (CAVITY): the probe a direct
                     callable each walk calls where it meets the steel, which the stack then holds; M_cavity,
                     S_cavity, B_cavity, D_cavity, J_cavity and U_cavity the same in the other families' modes
              cavitymix the steel a mix whose minor layer reads `cavity` (CAVITY_MIX): probed where the mix picks
                     that layer; M_cavitymix and D_cavitymix the same; B_cavitygel a pane before the box, a mix
                     of a gel whose transmission reads `cavity` and white, which a camera leg crosses (CAVITY_GEL)
              W_box   mode W with its gathers (-gi), the hero bundle; W_box1 at one wavelength; W_fog a gather ray's
                     walk through a medium; W_grin its rays bent by the GRIN ball; W_cavity the gather rays' walks
                     probing cavity: each gather and each gather ray's walk a direct callable the stack holds for
                     mode W with -gi alone; W_nogi mode W without -gi, its stack without them
              grin    a gradient-index ball over the box (GRIN): the rays through it bend, a step at a time (the march a
                     direct callable each family calls, which the stack then holds); grinfog the ball a scattering
                     haze too (GRIN_FOG), its collisions sampled along the curve; M_grin, S_grin, B_grin and
                     B_grinfog the same in the photon passes and gathers (modes D, J and U refuse GRIN)
  hair    hair does not keep to one path: a fibre's hit a last bit apart picks another lobe, and a path
            through a coat bounces off dozens. So the walks agree in law, not sample by sample: each case
            renders over 8 seeds a walk, and the mean images agree -- the whole image's light within 4
            standard errors (from the seeds' spread), and each 40x40 block's within 5.
              solid  a fur ball, its fibres opaque
              half   the same at `opacity 0.5`: a shadow ray's transmittance through the fibres
                     multiplied up by the any-hit program
              pat    the same, its opacity a pattern
              null   at `opacity 0` the coat must vanish: on the RT cores, against the ball with no fur
              far    solid's box 100 m from the origin on each axis (the fibres' vertices in float an
                     eightieth of a fibre's radius apart): the RT cores' boxes and traversal against the
                     CUDA walk's there -- both test a fibre alike, so the test's own precision far out is
                     -checkcurve's (section 6)
  photon    the photon passes of modes M and S on the RT cores (the forward trace's programs), mode M's
            gathers and mode S's visible points and gathers (the gather's programs): each case below with
            -rtcores on and off (same seed). The on run says its photons and the rest traced on the RT cores
            (and that each route launched there more than none: FTRACE_RTCORES_DEBUG's count),
            the photons with the stack their case can reach (the movers' program for a moving scene's
            passes), and the images agree -- the whole image's light within 0.01 %, all
            but 1 % of the pixels within 1 % of the pixel and all but 0.05 % within 5 % (a photon whose path a
            rounding turned lands elsewhere, and moves the estimate of the pixels that gather it; measured
            2026-12-08, at most 0.001 %, 0.31 % and 0.003 %). Times both runs whole, after a
            warm-up run of each variant of the photon programs (the driver's compile is not in the times).
              M_box     the box in mode M, 2 M photons (the hero bundle's walk)
              M_box1    the same at -heroc 1 (the single-wavelength walk)
              M_fog     the fog box in mode M with -beams (a medium: one wavelength a photon, and its beams),
                        every beam kept (-beamcount 0: the ceiling's trim draws by the deposits' order, which
                        the atomics make the run's own -- a route against itself differs as much)
              M_meshes  scenes/rtbench_meshes.ftsl in mode M at 320x180, 4 M photons: the timing
              M_sphere  the sphere box in mode M (custom primitives)
              M_iso     the isosurface box in mode M (the custom hit slot)
              M_gel     the gather's footprint (its probes' crossing queries on the RT cores) passes the faces
                        light passes: a gel and a half mirror under a ledge on the back wall, the radius 5 cm
                        (GEL_FOOT says where they turn a probe's parity)
              M_curve   the footprint sees no curve: a curve lying along the back wall (CURVE_FOOT)
              M_motion  the moving box in mode M under its shutter: each epoch's pass at a time (the
                        programs for motion); M_motion2 MOTION2's, M_motionsw on the movers' path
              S_box     the box in mode S, 8 passes (its visible points and gathers in the gather's programs)
              S_sphere  the sphere box in mode S
              S_meshes  rtbench_meshes in mode S at 320x180: the timing
              S_gel     GEL_FOOT in mode S, its starting radius 5 cm: mode S's footprint
              S_motion  the moving box in mode S: each pass at a time (the programs for motion)
              S_cammove the box under a camera that moves over it: each pixel's ray posed at its own time
              A_box, B_box  the box in modes A and B: photon passes that splat to the camera (the camera
                        splats' programs, which the stack then holds), 2 M photons. Their images are held block
                        by block, not pixel by pixel: a photon whose path a rounding turned moves each of its
                        splats, a pixel's few among them -- the light within 0.01 %, all but 2 % of the 8x8
                        blocks within 1 %, none past 3 % (measured 2026-12-09: at most 0.005 %, 1.16 % (mode C)
                        and 1.82 %; two seeds of one route differ in 70 % of the blocks, up to 30 %)
              C_lens    the box through a thin lens in mode C, 8 M photons (what crosses the aperture)
              B_box1    mode B at -heroc 1 (the single-wavelength walk)
              B_meshes  rtbench_meshes in mode B at 320x180, 4 M photons: the timing
              B_curve   the curve box in mode B (a curve's splat)
              B_motion  the moving box in mode B under its shutter: each photon at its own time; B_motion2
                        MOTION2's, B_motionsw on the movers' path
              B_cammove the box in mode B under a camera that moves (its posed copies a launch index's); A_cammove
                        in mode A (its lens posed too); C_cammove through a wide thin lens in mode C;
                        B_motioncam a moving camera over the moving box (the programs for motion)
              B_beams2  the fog box seen by two cameras in mode B with -beams: a shared flight whose cameras
                        gather photon beams, each camera's image held so
              B_gel, A_gel  modes B and A behind a gel (B: GEL_ONLY; A: the gel box, its half mirror too):
                        camera legs through what light passes straight on (an any-hit query that passes it
                        and notes it, kOtPassStraight)
              B_gelshapes  a gel isosurface, sphere and instance (the custom primitives' and the instances')
              B_motiongel  a gel before the moving box, and its moving instance in gel (on OptiX's motion: a
                        camera leg's any-hit query through the instance's triangles); B_motiongelsw the same on the
                        movers' path (their program: a moving instance's crossings each its own)
              B_motiondecl the moving box declaring a gel it places nowhere (no query to pass it)
              B_sphere, B_mirrors, B_half  mode B's specular splat through glass spheres (SPHERE), off a mirror
                        sphere and a mirror plane (MIRRORS), off a half mirror beside a gel (GEL): each connection
                        queued for kSphConnect on both routes
              B_specmotion  through a moving glass sphere and off a moving mirror (MOTION_SPEC; the programs for
                        motion, kSphConnect posing the plane again)
              B_sphcam  through a glass sphere under a camera that moves (kSphConnect posing each request's
                        camera at its photon's time), held in law over 8 seeds (IN_LAW)
              B_sphover the glass spheres with a queue too small for a wave (FTRACE_SPHQCAP=32768): the RT cores'
                        waves traced again for the connections it turned away (FTRACE_WAVE_DEBUG: replayed in
                        rounds), the CUDA kernel connecting them inline
  bdpt      modes D and J on the RT cores (the BDPT programs: kBdptT's sample, each instantiation a program): each case
            with -rtcores on and off (same seed). The on run says its samples traced on the RT cores and launched
            there, with the stack its case can reach (the movers' program, the deep stacks), and the images agree
            (bdpt_agree: a turned sample moves its pixel, as mode R's, and its light subpath's splats, as mode B's
            photons -- the light within 0.01 % but for the fireflies, which their blocks hold, at most 0.1 % of
            the pixels off by >5 %, the 8x8 blocks as mode B's). The BDPT programs are compiled by a warm-up run
            of each variant first. Mode J's cases (8 spp, two epochs fixed by -beamepochs, so the camera pass's
            work, which a rounding moves, does not place the light side's maps) the same, their stack with the
            merges where their calls carry maps. Their surface map is drawn on the RT cores too (__raygen__jsLight),
            so the routes would merge each against its own: the samples are compared with the light pass kept on
            its CUDA kernel (FTRACE_RTCORES_JLIGHT=0), over one map; and a run with it on the RT cores must launch
            it there, draw a first map of the CUDA kernel's photons and power at the same seed (within 0.1 %: only
            a subpath a rounding turns differs), and agree in light and pixels (bdpt_agree without the blocks, which
            a firefly from a turned photon moves):
              D_box, D_box1  the box with -heroc 4 (the hero bundle's sample) and 1 (the single wavelength's)
              D_fog     the fog box (a medium: one wavelength)
              D_deep, D_deep1  -max-bounce 12: the deep stacks (BDPT_DEEPDEPTH), the hero's and the single one's
              D_sphere, D_iso, D_glassiso, D_curve, D_hidden, D_gel  the custom primitives, a camera-hidden light,
                        a gel and a half mirror
              D_motion  the moving box under its shutter: each sample at its own time (the programs for motion);
                        D_motion2 MOTION2's (at 64 spp: at 32 a glossy sample the RT cores' walk turns at seed 7 holds
                        3.5 % of its block), D_motionsw on the movers' path
              D_cammove a camera that moves over the still box (each sample's camera posed at its time)
              D_lens    the box through a wide thin lens
              D_sun     sunlight through glass on an open floor: the aimed sun (its targets the launch's)
              D_meshes  rtbench_meshes at 320x180: the timing
              J_box     the box: the surface merges, queued for kWfSurfGather
              J_fog     the fog box with 20 000 beams (-jbeams): the beam queue's kernels between the launches
              J_inline, J_foginline  the surface merges and the beam merges made inline (FTRACE_NOSURFWF,
                        FTRACE_NOWAVEFRONT)
              J_strat   the beam queue's stratified waves (FTRACE_WFSTRAT)
              J_deep    -max-bounce 12: the deep merges (bdSampleJDeep), under -rtcores on beyond what a 24 GB card
                        holds (known-issues RT-STACK-BASE; -rtcores auto takes the CUDA kernel)
              J_nojsurf -nojsurf without media: no maps, so mode D's programs
              J_motion  the moving box (the programs for motion, which inline the merges' weighing); J_motion2
                        MOTION2's (the footprint's crossing queries through a moving instance's triangles and a
                        deforming mesh on OptiX's motion), J_motionsw on the movers' path
              J_meshes  rtbench_meshes at 320x180
  vcm       mode U on the RT cores (the VCM programs: its light pass a raygen's work, its camera paths a callable's),
            each case held in law over SEEDS seeds (light_over_seeds, agree_in_law), the RT cores' runs launching
            there with the stack their scene needs: each route draws its light subpaths on its own, which its camera
            paths connect and merge to, so a subpath a rounding turns moves what it lights:
              U_box, U_box1  the box at 16 spp with the hero bundle and at one wavelength (-heroc 1)
              U_motion  the moving box (the programs for motion); U_motion2 MOTION2's
              U_meshes  rtbench_meshes at 320x180
  reserve   every -rtcores on run under FTRACE_RTCORES_DEBUG: no launch took more of the card's memory than ftrace
            weighs it at (Prepared::reserveBytes: its stack and its module's largest frame beside it), which the
            VRAM preflight would otherwise underestimate
  refuse   a scene whose hair material's opacity reads `cavity` (read in the intersection program, which cannot
           trace the probe: optixrender::supports): -rtcores on fails and names
            it; -rtcores auto renders it with the CUDA walk and says so. In mode R, in mode M (its photon
            passes, refused before the render allocates anything), in mode D and in mode J; and a glowing sphere whose
            emission reads `cavity` (read at its sample point, where no walk is), in mode R. Modes D and B whose
            stack does not fit beside the render where their CUDA kernels' local memory does (FTRACE_VRAMFREE
            between the two): -rtcores auto takes the CUDA kernels, saying why, on the GPU. And mode B on the
            wavefront backend
            (-wavefront at one wavelength), which stays CUDA's: the same, and the reason named. And mode B whose
            connections overflow its queue at every wave (FTRACE_SPHQCAP): -rtcores auto takes the CUDA kernel
            once a wave has measured them, the image the CUDA kernel's.
  fail      a photon launch that fails (FTRACE_RTCORES_FAIL_PHOTON_LAUNCH=<n>, the process's n-th): in mode M,
            the first under -rtcores auto sends the render's passes to the CUDA kernel, which finishes it,
            saying so; the second, after one traced on the RT cores, fails the render (its passes would end on
            two routes); the first under -rtcores on fails it. In mode S, a later pass's failing on its first
            launch sends the session's passes to the CUDA kernel (its passes are independent). Mode M's gathers
            (FTRACE_RTCORES_FAIL_GATHER_LAUNCH=<n>): the first, or the second after one traced on the RT
            cores, failing under -rtcores auto sends the rest to kGather, which finishes the image as a clean
            render on the RT cores has it (the photon cases' tolerances); under -rtcores on the first fails it.
            And mode S's (the same knob counts the family's launches): a pass's visible points (its first) or
            its gather (its second) failing under auto sends the session's later launches to the CUDA kernels,
            the image the clean session's; under -rtcores on the first fails it.
            A camera pass (mode B) failing under auto takes the CUDA kernel, the image the clean render's; a
            later batch's (a -time render's second launch) too, the render finishing rather than refusing to mix
            routes as a deposit does. A replay's (a wave whose connections' queue overflowed, traced again for
            them: FTRACE_SPHQCAP) is finished by the CUDA kernel, the image a clean render's. Mode D's
            (FTRACE_RTCORES_FAIL_BDPT_LAUNCH=<n>): its first or second launch failing under auto sends the
            render's launches from there to kBdptT, the image the clean render's; under -rtcores on the first fails
            it. Mode J's the same, its queues' kernels between the launches, its first launch its first surface
            map's light pass and its third one after samples traced on the RT cores (the film holding both routes'),
            the image the clean render's in light and pixels (its maps drawn from there on the
            CUDA kernel, the clean render's on the RT cores; that its failure under -rtcores on frees its queues is
            tools/check_rt_fail_frees.py's to show). Mode U's (FTRACE_RTCORES_FAIL_VCM_LAUNCH), at one sample: its
            light subpaths' launch failing under auto sends the session to the CUDA kernels, the image theirs
            (-rtcores off); its camera paths' (its second) leaves the light subpaths the RT cores', the image the
            clean render's; under -rtcores on the first fails it.

--only runs the cases named (comma-separated: `box`, `M_gel`, `solid`, `refuse`, `fail` ...) and nothing else:
to try a change, or to see that a broken build fails the cases meant to catch it.

Exits 1 on any failure; skips (and passes) without a CUDA device or a build without OptiX.
"""
import argparse
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pfm import read_pfm  # noqa: E402

BOX = """scene {{ units meters  spectral 360 830 1 }}
material "white" {{ type diffuse reflect whitewall 0.75 }}
material "red"   {{ type diffuse reflect redwall }}
material "green" {{ type diffuse reflect greenwall }}
material "glass" {{ type dielectric ior glass:SF10 }}
material "steel" {{ type glossy reflect rgb 0.86 0.86 0.88 roughness 0.3 }}
quad {{ origin 0 0 0   u 1 0 0   v 0 0 1   material white }}
quad {{ origin 0 1 0   u 0 0 1   v 1 0 0   material white }}
quad {{ origin 0 0 0   u 0 1 0   v 1 0 0   material white }}
quad {{ origin 0 0 0   u 0 0 1   v 0 1 0   material red   }}
quad {{ origin 1 0 0   u 0 1 0   v 0 0 1   material green }}
mesh "glass_torus" {{ file "{torus}"  translate 0.5 0.3 0.45  rotate -60 0 0  scale 0.55  material glass }}
mesh_asset "torus" {{ file "{torus}"  material white }}
mesh_instance {{ of "torus"  translate 0.2 0.12 0.75  rotate -80 0 0  scale 0.3 }}
mesh_instance {{ of "torus"  translate 0.8 0.12 0.75  rotate -80 0 0  scale 0.3  material steel }}
mesh_instance {{ of "torus"  translate 0.5 0.7 0.3   rotate 0 0 30   scale 0.25 }}
{medium}
light area {{
    origin 0.35 0.999 0.35   u 0.3 0 0   v 0 0 0.3   normal 0 -1 0
    spd preset:bb6500
}}
camera "cam" {{
    eye 0.5 0.5 2.7   look_at 0.5 0.5 0.5   up 0 1 0   fov_y 40
    mode R
    film {{ res 192 192 }}
}}
"""
SPHERE = BOX.replace('mesh "glass_torus"', 'sphere {{ center 0.5 0.3 0.45  radius 0.2  material glass }}\n'
                     'sphere {{ center 0.2 0.5 0.3  radius 0.12  rotate 30 40 0  material white }}\n# mesh "glass_torus"')
ISO = BOX.replace('mesh "glass_torus"', 'isosurface {{ material steel  translate 0.5 0.3 0.45  scale 0.2\n'
                  '    function {{ expr "r - 0.8 - 0.15*noise(3*x, 3*y, 3*z)" }}\n'
                  '    contained_by {{ min -1.2 -1.2 -1.2  max 1.2 1.2 1.2 }}  max_gradient 3 }}\n# mesh "glass_torus"')
# A smooth blob in glass: its rays bend at each crossing, so a crossing found a last bit apart sends a path
# elsewhere. (ISO's noisy field is not used: the two routes' compiles evaluate it a last bit apart, known-issues.md
# RT-COMPILE-ROUNDING.)
GLASS_ISO = BOX.replace("{medium}",
                        'isosurface {{ material glass  translate 0.25 0.25 0.75  scale 0.12\n'
                        '    function {{ expr "r - 0.8" }}\n'
                        '    contained_by {{ min -1.2 -1.2 -1.2  max 1.2 1.2 1.2 }}  max_gradient 3 }}\n'
                        '{medium}')
CURVE = BOX.replace('mesh "glass_torus"', 'curve {{ material white  radius 0.02  segments 16  point 0.3 0.1 0.4'
                    '  point 0.5 0.4 0.5  point 0.7 0.2 0.6  point 0.6 0.6 0.4 }}\n# mesh "glass_torus"')


def endon_scene():
    """Black fibres pointing at the camera before a lit wall: a 9x9 grid, rays from along a fibre's axis at the
    centre to ~0.2 rad off at the edge, the columns alternately a single 1 m segment and an 8-segment strand -- where
    OptiX's own curve test lost hits (design.md, *OptiX's own curves were tried and declined*)."""
    fibres = []
    for i in range(9):
        segs = 1 if i % 2 == 0 else 8
        for j in range(9):
            x, y = -0.24 + 0.06 * i, -0.24 + 0.06 * j
            pts = "  ".join("point %r %r %r" % (x, y, -1.5 + k / segs) for k in range(segs + 1))
            fibres.append("curve { material black  radius 0.004  segments %d  %s }" % (segs, pts))
    return """scene { units meters  spectral 360 830 1 }
material "white" { type diffuse  reflect 0.8 }
material "black" { type diffuse  reflect 0 }
quad { origin -2 -2 -2   u 4 0 0   v 0 4 0   material white }
light area { origin -1 -1 0.8   u 2 0 0   v 0 2 0   normal 0 0 -1   power 400   spd preset:d65 }
%s
camera "cam" {
    eye 0 0 0.5   look_at 0 0 -1   up 0 1 0   fov_y 30
    mode R
    film { res 320 320 }
}
""" % "\n".join(fibres)
HIDDEN = BOX.replace("{medium}", """light area {{
    origin 0.12 0.3 0.25   u 0.18 0 0   v 0 0.18 0   normal 0 0 1
    spd preset:bb6500
    hide_camera on
}}
{medium}""")
GEL = BOX.replace('material "steel"', 'material "gel" {{ type filter  transmit gaussian center=545 sigma=35 }}\n'
                  'material "half" {{ type halfmirror  reflect 0.6 }}\n'
                  'quad {{ origin 0.08 0.05 0.95  u 0.35 0 0  v 0 0.45 0  material gel }}\n'
                  'quad {{ origin 0.57 0.05 0.95  u 0.35 0 0  v 0 0.45 0  material half }}\n'
                  'material "steel"')
# The footprint's crossing queries, on the back wall (seen head-on; the photon cases pin the gather radius at
# 5 cm, -pmradius 0.05). A probe's count of the faces above it and of those its low leg crosses decides it by
# parity, so a face the queries should not see changes the coverage only where it turns one: under GEL_FOOT's
# ledge (an open face from the wall) a gel and a half mirror stand 2 cm off the wall, and a probe from above the
# ledge that lands under it passes one coming down -- counted, it would make the ledge its low leg crosses a
# wall it stands behind. CURVE_FOOT's curve lies along the wall, sunk a fifth of its radius into it, behind a
# shelf 3 cm off the wall: a probe from beside the shelf that lands behind it passes the shelf coming down (and
# the curve, a diffuse strand, which holds no photon), and its low leg ends inside the curve's tube -- seen, the
# tube's one face there would put the probe behind a wall too.
GEL_FOOT = BOX.replace('material "steel"', 'material "gel" {{ type filter  transmit gaussian center=545 sigma=35 }}\n'
                       'material "half" {{ type halfmirror  reflect 0.6 }}\n'
                       'quad {{ origin 0.1 0.5 0  u 0.8 0 0  v 0 0 0.1  material white }}\n'
                       'quad {{ origin 0.1 0.3 0.02  u 0.4 0 0  v 0 0.2 0  material gel }}\n'
                       'quad {{ origin 0.5 0.3 0.02  u 0.4 0 0  v 0 0.2 0  material half }}\n'
                       'material "steel"', 1)
CURVE_FOOT = BOX.replace('material "steel"', 'curve {{ material white  radius 0.01  segments 8  point 0.1 0.5 0.008'
                         '  point 0.5 0.5 0.008  point 0.9 0.5 0.008 }}\n'
                         'quad {{ origin 0.1 0.47 0.03  u 0.8 0 0  v 0 0.06 0  material white }}\n'
                         'material "steel"', 1)
MOVERS = """group {{
    motion {{ key {{ translate -0.12 0 0 }}  key {{ translate 0.12 0.06 0 }} }}
    sphere {{ center 0.3 0.75 0.5  radius 0.08  material white }}
    quad {{ origin 0.62 0.62 0.4  u 0.14 0 0  v 0 0.14 0  material red }}
    mesh_instance {{ of "torus"  translate 0.5 0.47 0.62  rotate 30 0 0  scale 0.14 }}
    curve {{ material white  radius 0.015  segments 8  point 0.2 0.3 0.75  point 0.35 0.42 0.8  point 0.5 0.3 0.75 }}
    isosurface {{ material steel  translate 0.78 0.35 0.7  scale 0.07
        function {{ expr "r - 0.8 - 0.15*noise(3*x, 3*y, 3*z)" }}
        contained_by {{ min -1.2 -1.2 -1.2  max 1.2 1.2 1.2 }}  max_gradient 3 }}
}}
mesh "bend" {{ file "{torus}"  translate 0.25 0.12 0.3  scale 0.12  material steel
    deform falloff {{ handle {{ at 1 0 0  radius 0.9  motion {{ key {{ to 1 0 0 }}  key {{ to 1 0.3 0 }}  key {{ to 1 0.6 0 }} }} }} }}
}}
{medium}"""
MOTION = (BOX.replace("scene {{ units meters  spectral 360 830 1 }}",
                      "scene {{ units meters  spectral 360 830 1  motion_interval -0.5 0.5 }}")
          .replace("    mode R\n", "    mode R\n    shutter_open -0.5  shutter_close 0.5\n")
          .replace("{medium}", MOVERS))
# The box under a shutter with what OptiX's motion carries in its other shapes: a group that turns unevenly (keys
# 8 and 70 degrees apart, which the loader cuts unevenly: its transform's even keys must land on them), holding a
# quad, an instance, a mesh that deforms within it (motion geometry under the transform, the set's own instance
# AS) and a light the camera does not see (the filtered record, moving).
MOVERS2 = """group {{ translate 0.5 0.35 0.55
  group {{
    motion {{ key {{ rotate 0 0 0 }}  key {{ rotate 0 8 0 }}  key {{ rotate 0 70 0 }} }}
    quad {{ origin -0.25 0.15 -0.1  u 0.16 0 0  v 0 0.12 0  material red }}
    mesh_instance {{ of "torus"  translate 0.2 0.12 0.05  rotate 30 0 0  scale 0.12 }}
    mesh "bend2" {{ file "{torus}"  translate -0.1 -0.15 0.1  scale 0.1  material steel
        deform falloff {{ handle {{ at 1 0 0  radius 0.9  motion {{ key {{ to 1 0 0 }}  key {{ to 1 0.2 0 }}  key {{ to 1 0.6 0 }} }} }} }}
    }}
    light area {{ origin -0.3 -0.05 -0.2  u 0.12 0 0  v 0 0.12 0  normal 0 0 1  spd preset:bb6500  hide_camera on }}
  }}
}}
{medium}"""
MOTION2 = (BOX.replace("scene {{ units meters  spectral 360 830 1 }}",
                       "scene {{ units meters  spectral 360 830 1  motion_interval -0.5 0.5 }}")
           .replace("    mode R\n", "    mode R\n    shutter_open -0.5  shutter_close 0.5\n")
           .replace("{medium}", MOVERS2))
# The box under a shutter with a group whose last key flattens it (scale 0 along y): a quad lying in the flattened
# plane, which stays as it was, and an instance, which flattens onto it. OptiX cannot invert the poses near that
# key, so the group is the movers' (optix_trace.cpp keepsInverse).
MOTIONFLAT = (BOX.replace("scene {{ units meters  spectral 360 830 1 }}",
                          "scene {{ units meters  spectral 360 830 1  motion_interval -0.5 0.5 }}")
              .replace("    mode R\n", "    mode R\n    shutter_open -0.5  shutter_close 0.5\n")
              .replace("{medium}", """group {{ translate 0.5 0.55 0.55
  group {{
    motion {{ key {{ scale 1 1 1 }}  key {{ scale 1 1 1 }}  key {{ scale 1 0 1 }} }}
    quad {{ origin -0.15 0 -0.15  u 0.3 0 0  v 0 0 0.3  material red }}
    mesh_instance {{ of "torus"  translate 0.22 0.05 0.1  rotate 30 0 0  scale 0.12 }}
  }}
}}
{medium}"""))
# A moving camera over the moving box (both under the shutter: the programs for motion, and each photon's camera
# posed at its time).
MOTIONCAM = MOTION.replace("    shutter_open -0.5  shutter_close 0.5\n",
                           "    shutter_open -0.5  shutter_close 0.5\n"
                           "    motion {{ key {{ eye 0.42 0.5 2.7 }}  key {{ eye 0.58 0.55 2.7 }} }}\n")
# The box behind a gel alone (GEL's half mirror is a mirror mode B's specular splat would connect through).
GEL_ONLY = BOX.replace('material "steel"',
                       'material "gel" {{ type filter  transmit gaussian center=545 sigma=35 }}\n'
                       'quad {{ origin 0.08 0.05 0.95  u 0.84 0 0  v 0 0.45 0  material gel }}\n'
                       'material "steel"', 1)
# A gel before the moving box (MOTION's), and its moving instance in gel: camera legs past a gel at a photon's
# time, a moving instance's crossings each its own (the movers' program).
MOTION_GEL = (MOTION.replace('material "steel"',
                             'material "gel" {{ type filter  transmit gaussian center=545 sigma=35 }}\n'
                             'quad {{ origin 0.08 0.05 0.95  u 0.35 0 0  v 0 0.45 0  material gel }}\n'
                             'material "steel"', 1)
              .replace('rotate 30 0 0  scale 0.14 }}', 'rotate 30 0 0  scale 0.14  material gel }}', 1))
# The moving box declaring a gel it puts on no surface: its legs need ask nothing of the gel.
MOTION_DECL = MOTION.replace('material "steel"',
                             'material "gel" {{ type filter  transmit gaussian center=545 sigma=35 }}\n'
                             'material "steel"', 1)
# Gel shapes: an isosurface, a sphere and an instance in gel (the custom primitives' and the instances' paths).
GEL_SHAPES = BOX.replace("{medium}",
                         'material "gel" {{ type filter  transmit gaussian center=545 sigma=35 }}\n'
                         'isosurface {{ material gel  translate 0.25 0.25 0.75  scale 0.12\n'
                         '    function {{ expr "r - 0.8" }}\n'
                         '    contained_by {{ min -1.2 -1.2 -1.2  max 1.2 1.2 1.2 }}  max_gradient 3 }}\n'
                         'sphere {{ center 0.75 0.6 0.75  radius 0.1  material gel }}\n'
                         'mesh_instance {{ of "torus"  translate 0.5 0.15 0.8  rotate -80 0 0  scale 0.2  material gel }}\n'
                         '{medium}')
# A second camera, for a shared flight (appended to a formatted scene).
CAM2 = """camera "cam2" {
    eye 0.3 0.6 2.5   look_at 0.5 0.4 0.5   up 0 1 0   fov_y 45
    mode R
    film { res 192 192 }
}
"""
# The box through a wide thin lens: mode C counts what passes its aperture (the default's, 2 cm, lets few
# through), as mode A shapes its depth of field; mode R takes no thin lens but a physical one.
LENS = BOX.replace("    mode R\n", "    mode R\n    aperture 0.3  focus 2.2\n")
# A camera that moves over a still scene, under its shutter: mode S poses each pixel's ray at a time of its own.
CAMMOVE = (BOX.replace("scene {{ units meters  spectral 360 830 1 }}",
                       "scene {{ units meters  spectral 360 830 1  motion_interval -0.5 0.5 }}")
           .replace("    mode R\n", "    mode R\n    shutter_open -0.5  shutter_close 0.5\n"
                    "    motion {{ key {{ eye 0.42 0.5 2.7 }}  key {{ eye 0.58 0.55 2.7 }} }}\n"))
# The moving camera through a wide thin lens (mode C's catch through a posed lens).
LENSCAM = CAMMOVE.replace("    mode R\n", "    mode R\n    aperture 0.3  focus 2.2\n")
# Mode B's specular splat connects through a mirror sphere and a mirror on the left wall, 1 mm off it (SPHERE's glass
# spheres and GEL's half mirror the rest): every connection queued for kSphConnect, on both routes.
MIRRORS = BOX.replace('mesh "glass_torus"', 'material "chrome" {{ type mirror reflect 0.9 }}\n'
                      'sphere {{ center 0.5 0.3 0.45  radius 0.18  material chrome }}\n'
                      'quad {{ origin 0.001 0.1 0.2  u 0 0.6 0  v 0 0 0.6  material chrome }}\n# mesh "glass_torus"')
# The moving box (MOTION's) with its sphere in glass and its quad a mirror: connections through what moves, at each
# photon's time (the sphere posed, the plane posed again by kSphConnect).
MOTION_SPEC = (MOTION.replace('material "steel"', 'material "chrome" {{ type mirror reflect 0.9 }}\nmaterial "steel"', 1)
               .replace('radius 0.08  material white', 'radius 0.08  material glass', 1)
               .replace('v 0 0.14 0  material red', 'v 0 0.14 0  material chrome', 1))
# A camera that moves (CAMMOVE's) through SPHERE's glass sphere: each request holds its camera as posed.
SPHERE_CAM = CAMMOVE.replace('mesh "glass_torus"', 'sphere {{ center 0.5 0.3 0.45  radius 0.2  material glass }}\n'
                             '# mesh "glass_torus"')
FUR = """scene {{ units meters  spectral 360 830 1 }}
material "white" {{ type diffuse  reflect whitewall 0.75 }}
material "grey"  {{ type diffuse  reflect 0.30 }}
material "skin"  {{ type diffuse  reflect rgb 0.35 0.26 0.22 }}
pattern "op" {{ expr "0.2 + 0.6*clamp(y*4 - 0.6, 0, 1)" }}
material "blonde" {{ type hair  reflect rgb 0.72 0.55 0.28  beta_m 0.30  beta_n 0.30  opacity {opacity} }}
{open}
quad {{ origin 0 0 0   u 1 0 0   v 0 0 1   material white }}
quad {{ origin 0 1 0   u 0 0 1   v 1 0 0   material white }}
quad {{ origin 0 0 0   u 0 1 0   v 1 0 0   material grey  }}
quad {{ origin 0 0 0   u 0 0 1   v 0 1 0   material white }}
quad {{ origin 1 0 0   u 0 1 0   v 0 0 1   material white }}
light area {{
    origin 0.35 0.985 0.35   u 0.30 0 0   v 0 0 0.30   normal 0 -1 0
    power 120   spd preset:d65
}}
sphere "b1" {{ center 0.5 0.22 0.5  radius 0.12  material skin }}
{close}
{coat}
camera "cam" {{
    eye {eye}   look_at {look}   up 0 1 0   fov_y 40
    mode R
    film {{ res 320 180 }}
}}
"""
COAT = """fur "b1_coat" {
    on "b1"   material blonde
    count 40000   length 0.06  length_jitter 0.35   radius 0.0006
    droop 0.55   jitter 0.25   seed 1
}"""
# The hair cases' far one: FUR 100 m from the origin on each axis.
FAR = 100.0


def fur_scene(opacity, coat, at=0.0):
    """FUR with its fibres' `opacity` and coat `coat`, the box, its light, the skin and the camera `at` metres from the
    origin on each axis (a group around them, the coat grown on the skin where it stands)."""
    xyz = lambda x, y, z: "%r %r %r" % (at + x, at + y, at + z)
    return FUR.format(opacity=opacity, coat=coat, open="group { translate %s" % xyz(0, 0, 0) if at else "",
                      close="}" if at else "", eye=xyz(0.5, 0.5, 1.9), look=xyz(0.5, 0.22, 0.5))


# Sunlight through glass on an open floor: mode D's light subpaths from a sun, most of them aimed at the glass (the
# aimed sun, -sunaim's default: its targets the launch's, DBdptKnobs).
SUN = """scene {{ units meters  spectral 360 830 1 }}
material "white" {{ type diffuse reflect whitewall 0.75 }}
material "glass" {{ type dielectric ior glass:SF10 }}
quad {{ origin -1 0 -1   u 3 0 0   v 0 0 3   material white }}
quad {{ origin -1 0 -0.2   u 3 0 0   v 0 2 0   material white }}
mesh "glass_torus" {{ file "{torus}"  translate 0.5 0.3 0.45  rotate -60 0 0  scale 0.55  material glass }}
sphere {{ center 0.15 0.16 0.75  radius 0.15  material glass }}
light sun {{ dir -0.3 0.8 0.5   angle 0.53   spd blackbody 5800   intensity 9.2649e-14 }}
camera "cam" {{
    eye 0.5 0.9 2.7   look_at 0.5 0.3 0.5   up 0 1 0   fov_y 40
    mode R
    film {{ res 192 192 }}
}}
"""
# The box with its glossy steel's roughness read from `cavity` (the probe a direct callable each family calls where a
# walk meets the steel: dFillCavity).
CAVITY = BOX.replace('material "steel" {{ type glossy reflect rgb 0.86 0.86 0.88 roughness 0.3 }}',
                     'pattern "cav" {{ expr "0.1 + 0.6*cavity" }}\n'
                     'material "steel" {{ type glossy reflect rgb 0.86 0.86 0.88 roughness pattern:cav }}')
# The CAVITY box's steel a mix -- white the most of it, the cavity-reading glossy the rest: the RT cores probe each of
# its hits (dFillCavity, on the lifted readsCavity), the CUDA walk those whose pick is the glossy layer.
CAVITY_MIX = BOX.replace('material "steel" {{ type glossy reflect rgb 0.86 0.86 0.88 roughness 0.3 }}',
                         'pattern "cav" {{ expr "0.1 + 0.6*cavity" }}\n'
                         'material "cavsteel" {{ type glossy reflect rgb 0.86 0.86 0.88 roughness pattern:cav }}\n'
                         'material "steel" {{ type mix layer "white" 0.7 layer "cavsteel" 0.3 }}')
# A pane before the box, a mix of a gel whose transmission reads `cavity` and white: a camera leg that crosses it
# reads every layer's transmission at once (dStraightPassMul), no layer picked, so the walk fills its cavity there.
CAVITY_GEL = GEL_ONLY.replace('material "gel" {{ type filter  transmit gaussian center=545 sigma=35 }}\n'
                              'quad {{ origin 0.08 0.05 0.95  u 0.84 0 0  v 0 0.45 0  material gel }}',
                              'pattern "cav" {{ expr "0.2 + 0.7*cavity" }}\n'
                              'material "gel" {{ type filter  transmit gaussian center=545 sigma=35  '
                              'transmit_map pattern:cav }}\n'
                              'material "pane" {{ type mix layer "gel" 0.6 layer "white" 0.4 }}\n'
                              'quad {{ origin 0.08 0.05 0.95  u 0.84 0 0  v 0 0.45 0  material pane }}')
# A glowing sphere whose emission reads `cavity`: read at its sample point, where no walk is, so the scene stays the
# CUDA walk's (optixrender::supports).
GLOW_CAVITY = BOX.replace("{medium}",
                          'pattern "cav" {{ expr "0.1 + 0.6*cavity" }}\n'
                          'material "lamp" {{ type diffuse  reflect 0.05  emit blackbody 3200  emit_map pattern:cav }}\n'
                          'sphere {{ center 0.75 0.6 0.75  radius 0.08  material lamp }}\n'
                          '{medium}')
# A gradient-index ball over the left of the box, its index falling from 1.5 at its centre to 1.1 at its rim: the
# rays through it bend a step at a time (dGrinMarch, a direct callable of each family whose walks bend rays, which
# traces a ray a step). GRIN_FOG is the ball a scattering haze as well: the march samples its collisions along the
# curve.
GRIN = BOX.replace("{medium}",
                   'medium {{ bounds {{ center 0.32 0.42 0.62  radius 0.2 }}\n'
                   '    ior "1.5 - 0.4 * (sqrt((x-0.32)*(x-0.32) + (y-0.42)*(y-0.42) + (z-0.62)*(z-0.62)) / 0.2)" }}\n'
                   '{medium}')
GRIN_FOG = BOX.replace("{medium}",
                       'medium {{ bounds {{ center 0.32 0.42 0.62  radius 0.2 }}  sigma_t 2.0  albedo 0.9  g 0.0\n'
                       '    ior "1.5 - 0.4 * (sqrt((x-0.32)*(x-0.32) + (y-0.42)*(y-0.42) + (z-0.62)*(z-0.62)) / 0.2)" }}\n'
                       '{medium}')
# A hair fibre whose opacity reads `cavity`: read in the intersection program, which cannot trace the probe, so the
# scene stays the CUDA walk's (optixrender::supports).
HAIR_CAVITY = BOX.replace('material "steel"',
                          'pattern "cav" {{ expr "0.1 + 0.6*cavity" }}\n'
                          'material "fur" {{ type hair  reflect rgb 0.72 0.55 0.28  beta_m 0.30  beta_n 0.30  '
                          'opacity pattern:cav }}\n'
                          'curve {{ material fur  radius 0.01  segments 8  point 0.2 0.3 0.75  point 0.5 0.4 0.8  '
                          'point 0.8 0.3 0.75 }}\n'
                          'material "steel"', 1)


# The renders one of whose launches on the RT cores, growing the context's memory, took more of it than ftrace weighs
# it to add (a run under FTRACE_RTCORES_DEBUG says so): the VRAM preflight then underestimates that family's routes.
RESERVE_MISSES = []


def run(exe, scene, png, extra, env=None, seed=7, mode="R"):
    cmd = ([exe, "-in", scene, "-device", "gpu", "-mode", mode, "-hdr", "-no-meter", "-seed", str(seed), "-o", png]
           + extra)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                       env=dict(os.environ, **(env or {})))
    took = [ln for ln in (r.stdout + r.stderr).splitlines() if "launch reserving" in ln]
    if any("warning: the launch took more than" in ln for ln in (r.stdout + r.stderr).splitlines()):
        RESERVE_MISSES.append("%s %s: %s" % (os.path.basename(scene), " ".join(extra), "; ".join(took)))
    return r


def sized_for(name, out, split, hair, movers="without", family="render", cameras="without", deep="without",
              merges="without"):
    """Whether an -rtcores on run (FTRACE_RTCORES_DEBUG=1, its output `out`) rendered with the stack `split` the
    split loops, `hair` hair, `movers` the movers' program, `cameras` the camera splats, `deep` the deep BDPT
    stacks and `merges` mode J's ("with" or "without"), the cavity probe and the GRIN march where the case is
    named for them, and mode W's gathers for a case named W_ (not W_nogi): the
    last one set (the decision sizes it for -herosplit, the render then for what it can reach) of the `family`
    programs ("render", mode R's; "photon", a photon pass's; "BDPT", modes D's and J's). Says so where not."""
    sized = re.findall(r"\[rtcores\] OptiX " + family + r" programs(?: for motion)?: stack a thread [\d.]+ KB, "
                       r"[\d.]+ KB reserved \((with|without) the split loops, (with|without) hair, "
                       r"(with|without) movers, (with|without) cameras, (with|without) the deep stacks, "
                       r"(with|without) the merges, (with|without) the cavity probe, (with|without) the GRIN march, "
                       r"(with|without) the gathers\)", out)
    want = (split, hair, movers, cameras, deep, merges, "with" if "cavity" in name else "without",
            "with" if "grin" in name else "without",
            "with" if name.startswith("W_") and "nogi" not in name else "without")
    got = sized[-1] if sized else None
    if got == want:
        return True
    says = ("%s the split loops, %s hair, %s movers, %s cameras, %s the deep stacks, %s the merges, %s the cavity "
            "probe, %s the GRIN march and %s the gathers")
    print("%-7s rendered with the stack %s, not %s" % (name, says % got if got else "(none printed)", says % want))
    return False


# How an -rtcores on run's timed build carried its scene's motion (FTRACE_RTCORES_DEBUG's line, optix_render.cpp):
# the sets on OptiX's motion transforms, those of them on a finer grid than their own uneven keys, those left to the
# movers' software test, the deforming triangles on motion geometry, and the movers by kind -- triangles, instances,
# the rest (spheres, isosurfaces and curve segments, movers always).
MOTION_LINE = re.compile(r"\[rtcores\] motion built in \d+ ms: (\d+) sets on OptiX's motion transforms \(up to \d+ "
                         r"keys; (\d+) of them on a finer grid than their own uneven keys\), (\d+) left to software "
                         r"\(\d+ for the key budget, (\d+) flattening\), (\d+) deforming triangles on motion "
                         r"geometry; movers tested in software: (\d+) triangles, (\d+) instances, (\d+) spheres")
# A case's environment that leaves everything that moves to the movers' software test; and one where OptiX's
# motion fails half built (FTRACE_RTCORES_FAIL_MOTION), which the build must leave to the movers, warning why.
SOFTWARE = {"FTRACE_RTCORES_MOTION_SOFTWARE": "1"}
FAIL_MOTION = {"FTRACE_RTCORES_FAIL_MOTION": "1"}


def carried(name, out, env):
    """Whether an -rtcores on run of case `name` (FTRACE_RTCORES_DEBUG=1, its output `out`, its environment `env`)
    carried its motion as the case means to -- a case named for motion, its scene MOTION's or MOTION2's, each with a
    deforming mesh: its sets on OptiX's motion transforms (motion2's, a finer grid through its uneven keys among
    them), its deforming mesh on motion geometry, and no triangle or instance among the movers; or under SOFTWARE
    everything that moves a mover, and under FAIL_MOTION too, the build saying OptiX's motion failed; or, a case
    named `flat` (MOTIONFLAT, whose one group flattens), that group left to the movers for it. Says so where not."""
    if "motion" not in name:
        return True
    found = MOTION_LINE.findall(out)
    if not found:
        print("%-7s printed no line of how its motion was carried" % name)
        return False
    native, regridded, software, flattening, deform, tris, insts, _ = map(int, found[-1])
    if "flat" in name:
        good = native == 0 and flattening > 0 and tris > 0 and insts > 0
        if not good:
            print("%-7s carried its flattening group %d sets on transforms, %d flattening; movers %d triangles, %d "
                  "instances" % (name, native, flattening, tris, insts))
        return good
    failed = (env or {}).get("FTRACE_RTCORES_FAIL_MOTION") == "1"
    if failed and "[rtcores] warning: OptiX's motion could not be built (a failure asked for" not in out:
        print("%-7s did not warn that OptiX's motion could not be built" % name)
        return False
    if failed or (env or {}).get("FTRACE_RTCORES_MOTION_SOFTWARE") == "1":
        good = native == 0 and software > 0 and deform == 0 and tris > 0
    else:
        good = (native > 0 and software == 0 and deform > 0 and tris == 0 and insts == 0 and
                (regridded > 0 or "motion2" not in name))
    if not good:
        print("%-7s carried its motion %d sets on transforms (%d on a finer grid), %d left to software, %d deforming "
              "triangles on motion geometry; movers %d triangles, %d instances"
              % (name, native, regridded, software, deform, tris, insts))
    return good


# The hair cases: each a name, and the two runs it compares (a fur scene, -rtcores).
HAIR_CASES = (("solid", ("solid", "on"), ("solid", "off")),
              ("half", ("half", "on"), ("half", "off")),
              ("pat", ("pat", "on"), ("pat", "off")),
              ("null", ("zero", "on"), ("bare", "on")),
              ("far", ("far", "on"), ("far", "off")))
SEEDS, BLOCK = 8, 40   # the hair cases': renders a walk, and the side of a block compared
# Photon cases held in law, as the hair is: B_sphcam's connections through glass near a caustic's singularity turn
# a vertex the routes place a last bit apart (the RT cores' own triangle test) into a firefly on one route and not
# the other.
IN_LAW = {"B_sphcam"}


def light_over_seeds(exe, out, tag, scene, rt, mode="R", extra=("-spp", "32"), env=None,
                     traced="[rtcores] mode R traces on the RT cores", sized=lambda text: True, launched=None):
    """`scene` rendered in `mode` with arguments `extra` and environment `env`, -rtcores `rt`, over SEEDS seeds:
    each render's light, the whole image's (the first column) and each BLOCK x BLOCK block's, a row a seed. On the
    RT cores the output must say `traced`, the route `launched` names have launched there (FTRACE_RTCORES_DEBUG's
    count, where given), and the first render's `sized` (its stack's check) hold. A string (what went wrong) on
    failure."""
    rows = []
    for k in range(SEEDS):
        png = os.path.join(out, "%s_%s.png" % (tag, rt))
        r = run(exe, scene, png, list(extra) + ["-rtcores", rt],
                dict(env or {}, **({"FTRACE_RTCORES_DEBUG": "1"} if rt == "on" else {})), seed=100 + k, mode=mode)
        text = r.stdout + r.stderr
        if r.returncode != 0 or not os.path.exists(png[:-4] + ".pfm"):
            return "-rtcores %s failed (exit %d)%s%s" % (rt, r.returncode, NL, text[-600:])
        if rt == "on" and traced not in text:
            return "-rtcores on did not trace on the RT cores:%s%s" % (NL, text[-600:])
        if rt == "on" and k == 0 and not sized(text):
            return "its stack is not the one its scene needs"
        if rt == "on" and launched:
            n = [int(x) for x in re.findall(r"\[rtcores\] " + launched + r": (\d+) launches on the RT cores", text)]
            if not (n and min(n) > 0):
                return "-rtcores on: its %s launched %s times on the RT cores" % (launched, n or "no")
        lum = read_pfm(png[:-4] + ".pfm", top_down=False).astype(np.float64).sum(axis=-1)
        h, w = lum.shape[0] - lum.shape[0] % BLOCK, lum.shape[1] - lum.shape[1] % BLOCK
        blocks = lum[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).sum(axis=(1, 3)).ravel()
        rows.append(np.concatenate(([lum.sum()], blocks)))
    return np.array(rows)


def agree_in_law(a, b):
    """Whether the renders `a` and `b` (light_over_seeds') have one mean: the difference of their means in
    standard errors of it (Welch's), the whole image's within 4 and every block's within 5 (blocks dark in both
    left out). The verdict, and a line saying it."""
    se = np.sqrt(a.var(axis=0, ddof=1) / len(a) + b.var(axis=0, ddof=1) / len(b))
    z = (a.mean(axis=0) - b.mean(axis=0)) / np.maximum(se, 1e-30)
    zb = z[1:][se[1:] > 0]
    good = abs(z[0]) <= 4.0 and (zb.size == 0 or np.abs(zb).max() <= 5.0)
    return good, ("light %+.3f%% = %+.2f standard errors; %d blocks, the worst %.2f"
                  % (100.0 * (a[:, 0].mean() - b[:, 0].mean()) / max(abs(b[:, 0].mean()), 1e-30), z[0], zb.size,
                     np.abs(zb).max() if zb.size else 0.0))


def compare(x, y):
    """Images `x` (-rtcores off) and `y` (on): the whole image's light's change, as a fraction, and the fraction
    of pixels more than 1 % and more than 5 % off (of the pixel, or of a thousandth of the brightest)."""
    lum = lambda im: im.sum(axis=-1)   # a pixel's light, its channels together
    total = (lum(y).sum() - lum(x).sum()) / max(abs(lum(x).sum()), 1e-30)
    ref = np.maximum(np.abs(lum(x)), 1e-3 * max(float(np.abs(lum(x)).max()), 1e-30))
    rel = np.abs(lum(y) - lum(x)) / ref
    return total, float((rel > 0.01).mean()), float((rel > 0.05).mean())


def compare_blocks(x, y, k=8):
    """Images `x` (-rtcores off) and `y` (on) of a pass that splats to a camera: the whole image's light's change,
    as a fraction, and over k x k blocks' light (those above a thousandth of the brightest) the fraction more than
    1 % off and the largest change. A photon whose path a rounding turned moves every splat it makes, a pixel's
    few among them: pixel by pixel such an image differs by percents where its blocks agree."""
    lum = lambda im: im.sum(axis=-1)
    a, b = lum(x), lum(y)
    total = (b.sum() - a.sum()) / max(abs(a.sum()), 1e-30)
    H, W = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    A = a[:H, :W].reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    B = b[:H, :W].reshape(H // k, k, W // k, k).sum(axis=(1, 3))
    m = A > 1e-3 * max(float(A.max()), 1e-30)
    if not m.any():   # nothing rendered: no block to hold, which no case should be
        return total, 1.0, float("inf")
    rel = np.abs(B[m] - A[m]) / A[m]
    return total, float((rel > 0.01).mean()), float(rel.max())


# Mode J's first surface map of a render, as the device drew it: its photons and their power (luminance).
JMAP = re.compile(r"\[jdevlight\] device light pass: \d+ subpaths -> (\d+) surface photons of power ([0-9.eE+-]+)")
# Where a call's light passes went, under FTRACE_RTCORES_DEBUG: on the RT cores, on the CUDA kernel.
JLIGHT = re.compile(r"\[rtcores\] mode-J light passes: (\d+) on the RT cores, (\d+) on the CUDA kernel")


def bdpt_agree(x, y, blocks=True):
    """Whether mode D's images `x` (-rtcores off) and `y` (on) agree, and a line saying how. A sample whose path a
    rounding turned changes its pixel, as mode R's does, and moves the splats of its light subpath to the camera
    (t = 1), a pixel's few among them, as a photon's in mode B: so the image's light within 0.01 %, at most 0.1 % of
    the pixels off by more than 5 %, and the 8x8 blocks as mode B's (compare_blocks: all but 2 % within 1 %, none
    past 3 %). The light is the image's but its fireflies' (a pixel holding over 0.1 % of it, ten times the
    brightest of its neighbours): a firefly is one sample whose weight is near a singularity, which the two compiles
    round apart by percents -- J_motion at seed 7, a firefly of 0.68 % of the light 2 % apart, its block 1.6 % -- so
    it is held by its block, as any pixel is, and the light by the rest. Measured 2026-12-10 (0.466.0, 32 spp): at
    most 0.0034 % of the light, 0.035 % of the pixels by 5 %, no block by 1 %; rtbench_meshes 2.7 % of its pixels
    by 1 %, symmetric about none, over the whole frame.
    Without `blocks`, the light and the pixels alone: mode J's images whose surface maps the routes drew each its
    own, where a photon a rounding turned moves what it merges, a block's few among them -- J_motion at seed 7, a
    firefly of 0.68 % of the light 2.5x apart, its block 47 %."""
    _, frac1, frac5 = compare(x, y)
    a, b = x.sum(axis=-1), y.sum(axis=-1)
    p = np.pad(a, 1)   # past the border, nothing
    H, W = a.shape
    near = np.max([p[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if dy or dx], axis=0)   # the brightest of each pixel's eight neighbours
    calm = ~((a > 1e-3 * max(float(a.sum()), 1e-30)) & (a > 10.0 * near))
    total = (b[calm].sum() - a[calm].sum()) / max(abs(float(a[calm].sum())), 1e-30)
    _, bfrac, bworst = compare_blocks(x, y)
    good = abs(total) <= 1e-4 and frac5 <= 1e-3 and (not blocks or (bfrac <= 0.02 and bworst <= 0.03))
    return good, ("light %+.4f%% (%d fireflies apart), pixels off by >1%% %.3f%%, by >5%% %.3f%%; 8x8 blocks by "
                  ">1%% %.2f%%, the worst %.2f%%" % (100.0 * total, int((~calm).sum()), 100.0 * frac1, 100.0 * frac5,
                                                     100.0 * bfrac, 100.0 * bworst))


def seconds(out):
    """The render's own time, from its last `[spp] n / n, <time>` line, in seconds."""
    m = re.findall(r"\[spp\] \d+ / \d+, (?:(\d+):)?(\d+(?:\.\d+)?)s?", out)
    if not m:
        return float("nan")
    mins, secs = m[-1]
    return (float(mins) * 60.0 if mins else 0.0) + float(secs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_rtcores"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--only", default="", help="the cases to run, comma-separated (default: all)")
    a = ap.parse_args()
    only = {c.strip() for c in a.only.split(",") if c.strip()}

    def wanted(case):
        return not only or case in only
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    torus = os.path.join(ROOT, "scenes", "torus_fat.obj").replace(chr(92), "/")
    scenes = {}
    for name, medium in (("box", ""), ("fog", "medium { sigma_t 0.6  albedo 0.85  g 0.0 }")):
        p = os.path.join(a.out, name + ".ftsl")
        open(p, "w", encoding="utf-8").write(BOX.format(torus=torus, medium=medium))
        scenes[name] = (p, ["-spp", "64"] + (["-heroc", "4"] if name == "box" else []))
        if name == "box":
            scenes["split"] = (p, ["-spp", "64", "-heroc", "4", "-herosplit"])
            scenes["split1"] = (p, ["-spp", "64", "-heroc", "1", "-herosplit"])
    scenes["curv"] = (os.path.join(ROOT, "scenes", "pattern_curvature.ftsl"), ["-spp", "64", "-r", "360", "200"])
    scenes["meshes"] = (os.path.join(ROOT, "scenes", "rtbench_meshes.ftsl"), ["-spp", "64", "-r", "320", "180"])
    for name, text in (("sphere", SPHERE), ("iso", ISO), ("glassiso", GLASS_ISO), ("curve", CURVE),
                       ("hidden", HIDDEN), ("gel", GEL),
                       ("motion", MOTION), ("motion2", MOTION2), ("motionflat", MOTIONFLAT), ("cammove", CAMMOVE),
                       ("cavity", CAVITY), ("cavitymix", CAVITY_MIX), ("grin", GRIN), ("grinfog", GRIN_FOG)):
        p = os.path.join(a.out, name + ".ftsl")
        open(p, "w", encoding="utf-8").write(text.format(torus=torus, medium=""))
        scenes[name] = (p, ["-spp", "64", "-heroc", "4"])
    p = os.path.join(a.out, "endon.ftsl")
    open(p, "w", encoding="utf-8").write(endon_scene())
    scenes["endon"] = (p, ["-spp", "64"])
    scenes["motionsw"] = scenes["motion"] + (SOFTWARE,)   # its environment, on both routes
    scenes["motionfail"] = scenes["motion2"] + (FAIL_MOTION,)
    scenes["gallery"] = (os.path.join(ROOT, "scenes", "gallery.ftsl"), ["-spp", "64", "-r", "320", "180"])

    # The photon passes: modes M and S, -rtcores on against off.
    fog2 = os.path.join(a.out, "fog2.ftsl")   # two cameras: a shared flight, which with -beams gathers beams
    open(fog2, "w", encoding="utf-8").write(BOX.format(torus=torus, medium="medium { sigma_t 0.6  albedo 0.85  g 0.0 }")
                                            + CAM2)
    foot = {}
    for name, text in (("gel", GEL_FOOT), ("curve", CURVE_FOOT), ("lens", LENS), ("gelonly", GEL_ONLY),
                       ("motioncam", MOTIONCAM), ("lenscam", LENSCAM), ("motiongel", MOTION_GEL),
                       ("motiondecl", MOTION_DECL), ("gelshapes", GEL_SHAPES), ("mirrors", MIRRORS),
                       ("motionspec", MOTION_SPEC), ("sphcam", SPHERE_CAM), ("cavitygel", CAVITY_GEL)):
        foot[name] = os.path.join(a.out, "foot_%s.ftsl" % name)
        open(foot[name], "w", encoding="utf-8").write(text.format(torus=torus, medium=""))
    photon = {
        "M_box": (scenes["box"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "M_box1": (scenes["box"][0], "M", ["-n", "2000000", "-spp", "8", "-heroc", "1"]),
        "M_fog": (scenes["fog"][0], "M", ["-n", "200000", "-spp", "2", "-beams", "-beamcount", "0"]),
        "M_meshes": (scenes["meshes"][0], "M", ["-n", "4000000", "-spp", "8", "-r", "320", "180"]),
        "M_sphere": (scenes["sphere"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "M_iso": (scenes["iso"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "M_gel": (foot["gel"], "M", ["-n", "2000000", "-spp", "8", "-pmradius", "0.05"]),
        "M_curve": (foot["curve"], "M", ["-n", "2000000", "-spp", "8", "-pmradius", "0.05"]),
        "M_motion": (scenes["motion"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "M_cavity": (scenes["cavity"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "M_cavitymix": (scenes["cavitymix"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "M_grin": (scenes["grin"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "S_grin": (scenes["grin"][0], "S", ["-spp", "8"]),
        "B_grin": (scenes["grin"][0], "B", ["-n", "2000000"]),
        "B_grinfog": (scenes["grinfog"][0], "B", ["-n", "2000000"]),
        "S_cavity": (scenes["cavity"][0], "S", ["-spp", "8"]),
        "B_cavity": (scenes["cavity"][0], "B", ["-n", "2000000"]),
        "M_motion2": (scenes["motion2"][0], "M", ["-n", "2000000", "-spp", "8"]),
        "M_motionsw": (scenes["motion"][0], "M", ["-n", "2000000", "-spp", "8"], ("",), SOFTWARE),
        "S_box": (scenes["box"][0], "S", ["-spp", "8"]),
        "S_sphere": (scenes["sphere"][0], "S", ["-spp", "8"]),
        "S_meshes": (scenes["meshes"][0], "S", ["-spp", "8", "-r", "320", "180"]),
        "S_gel": (foot["gel"], "S", ["-spp", "8", "-pmradius", "0.05"]),
        "S_motion": (scenes["motion"][0], "S", ["-spp", "8"]),
        "S_cammove": (scenes["cammove"][0], "S", ["-spp", "8"]),
        "A_box": (scenes["box"][0], "A", ["-n", "2000000"]),
        "B_box": (scenes["box"][0], "B", ["-n", "2000000"]),
        "B_box1": (scenes["box"][0], "B", ["-n", "2000000", "-heroc", "1"]),
        "C_lens": (foot["lens"], "C", ["-n", "8000000"]),
        "B_meshes": (scenes["meshes"][0], "B", ["-n", "4000000", "-r", "320", "180"]),
        "B_curve": (scenes["curve"][0], "B", ["-n", "2000000"]),
        "B_motion": (scenes["motion"][0], "B", ["-n", "2000000"]),
        "B_motion2": (scenes["motion2"][0], "B", ["-n", "2000000"]),
        "B_motionsw": (scenes["motion"][0], "B", ["-n", "2000000"], ("",), SOFTWARE),
        "B_cammove": (scenes["cammove"][0], "B", ["-n", "2000000"]),
        "A_cammove": (scenes["cammove"][0], "A", ["-n", "2000000"]),
        "C_cammove": (foot["lenscam"], "C", ["-n", "8000000"]),
        "B_motioncam": (foot["motioncam"], "B", ["-n", "2000000"]),
        "B_beams2": (fog2, "B", ["-n", "2000000", "-beams"], ("_cam", "_cam2")),
        "B_gel": (foot["gelonly"], "B", ["-n", "2000000"]),
        "B_cavitygel": (foot["cavitygel"], "B", ["-n", "2000000"]),
        "A_gel": (scenes["gel"][0], "A", ["-n", "2000000"]),
        "B_gelshapes": (foot["gelshapes"], "B", ["-n", "2000000"]),
        "B_motiongel": (foot["motiongel"], "B", ["-n", "2000000"]),
        "B_motiongelsw": (foot["motiongel"], "B", ["-n", "2000000"], ("",), SOFTWARE),
        "B_motiondecl": (foot["motiondecl"], "B", ["-n", "2000000"]),
        "B_sphere": (scenes["sphere"][0], "B", ["-n", "2000000"]),
        "B_mirrors": (foot["mirrors"], "B", ["-n", "2000000"]),
        "B_half": (scenes["gel"][0], "B", ["-n", "2000000"]),
        "B_specmotion": (foot["motionspec"], "B", ["-n", "2000000"]),
        "B_sphcam": (foot["sphcam"], "B", ["-n", "2000000"]),
        "B_sphover": (scenes["sphere"][0], "B", ["-n", "2000000"], ("",),
                      {"FTRACE_SPHQCAP": "32768", "FTRACE_WAVE_DEBUG": "1"}),
    }
    # Mode D (the BDPT programs): each case its scene, its arguments, and whether its depth takes the deep stacks.
    sun = os.path.join(a.out, "sun.ftsl")
    open(sun, "w", encoding="utf-8").write(SUN.format(torus=torus))
    d_args = ["-spp", "32", "-heroc", "4"]
    bdpt = {
        "D_box": (scenes["box"][0], d_args, False),
        "D_box1": (scenes["box"][0], ["-spp", "32", "-heroc", "1"], False),
        "D_fog": (scenes["fog"][0], ["-spp", "32"], False),
        "D_deep": (scenes["box"][0], ["-spp", "16", "-heroc", "4", "-max-bounce", "12"], True),
        "D_deep1": (scenes["fog"][0], ["-spp", "16", "-max-bounce", "12"], True),
        "D_sphere": (scenes["sphere"][0], d_args, False),
        "D_iso": (scenes["iso"][0], d_args, False),
        "D_glassiso": (scenes["glassiso"][0], d_args, False),
        "D_curve": (scenes["curve"][0], d_args, False),
        "D_hidden": (scenes["hidden"][0], d_args, False),
        "D_gel": (scenes["gel"][0], d_args, False),
        "D_motion": (scenes["motion"][0], d_args, False),
        "D_cavity": (scenes["cavity"][0], d_args, False),
        "D_cavitymix": (scenes["cavitymix"][0], d_args, False),
        # 64 spp: at 32, seed 7 (the cases' own), a glossy sample off the steel torus that the RT cores' walk turns
        # -- as much with the movers' path as with OptiX's motion -- holds 3.5 % of its block.
        "D_motion2": (scenes["motion2"][0], ["-spp", "64", "-heroc", "4"], False),
        "D_motionsw": (scenes["motion"][0], d_args, False, False, SOFTWARE),
        "D_cammove": (scenes["cammove"][0], d_args, False),
        "D_lens": (foot["lens"], d_args, False),
        "D_sun": (sun, d_args, False),
        "D_meshes": (scenes["meshes"][0], ["-spp", "32", "-r", "320", "180"], False),
    }
    # Mode J: each case its scene, its arguments, whether deep, the merges' programs in its stack or not (a call with
    # maps), and its environment (both routes'). Its epochs fixed (-beamepochs), so the light side's maps are drawn
    # where the camera pass's work would otherwise place them, which a sample a rounding turned would move.
    j_args = ["-spp", "8", "-beamepochs", "2"]
    beams = ["-jbeams", "20000"]
    bdpt.update({
        "J_box": (scenes["box"][0], j_args, False, True, {}),
        "J_fog": (scenes["fog"][0], j_args + beams, False, True, {}),
        "J_inline": (scenes["box"][0], j_args, False, True, {"FTRACE_NOSURFWF": "1"}),
        "J_foginline": (scenes["fog"][0], j_args + beams, False, True, {"FTRACE_NOWAVEFRONT": "1"}),
        "J_strat": (scenes["fog"][0], j_args + beams, False, True, {"FTRACE_WFSTRAT": "1"}),
        "J_deep": (scenes["fog"][0], j_args + beams + ["-max-bounce", "12"], True, True, {}),
        "J_nojsurf": (scenes["box"][0], j_args + ["-nojsurf"], False, False, {}),
        "J_motion": (scenes["motion"][0], j_args, False, True, {}),
        "J_cavity": (scenes["cavity"][0], j_args, False, True, {}),
        "J_motion2": (scenes["motion2"][0], j_args, False, True, {}),
        "J_motionsw": (scenes["motion"][0], j_args, False, True, SOFTWARE),
        "J_meshes": (scenes["meshes"][0], j_args + ["-r", "320", "180"], False, True, {}),
    })
    # Mode U: each case its scene and its arguments (the VCM programs' raygens: its light and camera passes).
    vcm = {
        "U_box": (scenes["box"][0], ["-spp", "16"]),
        "U_box1": (scenes["box"][0], ["-spp", "16", "-heroc", "1"]),
        "U_motion": (scenes["motion"][0], ["-spp", "16"]),
        "U_cavity": (scenes["cavity"][0], ["-spp", "16"]),
        "U_motion2": (scenes["motion2"][0], ["-spp", "16"]),
        "U_meshes": (scenes["meshes"][0], ["-spp", "16", "-r", "320", "180"]),
    }
    # Mode W: the deterministic walk with its one-bounce gathers (-gi), each gather ray a walk of its own (a direct
    # callable a depth further), against the CUDA walk -- the hero bundle and its split loops (W_box: mode W always
    # splits at dispersion where it carries a bundle), one wavelength (W_box1), a medium (W_fog: a gather ray's walk
    # through it), the GRIN ball (W_grin: its rays bend, at one wavelength). The image is a quadrature, the same lattice on both
    # routes, so the two agree as mode R's do.
    whitted = {
        "W_box": (scenes["box"][0], ["-spp", "4", "-gi", "8", "-heroc", "4"]),
        "W_box1": (scenes["box"][0], ["-spp", "4", "-gi", "8", "-heroc", "1"]),
        "W_fog": (scenes["fog"][0], ["-spp", "4", "-gi", "6"]),
        "W_grin": (scenes["grin"][0], ["-spp", "4", "-gi", "6"]),
        "W_nogi": (scenes["box"][0], ["-spp", "4", "-heroc", "4"]),          # no gathers: its stack without them
        "W_cavity": (scenes["cavity"][0], ["-spp", "4", "-gi", "6"]),       # the gather rays' walks probe cavity
    }
    unknown = (only - set(scenes) - set(photon) - set(bdpt) - set(vcm) - set(whitted) - {h[0] for h in HAIR_CASES} -
               {"refuse", "fail"})
    if unknown:
        print("--only: no such case: %s" % ", ".join(sorted(unknown)))
        return 2

    probe = run(exe, scenes["box"][0], os.path.join(a.out, "probe.png"), ["-spp", "1", "-rtcores", "on"])
    text = probe.stdout + probe.stderr
    low = text.lower()
    if "without the optix render build" in low or "no cuda" in low or "-> cpu" in low:
        print("skipped: no CUDA device, or an ftrace built without OptiX" + NL + "PASS")
        return 0

    ok = True
    rows = []
    for name, spec in scenes.items():
        if not wanted(name):
            continue
        scene, extra = spec[:2]
        env = spec[2] if len(spec) > 2 else {}
        imgs, times = {}, {}
        for mode in ("on", "off"):
            png = os.path.join(a.out, "%s_%s.png" % (name, mode))
            r = run(exe, scene, png, extra + ["-rtcores", mode],
                    dict(env, FTRACE_RTCORES_DEBUG="1") if mode == "on" else (env or None))
            out = r.stdout + r.stderr
            if r.returncode != 0 or not os.path.exists(png[:-4] + ".pfm"):
                print("%-7s -rtcores %s failed (exit %d)%s%s" % (name, mode, r.returncode, NL, out[-600:]))
                ok = False
                break
            if mode == "on" and "[rtcores] mode R traces on the RT cores" not in out:
                print("%-7s -rtcores on did not trace on the RT cores:%s%s" % (name, NL, out[-600:]))
                ok = False
            if mode == "on" and not sized_for(name, out, "with" if name == "split" else "without", "without",
                                              "with" if "motion" in name else "without"):
                ok = False
            if mode == "on" and not carried(name, out, env):
                ok = False
            imgs[mode] = read_pfm(png[:-4] + ".pfm", top_down=False).astype(np.float64)
            times[mode] = seconds(out)
        if len(imgs) < 2:
            continue
        total, frac, _ = compare(imgs["off"], imgs["on"])
        good = abs(total) <= 0.002 and frac <= 0.005
        ok &= good
        rows.append("%-7s light %+.4f%%, pixels off by >1%% %.3f%%   CUDA %.2f s, RT cores %.2f s   %s"
                    % (name, 100.0 * total, 100.0 * frac, times["off"], times["on"], "ok" if good else "FAIL"))
    if rows:
        print("match:")
    for r in rows:
        print("  " + r)

    wrows = []
    for name, (scene, extra) in whitted.items():
        if not wanted(name):
            continue
        imgs, times = {}, {}
        for mode in ("on", "off"):
            png = os.path.join(a.out, "%s_%s.png" % (name, mode))
            r = run(exe, scene, png, extra + ["-rtcores", mode], {"FTRACE_RTCORES_DEBUG": "1"} if mode == "on" else None,
                    mode="W")
            out = r.stdout + r.stderr
            if r.returncode != 0 or not os.path.exists(png[:-4] + ".pfm"):
                print("%-7s -rtcores %s failed (exit %d)%s%s" % (name, mode, r.returncode, NL, out[-600:]))
                ok = False
                break
            # The decision's line, and no fallback after it (its stack, a launch), which would leave both images the
            # CUDA walk's.
            if mode == "on" and ("[rtcores] mode W traces on the RT cores" not in out or "takes the CUDA walk" in out):
                print("%-7s -rtcores on did not trace on the RT cores:%s%s" % (name, NL, out[-600:]))
                ok = False
            if mode == "on" and not sized_for(name, out, "with" if name in ("W_box", "W_fog", "W_nogi", "W_cavity")
                                              else "without", "without"):
                ok = False
            imgs[mode] = read_pfm(png[:-4] + ".pfm", top_down=False).astype(np.float64)
            times[mode] = seconds(out)
        if len(imgs) < 2:
            continue
        total, frac, _ = compare(imgs["off"], imgs["on"])
        good = abs(total) <= 0.002 and frac <= 0.005
        ok &= good
        wrows.append("%-7s light %+.4f%%, pixels off by >1%% %.3f%%   CUDA %.2f s, RT cores %.2f s   %s"
                     % (name, 100.0 * total, 100.0 * frac, times["off"], times["on"], "ok" if good else "FAIL"))
    if wrows:
        print("mode W:")
    for r in wrows:
        print("  " + r)

    photon = {k: v for k, v in photon.items() if wanted(k)}
    # The photon programs compiled before anything is timed: the still ones and those for motion.
    for warm in (scenes["box"][0], scenes["motion"][0]) if photon else ():
        w = run(exe, warm, os.path.join(a.out, "warm.png"), ["-n", "10000", "-spp", "1", "-rtcores", "on"], mode="M")
        if w.returncode != 0 or "[rtcores] photon passes trace on the RT cores" not in w.stdout + w.stderr:
            print("  warm-up of %s did not trace on the RT cores (exit %d):%s%s"
                  % (os.path.basename(warm), w.returncode, NL, (w.stdout + w.stderr)[-600:]))
            ok = False
    if photon:
        print("photon:")
    for name, case in photon.items():
        scene, mode, extra = case[:3]
        sfx = case[3] if len(case) > 3 else ("",)   # the outputs' suffixes, a camera each (several: _cam, _cam2)
        env = case[4] if len(case) > 4 else {}      # both routes' environment
        if name in IN_LAW:
            rows = {}
            for rt in ("on", "off"):
                got = light_over_seeds(exe, a.out, name, scene, rt, mode, extra, env,
                                       "[rtcores] photon passes trace on the RT cores", launched="photon passes")
                if isinstance(got, str):
                    print("  %-9s %s" % (name, got))
                    ok = False
                    break
                rows[rt] = got
            if len(rows) == 2:
                good, line = agree_in_law(rows["on"], rows["off"])
                ok &= good
                print("  %-9s %s (in law, %d seeds)   %s" % (name, line, SEEDS, "ok" if good else "FAIL"))
            continue
        imgs, times = {}, {}
        for rt in ("on", "off"):
            png = os.path.join(a.out, "%s_%s.png" % (name, rt))
            t0 = time.perf_counter()
            r = run(exe, scene, png, extra + ["-rtcores", rt], dict(env, **({"FTRACE_RTCORES_DEBUG": "1"} if rt == "on"
                                                                             else {})), mode=mode)
            elapsed = time.perf_counter() - t0
            out = r.stdout + r.stderr
            if r.returncode != 0 or not all(os.path.exists(png[:-4] + x + ".pfm") for x in sfx):
                print("  %-9s -rtcores %s failed (exit %d)%s%s" % (name, rt, r.returncode, NL, out[-600:]))
                ok = False
                break
            if rt == "on" and "[rtcores] photon passes trace on the RT cores" not in out:
                print("  %-9s -rtcores on did not trace its photons on the RT cores:%s%s" % (name, NL, out[-600:]))
                ok = False
            # ...and launched there: a route decided and never taken says so too (FTRACE_RTCORES_DEBUG).
            routes = ["photon passes"] + {"M": ["gathers"], "S": ["visible points and gathers"]}.get(mode, [])
            for what in routes:
                n = [int(x) for x in re.findall(r"\[rtcores\] " + what + r": (\d+) launches on the RT cores", out)]
                if rt == "on" and not (n and min(n) > 0):
                    print("  %-9s -rtcores on: its %s launched %s times on the RT cores" % (name, what, n or "no"))
                    ok = False
            # A queue too small for its waves (FTRACE_SPHQCAP): the RT cores' waves traced again for what it turned
            # away (FTRACE_WAVE_DEBUG's lines).
            if rt == "on" and "FTRACE_SPHQCAP" in env:
                rounds = [int(x) for x in re.findall(r"replayed in (\d+) rounds", out)]
                if not (rounds and max(rounds) > 0):
                    print("  %-9s -rtcores on: no wave was replayed (rounds: %s)" % (name, rounds or "none"))
                    ok = False
            if rt == "on" and mode == "M" and "[rtcores] gathers trace on the RT cores" not in out:
                print("  %-9s -rtcores on did not gather on the RT cores:%s%s" % (name, NL, out[-600:]))
                ok = False
            if rt == "on" and mode == "S" and "[rtcores] visible points and gathers trace on the RT cores" not in out:
                print("  %-9s -rtcores on did not find its visible points and gather on the RT cores:%s%s"
                      % (name, NL, out[-600:]))
                ok = False
            if rt == "on" and not sized_for(name, out, "without", "without", "with" if "motion" in name else "without",
                                            family="photon", cameras="with" if mode in "ABC" else "without"):
                ok = False
            if rt == "on" and not carried(name, out, env):
                ok = False
            imgs[rt] = [read_pfm(png[:-4] + x + ".pfm", top_down=False).astype(np.float64) for x in sfx]
            times[rt] = elapsed   # the whole run's: the scene's load and the gathers too
        if len(imgs) < 2:
            continue
        if mode in "ABC":   # a camera's splats: block by block (compare_blocks), the worst of its cameras
            per = [compare_blocks(x, y) for x, y in zip(imgs["off"], imgs["on"])]
            total = max((c[0] for c in per), key=abs)
            frac1 = max(c[1] for c in per)
            worst = max(c[2] for c in per)
            good = abs(total) <= 1e-4 and frac1 <= 0.02 and worst <= 0.03
            line = "8x8 blocks off by >1%% %.2f%%, the worst %.2f%%" % (100.0 * frac1, 100.0 * worst)
        else:
            total, frac1, frac5 = compare(imgs["off"][0], imgs["on"][0])
            good = abs(total) <= 1e-4 and frac1 <= 0.01 and frac5 <= 5e-4
            line = "pixels off by >1%% %.2f%%, by >5%% %.3f%%" % (100.0 * frac1, 100.0 * frac5)
        ok &= good
        print("  %-9s light %+.4f%%, %s   CUDA %.2f s, RT cores %.2f s   %s"
              % (name, 100.0 * total, line, times["off"], times["on"], "ok" if good else "FAIL"))

    bdpt = {k: v for k, v in bdpt.items() if wanted(k)}
    # The BDPT programs compiled before anything is timed: the still ones and those for motion.
    for warm in (scenes["box"][0], scenes["motion"][0]) if bdpt else ():
        w = run(exe, warm, os.path.join(a.out, "warm.png"), ["-spp", "1", "-rtcores", "on"], mode="D")
        if w.returncode != 0 or "[rtcores] mode-D samples trace on the RT cores" not in w.stdout + w.stderr:
            print("  warm-up of %s did not trace on the RT cores (exit %d):%s%s"
                  % (os.path.basename(warm), w.returncode, NL, (w.stdout + w.stderr)[-600:]))
            ok = False
    if bdpt:
        print("bdpt:")
    for name, case in bdpt.items():
        scene, extra, deep = case[:3]
        merges = case[3] if len(case) > 3 else False   # mode J's call with maps: the merges' programs
        env = case[4] if len(case) > 4 else {}
        mode = name[0]
        what = "mode-J samples" if merges else "mode-D samples"
        imgs, times, maps = {}, {}, {}
        # A call with maps draws its surface map on the RT cores too, so the routes merge each against its own:
        # "on" keeps the light pass on its CUDA kernel (FTRACE_RTCORES_JLIGHT=0), its samples compared with the CUDA
        # kernel's over one map; "light" takes it to the RT cores, its map held to the CUDA kernel's at one seed.
        runs = ("on", "light", "off") if merges else ("on", "off")
        for rt in runs:
            png = os.path.join(a.out, "%s_%s.png" % (name, rt))
            renv = dict(env)
            if rt != "off":
                renv["FTRACE_RTCORES_DEBUG"] = "1"
            if rt == "on" and merges:
                renv["FTRACE_RTCORES_JLIGHT"] = "0"
            r = run(exe, scene, png, extra + ["-rtcores", "off" if rt == "off" else "on"], renv, mode=mode)
            out = r.stdout + r.stderr
            if r.returncode != 0 or not os.path.exists(png[:-4] + ".pfm"):
                print("  %-11s -rtcores %s failed (exit %d)%s%s" % (name, rt, r.returncode, NL, out[-600:]))
                ok = False
                break
            if rt != "off":
                n = [int(x) for x in re.findall(r"\[rtcores\] " + what + r": (\d+) launches on the RT cores", out)]
                if ("[rtcores] %s trace on the RT cores" % what) not in out or not (n and min(n) > 0):
                    print("  %-11s -rtcores on did not trace on the RT cores (launches: %s):%s%s"
                          % (name, n or "none", NL, out[-600:]))
                    ok = False
                # Where its calls' light passes went (on the RT cores, on the CUDA kernel), a pair a call.
                nl = [(int(x), int(y)) for x, y in JLIGHT.findall(out)]
                if rt == "light" and not (nl and sum(x for x, _ in nl) > 0 and all(y == 0 for _, y in nl)):
                    print("  %-11s -rtcores on did not trace every light pass on the RT cores (each call's on them, "
                          "on the CUDA kernel: %s)" % (name, nl or "none"))
                    ok = False
                if rt == "on" and merges and not (nl and all(x == 0 for x, _ in nl)):
                    print("  %-11s FTRACE_RTCORES_JLIGHT=0 did not keep its light passes on the CUDA kernel (%s)"
                          % (name, nl or "none"))
                    ok = False
                if not sized_for(name, out, "without", "without", "with" if "motion" in name else "without",
                                 family="BDPT", deep="with" if deep else "without",
                                 merges="with" if merges else "without"):
                    ok = False
                if not carried(name, out, env):
                    ok = False
            m = JMAP.search(out)
            if m:
                maps[rt] = (int(m.group(1)), float(m.group(2)))
            imgs[rt] = read_pfm(png[:-4] + ".pfm", top_down=False).astype(np.float64)
            times[rt] = seconds(out)
        if len(imgs) < len(runs):
            continue
        good, line = bdpt_agree(imgs["off"], imgs["on"])
        ok &= good
        print("  %-11s %s   CUDA %.2f s, RT cores %.2f s   %s"
              % (name, line, times["off"], times["on"], "ok" if good else "FAIL"))
        if merges:
            # The first surface map: a subpath only a rounding turns differs between the routes.
            mo, ml = maps.get("off"), maps.get("light")
            same = bool(mo and ml and abs(ml[0] - mo[0]) <= 1e-3 * mo[0] and abs(ml[1] - mo[1]) <= 1e-3 * abs(mo[1]))
            good, line = bdpt_agree(imgs["off"], imgs["light"], blocks=False)
            ok &= good and same
            print("  %-11s its light pass on the RT cores: the first map %s against %s photons, power %s; %s; "
                  "RT cores %.2f s   %s"
                  % ("", "%d" % ml[0] if ml else "?", "%d" % mo[0] if mo else "?",
                     "%+.4f%%" % (100.0 * (ml[1] - mo[1]) / max(abs(mo[1]), 1e-30)) if ml and mo else "?",
                     line.split(";")[0], times["light"], "ok" if good and same else "FAIL"))

    vcm = {k: v for k, v in vcm.items() if wanted(k)}
    if vcm:
        print("vcm:")
    for name, (scene, extra) in vcm.items():
        # Each route draws its light subpaths on its own, which its camera paths connect and merge to: a subpath a
        # rounding turns moves what it connects and merges -- U_meshes at seed 7, the light 0.017 % apart on merges
        # that light several pixels each, fireflies the rule does not single out. So the routes are held in law,
        # as B_sphcam's are: SEEDS renders each, the whole image's light and every block's.
        rows = {}
        for rt in ("on", "off"):
            got = light_over_seeds(exe, a.out, name, scene, rt, "U", extra, None,
                                   "[rtcores] mode-U passes trace on the RT cores", launched="mode-U passes",
                                   sized=lambda text, n=name: sized_for(
                                       n, text, "without", "without", "with" if "motion" in n else "without",
                                       family="VCM") and carried(n, text, None))
            if isinstance(got, str):
                print("  %-11s %s" % (name, got))
                ok = False
                break
            rows[rt] = got
        if len(rows) == 2:
            good, line = agree_in_law(rows["on"], rows["off"])
            ok &= good
            print("  %-11s %s (in law, %d seeds)   %s" % (name, line, SEEDS, "ok" if good else "FAIL"))

    fur = {}
    for name, opacity, coat in (("solid", "1", COAT), ("half", "0.5", COAT), ("pat", "pattern:op", COAT),
                                ("zero", "0", COAT), ("bare", "1", "")):
        fur[name] = os.path.join(a.out, "fur_%s.ftsl" % name)
        open(fur[name], "w", encoding="utf-8").write(fur_scene(opacity, coat))
    fur["far"] = os.path.join(a.out, "fur_far.ftsl")
    open(fur["far"], "w", encoding="utf-8").write(fur_scene("1", COAT, FAR))
    hair = [h for h in HAIR_CASES if wanted(h[0])]
    if hair:
        print("hair:")
    for name, (sa, ra), (sb, rb) in hair:
        la = light_over_seeds(exe, a.out, "fur_" + sa, fur[sa], ra,
                              sized=lambda text: sized_for("fur_" + sa, text, "without", "with"))
        lb = light_over_seeds(exe, a.out, "fur_" + sb, fur[sb], rb,
                              sized=lambda text: sized_for("fur_" + sb, text, "without", "with"))
        if isinstance(la, str) or isinstance(lb, str):
            print("  %-6s %s" % (name, la if isinstance(la, str) else lb))
            ok = False
            continue
        good, line = agree_in_law(la, lb)
        ok &= good
        print("  %-6s %s   %s" % (name, line, "ok" if good else "FAIL"))

    if wanted("refuse"):
        cav = os.path.join(a.out, "haircavity.ftsl")
        open(cav, "w", encoding="utf-8").write(HAIR_CAVITY.format(torus=torus, medium=""))
        on = run(exe, cav, os.path.join(a.out, "cavity_on.png"), ["-spp", "1", "-rtcores", "on"])
        auto = run(exe, cav, os.path.join(a.out, "cavity_auto.png"), ["-spp", "1", "-rtcores", "auto"])
        why = "a hair material's opacity reads `cavity`"
        refused = on.returncode != 0 and why in (on.stdout + on.stderr)
        fell = auto.returncode == 0 and "takes the CUDA walk: " + why in (auto.stdout + auto.stderr)
        print("refuse:  mode R: -rtcores on %s, -rtcores auto %s"
              % ("refused" if refused else "DID NOT REFUSE", "took the CUDA walk" if fell else "DID NOT FALL BACK"))
        ok &= refused and fell
        m_on = run(exe, cav, os.path.join(a.out, "cavity_M_on.png"), ["-n", "100000", "-spp", "1", "-rtcores", "on"],
                   mode="M")
        m_auto = run(exe, cav, os.path.join(a.out, "cavity_M_auto.png"),
                     ["-n", "100000", "-spp", "1", "-rtcores", "auto"], mode="M")
        m_text = m_on.stdout + m_on.stderr
        refused = m_on.returncode != 0 and "photon passes cannot trace this scene" in m_text and why in m_text
        fell = (m_auto.returncode == 0 and
                "photon passes take the CUDA kernel: " + why in (m_auto.stdout + m_auto.stderr))
        print("         mode M: -rtcores on %s, -rtcores auto %s"
              % ("refused" if refused else "DID NOT REFUSE", "took the CUDA kernel" if fell else "DID NOT FALL BACK"))
        ok &= refused and fell
        d_on = run(exe, cav, os.path.join(a.out, "cavity_D_on.png"), ["-spp", "1", "-rtcores", "on"], mode="D")
        d_auto = run(exe, cav, os.path.join(a.out, "cavity_D_auto.png"), ["-spp", "1", "-rtcores", "auto"], mode="D")
        d_text = d_on.stdout + d_on.stderr
        refusedD = d_on.returncode != 0 and "mode-D samples cannot trace this scene" in d_text and why in d_text
        fellD = (d_auto.returncode == 0 and
                 "mode-D samples take the CUDA kernel: " + why in (d_auto.stdout + d_auto.stderr))
        print("         mode D: -rtcores on %s, -rtcores auto %s"
              % ("refused" if refusedD else "DID NOT REFUSE", "took the CUDA kernel" if fellD else "DID NOT FALL BACK"))
        if not (refusedD and fellD):
            print("  (exit %d / %d)%s%s%s%s" % (d_on.returncode, d_auto.returncode, NL, d_text[-400:], NL,
                                               (d_auto.stdout + d_auto.stderr)[-400:]))
        ok &= refusedD and fellD
        j_on = run(exe, cav, os.path.join(a.out, "cavity_J_on.png"), ["-spp", "1", "-rtcores", "on"], mode="J")
        j_auto = run(exe, cav, os.path.join(a.out, "cavity_J_auto.png"), ["-spp", "1", "-rtcores", "auto"], mode="J")
        j_text = j_on.stdout + j_on.stderr
        refusedJ = j_on.returncode != 0 and "mode-J samples cannot trace this scene" in j_text and why in j_text
        fellJ = (j_auto.returncode == 0 and
                 "mode-J samples take the CUDA kernel: " + why in (j_auto.stdout + j_auto.stderr))
        print("         mode J: -rtcores on %s, -rtcores auto %s"
              % ("refused" if refusedJ else "DID NOT REFUSE", "took the CUDA kernel" if fellJ else "DID NOT FALL BACK"))
        if not (refusedJ and fellJ):
            print("  (exit %d / %d)%s%s%s%s" % (j_on.returncode, j_auto.returncode, NL, j_text[-400:], NL,
                                               (j_auto.stdout + j_auto.stderr)[-400:]))
        ok &= refusedJ and fellJ
        glow = os.path.join(a.out, "glowcavity.ftsl")
        open(glow, "w", encoding="utf-8").write(GLOW_CAVITY.format(torus=torus, medium=""))
        g_on = run(exe, glow, os.path.join(a.out, "glowcavity_on.png"), ["-spp", "1", "-rtcores", "on"])
        g_auto = run(exe, glow, os.path.join(a.out, "glowcavity_auto.png"), ["-spp", "1", "-rtcores", "auto"])
        gwhy = "a glowing primitive's emission reads `cavity`"
        refusedG = g_on.returncode != 0 and gwhy in (g_on.stdout + g_on.stderr)
        fellG = g_auto.returncode == 0 and "takes the CUDA walk: " + gwhy in (g_auto.stdout + g_auto.stderr)
        print("         mode R, a glow reading `cavity`: -rtcores on %s, -rtcores auto %s"
              % ("refused" if refusedG else "DID NOT REFUSE", "took the CUDA walk" if fellG else "DID NOT FALL BACK"))
        ok &= refusedG and fellG
        # A render whose RT cores' stack does not fit beside it where its CUDA kernels' smaller local memory does
        # (vramPreflight's step down): the card made to read as having room between the two (FTRACE_VRAMFREE; each
        # route's reservation off its [vram] line), -rtcores auto takes the CUDA kernels, says why, and renders on the
        # GPU. Mode D's and mode B's stacks are larger than their CUDA kernels'.
        box = scenes["box"][0]
        for fmode, fargs, froute in (("D", ["-spp", "1"], "mode-D samples"),
                                     ("B", ["-n", "100000"], "photon passes")):
            want = re.compile(r"mode-%s kernel wants ([\d.]+) GB local" % fmode)
            gb = {}
            for rt in ("on", "off"):
                r = run(exe, box, os.path.join(a.out, "fit_%s_%s.png" % (fmode, rt)), fargs + ["-rtcores", rt],
                        mode=fmode)
                m = want.search(r.stdout + r.stderr)
                gb[rt] = float(m.group(1)) if m else None
            if gb["on"] is None or gb["off"] is None or gb["on"] <= gb["off"] + 0.1:
                print("         mode %s whose stack does not fit: CANNOT TEST (the routes' reservations %s)"
                      % (fmode, gb))
                ok = False
                continue
            free = (gb["on"] + gb["off"]) / 2.0 + 0.25   # the headroom (kVramHeadroomBytes) beside either
            r = run(exe, box, os.path.join(a.out, "fit_%s.png" % fmode), fargs + ["-rtcores", "auto"],
                    {"FTRACE_VRAMFREE": "%.3f" % free}, mode=fmode)
            t = r.stdout + r.stderr
            m = want.search(t)
            fit = (r.returncode == 0
                   and re.search(r"\[vram\] the RT cores' stack \([\d.]+ GB\) does not fit beside this render: its "
                                 r"CUDA kernels' local memory \([\d.]+ GB\) takes it", t) is not None
                   and (froute + " take the CUDA kernel: the card holds the CUDA kernels' local memory beside the "
                        "render, not the RT cores' stack") in t
                   and m is not None and abs(float(m.group(1)) - gb["off"]) < 0.01
                   and "NOT ENOUGH FREE VRAM" not in t)
            print("         mode %s whose stack does not fit (%.2f GB, the CUDA kernels' %.2f, %.2f GB free): -rtcores "
                  "auto %s" % (fmode, gb["on"], gb["off"], free,
                               "took the CUDA kernels on the GPU" if fit else "DID NOT TAKE THE CUDA KERNELS"))
            if not fit:
                print("  (exit %d)%s%s" % (r.returncode, NL, t[-600:]))
            ok &= fit
        # A camera pass on the wavefront backend (-wavefront at one wavelength), which stays CUDA's.
        box = scenes["box"][0]
        wf = ["-n", "100000", "-wavefront", "-heroc", "1"]
        b_on = run(exe, box, os.path.join(a.out, "wavefront_B_on.png"), wf + ["-rtcores", "on"], mode="B")
        b_auto = run(exe, box, os.path.join(a.out, "wavefront_B_auto.png"), wf + ["-rtcores", "auto"], mode="B")
        b_text = b_on.stdout + b_on.stderr
        refused = b_on.returncode != 0 and "it runs on the wavefront backend" in b_text
        fell = (b_auto.returncode == 0 and "photon passes take the CUDA kernel: it runs on the wavefront backend"
                in (b_auto.stdout + b_auto.stderr))
        print("         mode B on the wavefront backend: -rtcores on %s, -rtcores auto %s"
              % ("refused" if refused else "DID NOT REFUSE", "took the CUDA kernel" if fell else "DID NOT FALL BACK"))
        # Mode B whose connections a least wave's overflow its queue (FTRACE_SPHQCAP): every wave on the RT cores
        # would be traced again for them, so -rtcores auto takes the CUDA kernel once a wave has measured them --
        # the image the CUDA kernel's.
        sph = scenes["sphere"][0]
        sq = {"FTRACE_SPHQCAP": "4096"}
        o_auto = run(exe, sph, os.path.join(a.out, "overflow_auto.png"), ["-n", "400000", "-rtcores", "auto"], sq,
                     mode="B")
        o_off = run(exe, sph, os.path.join(a.out, "overflow_off.png"), ["-n", "400000", "-rtcores", "off"], sq,
                    mode="B")
        o_text = o_auto.stdout + o_auto.stderr
        fellO = (o_auto.returncode == 0 and "failed on the RT cores" not in o_text and
                 re.search(r"photon passes take the CUDA kernel: its connections \([\d.]+ a photon\) would retrace "
                           r"each wave \d+ times on a queue of 4096", o_text))
        agreeO = None
        if fellO and o_off.returncode == 0:
            total, frac1, worst = compare_blocks(
                read_pfm(os.path.join(a.out, "overflow_off.pfm"), top_down=False).astype(np.float64),
                read_pfm(os.path.join(a.out, "overflow_auto.pfm"), top_down=False).astype(np.float64))
            agreeO = abs(total) <= 1e-4 and frac1 <= 0.02 and worst <= 0.03
        print("         mode B whose connections overflow its queue at every wave: -rtcores auto %s%s"
              % ("took the CUDA kernel" if fellO else "DID NOT FALL BACK",
                 "" if agreeO is None else (", the image the CUDA kernel's" if agreeO else ", THE IMAGE NOT ITS")))
        if not (fellO and agreeO):
            print("  (exit %d)%s%s" % (o_auto.returncode, NL, o_text[-400:]))
        ok &= bool(fellO and agreeO)
        if not (refused and fell):
            print("  (exit %d / %d)%s%s%s%s" % (b_on.returncode, b_auto.returncode, NL, b_text[-400:], NL,
                                               (b_auto.stdout + b_auto.stderr)[-400:]))
        ok &= refused and fell

    if wanted("fail"):
        box = scenes["box"][0]

        def failing(tag, n, rt, mode, extra, what="PHOTON"):
            r = run(exe, box, os.path.join(a.out, "fail_%s.png" % tag), extra + ["-rtcores", rt],
                    {"FTRACE_RTCORES_FAIL_%s_LAUNCH" % what: str(n)} if n else None, mode=mode)
            return r.returncode, r.stdout + r.stderr
        m_args = ["-n", "200000", "-spp", "1"]
        rc1, t1 = failing("M1", 1, "auto", "M", m_args)
        fell1 = rc1 == 0 and "warning: a photon pass failed on the RT cores" in t1
        rc2, t2 = failing("M2", 2, "auto", "M", m_args)
        failed2 = rc2 != 0 and "cannot finish on one route" in t2
        rc3, t3 = failing("Mon", 1, "on", "M", m_args)
        failed3 = rc3 != 0 and "-rtcores on: a photon pass failed on the RT cores" in t3
        # Few enough photons a pass that its first buffer holds them: one launch a pass, so the second is pass 2's.
        rc4, t4 = failing("S2", 2, "auto", "S", ["-n", "200000", "-spp", "3"])
        fell4 = rc4 == 0 and "warning: a photon pass failed on the RT cores" in t4
        print("fail:    mode M: the first launch under auto %s; the second %s; the first under -rtcores on %s"
              % ("fell back" if fell1 else "DID NOT FALL BACK", "failed the render" if failed2 else "DID NOT FAIL IT",
                 "failed it" if failed3 else "DID NOT FAIL IT"))
        print("         mode S: a later pass's first launch %s" % ("fell back" if fell4 else "DID NOT FALL BACK"))
        # Mode M's gathers (FTRACE_RTCORES_FAIL_GATHER_LAUNCH): enough samples for several launches. A gather's
        # launches are independent, so a later one's failure sends the rest to kGather too, and either way the
        # image is the clean render's (photon's thresholds).
        g_args = ["-n", "200000", "-spp", "16"]
        rc0, t0 = failing("G0", 0, "on", "M", g_args)
        clean = rc0 == 0 and "[rtcores] gathers trace on the RT cores" in t0
        rows = []
        for tag, n in (("G1", 1), ("G2", 2)):
            rc, t = failing(tag, n, "auto", "M", g_args, "GATHER")
            fell = rc == 0 and "warning: a gather failed on the RT cores" in t
            agree = None
            if fell and clean:
                total, frac1, frac5 = compare(
                    read_pfm(os.path.join(a.out, "fail_G0.pfm"), top_down=False).astype(np.float64),
                    read_pfm(os.path.join(a.out, "fail_%s.pfm" % tag), top_down=False).astype(np.float64))
                agree = abs(total) <= 1e-4 and frac1 <= 0.01 and frac5 <= 5e-4
            rows.append((bool(fell and agree), rc, t, "fell back" if fell else "DID NOT FALL BACK",
                         "" if agree is None else (", the image the clean render's" if agree
                                                   else ", THE IMAGE NOT THE CLEAN RENDER'S")))
        # Mode S's: a pass's visible points (its first launch), then its gather (its second) -- either failing
        # sends the session's later launches to the CUDA kernels, its image the clean session's; under -rtcores on
        # the first fails it.
        s_args = ["-spp", "3"]
        rcS0, tS0 = failing("S0", 0, "on", "S", s_args)
        cleanS = rcS0 == 0 and "[rtcores] visible points and gathers trace on the RT cores" in tS0
        for tag, n in (("SG1", 1), ("SG2", 2)):
            rc, t = failing(tag, n, "auto", "S", s_args, "GATHER")
            fell = rc == 0 and "warning: a visible-point pass or a gather failed on the RT cores" in t
            agree = None
            if fell and cleanS:
                total, frac1, frac5 = compare(
                    read_pfm(os.path.join(a.out, "fail_S0.pfm"), top_down=False).astype(np.float64),
                    read_pfm(os.path.join(a.out, "fail_%s.pfm" % tag), top_down=False).astype(np.float64))
                agree = abs(total) <= 1e-4 and frac1 <= 0.01 and frac5 <= 5e-4
            rows.append((bool(fell and agree and cleanS), rc, t, "fell back" if fell else "DID NOT FALL BACK",
                         "" if agree is None else (", the image the clean session's" if agree
                                                   else ", THE IMAGE NOT THE CLEAN SESSION'S")))
        if not cleanS:
            print("  the clean session (exit %d) did not run its pass on the RT cores:%s%s"
                  % (rcS0, NL, tS0[-600:]))
        # A camera pass's (mode B): its launch failing under auto sends it to the CUDA kernel, the image the clean
        # render's block by block.
        b_args = ["-n", "2000000"]
        rcB0, tB0 = failing("B0", 0, "on", "B", b_args)
        cleanB = rcB0 == 0 and "[rtcores] photon passes trace on the RT cores" in tB0
        rcB, tB = failing("B1", 1, "auto", "B", b_args)
        fellB = rcB == 0 and "warning: a photon pass failed on the RT cores" in tB
        agreeB = None
        if fellB and cleanB:
            total, frac1, worst = compare_blocks(
                read_pfm(os.path.join(a.out, "fail_B0.pfm"), top_down=False).astype(np.float64),
                read_pfm(os.path.join(a.out, "fail_B1.pfm"), top_down=False).astype(np.float64))
            agreeB = abs(total) <= 1e-4 and frac1 <= 0.02 and worst <= 0.03
        rows.append((bool(fellB and agreeB and cleanB), rcB, tB, "fell back" if fellB else "DID NOT FALL BACK",
                     "" if agreeB is None else (", the image the clean render's" if agreeB
                                                else ", THE IMAGE NOT THE CLEAN RENDER'S")))
        # ...and a later one (a -time render's second batch, through the render's one route): the batches after it
        # take the CUDA kernel and the render finishes -- a camera pass's launches are each their own, where a
        # deposit's refuse to mix.
        failing("Bwarm", 0, "on", "B", ["-n", "10000"])   # the programs compiled: -time 3 is then several batches
        rcB2, tB2 = failing("B2", 2, "auto", "B", ["-time", "3"])
        fellB2 = (rcB2 == 0 and "warning: a photon pass failed on the RT cores" in tB2 and
                  "cannot finish on one route" not in tB2)
        rows.append((fellB2, rcB2, tB2, "fell back" if fellB2 else "DID NOT FALL BACK", ""))
        # ...and a replay's (a wave whose queue turned connections away, traced again for them: FTRACE_SPHQCAP holds
        # few, so the second launch is the first wave's replay): the CUDA kernel finishes the replay, connecting
        # inline what its queue turns away, and the render's rest -- the image a clean render's on the RT cores.
        sq = {"FTRACE_SPHQCAP": "4096"}
        rR0 = run(exe, scenes["sphere"][0], os.path.join(a.out, "fail_BR0.png"), ["-n", "200000", "-rtcores", "on"],
                  sq, mode="B")
        rR = run(exe, scenes["sphere"][0], os.path.join(a.out, "fail_BR.png"), ["-n", "200000", "-rtcores", "auto"],
                 dict(sq, FTRACE_RTCORES_FAIL_PHOTON_LAUNCH="2"), mode="B")
        tR = rR.stdout + rR.stderr
        fellR = (rR.returncode == 0 and "warning: a photon pass failed on the RT cores" in tR and
                 "a replay of a wave's connections failed on the RT cores: the CUDA kernel finishes it" in tR)
        agreeR = None
        if fellR and rR0.returncode == 0:
            total, frac1, worst = compare_blocks(
                read_pfm(os.path.join(a.out, "fail_BR0.pfm"), top_down=False).astype(np.float64),
                read_pfm(os.path.join(a.out, "fail_BR.pfm"), top_down=False).astype(np.float64))
            agreeR = abs(total) <= 1e-4 and frac1 <= 0.02 and worst <= 0.03
        rows.append((bool(fellR and agreeR), rR.returncode, tR, "fell back" if fellR else "DID NOT FALL BACK",
                     "" if agreeR is None else (", the image the clean render's" if agreeR
                                                else ", THE IMAGE NOT THE CLEAN RENDER'S")))
        rcS1, tS1 = failing("Son", 1, "on", "S", s_args, "GATHER")
        failedS = rcS1 != 0 and "-rtcores on: a visible-point pass or a gather failed on the RT cores" in tS1
        rc5, t5 = failing("Gon", 1, "on", "M", g_args, "GATHER")
        failed5 = rc5 != 0 and "-rtcores on: a gather failed on the RT cores" in t5
        print("         mode M's gathers: the first launch under auto %s%s; the second %s%s; the first under "
              "-rtcores on %s" % (rows[0][3], rows[0][4], rows[1][3], rows[1][4],
                                  "failed it" if failed5 else "DID NOT FAIL IT"))
        print("         mode S's: a pass's visible points under auto %s%s; its gather %s%s; the first under -rtcores "
              "on %s" % (rows[2][3], rows[2][4], rows[3][3], rows[3][4], "failed it" if failedS else "DID NOT FAIL IT"))
        print("         mode B: its launch under auto %s%s; a later batch's %s; a replay's %s%s"
              % (rows[4][3], rows[4][4], rows[5][3], rows[6][3], rows[6][4]))
        # Mode D's (FTRACE_RTCORES_FAIL_BDPT_LAUNCH): its first or its second launch failing under auto sends the
        # render's launches from there to kBdptT -- the same samples, the image the clean render's; under -rtcores on
        # the first fails it.
        dA = ["-spp", "16"]
        rcD0, tD0 = failing("D0", 0, "on", "D", dA)
        cleanD = rcD0 == 0 and "[rtcores] mode-D samples trace on the RT cores" in tD0
        rowsD = []
        for tag, n in (("D1", 1), ("D2", 2)):
            rc, t = failing(tag, n, "auto", "D", dA, "BDPT")
            fell = rc == 0 and "warning: a mode-D launch failed on the RT cores" in t
            agree = None
            if fell and cleanD:
                agree, _ = bdpt_agree(
                    read_pfm(os.path.join(a.out, "fail_D0.pfm"), top_down=False).astype(np.float64),
                    read_pfm(os.path.join(a.out, "fail_%s.pfm" % tag), top_down=False).astype(np.float64))
            rowsD.append((bool(fell and agree), rc, t, "fell back" if fell else "DID NOT FALL BACK",
                          "" if agree is None else (", the image the clean render's" if agree
                                                    else ", THE IMAGE NOT THE CLEAN RENDER'S")))
        rcDon, tDon = failing("Don", 1, "on", "D", dA, "BDPT")
        failedD = rcDon != 0 and "-rtcores on: a mode-D launch failed on the RT cores" in tDon
        print("         mode D: the first launch under auto %s%s; the second %s%s; the first under -rtcores on %s"
              % (rowsD[0][3], rowsD[0][4], rowsD[1][3], rowsD[1][4], "failed it" if failedD else "DID NOT FAIL IT"))
        if not cleanD:
            print("  the clean mode-D render (exit %d) did not trace on the RT cores:%s%s" % (rcD0, NL, tD0[-600:]))
        rows += rowsD
        # Mode J's the same (its queues' kernels between the launches), its first launch its first surface map's light
        # pass and the third one after samples traced on the RT cores: what falls back draws its later maps on the
        # CUDA kernel, the clean render on the RT cores, so the images agree as a run whose light pass took the RT
        # cores does (bdpt_agree without the blocks). Under
        # -rtcores on the failure throws through the render's queues, whose freeing a one-shot process cannot show:
        # tools/check_rt_fail_frees.py holds it.
        jA = ["-spp", "8", "-beamepochs", "2"]
        rcJ0, tJ0 = failing("J0", 0, "on", "J", jA)
        cleanJ = rcJ0 == 0 and "[rtcores] mode-J samples trace on the RT cores" in tJ0
        rowsJ = []
        for tag, n in (("J1", 1), ("J2", 2), ("J3", 3)):
            rc, t = failing(tag, n, "auto", "J", jA, "BDPT")
            fell = rc == 0 and "warning: a mode-J launch failed on the RT cores" in t
            agree = None
            if fell and cleanJ:
                agree, _ = bdpt_agree(
                    read_pfm(os.path.join(a.out, "fail_J0.pfm"), top_down=False).astype(np.float64),
                    read_pfm(os.path.join(a.out, "fail_%s.pfm" % tag), top_down=False).astype(np.float64),
                    blocks=False)
            rowsJ.append((bool(fell and agree), rc, t, "fell back" if fell else "DID NOT FALL BACK",
                          "" if agree is None else (", the image the clean render's" if agree
                                                    else ", THE IMAGE NOT THE CLEAN RENDER'S")))
        rcJon, tJon = failing("Jon", 1, "on", "J", jA, "BDPT")
        failedJ = rcJon != 0 and "-rtcores on: a mode-J launch failed on the RT cores" in tJon
        print("         mode J: the first launch under auto %s%s; the second %s%s; the third %s%s; the first under "
              "-rtcores on %s" % (rowsJ[0][3], rowsJ[0][4], rowsJ[1][3], rowsJ[1][4], rowsJ[2][3], rowsJ[2][4],
                                  "failed it" if failedJ else "DID NOT FAIL IT"))
        if not cleanJ:
            print("  the clean mode-J render (exit %d) did not trace on the RT cores:%s%s" % (rcJ0, NL, tJ0[-600:]))
        rows += rowsJ
        # Mode U's (FTRACE_RTCORES_FAIL_VCM_LAUNCH), at one sample -- one pass: its first launch (the pass's light
        # subpaths) failing under auto sends the session to its CUDA kernels, the image a render on them alone has
        # (-rtcores off); its second (the pass's first wave of camera paths) leaves its light subpaths the RT
        # cores', the image the clean render's, whose subpaths they are, as the samples' routes agree over one
        # map (bdpt_agree). Under -rtcores on the first fails it.
        uA = ["-spp", "1"]
        rcU0, tU0 = failing("U0", 0, "on", "U", uA)
        rcUoff, _ = failing("Uoff", 0, "off", "U", uA)
        cleanU = rcU0 == 0 and rcUoff == 0 and "[rtcores] mode-U passes trace on the RT cores" in tU0
        rowsU = []
        for tag, n, ref in (("U1", 1, "Uoff"), ("U2", 2, "U0")):
            rc, t = failing(tag, n, "auto", "U", uA, "VCM")
            fell = rc == 0 and "warning: a mode-U pass failed on the RT cores" in t
            agree = None
            if fell and cleanU:
                agree, _ = bdpt_agree(
                    read_pfm(os.path.join(a.out, "fail_%s.pfm" % ref), top_down=False).astype(np.float64),
                    read_pfm(os.path.join(a.out, "fail_%s.pfm" % tag), top_down=False).astype(np.float64))
            rowsU.append((bool(fell and agree), rc, t, "fell back" if fell else "DID NOT FALL BACK",
                          "" if agree is None else (", the image %s" % ("the CUDA kernels'" if ref == "Uoff"
                                                                       else "the clean render's") if agree
                                                    else ", THE IMAGE NOT THE %s'S" % ref.upper())))
        rcUon, tUon = failing("Uon", 1, "on", "U", uA, "VCM")
        failedU = rcUon != 0 and "-rtcores on: a mode-U pass failed on the RT cores" in tUon
        print("         mode U: the first launch under auto %s%s; the second %s%s; the first under -rtcores on %s"
              % (rowsU[0][3], rowsU[0][4], rowsU[1][3], rowsU[1][4], "failed it" if failedU else "DID NOT FAIL IT"))
        if not cleanU:
            print("  the clean mode-U render (exit %d) did not trace on the RT cores:%s%s" % (rcU0, NL, tU0[-600:]))
        rows += rowsU
        if not cleanB:
            print("  the clean mode-B render (exit %d) did not trace on the RT cores:%s%s" % (rcB0, NL, tB0[-600:]))
        if not clean:
            print("  the clean render (exit %d) did not gather on the RT cores:%s%s" % (rc0, NL, t0[-600:]))
        checks = [(fell1, rc1, t1), (failed2, rc2, t2), (failed3, rc3, t3), (fell4, rc4, t4)]
        checks += [(r[0], r[1], r[2]) for r in rows] + [(failed5, rc5, t5), (failedS, rcS1, tS1),
                                                         (failedD, rcDon, tDon), (failedJ, rcJon, tJon),
                                                         (failedU, rcUon, tUon)]
        for good, rc, text in checks:
            if not good:
                print("  (exit %d)%s%s" % (rc, NL, text[-600:]))
        ok &= bool(clean and cleanS and cleanB and cleanD and cleanJ and cleanU and all(c[0] for c in checks))
    for miss in RESERVE_MISSES:
        print("reserved more than weighed: " + miss)
    ok &= not RESERVE_MISSES
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
