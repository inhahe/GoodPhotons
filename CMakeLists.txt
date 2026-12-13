# 3.23 for the OptiX programs' file set (FILE_SET, below), and DEPFILE under Visual Studio's generators (3.21). The
# policies stay as 3.20 set them, under which the build's flags were settled and its output checked bit for bit;
# a newer one it wants, it names (CMP0154).
cmake_minimum_required(VERSION 3.23)
cmake_policy(VERSION 3.20)
project(forward_raytracer LANGUAGES CXX C)   # C for the vendored ufbx.c (FBX loader)
# A target's generated files are its own (CMake 3.28): so ftrace's compiles need not wait for the OptiX
# programs, which a target of their own makes (ftrace_optix_programs, below).
if(POLICY CMP0154)
    cmake_policy(SET CMP0154 NEW)
endif()

# --- Version -----------------------------------------------------------------
# The repo-root VERSION file is the single source of truth (release.bat tags
# v<VERSION>). Bake it into the binary too, so a built ftrace.exe can say which
# version it is (`ftrace -version`) instead of being anonymous. CONFIGURE_DEPENDS
# semantics: touching VERSION re-runs CMake, so the define never goes stale.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${CMAKE_CURRENT_SOURCE_DIR}/VERSION")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" FTRACE_VERSION_RAW)
string(STRIP "${FTRACE_VERSION_RAW}" FTRACE_VERSION)
message(STATUS "ftrace version: ${FTRACE_VERSION}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Put binaries in build/bin regardless of generator/config
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/bin")
endforeach()

if(MSVC)
    # C++ only: passing these MSVC flags to nvcc directly makes it mis-parse the
    # command line, so scope them to the CXX compile with a generator expression.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>
                        $<$<COMPILE_LANGUAGE:CXX>:/permissive->
                        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
                        $<$<COMPILE_LANGUAGE:CXX>:/bigobj>)
    # /bigobj: a COFF object file may hold only 65,279 sections, and main.cpp had reached
    # that ceiling by 0.215.0 -- the mode-J template instantiation of gatherPhotonBeamsW was
    # merely the straw that broke it (`error C1128: number of sections exceeded object file
    # format limit`). Every COMDAT -- each inline function, each template instantiation, each
    # string literal -- costs a section, and main.cpp transitively includes essentially the
    # whole renderer, so the count only ever goes up. /bigobj raises the limit to 2^32 and
    # costs nothing but a slightly larger .obj; it changes no generated code. Applied to all
    # C++ TUs rather than just main.cpp because viewer_gui.cpp pulls in the same headers and
    # is the next one that would hit the wall.
    # Fast math is NOT enabled: physical correctness matters more than speed for now.
    # A printf whose format string its arguments do not match -- too few (C4473), too many (C4474),
    # the wrong type (C4477) -- reads what was never passed: an error, not a warning. So is a name that
    # hides another -- a local hiding a local (C4456), a parameter (C4457), a class member (C4458) or a
    # global (C4459) -- which an edit moving a use across a brace gets silently wrong. A header included
    # in angle brackets (the CRT, the Windows SDK, the CUDA toolkit) is external, its warnings off, so
    # neither the code the project does not own nor a toolkit upgrade can fail the build. The CUDA
    # units' host pass takes the same flags through -Xcompiler, below.
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/we4473>
                        $<$<COMPILE_LANGUAGE:CXX>:/we4474>
                        $<$<COMPILE_LANGUAGE:CXX>:/we4477>
                        $<$<COMPILE_LANGUAGE:CXX>:/we4456>
                        $<$<COMPILE_LANGUAGE:CXX>:/we4457>
                        $<$<COMPILE_LANGUAGE:CXX>:/we4458>
                        $<$<COMPILE_LANGUAGE:CXX>:/we4459>
                        $<$<COMPILE_LANGUAGE:CXX>:/external:anglebrackets>
                        $<$<COMPILE_LANGUAGE:CXX>:/external:W0>)
    # Two that only bury the rest: the CRT's "use the _s variant" for getenv / fopen / sscanf (C4996),
    # and a struct padded to the alignment it asks for (C4324, which is the point of the alignas).
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/wd4324>)
endif()

add_executable(ftrace
    src/main.cpp
    src/stb_image_impl.cpp   # compiles vendored stb_image (texture load) + stb_image_write (PNG/JPG output) once
    src/livewindow.cpp       # -window live-preview OS window (Win32 GDI; no-op stub off Windows)
    src/oidn_rt.cpp          # -oidn: loads Intel Open Image Denoise at run time (keeps <windows.h> out of main.cpp)
    src/vdbgrid.cpp          # confines vendored NanoVDB.h to one TU; bakes .nvdb -> dense fog grid
    src/vdb_openvdb.cpp      # native OpenVDB .vdb reader (no OpenVDB/NanoVDB dep); bakes .vdb -> dense fog grid
    src/third_party/lz4.c    # vendored single-file LZ4 (BSD) for blosc LZ4 decode in the .vdb reader
    src/fbx_load.cpp         # FBX mesh loader (bridge over vendored ufbx); confines ufbx.h to one TU
    src/third_party/ufbx.c   # vendored single-file FBX parser (MIT / public-domain), compiled as C
    src/gpda/tokenized.cpp        # vendored GPDA parser engine (J3c grammar-validation shim)
    src/gpda/ftsl_scene.gen.cpp   # GENERATED (loom.grammar.emit_cpp): shared .ftsl grammar graph + lexer table
    src/viewer_gui.cpp            # -viewer: loom native viewer host (Dear ImGui + Win32/D3D11)
    # --- vendored Dear ImGui core + Win32/D3D11 backends (the -viewer GUI) ---
    src/third_party/imgui/imgui.cpp
    src/third_party/imgui/imgui_draw.cpp
    src/third_party/imgui/imgui_tables.cpp
    src/third_party/imgui/imgui_widgets.cpp
    src/third_party/imgui/backends/imgui_impl_win32.cpp
    src/third_party/imgui/backends/imgui_impl_dx11.cpp
    # --- vendored ImPlot (F3 strip charts), built on ImGui ---
    src/third_party/implot/implot.cpp
    src/third_party/implot/implot_items.cpp
    # --- vendored imnodes (F5 modulator-DAG panel), built on ImGui ---
    src/third_party/imnodes/imnodes.cpp
)
target_include_directories(ftrace PRIVATE src src/gpda src/third_party/imgui src/third_party/implot src/third_party/imnodes)
# The version string lives in ONE tiny translation unit, so a VERSION bump -- this project
# bumps on every observable change -- recompiles version.cpp and relinks, where a target-wide
# definition would dirty every TU, the CUDA ones included.
target_sources(ftrace PRIVATE src/version.cpp)
# The process code page is UTF-8 (src/ftrace.manifest), so any path can be named on the command
# line and in a scene. MSVC's linker merges a .manifest source into the embedded manifest.
if(MSVC)
    target_sources(ftrace PRIVATE src/ftrace.manifest)
endif()
set_source_files_properties(src/version.cpp PROPERTIES
    COMPILE_DEFINITIONS "FTRACE_VERSION=\"${FTRACE_VERSION}\"")
# Under Visual Studio's generator the host TUs compile in parallel only by /MP: MSBuild's CL task
# runs one cl.exe over the dirty items. (Ninja, which build.bat uses, runs a cl.exe a TU, all at
# once, and wants no /MP.)
if(MSVC AND CMAKE_GENERATOR MATCHES "Visual Studio")
    target_compile_options(ftrace PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/MP>)
endif()

# The vendored GPDA engine + generated grammar are third-party/generated code;
# don't hold them to ftrace's /W4 /permissive- bar (keeps the build-warning
# signal about our own code).
if(MSVC)
    set_source_files_properties(
        src/gpda/tokenized.cpp src/gpda/ftsl_scene.gen.cpp src/third_party/lz4.c
        src/third_party/imgui/imgui.cpp src/third_party/imgui/imgui_draw.cpp
        src/third_party/imgui/imgui_tables.cpp src/third_party/imgui/imgui_widgets.cpp
        src/third_party/imgui/backends/imgui_impl_win32.cpp
        src/third_party/imgui/backends/imgui_impl_dx11.cpp
        src/third_party/implot/implot.cpp src/third_party/implot/implot_items.cpp
        src/third_party/imnodes/imnodes.cpp
        PROPERTIES COMPILE_OPTIONS "/W0")
endif()

# The -viewer GUI links Direct3D 11 (+ DXGI). These import libs ship with the
# Windows SDK, so no extra dependency — just name them on Windows.
if(WIN32)
    target_link_libraries(ftrace PRIVATE d3d11 dxgi d3dcompiler dwmapi)
endif()

# --- Optional CUDA backend (GPU forward light tracer, model B) ---------------
# If a CUDA toolkit is present, compile src/render_cuda.cu (by nvcc) into ftrace
# and define HAVE_CUDA so main.cpp exposes the -device gpu path. Without CUDA the
# renderer builds and runs exactly as before (CPU-only), so CUDA is not required.
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    # Which GPU architectures to build device code for. This is what makes the
    # binary portable across NVIDIA GPUs rather than baked to one card:
    #   native     (default) — build only for the GPU present in THIS machine.
    #                Fast local builds; ideal when you run where you build. Requires
    #                a visible CUDA GPU at configure time.
    #   all-major  — a redistributable fat binary: one cubin per major arch PLUS
    #                forward-compatible PTX, so even GPUs newer than this toolkit
    #                knows about JIT-compile at load. Use this to ship to others.
    #   all        — every arch the toolkit supports (largest/slowest build).
    #   "75;86;89" — an explicit semicolon list of compute capabilities.
    # Override at configure time, e.g.  -DFTRACE_CUDA_ARCH=all-major
    set(FTRACE_CUDA_ARCH "native" CACHE STRING
        "CUDA architectures to build (native | all-major | all | semicolon list)")

    # Device transport precision. Consumer GeForce GPUs run FP64 at ~1/64 the FP32
    # rate, so by default the megakernel computes geometry/BRDF/spectral math in
    # float and accumulates the film/energy in double (mixed precision). Set OFF for
    # a full-FP64 device path (bit-closer to the CPU reference, far slower on GeForce;
    # useful on datacenter cards or for precision debugging). The CPU renderer is
    # always double and remains the ground-truth regardless of this switch.
    option(FTRACE_GPU_FP32 "Compute GPU transport in float (mixed precision)" ON)

    target_sources(ftrace PRIVATE src/render_cuda.cu src/render_cuda_bdpt.cu src/render_cuda_jsurf.cu
                                  src/raster_cuda.cu)
    # The launch-bounded kernels compile in units of their own, each under -maxrregcount at its
    # bounds, so every helper ptxas compiles out of line there fits them: under separate
    # compilation ptxas does not hold such a helper to its callers' bounds, and the device link
    # refuses a kernel calling one that takes more (render_cuda_dev.cuh says more). kBdptT's
    # __launch_bounds__(128, 3) allow 168 registers, kJSurfLightT's (128, 4) 128.
    set_source_files_properties(src/render_cuda_bdpt.cu PROPERTIES COMPILE_OPTIONS "-maxrregcount=168")
    set_source_files_properties(src/render_cuda_jsurf.cu PROPERTIES COMPILE_OPTIONS "-maxrregcount=128")

    # Header dependencies for the .cu TUs under Visual Studio's generator — DO NOT REMOVE.
    #
    # MSBuild's CudaCompile task does not scan #includes, so a header edit leaves the .cu
    # objects stale AND (because the .cu TUs share headers with the C++ ones) can leave the
    # linker holding a stale COMDAT of an inline function you just changed. OBJECT_DEPENDS
    # does not help — the VS generator emits CudaCompile items with no metadata. Instead a
    # pre-build step bumps the mtime of any .cu older than the headers, which is the one
    # signal CudaCompile does honour. Full rationale in cmake/touch_stale_cu.cmake.
    # Ninja needs none: it reads the headers each .cu includes from nvcc's own depfile. Nor
    # could any other generator have it: they run a PRE_BUILD step after the compile, where
    # the touch would only make the next build compile every .cu again.
    if(CMAKE_GENERATOR MATCHES "Visual Studio")
        add_custom_command(TARGET ftrace PRE_BUILD
            COMMAND "${CMAKE_COMMAND}" "-DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}/src" "-DSKIP=optix_trace_dev.cu;optix_render_dev.cu"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/touch_stale_cu.cmake"
            COMMENT "Checking .cu header dependencies (MSBuild CudaCompile does not)")
    endif()

    target_compile_definitions(ftrace PRIVATE HAVE_CUDA=1)
    # OptiX's temporal denoiser (`-denoise-shot optix`, ROADMAP 11 stage D). OptiX itself is in the
    # display driver; building against it needs only NVIDIA's headers (github.com/NVIDIA/optix-dev),
    # fetched into external/optix-dev and not vendored -- their licence lets binaries built with
    # them be redistributed, not the headers. Found there (or at FTRACE_OPTIX_INCLUDE), the denoiser
    # is built in; absent, ftrace builds without it and says so when asked for it.
    set(FTRACE_OPTIX_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/external/optix-dev/include" CACHE PATH
        "OptiX headers (optix.h), for -denoise-shot optix")
    if(EXISTS "${FTRACE_OPTIX_INCLUDE}/optix.h")
        target_sources(ftrace PRIVATE src/optix_core.cpp src/optix_denoise.cpp src/optix_trace.cpp
                                      src/optix_bench.cpp)
        target_include_directories(ftrace PRIVATE "${FTRACE_OPTIX_INCLUDE}"
                                                  ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_compile_definitions(ftrace PRIVATE HAVE_OPTIX=1)
        # The OptiX tracer's device programs (optix_trace.h) are not ftrace's CUDA code: nvcc compiles
        # them to OptiX-IR, which is embedded in the executable and compiled by the driver's OptiX for
        # the card it meets, when first used. compute_75 (Turing, the first RT cores), so one binary
        # serves every RTX card.
        # The OptiX programs carry nvcc's line info (-lineinfo) only when asked: OptiX's compiler reads it, at every
        # debug level, so with it a line moved in any header they include moves the last bits of some results, and
        # now and then a sample's path, which tools/check_bitid.py then reports. A build chasing a fault in them, for
        # compute-sanitizer or a profiler to name its source line, turns it on.
        option(FTRACE_OPTIX_LINEINFO "OptiX programs with nvcc's line info, for a fault's or profile's source line" OFF)
        set(FTRACE_OPTIX_LINEINFO_FLAG)
        if(FTRACE_OPTIX_LINEINFO)
            set(FTRACE_OPTIX_LINEINFO_FLAG -lineinfo)
            # The option is cached: a build directory configured with it keeps it until it is turned off.
            message(STATUS "OptiX programs with line info (FTRACE_OPTIX_LINEINFO): the RT cores' output moves "
                           "with any line moved in a header they include, which check_bitid reports")
        endif()
        # The OptiX programs' nvcc runs (22: the modules, the call graphs, the tracer's) share a pool sized to the
        # machine's memory, so a smaller one than this project's (62 GB) does not run out of it with every one at
        # once. Measured 2026-12-12: an OptiX run takes up to 1.7 GB (VCM's programs for motion, the largest), a
        # CUDA unit up to 2.05 GB, the host units' compiles some 3 GB at once. So what runs outside the pool is kept
        # -- 4 GB for the system, 4 x 2.05 GB for the CUDA units, 3 GB for the host units -- and the pool takes
        # 2 GB a run of the rest. Ninja's alone; another generator ignores it.
        cmake_host_system_information(RESULT FTRACE_MEM_MIB QUERY TOTAL_PHYSICAL_MEMORY)
        math(EXPR FTRACE_NVCC_JOBS "(${FTRACE_MEM_MIB} - 4096 - 4 * 2100 - 3072) / 2048")
        if(FTRACE_NVCC_JOBS LESS 1)
            set(FTRACE_NVCC_JOBS 1)
        endif()
        set_property(GLOBAL APPEND PROPERTY JOB_POOLS ftrace_nvcc=${FTRACE_NVCC_JOBS})
        set(FTRACE_OPTIX_IR "${CMAKE_CURRENT_BINARY_DIR}/optix_trace_dev.optixir")
        set(FTRACE_OPTIX_IR_CPP "${CMAKE_CURRENT_BINARY_DIR}/optix_trace_dev_ir.cpp")
        add_custom_command(OUTPUT "${FTRACE_OPTIX_IR}"
            COMMAND "${CMAKE_CUDA_COMPILER}" -optix-ir -arch=compute_75 -std=c++17 ${FTRACE_OPTIX_LINEINFO_FLAG}
                    -ccbin "${CMAKE_CXX_COMPILER}"
                    -I "${FTRACE_OPTIX_INCLUDE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/src"
                    -MD -MT "${FTRACE_OPTIX_IR}" -MF "${FTRACE_OPTIX_IR}.d"
                    -o "${FTRACE_OPTIX_IR}" "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_trace_dev.cu"
            DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_trace_dev.cu"
            DEPFILE "${FTRACE_OPTIX_IR}.d"
            JOB_POOL ftrace_nvcc
            COMMENT "OptiX-IR of src/optix_trace_dev.cu"
            VERBATIM)
        add_custom_command(OUTPUT "${FTRACE_OPTIX_IR_CPP}"
            COMMAND "${CMAKE_COMMAND}" "-DIN=${FTRACE_OPTIX_IR}" "-DOUT=${FTRACE_OPTIX_IR_CPP}"
                    -DSYM=ftraceOptixTraceIr -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake"
            DEPENDS "${FTRACE_OPTIX_IR}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_binary.cmake"
            COMMENT "Embedding the OptiX tracer's programs"
            VERBATIM)
        # The OptiX programs -- this tracer's, and the render build's below with optix_render.cpp, which includes
        # their call graphs -- are made in a target of their own, whose objects ftrace links. Under Ninja a target's
        # every compile waits for the custom commands that make its own sources, as one might write a header the
        # others include: in ftrace that held the host and CUDA units back until the last of the 22 nvcc runs had
        # finished. A dependency's generated files hold back nothing of the target that links it where they are
        # private (CMP0154, above; the target lists them in a file set), so the two halves compile at once. Its
        # units compile as ftrace's do: the same include directories, definitions and options, ftrace's own.
        add_library(ftrace_optix_programs OBJECT "${FTRACE_OPTIX_IR_CPP}")
        target_include_directories(ftrace_optix_programs PRIVATE $<TARGET_PROPERTY:ftrace,INCLUDE_DIRECTORIES>)
        target_compile_definitions(ftrace_optix_programs PRIVATE $<TARGET_PROPERTY:ftrace,COMPILE_DEFINITIONS>)
        target_compile_options(ftrace_optix_programs PRIVATE $<TARGET_PROPERTY:ftrace,COMPILE_OPTIONS>)
        target_link_libraries(ftrace PRIVATE ftrace_optix_programs)
        # The OptiX render build (optix_render_dev.cu, optix_render.h): the renderer's device code compiled a
        # second time, as OptiX programs. Relocatable, so a device global it reads but does not define stays an
        # unresolved extern, which optixModuleCreate refuses; the same defines as the CUDA units. Each command
        # depends on the headers its compile read, from the depfile nvcc writes beside its output (-MD), so a
        # change to a header the device code does not include (ftsl.h, say) compiles none of them.
        if(FTRACE_GPU_FP32)
            set(FTRACE_OPTIX_FP32 -DFTRACE_GPU_FP32=1)
        else()
            set(FTRACE_OPTIX_FP32 -DFTRACE_GPU_FP32=0)
        endif()
        # Its pipeline's stack is sized by the deepest chain of direct calls (optix_render.cpp), whose graph
        # tools/optix_dc_graph.py reads from the same unit's PTX into optix_render_<family>_graph.h: so it needs
        # Python.
        # It is built in the float configuration alone: OptiX traces in float, where the FP64 one is the host's
        # exact twin.
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND AND FTRACE_GPU_FP32)
            set(FTRACE_OPTIX_RENDER_FLAGS -rdc=true -arch=compute_75 -std=c++20 ${FTRACE_OPTIX_LINEINFO_FLAG}
                -ccbin "${CMAKE_CXX_COMPILER}"
                -DHAVE_CUDA=1 -DHAVE_OPTIX=1 ${FTRACE_OPTIX_FP32} -DNDEBUG
                -I "${FTRACE_OPTIX_INCLUDE}" -I "${CMAKE_CURRENT_SOURCE_DIR}/src"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/src/gpda")
            if(MSVC)   # as the CUDA units have it (CCCL needs MSVC's conforming preprocessor)
                list(APPEND FTRACE_OPTIX_RENDER_FLAGS -Xcompiler=/Zc:preprocessor)
            endif()
            if(WIN32)
                list(APPEND FTRACE_OPTIX_RENDER_FLAGS -D_WINDOWS -DWIN32)
            endif()
            set(FTRACE_OPTIX_RENDER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_render_dev.cu")
            # A module a family of programs (FT_OT_FAMILY, optix_render_dc.h: the backward walk's, mode R's; the
            # forward trace's, the photon passes'; the gathers, mode M's camera side and mode S's; BDPT's, modes
            # D's and J's; VCM's, mode U's) and variant: the programs for a scene that holds still, whose path's
            # time is the instant (every branch on a time compiled out), and those for one that moves
            # (FT_OT_MOTION: the path's time a launch index's), each loaded only when a render first wants it.
            # Embedded as ftraceOptix<Family>[Motion]Ir (optix_render.cpp).
            set(FTRACE_OPTIX_RENDER_GENERATED)   # each module embedded, as a .cpp
            set(FTRACE_OPTIX_RENDER_GRAPHS)      # each family's direct-call graph, optix_render.cpp's header
            foreach(family backward forward gather bdpt vcm)
                string(TOUPPER "${family}" FAMILY_UPPER)
                string(SUBSTRING "${FAMILY_UPPER}" 0 1 family_initial)
                string(SUBSTRING "${family}" 1 -1 family_rest)
                set(family_sym "${family_initial}${family_rest}")
                if(family STREQUAL "forward")   # FT_OT_FAMILY_FORWARD, optix_render_dc.h
                    set(family_flags -DFT_OT_FAMILY=1)
                elseif(family STREQUAL "gather")   # FT_OT_FAMILY_GATHER
                    set(family_flags -DFT_OT_FAMILY=2)
                elseif(family STREQUAL "bdpt")   # FT_OT_FAMILY_BDPT
                    set(family_flags -DFT_OT_FAMILY=3)
                elseif(family STREQUAL "vcm")   # FT_OT_FAMILY_VCM
                    set(family_flags -DFT_OT_FAMILY=4)
                else()
                    set(family_flags -DFT_OT_FAMILY=0)
                endif()
                # A family split by reach (FT_OT_FAMILY_SPLITS, optix_render_dc.h) is a module a part: Name=reach
                # (FT_OT_PART, an FT_OT_REACH_* name, which optix_reach.h gives its value; optix_render.cpp's
                # kBdptPartReaches lists the same), the base's embedded under the family's own name. Any other is one
                # module, every program in it.
                if(family STREQUAL "bdpt")
                    set(family_parts "Base=FT_OT_REACH_NONE" "Deep=FT_OT_REACH_DEEP" "Merge=FT_OT_REACH_MERGE"
                                     "MergeDeep=FT_OT_REACH_MERGE_DEEP")
                else()
                    set(family_parts "Base")
                endif()
                foreach(variant still motion)
                    if(variant STREQUAL "motion")
                        set(variant_flags -DFT_OT_MOTION=1)
                        set(variant_suffix "_motion")
                        set(variant_sym "Motion")
                        set(variant_says ", for motion")
                    else()
                        set(variant_flags)
                        set(variant_suffix "")
                        set(variant_sym "")
                        set(variant_says "")
                    endif()
                    foreach(part ${family_parts})
                        string(REPLACE "=" ";" part_kv "${part}")
                        list(GET part_kv 0 part_name)
                        list(LENGTH part_kv part_n)
                        if(part_n GREATER 1)
                            list(GET part_kv 1 part_reach)
                            set(part_flags -DFT_OT_PART=${part_reach})
                        else()
                            set(part_flags)
                        endif()
                        if(part_name STREQUAL "Base")
                            set(part_sym "")
                            set(part_suffix "")
                            set(part_says "")
                        else()
                            set(part_sym "${part_name}")
                            set(part_suffix "_${part_name}")
                            set(part_says ", part ${part_name}")
                        endif()
                        set(ir "${CMAKE_CURRENT_BINARY_DIR}/optix_render_${family}${variant_suffix}${part_suffix}.optixir")
                        set(ir_cpp
                            "${CMAKE_CURRENT_BINARY_DIR}/optix_render_${family}${variant_suffix}${part_suffix}_ir.cpp")
                        add_custom_command(OUTPUT "${ir}"
                            COMMAND "${CMAKE_CUDA_COMPILER}" -optix-ir ${FTRACE_OPTIX_RENDER_FLAGS} ${family_flags}
                                    ${variant_flags} ${part_flags} -MD -MT "${ir}" -MF "${ir}.d"
                                    -o "${ir}" "${FTRACE_OPTIX_RENDER_SRC}"
                            DEPENDS "${FTRACE_OPTIX_RENDER_SRC}"
                            DEPFILE "${ir}.d"
                            JOB_POOL ftrace_nvcc
                            COMMENT "OptiX-IR of src/optix_render_dev.cu, the ${family} programs${variant_says}${part_says}"
                            VERBATIM)
                        # By Python, not cmake/embed_binary.cmake (the tracer's, above), whose string regex took 40 s
                        # to 4 minutes over a module (known-issues BUILD-EMBED).
                        add_custom_command(OUTPUT "${ir_cpp}"
                            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_binary.py"
                                    "${ir}" "${ir_cpp}" ftraceOptix${family_sym}${variant_sym}${part_sym}Ir
                            DEPENDS "${ir}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed_binary.py"
                            COMMENT "Embedding the OptiX ${family} programs${variant_says}${part_says}"
                            VERBATIM)
                        list(APPEND FTRACE_OPTIX_RENDER_GENERATED "${ir_cpp}")
                    endforeach()
                endforeach()
                # The family's direct-call graph, from the programs for motion's PTX: the others are the same code
                # with every branch on a time compiled out, so their calls are among these, and one graph sizes
                # both variants' stacks (the others' at worst a little large).
                set(ptx "${CMAKE_CURRENT_BINARY_DIR}/optix_render_${family}.ptx")
                set(graph "${CMAKE_CURRENT_BINARY_DIR}/optix_render_${family}_graph.h")
                add_custom_command(OUTPUT "${graph}"
                    COMMAND "${CMAKE_CUDA_COMPILER}" -ptx ${FTRACE_OPTIX_RENDER_FLAGS} ${family_flags} -DFT_OT_MOTION=1
                            -MD -MT "${graph}" -MF "${graph}.d"
                            -o "${ptx}" "${FTRACE_OPTIX_RENDER_SRC}"
                    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/optix_dc_graph.py"
                            "${ptx}" --header "${graph}"
                            --labels "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_render_dc.h"
                            --list FT_OT_DC_LIST_${FAMILY_UPPER}
                    DEPENDS "${FTRACE_OPTIX_RENDER_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/src/optix_render_dc.h"
                            "${CMAKE_CURRENT_SOURCE_DIR}/tools/optix_dc_graph.py"
                    DEPFILE "${graph}.d"
                    JOB_POOL ftrace_nvcc
                    COMMENT "The OptiX ${family} programs' direct-call graph (tools/optix_dc_graph.py)"
                    VERBATIM)
                list(APPEND FTRACE_OPTIX_RENDER_GRAPHS "${graph}")
            endforeach()
            target_sources(ftrace_optix_programs PRIVATE src/optix_render.cpp ${FTRACE_OPTIX_RENDER_GENERATED})
            # The graphs are the programs target's own (a private file set), which optix_render.cpp names, so that it
            # waits for them: a generated header in a file set holds back no compile of its own accord.
            target_sources(ftrace_optix_programs PRIVATE FILE_SET optix_graphs TYPE HEADERS
                           BASE_DIRS "${CMAKE_CURRENT_BINARY_DIR}" FILES ${FTRACE_OPTIX_RENDER_GRAPHS})
            set_source_files_properties(src/optix_render.cpp PROPERTIES OBJECT_DEPENDS "${FTRACE_OPTIX_RENDER_GRAPHS}")
            target_include_directories(ftrace PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
            target_compile_definitions(ftrace PRIVATE HAVE_OPTIX_RENDER=1)
        elseif(NOT FTRACE_GPU_FP32)
            message(STATUS "FTRACE_GPU_FP32 is off: the OptiX render build (-rtcores), which traces in float, is off")
        else()
            message(STATUS "Python 3 not found: the OptiX render build (-rtcores) is off")
        endif()
        message(STATUS "OptiX headers: ${FTRACE_OPTIX_INCLUDE} (-denoise-shot optix, -rtbench, -rtcores)")
    else()
        message(STATUS "OptiX headers not found (${FTRACE_OPTIX_INCLUDE}): -denoise-shot optix is off")
    endif()
    # Emit source line-number info in device code (nvcc -lineinfo). This is
    # essentially free at runtime (unlike -G, which disables optimisation) and
    # lets compute-sanitizer / cuda-gdb map GPU faults back to file:line — the
    # difference between "an OOB happened somewhere" and "OOB at render_cuda.cu:1234".
    target_compile_options(ftrace PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
    # No --split-compile: it partitions a unit's device code across threads, which speeds the compile
    # but makes the generated code depend on the run, so no two builds of one source are alike and no
    # timing across builds means anything; and its code renders slower in every mode but J (design.md,
    # Build time; J-NOSPLIT).
    # A global -maxrregcount is no answer to a launch-bounded kernel's out-of-line helpers: 35
    # kernels legitimately use up to 255 registers. Those kernels' own units cap them instead
    # (render_cuda_bdpt.cu, render_cuda_jsurf.cu, above).
    # CCCL 3.x (the thrust/cub shipped with CUDA 13) requires MSVC's standard-conforming
    # preprocessor; without it the thrust headers #error out. Scoped to the CUDA host
    # pass-through so plain C++ TUs keep their default flags. The warning rules are the C++
    # units' (above), but for C4193: CCCL pushes MSVC's warning state in one header and pops it in
    # another, which the external-header boundary splits, so a pop finds no push.
    if(MSVC)
        target_compile_options(ftrace PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4473>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4474>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4477>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4456>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4457>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4458>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/we4459>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/external:anglebrackets>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/external:W0>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4324>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4193>)
    endif()
    if(FTRACE_GPU_FP32)
        target_compile_definitions(ftrace PRIVATE FTRACE_GPU_FP32=1)
    else()
        target_compile_definitions(ftrace PRIVATE FTRACE_GPU_FP32=0)
    endif()
    set_target_properties(ftrace PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_ARCHITECTURES "${FTRACE_CUDA_ARCH}")
    # cudart_static is built against the static CRT (LIBCMT) while our C++ uses the
    # dynamic CRT (/MD). Drop the static CRT from the default lib set so the linker
    # resolves the CRT once (dynamic) — clears the benign LNK4098 conflict warning.
    if(MSVC)
        target_link_options(ftrace PRIVATE /NODEFAULTLIB:LIBCMT)
    endif()
    # THE HOST COMPILER'S HEADERS REACH THE DEVICE CODE. Measured 2026-08-16 with CUDA 13.3 +
    # MSVC 14.51 (VS 2026): every kernel launched without a CUDA error and every GPU render came
    # out BLACK (mode B: absorbed=1.0000). That was blamed on a miscompile and VS 2022 pinned.
    # 2026-10-18, with VS 2022 gone from this machine, it was found instead (render_cuda.cu, the
    # copysign overloads at the top of namespace gpu): nvcc's device pass compiles against the
    # host compiler's <cmath>, and MSVC 14.5x's float copysign(float, float) came out of it as a
    # device function returning 0 for every input, which NaN-ed every sampled direction. Routed
    # explicitly now, MSVC 14.51 + CUDA 13.4 renders bit-identically to the old 14.44 + 13.3 build.
    # The general lesson stands, so instead of refusing a compiler, CHECK it: after any change to
    # the host compiler or the CUDA toolkit run `python tools/check_device_probe.py`, which has the
    # device report every uploaded struct's size and every math function it calls next to the host.
    if(MSVC AND MSVC_VERSION GREATER_EQUAL 1950)
        message(STATUS
            "MSVC ${MSVC_VERSION} with CUDA ${CMAKE_CUDA_COMPILER_VERSION}: run "
            "tools/check_device_probe.py on the new binary (a host-header change can break device "
            "math silently; see CMakeLists.txt).")
    endif()
    message(STATUS "CUDA backend enabled (FTRACE_CUDA_ARCH=${FTRACE_CUDA_ARCH}; "
                   "use -DFTRACE_CUDA_ARCH=all-major for a portable fat binary; "
                   "FTRACE_GPU_FP32=${FTRACE_GPU_FP32})")
else()
    message(STATUS "CUDA not found; building CPU-only (-device gpu unavailable)")
endif()

# --- Gates after every link ---------------------------------------------------
# tools/check_rng_args.py (no expression takes two RNG draws in an order the compiler chooses, which
# makes an image depend on the compiler that built it) and, with the CUDA backend,
# tools/check_device_linkage.py (no register-capped GPU unit shares an out-of-line function with
# another, which could make a later link refuse its kernel). They warn rather than fail: the
# binary that linked is sound, and the warning names what to fix. A link that fails runs no
# post-build step: run check_device_linkage.py by hand then, on the objects it left, to name the
# function behind an nvlink refusal. Without Python 3 they are skipped, and the configure says so.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_custom_command(TARGET ftrace POST_BUILD
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_rng_args.py" --warn-only
        COMMENT "RNG draw order (tools/check_rng_args.py)" VERBATIM)
    if(CMAKE_CUDA_COMPILER)
        get_filename_component(FTRACE_CUDA_BIN "${CMAKE_CUDA_COMPILER}" DIRECTORY)
        add_custom_command(TARGET ftrace POST_BUILD
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/check_device_linkage.py"
                    --warn-only --cuobjdump "${FTRACE_CUDA_BIN}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX}"
                    --objects "$<TARGET_OBJECTS:ftrace>"
            COMMAND_EXPAND_LISTS VERBATIM
            COMMENT "Device linkage of the register-capped GPU units (tools/check_device_linkage.py)")
    endif()
else()
    message(STATUS "Python 3 not found: the post-build gates (tools/check_rng_args.py, "
                   "tools/check_device_linkage.py) are skipped")
endif()
