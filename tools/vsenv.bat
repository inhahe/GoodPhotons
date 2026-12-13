@echo off
rem Puts Visual Studio's x64 C++ environment (cl, link, INCLUDE, LIB, and its ninja.exe on PATH) into the
rem environment of the script that `call`s it. A shell that has an x64 one already (an x64 Developer prompt:
rem VSCMD_ARG_TGT_ARCH x64, INCLUDE set, cl on PATH) keeps its own; any other gets vcvars64.bat from the
rem newest Visual Studio with the C++ tools that vswhere names -- the plain Developer prompt's cl is x86, and
rem would build 32-bit programs.
rem `call vsenv.bat <name>` says on stderr, under that name, why it found none; with no name (build.bat,
rem which goes on without it) it says nothing. Exits 1 when it found none.
rem No setlocal: the environment it sets is the point. Its own variables are _VSENV_*.
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" if defined INCLUDE (
    where cl >nul 2>&1 && exit /b 0
)
set "_VSENV_WHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%_VSENV_WHERE%" goto :none
rem vswhere's answer goes through a file of this run's own, as two runs at once must not share one (a FOR /F
rem over a command quoted for "Program Files (x86)" loses its quotes to cmd's rules).
set "_VSENV_TMP=%TEMP%\vsenv_%RANDOM%_%RANDOM%.txt"
"%_VSENV_WHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%_VSENV_TMP%" 2>nul
set "_VSENV_VS="
set /p _VSENV_VS=<"%_VSENV_TMP%"
del /q "%_VSENV_TMP%" >nul 2>&1
if not defined _VSENV_VS goto :none
if not exist "%_VSENV_VS%\VC\Auxiliary\Build\vcvars64.bat" goto :none
rem Its output goes nowhere, stderr too (its own scripts call vswhere by a name PATH does not hold, and say
rem so): whether it worked is read off cl.
call "%_VSENV_VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
where cl >nul 2>&1
if not errorlevel 1 exit /b 0
if not "%~1"=="" echo %~1: "%_VSENV_VS%\VC\Auxiliary\Build\vcvars64.bat" did not put cl.exe on PATH: run it by hand to see why 1>&2
exit /b 1
:none
if not "%~1"=="" echo %~1: no Visual Studio with the x64 C++ tools found (vswhere names none): install them, or run this from an x64 Developer prompt 1>&2
exit /b 1
