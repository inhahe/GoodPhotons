@echo off
rem Puts Visual Studio's C++ environment (cl, link, INCLUDE, LIB, and its ninja.exe on PATH) into
rem the environment of the script that `call`s it. A shell that has it already (cl on PATH,
rem as in a Developer prompt) keeps its own; otherwise it runs vcvars64.bat from the newest Visual
rem Studio with the C++ tools that vswhere names. Exits 1 when cl is still not on PATH, which a
rem caller that can go on without it ignores. No setlocal: the environment it sets is the point.
rem (vswhere's answer goes through a file: a FOR /F over a command quoted for "Program Files (x86)"
rem loses its quotes to cmd's rules.)
where cl >nul 2>&1
if not errorlevel 1 exit /b 0
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" exit /b 1
"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\ftrace_vswhere.txt" 2>nul
set "VSINSTALL="
set /p VSINSTALL=<"%TEMP%\ftrace_vswhere.txt"
del /q "%TEMP%\ftrace_vswhere.txt" >nul 2>&1
rem (Its stderr too: its own scripts call vswhere by a name PATH does not hold, and say so.)
if defined VSINSTALL if exist "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
where cl >nul 2>&1
if errorlevel 1 exit /b 1
exit /b 0
