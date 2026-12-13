@echo off
REM Builds tools\gpda_lexcheck\lexcheck.exe: the differential validator for
REM src\gpda\gpda_lexer.hpp's first-byte prefilter and literal fast path.
REM See lexcheck.cpp for what it proves and why it has to exist.
setlocal
cd /d "%~dp0"
call "%~dp0..\vsenv.bat"
if errorlevel 1 (
    echo lexcheck: no C++ compiler ^(cl.exe^) found: run this from a Developer prompt, or install Visual Studio's C++ tools
    exit /b 1
)
if not exist obj mkdir obj
cl /nologo /std:c++20 /EHsc /O2 /W3 /I"..\..\src\gpda" /Fe:lexcheck.exe /Fo:obj\ ^
   lexcheck.cpp "..\..\src\gpda\ftsl_scene.gen.cpp" "..\..\src\gpda\tokenized.cpp" ^
   || exit /b 1
echo built lexcheck.exe
