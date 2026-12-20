@echo off
rem Run in an "x64 Native Tools" prompt (Visual Studio or its Build Tools, C++).
rem nvrtc.h and the NVRTC DLLs: from the CUDA Toolkit 12, or from NVIDIA's package nvidia-cuda-nvrtc-cu12 (see README.md).
setlocal
cd /d "%~dp0"
if not defined NVRTC_DIR if defined CUDA_PATH set "NVRTC_DIR=%CUDA_PATH%"
if not defined NVRTC_DIR (echo set NVRTC_DIR to the folder that holds include\nvrtc.h and bin\nvrtc64_120_0.dll & exit /b 1)
if not exist "%NVRTC_DIR%\include\nvrtc.h" (echo nvrtc.h not found in "%NVRTC_DIR%\include" & exit /b 1)
if not exist obj mkdir obj
set "M= -link -MANIFEST:EMBED -MANIFESTINPUT:src/utf8.manifest"
set "F=-nologo -O2 -EHsc -std:c++17 -MT -w -D_CRT_SECURE_NO_WARNINGS -Fo:obj/"
cl %F% -arch:AVX2 "-I%NVRTC_DIR%\include" src/enc.cpp -Fe:cuav1enc.exe%M% || exit /b 1
cl %F% -arch:AVX2 src/verify.cpp -Fe:verify.exe%M% || exit /b 1
cl %F% src/ffargs.cpp -Fe:ffargs.exe%M% || exit /b 1
copy /y "%NVRTC_DIR%\bin\nvrtc*64_12*.dll" . >nul || exit /b 1
echo done
