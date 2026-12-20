@echo off
rem Encode any video FFmpeg can read with cuav1enc, and copy its audio and subtitles.
rem   ffcuav1 INPUT OUTPUT.mkv [cuav1enc options]      e.g.  ffcuav1 in.mp4 out.mkv -q 130 --preset medium
rem 10-bit video, colours and HDR10 data are taken over from the input (needs ffprobe next to ffmpeg).
rem   set DEPTH=8 or DEPTH=10 first to choose the bits handed to the encoder; set VF=scale=1280:-2 (any FFmpeg video filter) to filter first
setlocal
if "%~2"=="" (echo usage: ffcuav1 INPUT OUTPUT.mkv [cuav1enc options] & exit /b 1)
set "IN=%~f1" & set "OUT=%~f2" & set "EXE=%~dp0cuav1enc.exe"
if not exist "%IN%" (echo input not found & exit /b 1)
if /i "%IN%"=="%OUT%" (echo input and output are the same file & exit /b 1)
where ffmpeg >nul 2>nul && (set "FF=ffmpeg" & set "FP=ffprobe") || (set "FF=%FFMPEG%")
if "%FF%"=="" (echo ffmpeg not found: add its bin folder to PATH, or set FFMPEG to the full path of ffmpeg.exe & exit /b 1)
if not "%FF%"=="ffmpeg" for %%I in ("%FF%") do set "FP=%%~dpIffprobe.exe"
set "PIX=" & set "SUB=copy" & set "AUTO=" & set "FPS=-"
for /f "tokens=1,2,3*" %%a in ('2^>nul ^("%FP%" -v error -select_streams v:0 -read_intervals "%%+#1" -show_streams -show_frames -of flat "%IN%" ^& "%FP%" -v error -select_streams s -show_entries stream^=codec_name -of flat "%IN%" ^& "%FP%" -v error -select_streams v:0 -read_intervals "%%+#1000" -show_entries packet^=pts_time -of flat "%IN%"^) ^| "%~dp0ffargs.exe"') do (set "PIX=%%a" & set "SUB=%%b" & set "FPS=%%c" & set AUTO=%%d)
if not defined PIX (echo note: ffprobe could not read the input, so it is encoded as 8-bit without colour or HDR data 1>&2 & set "PIX=yuv420p")
if "%DEPTH%"=="8" set "PIX=yuv420p"
if "%DEPTH%"=="10" set "PIX=yuv420p10le"
if /i not "%~x2"==".mkv" set "SUB=copy"
if defined VF (set "VFA=-vf %VF%") else (set "VFA=")
if "%FPS%"=="-" (set "RATE=") else (set "RATE=-r %FPS%" & echo note: uneven frame timing, encoding at %FPS% frames per second 1>&2)
set "ARGS=" & shift & shift
:more
if not "%~1"=="" (set ARGS=%ARGS% %1& shift & goto more)
"%FF%" -v error -i "%IN%" -map 0:v:0 %VFA% %RATE% -pix_fmt %PIX% -strict -1 -f yuv4mpegpipe - | "%EXE%" -i - -o - --progress %AUTO% %ARGS% | "%FF%" -v error -y -f ivf -i - -i "%IN%" -map 0:v -map 1:a? -map 1:s? -map_metadata 1 -c copy -c:s %SUB% "%OUT%"
exit /b %errorlevel%
