# cuda-av1-enc

`cuav1enc` is an AV1 video encoder that runs on NVIDIA graphics cards through CUDA. It is meant for cards that have no AV1 encoder chip (everything before the RTX 40 series).

The graphics card does the motion search, block decisions, transforms, reconstruction and filters. The processor writes the final bitstream.

**State: experimental.** It has only ever run on one card, a GTX 1650 laptop GPU, on Windows 11. The code compiles for GTX 900 to RTX 50 cards; reports from other cards are very welcome. Most of the code was written with an AI assistant (Claude) and checked by measurement: every stream in the test suite is decoded with dav1d and must match the encoder's own picture bit for bit.

## Use

    cuav1enc -i in.y4m -o out.ivf --preset medium -q 130
    ffcuav1 in.mp4 out.mkv --preset medium -q 130

`ffcuav1.cmd` takes any video FFmpeg can read, copies sound and subtitles, and takes over 10-bit video, colour tags and HDR10 data. It needs `ffmpeg` and `ffprobe` on the PATH, or `FFMPEG` set to the full path of `ffmpeg.exe`.

| Option | Meaning |
|---|---|
| `--preset fast\|medium\|best` | speed against file size, default `best` |
| `-q 1..255` | constant quality, lower is better, default 120 |
| `--bitrate KBPS` | average bitrate instead of `-q` |
| `--maxrate KBPS`, `--bufsize KBIT` | peak bitrate, with `-q` or `--bitrate` |
| `--keyint N` | most frames between key frames, default about 10 s |
| `--mastering`, `--cll`, `--color` | HDR10 data and colour tags |

`cuav1enc --help` lists the rest. The first run compiles the kernels for your card, which takes about a minute per bit depth. The result is stored in `src`, or in `%LOCALAPPDATA%\cuav1enc` when that folder cannot be written to.

## What the presets do differently

All three search motion with two reference frames in groups of 16 frames, use blocks from 8x8 to 64x64, filter noise out of the frames that others build on, and apply deblocking and CDEF. They differ in how much they try. In a group of 16, 8 frames are never used as a reference; mistakes there cost least, so most savings are made there.

| | fast | medium | best |
|---|---|---|---|
| Precision for 8-bit video | 8 bits | 8 bits | 10 bits |
| Noise filter: neighbour frames used | 3 on each side | 5 on each side | 7 on each side, and 1 for the middle frame of a group |
| Motion search of the noise filter | CUDA | CUDA | the card's video chip, or CUDA if it has none |
| Second motion refinement pass | in 4 of 16 frames | in 4 of 16 frames | in 8 of 16 frames |
| Joint search in both references | 1 pass | 2 passes | 2 passes |
| Block choice in unreferenced frames | quick estimate, no 8x8 blocks | full | full |
| Rectangular blocks | no | no | key frames and the 2 most important frames of a group |
| Predicting blocks from their own frame, outside key frames | in 2 of 16 frames | in 4 of 16 frames | in 8 of 16 frames |
| Coding variants priced exactly, per block | 1 or 2, key frames 3 | 1 or 2, key frames 3 | 4 in key frames and the 4 most important of a group, 2 or 1 in the others, after ranking by estimated cost |
| Global motion (camera pans and zooms) | no | no | from about 720p up |
| Loop restoration filter | no | no | in the 4 most important frames of a group, and key frames |

`cuav1enc` uses `best` unless told otherwise.

## How it compares

GTX 1650 laptop GPU at stock clocks, Core i7-10870H, SVT-AV1 4.3.0. Bitrate needed for equal quality, luma PSNR / SSIM; negative means smaller files than SVT-AV1. Average of three 1080p clips, which were also used for tuning, so expect somewhat less on other video.

| Preset | 1080p speed, two clips | against SVT preset 8 | against SVT preset 6 |
|---|---|---|---|
| fast | 133 / 165 fps | -3.6 / -1.2 % | +18.7 / +23.4 % |
| medium | 112 / 139 fps | -7.8 / -4.2 % | +13.5 / +19.7 % |
| best | 75 / 95 fps | -20.3 / -18.4 % | -4.0 / -0.4 % |

`best` codes 8-bit video with 10 bits. The SVT-AV1 runs were 8-bit and would gain from 10 bits too, so that row flatters this encoder.

4096x2160, 8-bit, one clip: fast 40, medium 37, best 24 fps. That is about the 1080p speed per pixel; the graphics card is busy all the time. Video memory: 0.6 GB at 1080p (`best` 0.9 GB); about 2 GB in 4K, `best` 3.3 GB. A 2 GB card is too small for 4K.

## Limits

- 8 and 10-bit 4:2:0 only, up to 4096 pixels wide and about 9.4 million pixels in all. Output is IVF; FFmpeg puts it into MKV or MP4.
- The peak limit looks at sizes already coded and keeps a reserve. It held in all tests at moderate limits, but at a very low limit with hard cuts every second (2000 kbit/s, 1080p) 12 of 200 frames would have arrived late.
- No low-delay mode for live streaming.
- The encoder works at a constant frame rate. `ffcuav1.cmd` evens out phone, screen and browser recordings by repeating or dropping frames, so picture and sound stay together (within 27 ms in six generated test clips). Recordings that claim an implausible rate, such as 1000 fps, are encoded at 60 fps or more.
- Files can differ between cards: `best` uses the video chip for part of its noise filter.
- Use stock clocks. With overclocked video memory that was stable in games, about 1 in 20 long runs wrote a slightly different file.

## Build

You need a 64-bit Microsoft C++ compiler and NVRTC 12, NVIDIA's runtime compiler. NVRTC is part of the CUDA Toolkit 12; NVIDIA also publishes it alone as the Python package `nvidia-cuda-nvrtc-cu12` (a zip file; use its `nvidia/cuda_nvrtc` folder). In an "x64 Native Tools" prompt:

    set NVRTC_DIR=C:\path\to\cuda_nvrtc
    build.cmd

This makes `cuav1enc.exe`, `verify.exe` and `ffargs.exe` and copies the NVRTC files next to them.

## Check a file

    cuav1enc -i in.y4m -o out.ivf --recon out.yuv
    set DAV1D_DLL=C:\path\to\dav1d.dll
    verify out.ivf in.y4m out.yuv

It must print `bitexact-ok`. `python peak.py out.ivf KBPS` checks a file against a peak bitrate.

## Credits and licences

The code is under the BSD 3-Clause Clear licence, see `LICENSE`. Exceptions and sources:

- `src/av1_tables.h` and `src/dev_tables.h` contain the constant tables of the AV1 standard, extracted from [SVT-AV1](https://gitlab.com/AOMediaCodec/SVT-AV1) 4.3.0 (Alliance for Open Media). Its licence and patent texts are in `licenses`. Its documentation was also a guide for this encoder's design.
- `src/third_party/nvEncodeAPI.h` is NVIDIA's, under the MIT-style licence at its top.
- Choosing block sizes from summed small-block costs (preset `fast`) follows H. Su, M. Wen, N. Wu, J. Ren, C. Zhang, "Efficient Parallel Video Processing Techniques on GPU: From Framework to Implementation", The Scientific World Journal, 2014, [10.1155/2014/716020](https://doi.org/10.1155/2014/716020).
- Decoding checks use [dav1d](https://code.videolan.org/videolan/dav1d) (not included).
