# cuda-av1-enc

`cuav1enc` is an AV1 video encoder that runs on NVIDIA graphics cards through CUDA. It is meant for cards that have no AV1 encoder chip (everything before the RTX 40 series).

The graphics card does the motion search, block decisions, transforms, reconstruction and filters. The processor writes the final bitstream.

**State: experimental.** It is developed and tested on one card, a GTX 1650 laptop GPU, on Windows 11. One user runs it on a GTX 1080 Ti under Linux. The code compiles for GTX 900 to RTX 50 cards; reports from other cards are very welcome. Most of the code was written with an AI assistant (Claude) and checked by measurement: every stream in the test suite is decoded with dav1d and must match the encoder's own picture bit for bit.

## Use

    cuav1enc -i in.y4m -o out.ivf --preset medium -q 130
    ffcuav1 in.mp4 out.mkv --preset medium -q 130

`ffcuav1.cmd` (on Linux `./ffcuav1.sh`) takes any video FFmpeg can read, copies sound and subtitles, and takes over 10-bit video, colour tags and HDR10 data. It needs `ffmpeg` and `ffprobe` on the PATH, or `FFMPEG` set to the full path of `ffmpeg`.

| Option | Meaning |
|---|---|
| `--preset fast\|medium\|best\|slow` | speed against file size, default `best` |
| `-q 1..255` | constant quality, lower is better, default 120 |
| `--bitrate KBPS` | average bitrate instead of `-q` |
| `--maxrate KBPS`, `--bufsize KBIT` | peak bitrate, with `-q` or `--bitrate` |
| `--keyint N` | most frames between key frames, default about 10 s |
| `--keepgrain 1` | keep film grain; use a `-q` about 30 higher for the same file size |
| `--mastering`, `--cll`, `--color` | HDR10 data and colour tags |

`cuav1enc --help` lists the rest. The first run compiles the kernels for your card, which takes about a minute per bit depth. The result is stored in `src`, or in `%LOCALAPPDATA%\cuav1enc` when that folder cannot be written to.

## What the presets do differently

All four search motion with two reference frames in groups of 16 frames, use blocks from 8x8 to 64x64, filter noise out of the frames that others build on, predict with the sharp filter of the format, and apply deblocking and CDEF. They differ in how much they try. In a group of 16, 8 frames are never used as a reference; mistakes there cost least, so most savings are made there.

| | fast | medium | best | slow |
|---|---|---|---|---|
| Precision for 8-bit video | 8 bits | 8 bits | 10 bits | 10 bits |
| Noise filter: neighbour frames used | 3 on each side | 5 on each side | 5 on each side, and 1 for the middle frame of a group | as best |
| Motion search of the noise filter | CUDA | CUDA | the card's video chip, or CUDA if it has none | as best |
| Second motion refinement pass | in 4 of 16 frames | in 4 of 16 frames | in 4 of 16 frames | in 4 of 16 frames |
| Refining both motion vectors of a block together | 1 pass | 1 pass | 1 pass | 2 passes |
| Joining neighbouring blocks: passes over all blocks at once, before a last one in order | 2 | 2 | 2 | 2 |
| Second look: block sizes chosen again once the motion is settled | no | no | no | in the 8 of 16 frames others refer to |
| Block choice in unreferenced frames | quick estimate, no 8x8 blocks | full | full | full |
| Rectangular blocks | no | no | all frames; not in unreferenced ones if the video hardly uses them | as best |
| Predicting blocks from their own frame, outside key frames | in 2 of 16 frames | in 4 of 16 frames, or 1 | in 8 of 16 frames, or 1; also 64x64 blocks where the video uses many large ones | as best, always with 64x64 blocks; where the video uses many large ones, in all frames and also with 64x32 blocks |
| Coding variants priced exactly, per block | 1 or 2, key frames 3 | 1 or 2, key frames 3 | 4 in key frames and the 4 most important of a group, 1 in the others, after ranking by estimated cost | as best, with more transform types |
| CDEF strength | one per frame | one per frame | one per 64x64 block in key frames and the most important frame of a group | as best |
| Loop restoration filter | no | no | in the 4 most important frames of a group, and key frames | as best |

"Or 1" means: if the video hardly uses such blocks, they are tried only in the most important frame of a group. The encoder looks at earlier frames to decide that.

`cuav1enc` uses `best` unless told otherwise.

`--keepgrain 1` works with every preset. It turns off the noise filter, CDEF and loop restoration, spreads quality evenly over the frames and keeps small coefficients. On two clips with added grain, `best` kept 74 % of the grain instead of 53 % at the same file size; luma PSNR fell by about 0.7 dB. The settings came from a user (issue 1).

## How it compares

GTX 1650 laptop GPU, overclocked by about 5 % (memory 8 %), Core i7-10870H, SVT-AV1 4.3.0. Bitrate needed for equal quality, luma PSNR / SSIM; negative means smaller files than SVT-AV1. Average of three 1080p clips, which were also used for tuning, so expect somewhat less on other video.

| Preset | 1080p speed, two clips | against SVT preset 8 | against SVT preset 6 |
|---|---|---|---|
| fast | 133 / 160 fps | -12.6 / -12.3 % | +6.9 / +8.5 % |
| medium | 112 / 134 fps | -17.2 / -16.3 % | +1.0 / +3.4 % |
| best | 83 / 93 fps | -29.3 / -30.6 % | -15.8 / -16.5 % |
| slow | 63 / 64 fps | -30.7 / -32.1 % | -17.6 / -18.3 % |

`best` and `slow` code 8-bit video with 10 bits. The SVT-AV1 runs were 8-bit and would gain from 10 bits too, so those rows flatter this encoder. 

SVT-AV1's slowest presets still do better. With 10 bits on both sides, five 1080p clips, luma PSNR / SSIM / VMAF: `slow` files are 0.7 % smaller / 7.7 % larger / 0.8 % smaller than those of preset 4 and 17 / 15 / 13 % larger than those of preset 2. `best` files are 1.0 / 9.8 / 0.5 % and 19 / 17 / 14 % larger. VMAF rewards the sharp prediction filter, so its figures flatter this encoder. On this processor, preset 4 runs at about 11 to 17 fps and preset 2 at about 3 to 4.

4096x2160, 8-bit, one clip: fast 33, medium 31, best 23, slow 19 fps. That is about the 1080p speed per pixel; the graphics card is busy all the time. Video memory: 0.6 GB at 1080p (`best` and `slow` 0.9 GB); about 2 GB in 4K, `best` and `slow` 3.1 GB. A 2 GB card is too small for 4K.

## Limits

- 8 and 10-bit 4:2:0 only, up to 4096 pixels wide and about 9.4 million pixels in all. Output is IVF; FFmpeg puts it into MKV or MP4.
- The peak limit looks at sizes already coded and keeps a reserve. It held in all tests at moderate limits, but at a very low limit with hard cuts every second (2000 kbit/s, 1080p) 12 of 200 frames would have arrived late.
- No low-delay mode for live streaming.
- The encoder works at a constant frame rate. `ffcuav1.cmd` evens out phone, screen and browser recordings by repeating or dropping frames, so picture and sound stay together (within 27 ms in six generated test clips). Recordings that claim an implausible rate, such as 1000 fps, are encoded at 60 fps or more.
- Files can differ between cards: `best` uses the video chip for part of its noise filter.
- `--bitrate` can overshoot by far on clips of a second or two. With `--keepgrain 1` it is less exact (11 % over on one clip of 120 frames).
- With NVIDIA driver 580, the search on the video chip does not start, because this program asks for a newer interface than that driver has. CUDA does the search instead.
- Use stock clocks. With overclocked video memory that was stable in games, about 1 in 20 long runs wrote a slightly different file.

## Build

You need a 64-bit Microsoft C++ compiler and NVRTC 12, NVIDIA's runtime compiler. NVRTC is part of the CUDA Toolkit 12; NVIDIA also publishes it alone as the Python package `nvidia-cuda-nvrtc-cu12` (a zip file; use its `nvidia/cuda_nvrtc` folder). In an "x64 Native Tools" prompt:

    set NVRTC_DIR=C:\path\to\cuda_nvrtc
    build.cmd

This makes `cuav1enc.exe`, `verify.exe` and `ffargs.exe` and copies the NVRTC files next to them.

### Linux

You need g++, a processor with AVX2, the NVIDIA driver and NVRTC 12 (see above; in the Python package it is the same `nvidia/cuda_nvrtc` folder).

    ./build.sh

The script looks for NVRTC in `CUDA_PATH`, `/usr/local/cuda` and the system folders. If it is somewhere else:

    NVRTC_DIR=/path/to/cuda_nvrtc ./build.sh

This makes `cuav1enc`, which needs the `src` folder next to it, and `ffargs`, which `ffcuav1.sh` uses:

    ./ffcuav1.sh in.mkv out.mkv --preset best -q 120

It does the same as `ffcuav1.cmd`: 10-bit video, colour tags, HDR10 data, sound and subtitles are taken over from the input. `verify` is for Windows only. FFmpeg can also be connected by hand:

    ffmpeg -v error -i in.mkv -map 0:v:0 -pix_fmt yuv420p10le -strict -1 -f yuv4mpegpipe - \
      | ./cuav1enc -i - -o - --color 1:1:1 --preset best -q 120 \
      | ffmpeg -v error -f ivf -i - -i in.mkv -map 0:v -map 1:a? -map 1:s? -c copy out.mkv

`--color 1:1:1` marks the video as BT.709, which is right for most HD video but wrong for HDR. Nothing is taken over from the input here: HDR10 needs `--color 9:16:9`, and `--mastering` and `--cll` with the values of the input.

Tested on Ubuntu with g++ 15.2, NVRTC 12.8, driver 580 and a GTX 1080 Ti. With this driver the video chip search is not available (it offers NVENC API 13.0, the encoder asks for 13.1), and `best` uses CUDA for it instead. `--stats` does not record the state of the machine on Linux.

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
