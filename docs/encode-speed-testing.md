# Encode speed testing

Notes from December 2026 on ways to make ffswak's re-encode faster without losing visible quality. Nothing here is
implemented in ffswak yet. The goal is to pick an approach first.

## Test job

- Three clips (`a.mov`, `b.mov`, `c.mov`), 88 seconds in total, joined into one output.
- Source: 1080p HLG, 10-bit HEVC, from an iPhone.
- Quality is measured as SSIM and PSNR of the output against the source.

## Results on an Apple M1 Pro

Machine: Apple M1 Pro, macOS 26.7, Homebrew `ffmpeg-full` 9.0.2 (includes libx265, hevc_videotoolbox and libvmaf).

Baseline: ffswak's default `libx265 -preset medium -crf 20`, which took **125.7 s** (SSIM 0.9925, PSNR 47.2).

### Hardware encoding (VideoToolbox)

Settings that match the baseline quality (SSIM 0.9935):
`-c:v hevc_videotoolbox -profile:v main10 -pix_fmt p010le -q:v 65 -prio_speed 1`

| Variant                                     | Time   | Speedup |
|---------------------------------------------|--------|---------|
| VideoToolbox encode                         | 21.9 s | 5.7x    |
| + scale to 960x540                          | 14.0 s | 9x      |
| + 960x540 + `-hwaccel videotoolbox` decode  | 7.8 s  | 16x     |

- Without `-prio_speed 1` the encoder is the bottleneck (29 s), and hardware decode gives no speedup.
- `scale_vt` shifted the colors (PSNR 37), so use the normal `scale` filter instead.

### Software encoding (libx265)

Settings that match the baseline quality: `-c:v libx265 -preset faster -crf 18`

| Variant                          | Time | Speedup |
|----------------------------------|------|---------|
| `-preset faster -crf 18`         | 91 s | 1.4x    |
| + scale to 960x540               | 39 s | 3.2x    |
| + 960x540 + hardware decode      | 35 s | 3.6x    |

- `-preset fast` was no faster than `medium`, and `veryfast` was no faster than `faster`.
- `ultrafast` loses quality.
- 10-bit libx264 is fast (39 s at full resolution), but the output won't play on Apple devices.

## Hardware encoder calibration (VMAF)

Decision (December 2026): libx265 crf 20 stays the default. Hardware encoding will be opt-in, because no hardware
encoder tested matches its quality at the same file size on iPhone footage. Users who opt in choose their own quality.

`benchmarks/hwenc/calibrate.py` encodes each clip with the libx265 baseline and then sweeps one hardware encoder's
quality setting (or, with `--bitrate-percent`, a bitrate as a percentage of x265's). It scores every output against the
source with VMAF, VMAF NEG, PSNR and SSIM, and checks that the output's color tags match the source. A setting passes
when VMAF and VMAF NEG are within 0.5 of the baseline on every clip. VMAF's models were trained on SDR video, so treat
the HLG scores as comparisons between encodes, not as absolute quality.

Clips:

- iPhone HLG: the first 20 s of `a.mov`, `b.mov` (11 s long) and `c.mov`, the 10-bit 1080p clips above. x265 made
  3.9-4.2 Mbps from them, with VMAF 94.8-97.4. For every encoder except VideoToolbox the script applies ffswak's cap
  (`-maxrate` at the source bitrate).
- Xiph SDR: the first 250 frames (5 s) of `crowd_run`, `ducks_take_off`, `old_town_cross` and `park_joy`, 8-bit
  1080p50, fetched with `fetch-xiph` and kept lossless. x265 needed 18-70 Mbps on them. `park_joy` scores VMAF 99.9 at
  almost any setting, so it barely separates encoders.

### Summary: size needed to match libx265 crf 20

Each cell is the setting that passes on every clip in the set, and its file size as a percentage of x265's.

| Encoder (hardware)                     | iPhone HLG, quality mode | iPhone HLG, bitrate mode | Xiph SDR, quality mode | Xiph SDR, bitrate mode | Speed vs x265 |
|----------------------------------------|--------------------------|--------------------------|------------------------|------------------------|---------------|
| `hevc_videotoolbox` (Apple M1 Pro)     | `-q:v 65`: 234-390%      | none up to 200%          | `-q:v 70`: 163-214%    | none up to 200%        | 6-12x         |
| `hevc_vaapi` (AMD Radeon 610M, Mesa)   | `-qp 22`: 205-304%       | 200%: 210-216%           | `-qp 26`: 94-153%      | 125%: 126-139%         | 2-6x          |
| `hevc_nvenc` (NVIDIA RTX 2060 SUPER)   | `-cq 26`: 107-210%       | 125%: 130-136%           | not valid (see below)  | 125%: 135-155%         | 5-10x         |

- NVENC (Turing) comes closest: about 1.3x x265's size for the same quality in bitrate mode, on both clip sets.
- AMD does well on the SDR clips but needs twice x265's size on the iPhone clips. VideoToolbox needs 2-4x there.
- Speeds are against libx265 medium on each machine's own CPU (10-core M1 Pro, 16-core Ryzen 9 7950X3D, and the
  Windows VM's CPU), so they don't compare across rows. The AMD runs include 1-2 s of Docker startup per encode.
- Every output kept the source's color tags (`bt2020`/`arib-std-b67`/`bt2020nc` for the iPhone clips).


### VideoToolbox quality mode (`-q:v`), iPhone clips

| `-q:v` | Size vs x265 | VMAF vs x265 | Passes on all clips |
|--------|--------------|--------------|---------------------|
| 55     | 117-184%     | -0.5 to -2.3 | No                  |
| 60     | 154-244%     | +0.4 to -1.1 | No                  |
| 65     | 234-390%     | +0.5 to +1.5 | Yes                 |
| 70     | 396-686%     | +1.3 to +2.1 | Yes                 |

VideoToolbox was 6.3-7.8x faster than libx265 medium. Every output kept the source's color tags (`bt2020`,
`arib-std-b67`, `bt2020nc`).

### VideoToolbox bitrate mode (`-b:v`), iPhone clips

| Bitrate (% of x265) | Size vs x265 | VMAF vs x265 |
|---------------------|--------------|--------------|
| 100%                | 105-109%     | -3.2 to -5.1 |
| 150%                | 156-160%     | -1.2 to -3.5 |
| 200%                | 206-211%     | -0.2 to -2.1 |

Even at twice x265's bitrate, two of the three clips stayed 1.8-2.1 VMAF short, so quality mode is the better fit.

### `-maxrate` disables VideoToolbox's quality mode

With `-maxrate` set, VideoToolbox ignores `-q:v` and switches to bitrate control: on `a.mov`, `-q:v 55` and `-q:v 75`
gave identical 3.67 MB files with the cap, versus 2.96 MB and 12.2 MB without it. ffswak caps every encode at the
source bitrate, so a VideoToolbox option must drop the cap. With the cap, VideoToolbox's files were 151-254% of x265's
size and 0.1-1.6 VMAF lower. The SSIM match reported above for `-q:v 65` was most likely measured with the cap.

### AMD VAAPI notes (Radeon 610M, Mesa 26.2 radeonsi, Unraid)

- FFmpeg 9.0.2 ran in the `lscr.io/linuxserver/ffmpeg` container with `/dev/dri` passed through.
- The driver supports CQP, CBR, VBR and QVBR, but not ICQ. It encodes without B-frames ("Using intra and P-frames"),
  which costs compression.
- `hevc_vaapi` output tagged `hvc1` in the same command decodes as garbage (PSNR about 7) with no decoder error. With the
  default `hev1` tag it is fine. The cause: radeonsi encodes with its own VPS/SPS/PPS, which differ from the ones FFmpeg
  writes into the `hvcC` box (for example `max_transform_hierarchy_depth` 4 vs 0), and an `hvc1` file has only the
  `hvcC` copies. Adding `-bsf:v extract_extradata` rebuilds `hvcC` from the real headers and fixes it, which is what
  ffswak does. The script keeps `hev1` for VAAPI. See `TODO.md`.
- A QVBR sweep was capped by its `-maxrate 60M` on the Xiph clips. On the iPhone clips no QVBR setting passed on all
  three.

### NVENC notes (RTX 2060 SUPER, Windows 11 VM, gyan.dev FFmpeg)

- Settings: `-preset p6 -tune hq -rc vbr -spatial-aq 1 -temporal-aq 1 -rc-lookahead 32 -bf 3`, plus `-cq N -b:v 0` in
  quality mode.
- In quality mode on the Xiph clips, every `-cq` from 18 to 26 gave the same 17-19 Mbps file, so an implicit bitrate
  ceiling limited it, not `-cq`. Those rows are not valid. The iPhone clips stay below it, and ffswak caps at the source
  bitrate anyway. A future NVENC option should set `-maxrate` explicitly.

### Earlier published results

[arXiv 2511.18686](https://arxiv.org/html/2511.18686v1) and
[Tom's Hardware](https://www.tomshardware.com/news/amd-intel-nvidia-video-encoding-performance-quality-tested) put
Intel Quick Sync and Turing-or-newer NVENC about level with fast x265 presets at equal bitrate, and AMD 3-5% below
x265 medium. Intel was not measured here, since no cloud provider we checked rents Intel GPUs by the hour.

## `--preview` speed (December 2026)

`--preview` aims for at least 10x the speed of the default libx265 medium crf 20 encode. These runs used the three
iPhone HLG clips (88 s in total), with each machine's own libx265 baseline. "GPU decode" is `-hwaccel` on the input.

| Machine and preview                                         | Baseline | Preview | Speedup |
|-------------------------------------------------------------|----------|---------|---------|
| M1 Pro, VideoToolbox 960x540, GPU decode (ffswak)           | 125.7 s  | 9 s     | 14x     |
| RTX 2060 SUPER, NVENC p1 960x540, CPU decode                | 159.6 s  | 15.1 s  | 10.5x   |
| RTX 2060 SUPER, NVENC p1 960x540, CUDA decode               | 159.6 s  | 9.9 s   | 16.1x   |
| Radeon 610M + Ryzen 9 7950X3D, VAAPI 960x540, CPU decode    | 77.8 s   | 11.2 s  | 7.0x    |
| Radeon 610M + Ryzen 9 7950X3D, VAAPI 960x540, GPU decode    | 77.8 s   | 19.5 s  | 4.0x    |
| Same, decode and `scale_vaapi` on the GPU                   | 77.8 s   | 14.0 s  | 5.5x    |
| Ryzen 9 7950X3D, libx265 ultrafast 640x360                  | 77.8 s   | 12.5 s  | 6.2x    |

- GPU-decoded output was identical to CPU-decoded output (SSIM 1.000000), with the same color tags.
- ffswak decodes on the GPU for VideoToolbox and NVENC previews only. The 610M decodes more slowly than the 16-core CPU.
- The NVENC and VAAPI rows are plain FFmpeg commands with ffswak's settings, without ffswak's other filters.
- On a fast CPU no preview reached 10x, because the baseline is fast there too.

## Remote encode host survey

We also looked at a home server as somewhere to offload encodes. Its hardware:

- AMD Ryzen 9 7950X3D (16 cores), Unraid OS 7.4.
- GPUs: two NVIDIA GeForce RTX 2060 SUPER (TU106) and an AMD Radeon 610M iGPU (Raphael).
- Only the AMD iGPU has a DRI render node (`/dev/dri/renderD128`), so VAAPI on the iGPU is the only hardware encoder
  the host currently exposes. Both NVIDIA cards are bound to `vfio-pci` for VM passthrough, there is no NVIDIA driver
  on the host and Docker has no `nvidia` runtime. NVENC is therefore only usable from inside a VM that has a card.
- ffmpeg and vainfo are not installed on the host, so encodes there run in a Docker container (see the AMD VAAPI notes
  above). The NVENC results above came from a Windows VM that has one of the NVIDIA cards.

## Open questions

- Whether 540p output is acceptable, or only good for previews.
- Whether offloading to the remote host is worth it compared with VideoToolbox on the Mac.
