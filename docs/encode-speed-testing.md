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

Decision (December 2026): libx265 crf 20 stays the default. Hardware encoding will be opt-in, because VideoToolbox
needs 2.3-3.9x the file size to match its quality.

`benchmarks/hwenc/calibrate.py` encodes each clip with the libx265 baseline and then sweeps one hardware encoder's
quality setting (or, with `--bitrate-percent`, a bitrate as a percentage of x265's). It scores every output against the
source with VMAF, VMAF NEG, PSNR and SSIM, and checks that the output's color tags match the source. A setting passes
when VMAF and VMAF NEG are within 0.5 of the baseline on every clip. VMAF's models were trained on SDR video, so treat
the HLG scores as comparisons between encodes, not as absolute quality.

Clips: the first 20 s of `a.mov`, `b.mov` (11 s long) and `c.mov`, the iPhone 1080p HLG clips above. The x265
baseline averaged 3.9-4.2 Mbps on them, with VMAF 94.8-97.4. The script can also fetch four 8-bit SDR 1080p clips from
the Xiph test collection (`fetch-xiph`); those have not been run yet.

### VideoToolbox quality mode (`-q:v`), Apple M1 Pro

| `-q:v` | Size vs x265 | VMAF vs x265 | Passes on all clips |
|--------|--------------|--------------|---------------------|
| 55     | 117-184%     | -0.5 to -2.3 | No                  |
| 60     | 154-244%     | +0.4 to -1.1 | No                  |
| 65     | 234-390%     | +0.5 to +1.5 | Yes                 |
| 70     | 396-686%     | +1.3 to +2.1 | Yes                 |

VideoToolbox was 6.3-7.8x faster than libx265 medium. Every output kept the source's color tags (`bt2020`,
`arib-std-b67`, `bt2020nc`).

### VideoToolbox bitrate mode (`-b:v`), Apple M1 Pro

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

### Other platforms

Not measured yet. Published results ([arXiv 2511.18686](https://arxiv.org/html/2511.18686v1),
[Tom's Hardware](https://www.tomshardware.com/news/amd-intel-nvidia-video-encoding-performance-quality-tested)) put
Intel Quick Sync and Turing-or-newer NVENC about level with fast x265 presets at equal bitrate, and AMD 3-5% below
x265 medium. No published study gives settings that match a particular x265 crf, so each family needs its own sweep.

## Remote encode host survey

We also looked at a home server as somewhere to offload encodes. Its hardware:

- AMD Ryzen 9 7950X3D (16 cores), Unraid OS 7.4.
- GPUs: two NVIDIA GeForce RTX 2060 SUPER (TU106) and an AMD Radeon 610M iGPU (Raphael).
- Only the AMD iGPU has a DRI render node (`/dev/dri/renderD128`), so VAAPI on the iGPU is the only hardware encoder
  the host currently exposes. Both NVIDIA cards are bound to `vfio-pci` for VM passthrough, there is no NVIDIA driver
  on the host and Docker has no `nvidia` runtime. NVENC is therefore only usable from inside a VM that has a card.
- ffmpeg and vainfo are not installed on the host, so any encode there would have to run in a Docker container.
  Encoder support and VMAF have not been checked yet.

The M1 Pro has no AWS CLI installed, so cloud encoding hasn't been tried.

## Open questions

- Whether 540p output is acceptable, or only good for previews.
- Whether offloading to the remote host is worth it compared with VideoToolbox on the Mac.
