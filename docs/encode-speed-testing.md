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

- Hardware or software encoding: VideoToolbox is much faster, but its output is not bit-for-bit reproducible across
  machines.
- Whether 540p output is acceptable, or only good for previews.
- Whether offloading to the remote host is worth it compared with VideoToolbox on the Mac.
