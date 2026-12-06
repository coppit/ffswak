# TODO

## Report the radeonsi hevc_vaapi header mismatch, and drop the workaround once it's fixed

On AMD GPUs (Mesa radeonsi), `hevc_vaapi` output tagged `hvc1` decodes as garbage (PSNR about 7 dB) with no decoder
error, in .mp4 and .mov, 8-bit and 10-bit, with any rate control. The `hev1` tag is fine.

Cause: FFmpeg logs "All wanted packed headers available", but the driver encodes with its own VPS/SPS/PPS instead of the
packed headers FFmpeg supplies. FFmpeg builds the `hvcC` box from its own copies, so the two disagree (SPS
`max_transform_hierarchy_depth` 0 vs 4, PPS `init_qp_minus26` -4 vs 0, and others). With `hev1`, the in-band headers
win. With `hvc1`, the muxer drops them, leaving only the mismatched `hvcC` copies.

Workaround: ffswak adds `-bsf:v extract_extradata` for `hevc_vaapi` (see `VIDEO_ENCODERS`), which rebuilds `hvcC` from
the headers in the bitstream and gives a conformant `hvc1` file.

Found with FFmpeg 9.0.2 and Mesa 26.2.4 on a Radeon 610M, December 2026. Details are in the AMD VAAPI notes in
`docs/encode-speed-testing.md`.

Reported to Mesa as https://gitlab.freedesktop.org/mesa/mesa/-/work_items/17159 (December 2026).

- [ ] Once a fixed Mesa is common, remove the `extract_extradata` option from `hevc_vaapi`.
