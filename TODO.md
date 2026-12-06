# TODO

## Drop the separate hvc1 tagging step for hevc_vaapi

`hevc_vaapi` output tagged `hvc1` in the same ffmpeg command decodes as garbage (PSNR about 8) with no decoder error,
while the default `hev1` tag is fine and remuxing that file to `hvc1` afterwards also works. ffswak works around it
with `tag_video_hvc1()`, a stream copy after the encode (see `VideoEncoder.hvc1_tag_while_encoding`).

Found with FFmpeg 9.0.2 on an AMD Radeon 610M (Mesa 26.2 radeonsi), December 2026. See the AMD VAAPI notes in
`docs/encode-speed-testing.md`. It looks like an FFmpeg bug (in `hevc_vaapi` or the MP4 muxer), but the cause isn't
confirmed and no matching FFmpeg ticket was found.

Next steps:

- Reduce it to a minimal command (a few frames of `testsrc2`, 8-bit and 10-bit) and check a newer FFmpeg.
- Compare the `hvcC` box and the in-band parameter sets of the broken and working files to find the cause.
- If it's still there, file a ticket at https://trac.ffmpeg.org with the commands and sample files.
- Once a fixed FFmpeg is common, set `hvc1_tag_while_encoding` back to the default and remove `tag_video_hvc1()`.
