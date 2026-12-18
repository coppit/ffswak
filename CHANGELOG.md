# Changelog

All notable changes to ffswak are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and ffswak uses [semantic versioning](https://semver.org/).

## [Unreleased]

### Fixed

- With FFmpeg 9.1 and the `aac` audio encoder, joining a clip that has no audio with a later clip that has audio now
  stops with an error that explains how to avoid it, instead of hanging forever. FFmpeg 9.1's `aac` encoder hangs on
  silence followed by sound ([FFmpeg issue 25580](https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/25580)). Use another
  audio encoder, such as `aac_at` on a Mac, or another FFmpeg version.
- An input whose recorded creation time is before 1971, as from a camera whose clock was never set, no longer makes
  ffswak fail after the encode has finished. The output keeps the time it was written as its modification time.

## [0.3.0] - 2026-12-07

### Added

- `--preview` makes a quick, low-resolution encode for checking edits before the full encode. It uses the first
  hardware encoder that works on your machine (VideoToolbox, NVENC, then VAAPI) at 960x540, or libx265 at its fastest
  setting at 640x360 if there is none. A generated filename ends in `-preview`. `--encoder` and `-D` override its
  choices, and the `preview_hardware_dimensions` and `preview_software_dimensions` settings change the default sizes.
- `-L`/`--lut` color grades clips with a 3D LUT file, such as an underwater LUT pack for iPhone. `--lut-input` (or the
  `lut_input` setting, `hlg` by default) says what kind of video the LUT expects, and ffswak warns when a clip doesn't
  match.
- Warnings when HDR won't survive an edit: joining HDR clips with SDR ones, or writing output below 10 bits.
- `--encoder` and the `video_encoder` setting choose the video encoder, including the hardware HEVC encoders
  `hevc_videotoolbox` (Mac), `hevc_nvenc` (NVIDIA) and `hevc_vaapi` (AMD and Intel on Linux), or any other encoder your
  FFmpeg has. The HEVC encoders come with quality settings that roughly match the default libx265 quality, and
  `video_quality` sets the quality in the chosen encoder's own scale.
- `--audio-encoder` and the `audio_encoder` setting choose the audio encoder, such as `aac_at` on a Mac or `alac` for
  lossless audio.
- The `video_encoder_device` setting picks the GPU for NVENC or the render device for VAAPI.
- The config template shows a commented-out example group for each common encoder.

### Changed

- The settings `video_codec`, `crf` and `audio_codec` are renamed to `video_encoder`, `video_quality` and
  `audio_encoder`. Config files with the old names still work; `video_codec` and `crf` print a warning.
- Graded video drops Dolby Vision metadata, where the encoder supports it, since the grade would make it wrong.

### Fixed

- Running ffswak on a Python older than 3.11 now says which version is needed, instead of failing with an import error.
- Encoding with `libx264` no longer fails because of an unsupported profile option.

## [0.2.0] - 2026-12-05

### Added

- A per-user config file, `~/.config/ffswak/config.toml` (or `$XDG_CONFIG_HOME/ffswak/config.toml`), for your own
  defaults, such as the output directory, container, encoders and stabilization settings. The first run creates it with
  every setting commented out and described. Command-line options still win over it, and a misspelled setting or wrong
  type stops with an error that names it.
- ffswak keeps `config.default.toml` beside your config file, an up-to-date reference copy of every setting and its
  current default. Your own `config.toml` is never rewritten.
- Audio-only output. Choosing `.m4a`, `.mp3`, `.opus`, `.flac` or `.wav` with `-o` drops any video and encodes the
  audio in that format, or copies it when it's compatible. Audio-only inputs keep the requested format instead of always
  becoming `.m4a`.
- `-o` can take just an extension, such as `-o mp3`, to choose the format while keeping the generated filename and
  default output directory.

### Changed

- The default output directory is now the current directory, instead of `~/Pictures/Import`. Set `output_dir` in the
  config file to choose another.
- Output formats other than `.mp4`, `.mov`, `.m4v`, `.mkv` and the audio formats above, such as `.avi` and `.ts`, are
  rejected before encoding starts. So are outputs with nothing to encode, such as audio-only output from inputs with no
  audio, and stabilizing audio-only output.
- The `hvc1` tag, which Apple players need for HEVC, is only applied to MP4-family files.

## [0.1.3] - 2026-12-02

### Added

- A live estimate of the finished file's size in the progress bar, colored to show early whether the encode is likely
  to be worth keeping. It appears for a single clip of at least 40 seconds, once 20 seconds have been encoded.
- `--version` prints the installed version.
- Running `ffswak` with no arguments shows the help, even when FFmpeg isn't installed.

### Fixed

- Pressing a key such as `q` during an encode no longer stops FFmpeg early and leaves a truncated file that ffswak
  reported as complete.
- When the encoded file isn't much smaller than the source, ffswak only copies the original video stream instead if the
  output format can hold its codec. Before, sources such as WMV failed to copy into MP4.
- If copying the original video stream fails, the encoded file is kept, instead of leaving no output at all.

## [0.1.2] - 2026-11-16

### Changed

- Missing stabilization support in FFmpeg is now an error rather than a warning, and only when you ask for
  stabilization.

### Fixed

- The reported size of the source media is more accurate, so the size comparison after an encode is too.
- Paths containing spaces are shown in a single color in ffswak's output.

## [0.1.1] - 2026-09-29

### Changed

- Updated the installation instructions shown on PyPI.

## [0.1.0] - 2026-09-29

First release on PyPI. ffswak scales, trims, joins (with fade transitions), speeds up, slows down, reverses, rotates,
crops and stabilizes video and audio, and re-encodes with HEVC and AAC.

### Added

- A clear error at startup when `ffmpeg` or `ffprobe` is missing.
- A warning when FFmpeg was built without stabilization support.
- Some global metadata, such as the creation time, is carried over to the output.

### Fixed

- Clips with different SDR color matrices are normalized before joining, so colors stay correct.
- Tripod mode implies stabilization, as intended.
- Transitions involving very short clips.
- Audio-only inputs, and MKV files without an audio bitrate.
- Copying audio streams into containers that can't hold them.
- Blank video is generated with the configured `ffmpeg`.

[Unreleased]: https://github.com/coppit/ffswak/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/coppit/ffswak/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/coppit/ffswak/compare/v0.1.3...v0.2.0
[0.1.3]: https://github.com/coppit/ffswak/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/coppit/ffswak/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/coppit/ffswak/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/coppit/ffswak/releases/tag/v0.1.0
