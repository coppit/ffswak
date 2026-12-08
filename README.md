# ffswak

[![Package](https://github.com/coppit/ffswak/actions/workflows/package.yml/badge.svg)](https://github.com/coppit/ffswak/actions/workflows/package.yml)

A Python wrapper for `ffmpeg` that simplifies common video and audio editing tasks.

Things you can do:

* Scale a video so that it isn't too large
* Extract a short clip from a long video or audio file
* Join clips from several files, with fade transitions
* Speed up, slow down, reverse, or change the volume of video and audio
* Rotate a video, automatically zooming so that there are no black spaces on the sides
* Stabilize a shaky video
* Crop to zoom in on part of a video
* Color grade a video with a LUT, such as an underwater LUT pack for iPhone
* Re-encode video using the HEVC encoder (h265), and audio using AAC
* Make a quick, low-resolution preview to check edits before the full encode
* Extract the audio from a video, or convert audio, as MP3, AAC, Opus, FLAC or WAV

# Getting Started

Make sure you have ffmpeg and ffprobe installed, and that you have Python 3.11 or newer:

```sh
ffmpeg -version
ffprobe -version
python3 --version
```

Install [uv](https://docs.astral.sh/uv/):

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Or on macOS:

```sh
brew install uv
```

Then install ffswak from [PyPI](https://pypi.org/project/ffswak/):

```sh
uv tool install ffswak
```

Alternatively, with [pipx](https://pipx.pypa.io/):

```sh
pipx install ffswak
```

Or with pip in a virtual environment:

```sh
python3 -m pip install ffswak
```

To try ffswak without installing a persistent command, run it in uv's isolated, cached environment:

```sh
uvx ffswak --help
```

FFmpeg and ffprobe must still be installed separately. On macOS, use `ffmpeg-full` for stabilization support; see the
[FFmpeg setup instructions](https://github.com/coppit/ffswak/blob/main/tests/README.md).

Use `-D` to choose output dimensions and `-O` to choose the output directory.

Test it out:

```sh
ffswak --help
```

# Configuration

The first time ffswak runs, it creates `~/.config/ffswak/config.toml` (or `$XDG_CONFIG_HOME/ffswak/config.toml`). The
file lists every setting, such as the default output directory, the output container, the video and audio encoders and
quality, and the stabilization parameters, with a description of each. Every setting starts commented out, so ffswak
uses its built-in default. To change a setting, uncomment it and edit its value:

```toml
output_dir = "~/Movies"
video_quality = 22
```

The video encoder defaults to libx265 (software HEVC). The file has a commented-out `video_encoder` and
`video_quality` pair for each supported hardware encoder (Apple VideoToolbox, NVIDIA NVENC and VAAPI), with notes on
their quality scales, speed and file size. Uncomment one pair to use it, or use `--encoder` to choose an encoder for
one run.

To check your edits before the full encode, add `--preview`. It makes a smaller, lower-quality video at least 10x as
fast. ffswak picks the first hardware encoder that works on your computer (VideoToolbox, NVENC, then VAAPI) and limits
the video to 960x540. Without one, it uses libx265's fastest preset at 640x360. Add `--encoder` or `-D` to override
either choice, or change the sizes with `preview_hardware_dimensions` and `preview_software_dimensions`. A generated
filename ends in `-preview`, such as `a-b-c-preview.mp4`.

Settings left commented out follow any future changes to the built-in defaults. Your file isn't updated when the
defaults change or settings are added, so ffswak keeps a read-only `config.default.toml` beside it that always shows the
current defaults and every available setting. ffswak doesn't read that file, so edit `config.toml` instead. Each user
has their own file, so several users can share one installation with different settings. Command-line options override
the file. ffswak stops with an error naming the setting if the file has a misspelled setting or a value of the wrong
type.

# Usage Examples

## Example 1: Scale and re-encode one video

```sh
ffswak input.mov
```

Scale down the video to fit in 1920x1080 (or 1080x1920 if it's a portrait video). Re-encode with the HEVC codec,
using the same video bitrate. Re-encode the audio using the AAC codec, if the bitrate is higher than 192k. Save the
output to the current directory, generating a new filename if the file already exists. Keep the pixel format, bit depth,
frame rate, etc. the same.

If the resulting file is less than 10% smaller, issue a warning. If it's less than 2% smaller (or even larger!) copy the
input file to the output location and issue a warning.

## Example 2: Join clips from two videos, with a fade transition

```sh
ffswak input1.mov -10 input2.mp4 0:15-1:10
```

Same as above, but join portions of two videos with a .5s fade transition. When possible, the time ranges will be
increased by .5s so that the part you care about isn't lost in the transition. If a time is omitted, such as `-10` or
`10-`, it implies the start or end of the input. You can also specify multiple time ranges for a single input, such as
`input.mov 5-10 15-20`.

If one video is 1280x720 and the other is 720x1280, the resulting output will be 1280x1080, with black bars. (1280 wide
because the 1280x720 is less than 1920x1080, but only 1080 high because 720x1280 is taller than the default max size of
1920x1080.) The output frame rate, pixel format, video/audio bitrates, etc. will be the maximum of the values from the
input files.

## Example 3: Stabilize and join multiple videos

```sh
ffswak -s input1.mov input2.mov
```

Stabilize all the videos and join them. The output file will be named input1-input2.mp4.

## Example 4: Global versus per-input options

```sh
ffswak -O ~/Desktop -v 2 -- input1.mov -s input2.mov
```

Increase the volume of all the videos by 100%, but stabilize only the second video. Write the output file to the
~/Desktop directory.

Use the `--` syntax whenever you need to specify per-input options. Global options go before the `--`. Per-input options
go before the file name, and any time ranges go after the file name.

## Example 5: Extract or convert audio

```sh
ffswak -o song.mp3 concert.mov 1:30-5:10
```

Save just the audio of part of a video as an MP3 file. The `-o` extension chooses the output format:

| Extension | Contents |
| --- | --- |
| `.mp4`, `.mov`, `.m4v`, `.mkv` | Video (HEVC) and audio (AAC). `.mp4` is the default. |
| `.m4a` | Audio only, AAC. Used automatically when every input is audio-only. |
| `.mp3` | Audio only, MP3. The most widely playable choice. |
| `.opus` | Audio only, Opus. The best quality for the file size. |
| `.flac` | Audio only, lossless FLAC. |
| `.wav` | Audio only, uncompressed 16-bit PCM. |

To choose the format but keep the generated filename and output directory, give just the extension: `ffswak -o mp3
concert.mov` writes `concert.mp3`.

With an audio-only extension, any video in the inputs is ignored, so video options such as cropping have no effect, and
stabilization is an error. Audio inputs work too: `ffswak -o clip.opus -p 1.5 podcast.m4a 10:00-20:00` speeds up ten
minutes of a podcast and saves it as Opus. As with video, compatible audio that needs no changes is copied rather than
re-encoded.

## Example 6: Cropping and slowing one clip

```sh
ffswak -- input.mov 0-10 -cs .5 -cl bc -s .5 input.mov 10-15 input.mov 15-20
```

For a 5-second clip in the middle, slow it down 50% and crop it to be 50% of the original size, centered on the bottom
center of the original image.

## Example 7: Color grading with a LUT

```sh
ffswak -L "iPhone LUT Blue Water.cube" dive.mov
```

Apply a 3D LUT (a `.cube` file, or `.3dl`, `.dat`, `.m3d` or `.csp`) to grade the colors. Like other per-file options,
it can apply to all inputs or just one: `ffswak -- -L warm.cube reef.mov shark.mov` grades only `reef.mov`. The LUT is
applied after stabilization analysis, so it doesn't affect motion detection, and before scaling.

A LUT is made for one kind of video, but a `.cube` file doesn't say which, so tell ffswak with `--lut-input`:

| `--lut-input` | Video the LUT expects |
| --- | --- |
| `hlg` | HDR video as iPhones record it by default (HLG). This is the default. |
| `pq` | HDR10 (PQ) video. |
| `sdr` | Standard (Rec.709) video, such as an iPhone recording with HDR turned off. |

Change the default with `lut_input` in your [configuration file](#configuration). ffswak reads each clip's color tags
and warns when a clip is a different kind of video than the LUT expects, since its colors will likely come out wrong.
Check the LUT's documentation to find which kind it expects.

ffswak applies the LUT to the clip's own colors without converting between HDR and SDR, the way LumaFusion does, so
graded HDR video stays HDR, with its HDR color tags. iPhone HDR video also carries Dolby Vision metadata, which
describes the colors before grading, so ffswak leaves it out of graded video (with FFmpeg 7.1 or newer, which can copy
it). The output is plain HLG, which plays as HDR on Apple devices and most others.

Every video container ffswak writes (`.mp4`, `.mov`, `.m4v`, `.mkv`) can carry HDR, with or without a LUT. ffswak warns
when HDR still won't come through: when joining HDR and SDR clips, since the output can be tagged as only one kind, and
when the video encoder can't write 10-bit video, which HDR needs to avoid banding.

# All Options

This help message shows all of the options

```
usage: ffswak [global options] -- [per-file options] input_file [time_ranges ...] [ [per-file options] input_file [time_ranges... ] ... ]

A Python wrapper for ffmpeg that simplifies common video and audio editing tasks.

TIME FORMAT is [[HH:]MM:]SS[.frac] or NNN[.frac] or .frac. Time ranges do not include
transition times. A warning will be issued if the end of an input file requires the transition to
include part of the specified time range.

Global options apply to all files. Per-file options override global options for a specific
file. "--" can be omitted if there are no per-file options.

Global-Only Options:
  General options, and options for the output file.

  -F, --frame-rate-limit FRAME_RATE_LIMIT
                        Maximum frame rate.
  -D, --dimensions-limit DIMENSIONS_LIMIT
                        Maximum dimensions. .5 means 50% as wide and tall; .5,1 means half as wide, full height; 16:9 means the largest possible video with that aspect
                        ratio; 1280x720 means exactly that size. Default: 1920x1080, or for --preview, 960x540 with a hardware encoder and 640x360 with a software one.
  --preview             Make a quick, lower-quality version to check the edits, at least 10x as fast as a normal encode. It uses the first hardware encoder that works
                        here (hevc_videotoolbox, hevc_nvenc or hevc_vaapi) with its fastest settings, or libx265 at its fastest preset if there's none, and makes the
                        video smaller. --encoder and -D override its choices.
  --encoder ENCODER     Video encoder, such as libx265, hevc_videotoolbox, hevc_nvenc or hevc_vaapi. It uses video_quality from the configuration file if it's the
                        configured video_encoder. Otherwise the common encoders use a quality that roughly matches libx265 at 20, and others use their own default. The
                        configuration file documents the common encoders. Default: libx265, or for --preview, ffswak's choice
  --audio-encoder AUDIO_ENCODER
                        Audio encoder for video containers and .m4a, such as aac, aac_at (macOS) or alac (lossless). Default: aac
  -o, --output-file OUTPUT_FILE
                        Output file. The extension chooses the container: .mp4, .mov, .m4v or .mkv for video, or .m4a, .mp3, .opus, .flac or .wav for audio only (any
                        video is dropped). An extension alone, such as "-o mp3", chooses the container but keeps the generated filename. Relative paths use -O if
                        specified, otherwise the current directory. Absolute paths override -O. Existing filenames get a random suffix.
  -O, --output-dir OUTPUT_DIR
                        Output directory, also used as the base for relative -o paths. Without -o, defaults to the configured output directory.
  -d, --debug           Enable debugging messages
  --help                Show this help message and exit.
  --version             Show the package version and exit.

Per-File Options:
  Options for each input file. Can be specified at the global or per-file level.

  -cl, --crop-location CROP_LOCATION
                        Cropped portion should be in the top/middle/bottom and left/center/right. ".2,.3" means 20% over from the left, and 30% down from the top. 100%
                        means the right side of the crop window will be aligned with the right side of the original video.
  -cs, --crop-size CROP_SIZE
                        Cropped portion size. .5 means 50% as wide and tall; .5,1 means half as wide, full height; 1280x720 means exactly that size
  -p, --speedup SPEEDUP
                        Change the speed. 2 means twice as fast. Audio tempo is adjusted to match.
  -r, --rotate ROTATE   Rotate the video, cropping as needed. Positive values are clockwise.
  -v, --volume VOLUME   Modify volume level. 2 means twice as loud. 0 means omit the audio track.
  -s, --stabilize       Stabilize the video
  -t, --tripod TRIPOD   Enable tripod-mode stabilization, using the frame at the specified time as the reference.
  -R, --reverse         Reverse the clip.
  -T, --transition-duration TRANSITION_DURATION
                        Transition duration when concatenating ranges, in TIME FORMAT.
  -I, --interlace-test  Enable testing the video for interlacing.
  -L, --lut LUT         Apply a 3D LUT, such as a .cube file, to grade the colors.
  --lut-input {hlg,pq,sdr}
                        The kind of video the LUT is made for: hlg (iPhone HDR), pq (HDR10) or sdr. ffswak warns when a clip is a different kind. Default: hlg

Generally speaking, bitrate, frame rate, etc. will be chosen to avoid degrading the quality.
Width and height will be automatically adjusted (with a warning) when it's obvious that they are
wrong. e.g. Width and height will be swapped when all the inputs are portrait instead of landscape.

Default settings, such as the output directory and encoders, are in ~/.config/ffswak/config.toml.
```

# Known Issues and Limitations

iPhones produce extra metadata streams. Those get lost if the file is re-encoded. ffswak preserves a small whitelist of
global descriptive tags only when all non-blank source values agree. (Missing values do not prevent preservation.) It
computes `creation_time` from the earliest selected source clip (each file's recording time plus the start offset of
each clip). The whitelist includes GPS/location tags for personal-media use, so remove location metadata before sharing
a video if you do not want to disclose where it was recorded. Alternatively, remove location tags from
`preserved_metadata_keys` in your [configuration file](#configuration). Run ffprobe on the input and output to compare metadata.

FFmpeg 9.1's built-in `aac` encoder can hang forever, at 100% CPU, on audio where silence is followed by sound
([FFmpeg issue 25580](https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/25580), fixed in FFmpeg's development version). ffswak
makes exactly that kind of audio when it joins a clip that has no audio with a later clip that has audio. With FFmpeg 9.1
and the `aac` encoder, ffswak stops with an error instead of starting an encode that never finishes. To join such clips,
choose another audio encoder, such as `--audio-encoder aac_at` on a Mac (or `audio_encoder = "aac_at"` in your
[configuration file](#configuration)), or use another FFmpeg version.

I add features as I need them. Feel free to suggest enhancements or report problems in the
[issue tracker](https://github.com/coppit/ffswak/issues).

# Author

David Coppit `<david@coppit.org>`

# License

ffswak is licensed under the GNU General Public License, version 3 only. See [LICENSE](LICENSE). Its
interlace-detection policy is adapted from mpv's
[`TOOLS/idet.sh`](https://github.com/mpv-player/mpv/blob/master/TOOLS/idet.sh), which is GPL-2.0-or-later and therefore
compatible with GPL-3.0.

# Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development setup and checks. The detailed regression-test guide is in
[tests/README.md](tests/README.md). Maintainers can find release instructions in [DEVELOPMENT.md](DEVELOPMENT.md).
