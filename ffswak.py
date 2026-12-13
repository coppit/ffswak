#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only

# Require Python 3.11 so installations receive a currently supported interpreter. Check before the other imports, some
# of which need 3.11 (such as tomllib), so that an older Python gets this message instead of an ImportError.
import sys

MIN_PYTHON_MAJOR = 3
MIN_PYTHON_MINOR = 11

if sys.version_info < (MIN_PYTHON_MAJOR, MIN_PYTHON_MINOR):
    sys.exit(f"Error: This script requires Python {MIN_PYTHON_MAJOR}.{MIN_PYTHON_MINOR} or newer. "
             f"You are running Python {sys.version.split(' ')[0]}.")

#-----------------------------------------------------------------------------------------------------------------------

import argparse, atexit, copy, datetime, json, math, os, random, re, select, shlex, shutil, signal, subprocess
import tempfile, textwrap, threading, time, tomllib
from dataclasses import dataclass, field, fields
from enum import Enum
from fractions import Fraction as FractionBase
from functools import cache, cached_property, lru_cache
from importlib.metadata import PackageNotFoundError, version
from pprint import pformat
from typing import NamedTuple

import ffmpeg, humanize, psutil
from rich.console import Console
from rich.highlighter import ReprHighlighter
from rich.markup import escape
from rich.progress import Progress, ProgressColumn, BarColumn, TextColumn, TimeRemainingColumn
from rich.text import Text
from rich.traceback import install as install_pretty_exceptions

#-----------------------------------------------------------------------------------------------------------------------

# A recognized audio stream can omit its bit rate, particularly in Matroska. Zero is a sentinel for that case: it is
# enough to retain or stream-copy the audio, while a filtered stream is re-encoded at the configured AAC bitrate.
UNKNOWN_AUDIO_BITRATE = 0

#-----------------------------------------------------------------------------------------------------------------------

# A container ffswak can write, identified by its output filename extension. Its properties:
#
# - audio_only: Drop any video in the inputs.
# - audio_encoder, audio_bitrate: Used when the audio can't be stream-copied. Lossless encoders take no bitrate. A
#   container that names no encoder uses the chosen audio encoder (audio_encoder or --audio-encoder) and audio_bitrate.
# - lossless: Copy compatible audio regardless of its bitrate, since re-encoding it can't make it smaller.
# - audio_copy_codecs, video_copy_codecs: Input codecs that can be stream-copied into the container. None means any.
#   Keep these deliberately conservative: re-encoding a compatible-but-unlisted codec is preferable to producing an
#   FFmpeg muxer failure. For example, MP4 can't hold WMV2 video.
# - hvc1_tag: Tag HEVC video as hvc1, which macOS needs to show thumbnails and play it.
# - ffmpeg_format: Override FFmpeg's choice of muxer from the extension.
@dataclass(frozen=True)
class OutputContainer:
    extension: str
    audio_only: bool = False
    audio_encoder: str | None = None
    audio_bitrate: str | None = None
    lossless: bool = False
    audio_copy_codecs: set | frozenset | None = frozenset()
    video_copy_codecs: set | frozenset | None = frozenset()
    hvc1_tag: bool = False
    ffmpeg_format: str | None = None

    #-------------------------------------------------------------------------------------------------------------------

    # The encoder and bitrate for audio that can't be stream-copied. A container that names no encoder uses
    # default_encoder, the chosen audio encoder, and the configured audio_bitrate.
    def audio_encoding(self, default_encoder):
        if self.audio_encoder is None:
            return default_encoder, CONFIG.audio_bitrate

        return self.audio_encoder, self.audio_bitrate

    #-------------------------------------------------------------------------------------------------------------------

    def can_copy_audio_codec(self, codec):
        return self.audio_copy_codecs is None or codec in self.audio_copy_codecs

    #-------------------------------------------------------------------------------------------------------------------

    def can_copy_video_codec(self, codec):
        return self.video_copy_codecs is None or codec in self.video_copy_codecs

#-----------------------------------------------------------------------------------------------------------------------

# The containers ffswak can write, by output filename extension. Omitted properties take the defaults in
# OutputContainer.
#
# Opus gives the best audio quality for its size (128k is transparent for stereo music), AAC is the most widely
# supported efficient codec, and MP3 plays nearly everywhere.
OUTPUT_CONTAINERS = {container.extension: container for container in (
    # Video containers. These use the chosen video and audio encoders, and the configured audio_bitrate.
    OutputContainer('.mp4', audio_copy_codecs={'aac', 'alac'},
                    video_copy_codecs={'h264', 'hevc', 'mpeg4', 'av1', 'vp9'}, hvc1_tag=True),
    OutputContainer('.mov', audio_copy_codecs={'aac', 'alac'},
                    video_copy_codecs={'h264', 'hevc', 'mpeg4', 'av1', 'prores'}, hvc1_tag=True),
    # .m4v can contain HEVC in an MP4 container, but FFmpeg's extension guessing selects the legacy iPod muxer, which
    # rejects HEVC.
    OutputContainer('.m4v', audio_copy_codecs={'aac', 'alac'}, video_copy_codecs={'h264', 'hevc', 'mpeg4'},
                    hvc1_tag=True, ffmpeg_format='mp4'),
    OutputContainer('.mkv', audio_copy_codecs=None, video_copy_codecs=None),

    # Audio-only containers
    OutputContainer('.m4a', audio_only=True, audio_copy_codecs={'aac', 'alac'}),
    OutputContainer('.mp3', audio_only=True, audio_encoder='libmp3lame', audio_bitrate='192k',
                    audio_copy_codecs={'mp3'}),
    OutputContainer('.opus', audio_only=True, audio_encoder='libopus', audio_bitrate='128k',
                    audio_copy_codecs={'opus'}),
    OutputContainer('.flac', audio_only=True, audio_encoder='flac', audio_bitrate=None, lossless=True,
                    audio_copy_codecs={'flac'}),
    OutputContainer('.wav', audio_only=True, audio_encoder='pcm_s16le', audio_bitrate=None, lossless=True,
                    audio_copy_codecs={'pcm_s16le', 'pcm_s24le', 'pcm_s32le', 'pcm_f32le'}),
)}

#-----------------------------------------------------------------------------------------------------------------------

# The kinds of video a LUT can be made for, by the name used in --lut-input and the lut_input setting. A .cube file
# doesn't record which kind it expects, so the user has to say.
LUT_INPUTS = {
    'hlg': 'HLG HDR',
    'pq': 'PQ (HDR10) HDR',
    'sdr': 'SDR',
}

# ffprobe's color_transfer names for HDR video. Any other transfer, or none, is treated as SDR.
HDR_TRANSFERS = {
    'arib-std-b67': 'hlg',
    'smpte2084': 'pq',
}

#-----------------------------------------------------------------------------------------------------------------------

# A video encoder, chosen with the video_encoder setting or --encoder. Any encoder the user's FFmpeg has can be used.
# The common ones in VIDEO_ENCODERS have their own quality option and a default quality, since each has its own quality
# scale. Those defaults and notes come from docs/encode-speed-testing.md, measured in December 2026. Its properties:
#
# - quality_option: The FFmpeg option that video_quality sets.
# - default_quality: Used when video_quality isn't set. Roughly matches libx265 at crf 20. None leaves the quality to
#   the encoder's own default.
# - options: Other FFmpeg options, the ones the quality was calibrated with.
# - cap_bitrate: Cap the bitrate at the source's with -maxrate, so that the quality setting can't balloon the file.
#   VideoToolbox ignores -q:v when -maxrate is set and switches to bitrate control, so it gets no cap.
# - upload_pixel_formats: For encoders that take hardware frames (VAAPI), the software formats that are uploaded to the
#   device. FFmpeg reports only the hardware format for these encoders.
# - device_example: An example video_encoder_device, for encoders that can be pointed at a GPU. Shown with the encoder
#   in the template.
# - default_device: The device to use when video_encoder_device isn't set, for encoders that need one.
# - device_option: The FFmpeg output option that the device sets, for encoders that take the GPU as one.
# - template_doc: Describes the quality scale in the configuration file template.
# - preview_options: For --preview, options that override options to trade quality for speed.
# - preview_hwaccel: For --preview, the -hwaccel decoder to read the inputs with, where it was measured to help. It
#   made VideoToolbox previews (M1 Pro) and NVENC previews (RTX 2060 SUPER) about 1.6x as fast. On an AMD Radeon 610M,
#   VAAPI decoding was slower than the CPU's (a Ryzen 9 7950X3D), so VAAPI previews decode in software.
@dataclass(frozen=True)
class VideoEncoder:
    name: str
    quality_option: str
    default_quality: int | None
    template_doc: str
    options: dict = field(default_factory=dict)
    cap_bitrate: bool = True
    upload_pixel_formats: tuple | None = None
    device_example: str | None = None
    default_device: str | None = None
    device_option: str | None = None
    preview_options: dict = field(default_factory=dict)
    preview_hwaccel: str | None = None

    # Name endings of FFmpeg's hardware encoders, such as hevc_qsv or h264_amf.
    HARDWARE_SUFFIXES = ('_videotoolbox', '_nvenc', '_vaapi', '_qsv', '_amf', '_mf', '_v4l2m2m', '_vulkan')

    # For --preview, the hardware encoders to try, fastest first.
    PREVIEW_ENCODERS = ('hevc_videotoolbox', 'hevc_nvenc', 'hevc_vaapi')

    #-------------------------------------------------------------------------------------------------------------------

    # The encoder for name: a common one with known settings, or another one from the user's FFmpeg. Most software
    # encoders, such as libx264, libsvtav1 and libvpx-vp9, take -crf, so other encoders get video_quality as -crf.
    @staticmethod
    def named(name):
        if name in VIDEO_ENCODERS:
            return VIDEO_ENCODERS[name]

        return VideoEncoder(name, quality_option='crf', default_quality=None, template_doc='')

    #-------------------------------------------------------------------------------------------------------------------

    # For --preview without --encoder: the first hardware encoder in PREVIEW_ENCODERS that works here, or libx265.
    @staticmethod
    def fastest_working():
        available = available_encoders(CONFIG.ffmpeg)

        for name in VideoEncoder.PREVIEW_ENCODERS:
            if name in available and VideoEncoder.works(CONFIG.ffmpeg, name, CONFIG.device_for(name)):
                return VIDEO_ENCODERS[name]

        return VIDEO_ENCODERS['libx265']

    #-------------------------------------------------------------------------------------------------------------------

    # Whether the named encoder can encode a frame. FFmpeg lists hardware encoders that it was built with even when the
    # computer has no such hardware, or its driver is missing, so the only way to know is to try one.
    @staticmethod
    @lru_cache
    def works(ffmpeg_command, name, device):
        encoder = VideoEncoder.named(name)
        command = [ffmpeg_command, '-hide_banner', '-loglevel', 'error']
        video_filter = 'format=yuv420p'

        if encoder.upload_pixel_formats is not None:
            command += ['-vaapi_device', device]
            video_filter = f"format={encoder.upload_pixel_formats[0]},hwupload"

        command += ['-f', 'lavfi', '-i', 'color=black:size=320x240:duration=0.1', '-vf', video_filter, '-frames:v', '1',
                    '-c:v', name]

        if encoder.device_option is not None and device is not None:
            command += [f"-{encoder.device_option}", device]

        command += ['-f', 'null', '-']

        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as error:
            dprint(f"Cannot use {name} for the preview: {error}")
            return False

        if result.returncode != 0:
            dprint(f"Cannot use {name} for the preview: {result.stderr.strip()}")

        return result.returncode == 0

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def is_hardware(self):
        return self.name.endswith(VideoEncoder.HARDWARE_SUFFIXES)

    #-------------------------------------------------------------------------------------------------------------------

    # The largest output size for --preview without -D.
    @property
    def preview_dimensions(self):
        return CONFIG.preview_hardware_dimensions if self.is_hardware else CONFIG.preview_software_dimensions

    #-------------------------------------------------------------------------------------------------------------------

    # The pixel formats this encoder can be given.
    def pixel_formats(self, ffmpeg_command):
        if self.upload_pixel_formats is not None:
            return self.upload_pixel_formats

        return encoder_pixel_formats(ffmpeg_command, self.name)

    #-------------------------------------------------------------------------------------------------------------------

    # FFmpeg output options for encoding pixel_format video at the given quality on the given device (None for the
    # encoder's choice), capped at max_bitrate where the encoder honors a cap. A preview uses the faster settings.
    def encode_options(self, pixel_format, quality, max_bitrate, device, preview=False):
        options = dict(self.options)

        if preview:
            options.update(self.preview_options)

        if quality is not None:
            options[self.quality_option] = quality

        # Hardware encoders were calibrated with the profile set explicitly. libx265 picks main10 by itself.
        # libx264 calls its 10-bit profile high10, and picks it by itself too.
        if self.is_hardware and self.name in VIDEO_ENCODERS and parse_pixel_format(pixel_format)['depth'] == 10:
            options['profile:v'] = 'main10'

        # The encoder reads frames the filters upload to the device, so it takes no software pixel format.
        if self.upload_pixel_formats is None:
            options['pix_fmt'] = pixel_format

        if self.device_option is not None and device is not None:
            options[self.device_option] = device

        if self.cap_bitrate:
            options['maxrate'] = max_bitrate
            options['bufsize'] = 2*max_bitrate

        return options

#-----------------------------------------------------------------------------------------------------------------------

VIDEO_ENCODERS = {encoder.name: encoder for encoder in (
    VideoEncoder('libx265', quality_option='crf', default_quality=20, preview_options={'preset': 'ultrafast'},
                 template_doc="libx265: software HEVC, the default. video_quality is the constant rate factor, from 0 "
                              "to 51; lower is better quality and larger files. 20 gave the highest VMAF score on a "
                              "video directly from an iPhone; lower values blew up the size without improving "
                              "quality."),
    # FFmpeg's H.265 guide says x265 at crf 28 looks like x264 at crf 23, which puts x265's 20 at about x264's 15-16.
    VideoEncoder('libx264', quality_option='crf', default_quality=16, preview_options={'preset': 'ultrafast'},
                 template_doc="libx264: software H.264, for players that can't play HEVC. video_quality is the "
                              "constant rate factor, from 0 to 51; lower is better quality and larger files. 16 "
                              "should roughly match libx265 at 20 (estimated from FFmpeg's guidance, not measured), "
                              "with noticeably larger files. It was about 3x as fast as libx265 on an M1 Pro. HDR "
                              "(10-bit) video stays 10-bit, which many devices, including Apple's, can't play as "
                              "H.264."),
    VideoEncoder('hevc_videotoolbox', quality_option='q:v', default_quality=65,
                 options={'prio_speed': 1}, cap_bitrate=False, preview_hwaccel='videotoolbox',
                 template_doc="hevc_videotoolbox: Apple hardware HEVC, on macOS. video_quality is -q:v, from 1 to "
                              "100; higher is better quality and larger files. 65 roughly matches libx265 at 20, with "
                              "files 234-390% of libx265's size on iPhone HDR clips (70 was needed for some SDR "
                              "clips, at 163-214%). It was 6-12x as fast as libx265 on an M1 Pro. Its bitrate isn't "
                              "capped at the source's, since a cap turns off its quality mode."),
    # -b:v 0 keeps NVENC's default bitrate target from limiting -cq. The explicit -maxrate (the source's bitrate)
    # replaces an implicit ceiling of about 17-19 Mbps that NVENC otherwise applied.
    VideoEncoder('hevc_nvenc', quality_option='cq', default_quality=26,
                 options={'preset': 'p6', 'tune': 'hq', 'rc': 'vbr', 'spatial-aq': 1, 'temporal-aq': 1,
                          'rc-lookahead': 32, 'bf': 3, 'b:v': 0},
                 device_example='0', device_option='gpu', preview_options={'preset': 'p1'}, preview_hwaccel='cuda',
                 template_doc="hevc_nvenc: NVIDIA hardware HEVC. video_encoder_device chooses the GPU, numbered from "
                              "0; without it, NVENC picks. video_quality is -cq, from 1 to 51; lower is better "
                              "quality and larger files. 26 roughly matches libx265 at 20, with files 107-210% of "
                              "libx265's size on iPhone HDR clips. It was 5-10x as fast as libx265 on an RTX 2060 "
                              "SUPER."),
    # On AMD (Mesa radeonsi), the driver encodes with its own VPS/SPS/PPS rather than the ones FFmpeg puts in the
    # file's hvcC box. An hvc1-tagged file has only the hvcC copies, so it decodes as garbage with no error.
    # extract_extradata rebuilds hvcC from the headers in the bitstream. See TODO.md.
    VideoEncoder('hevc_vaapi', quality_option='qp', default_quality=22,
                 options={'rc_mode': 'CQP', 'bsf:v': 'extract_extradata'}, upload_pixel_formats=('nv12', 'p010le'),
                 device_example='/dev/dri/renderD128', default_device='/dev/dri/renderD128',
                 template_doc="hevc_vaapi: VAAPI hardware HEVC on Linux, such as on AMD GPUs. video_encoder_device "
                              "chooses the GPU, by its render node; without it, ffswak uses /dev/dri/renderD128. "
                              "video_quality is -qp, from 0 to 52; lower is better quality and larger files. 22 "
                              "roughly matches libx265 at 20, with files 205-304% of libx265's size on iPhone HDR "
                              "clips (26 was enough for SDR clips, at 94-153%). It was 2-6x as fast as libx265 on an "
                              "AMD Radeon 610M."),
)}

#-----------------------------------------------------------------------------------------------------------------------

# Common audio encoders for video containers, documented in the configuration file template, with an example
# audio_bitrate. Lossless encoders take no bitrate.
class AudioEncoderExample(NamedTuple):
    doc: str
    bitrate: str | None

#-----------------------------------------------------------------------------------------------------------------------

AUDIO_ENCODER_EXAMPLES = {
    'aac': AudioEncoderExample("aac: FFmpeg's own AAC encoder, the default. It's in every FFmpeg build.", '192k'),
    'aac_at': AudioEncoderExample("aac_at: Apple's AAC encoder, on macOS. It sounds better than aac at the same "
                                  "bitrate.", '192k'),
    'alac': AudioEncoderExample("alac: Apple Lossless. It keeps the audio exactly, in much larger files. It doesn't "
                                "use audio_bitrate.", None),
}

#-----------------------------------------------------------------------------------------------------------------------

class ConfigError(Exception):
    pass

#-----------------------------------------------------------------------------------------------------------------------

# User settings. Each user can override them in their own configuration file (see Config.path()), and command-line
# options override both. A setting the file leaves out keeps the built-in default below, so changes to these defaults
# still reach users who have a configuration file. Each field's doc is copied into the generated template.
@dataclass
class Config:
    FILENAME = 'config.toml'
    REFERENCE_FILENAME = 'config.default.toml'
    TEMPLATE_WIDTH = 120

    # Settings that were renamed, by their old names. The old names still work, with a warning.
    RENAMED_SETTINGS = {'video_codec': 'video_encoder', 'crf': 'video_quality', 'audio_codec': 'audio_encoder'}

    output_dir: str = field(default='.', metadata=dict(
        doc='Output directory for generated filenames, used when -O is not given. "." is the current directory, and '
            "other relative paths are relative to it."))
    output_extension: str = field(default='mp4', metadata=dict(
        doc="Output container for generated filenames, such as mp4, mov or mkv. Use -o to choose another container, "
            "including an audio-only one."))
    max_dimensions: str = field(default='1920x1080', metadata=dict(
        doc="Default for -D, the maximum output dimensions."))
    # Each makes a preview at least 10x as fast as libx265 at crf 20 (preset medium) at 1080p. VideoToolbox at 960x540
    # was 16x as fast on an M1 Pro, with hardware decoding. libx265 ultrafast at 960x540 was only about 10x as fast,
    # before counting the cost of decoding, so software encodes drop to 640x360.
    preview_hardware_dimensions: str = field(default='960x540', metadata=dict(
        doc="Default for -D with --preview, when the preview uses a hardware encoder."))
    preview_software_dimensions: str = field(default='640x360', metadata=dict(
        doc="Default for -D with --preview, when the preview uses a software encoder, which is much slower."))

    warning_threshold: float = field(default=10, metadata=dict(
        doc="Warn if the encoded file is only this many percent smaller than the input, or less. (It always warns if "
            "the encoded file is larger.)"))
    copy_threshold: float = field(default=2, metadata=dict(
        doc="Copy the input instead, if no transformations were requested and the encoded file is less than this "
            "many percent smaller."))

    interlaced_frame_sample: int = field(default=360, metadata=dict(
        doc="Frames to analyze for -I. Enough are needed for mpv's idet policy to make a meaningful decision."))
    interlaced_min_determined_frames: int = field(default=200, metadata=dict(
        doc="Analyzed frames that must be classified before -I decides whether a video is interlaced."))

    vidstab_mincontrast: float = field(default=.1, metadata=dict(
        doc="Stabilization detection: minimum contrast. Details are at https://github.com/georgmartius/vid.stab"))
    vidstab_shakiness: int = field(default=8, metadata=dict(
        doc="Stabilization detection: shakiness, from 1 (little) to 10. The vid.stab default is 5."))
    vidstab_smoothing: int = field(default=20, metadata=dict(
        doc="Stabilization transformation: smoothing. Setting this too high sometimes crops the video more than one "
            "would like."))
    vidstab_zoom: float = field(default=20, metadata=dict(
        doc="Stabilization transformation: zoom percentage."))
    vidstab_zoom_option: int = field(default=2, metadata=dict(
        doc="Stabilization transformation: optimal zoom. 0 is disabled, 1 lets strong movements lead to borders, 2 "
            "means no borders."))

    lut_input: str = field(default='hlg', metadata=dict(
        doc='Default for --lut-input, the kind of video that LUTs given with --lut are made for: "hlg" for the HDR '
            'video that iPhones record by default, "pq" for HDR10 video, or "sdr" for standard (Rec.709) video. A '
            ".cube file doesn't record this, so check the LUT's documentation. ffswak warns when a clip doesn't "
            "match."))

    video_encoder: str = field(default='libx265', metadata=dict(
        doc="Default for --encoder, the video encoder, and video_quality, its quality setting. Each encoder has its "
            "own quality scale, so to change them, uncomment one of the pairs below. These are common examples: "
            'which encoders you can use depends on your FFmpeg build ("ffmpeg -encoders" lists them), and any of them '
            "works here. Without video_quality, the examples use the value shown, which roughly matches libx265 at "
            "20, and other encoders use their own default. Other encoders get video_quality as -crf, which most "
            "software encoders, such as libx264 and libsvtav1, take. video_quality applies only to this encoder, so "
            "--encoder with another one uses that one's default. ffswak stops with FFmpeg's error if the encoder "
            "isn't available or rejects the quality. Sizes and speeds are from 1080p test clips in December 2026; "
            "see https://github.com/coppit/ffswak/blob/main/docs/encode-speed-testing.md",
        template_examples=lambda: Config.encoder_examples()))
    video_quality: int | None = field(default=None, metadata=dict(
        doc="Quality for video_encoder, in its own scale.", in_template=False))
    video_encoder_device: str = field(default='', metadata=dict(
        doc='The GPU for video_encoder, in its own form. "" leaves the choice to the encoder.', in_template=False))
    audio_encoder: str = field(default='aac', metadata=dict(
        doc="Default for --audio-encoder, the audio encoder for video containers and .m4a. The other audio-only "
            "containers have their own encoders. These are common examples: which encoders you can use depends on "
            'your FFmpeg build ("ffmpeg -encoders" lists them), and any of them works here if the container can hold '
            "its audio. ffswak stops with FFmpeg's error if the encoder isn't available. audio_bitrate applies to "
            "any lossy encoder.",
        template_examples=lambda: Config.audio_encoder_examples()))
    audio_bitrate: str = field(default='192k', metadata=dict(
        doc="Audio bitrate for audio_encoder. Lossless encoders, such as alac, ignore it.", in_template=False))

    preserved_metadata_keys: list[str] = field(default_factory=lambda: [
        'title', 'artist', 'author', 'album', 'album_artist', 'genre', 'composer', 'copyright', 'description',
        'comment', 'make', 'model', 'location', 'location-eng', 'com.apple.quicktime.location.ISO6709',
    ], metadata=dict(
        doc="Global descriptive tags that can safely describe an edited output. A tag is copied only when every "
            'non-blank source value agrees; missing values are treated as "don\'t care." Location is included for '
            "personal-media use; remove the location keys if you share videos and don't want to disclose where "
            "they were recorded."))

    ffmpeg: str = field(default='ffmpeg', metadata=dict(
        doc="The ffmpeg program to run, such as the full path to a particular build."))

    #-------------------------------------------------------------------------------------------------------------------

    # Relative to the current directory at the time it's used
    @property
    def expanded_output_dir(self):
        return os.path.abspath(os.path.expanduser(self.output_dir))

    #-------------------------------------------------------------------------------------------------------------------

    # The output extension with a leading dot, such as ".mp4"
    @property
    def output_container_extension(self):
        return '.' + self.output_extension.lower().removeprefix('.')

    #-------------------------------------------------------------------------------------------------------------------

    # The quality to use with the named encoder. video_quality is in video_encoder's scale, so another encoder, chosen
    # with --encoder, uses its own default.
    def quality_for(self, encoder_name):
        if encoder_name == self.video_encoder and self.video_quality is not None:
            return self.video_quality

        return VideoEncoder.named(encoder_name).default_quality

    #-------------------------------------------------------------------------------------------------------------------

    # The device to use with the named encoder, or None for the encoder's own choice. Like video_quality,
    # video_encoder_device is in video_encoder's form, so another encoder, chosen with --encoder, uses its own default.
    def device_for(self, encoder_name):
        if encoder_name == self.video_encoder and self.video_encoder_device != '':
            return self.video_encoder_device

        return VideoEncoder.named(encoder_name).default_device

    #-------------------------------------------------------------------------------------------------------------------

    # Follows the XDG base directory specification: $XDG_CONFIG_HOME/ffswak/config.toml, or
    # ~/.config/ffswak/config.toml.
    @staticmethod
    def path():
        config_home = os.environ.get('XDG_CONFIG_HOME', '')

        # The specification says to ignore a relative path.
        if not os.path.isabs(config_home):
            config_home = os.path.join(os.path.expanduser('~'), '.config')

        return os.path.join(config_home, 'ffswak', Config.FILENAME)

    #-------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def reference_path():
        return os.path.join(os.path.dirname(Config.path()), Config.REFERENCE_FILENAME)

    #-------------------------------------------------------------------------------------------------------------------

    # Returns the defaults overridden by the settings in the file at path. A missing file means no overrides.
    @classmethod
    def load(cls, path):
        try:
            with open(path, 'rb') as config_file:
                settings = tomllib.load(config_file)
        except FileNotFoundError:
            return cls()
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path} is not valid TOML: {e}")
        except OSError as e:
            raise ConfigError(f"Cannot read {path}: {e.strerror}")

        config_fields = {config_field.name: config_field for config_field in fields(cls)}

        for old_name, new_name in cls.RENAMED_SETTINGS.items():
            if old_name not in settings:
                continue

            if new_name in settings:
                raise ConfigError(f"{path} sets both {new_name} and {old_name}, its old name. Remove {old_name}.")

            warn_once(f"[yellow1]WARNING[/]: The {old_name} setting in {escape(str(path))} is now called {new_name}. "
                      "Rename it, since the old name may stop working in a future version.")
            settings[new_name] = settings.pop(old_name)

        for name, value in settings.items():
            if name not in config_fields:
                raise ConfigError(f"Unknown setting {name!r} in {path}. Known settings: {', '.join(config_fields)}")

            settings[name] = cls._checked_value(path, config_fields[name], value)

        config = cls(**settings)

        if config.output_container_extension not in OUTPUT_CONTAINERS:
            raise ConfigError(f"output_extension {config.output_extension!r} in {path} is not supported. Supported "
                              f"extensions: {', '.join(OUTPUT_CONTAINERS)}")

        if config.lut_input not in LUT_INPUTS:
            raise ConfigError(f"lut_input {config.lut_input!r} in {path} is not supported. Supported values: "
                              f"{', '.join(LUT_INPUTS)}")

        for name in ('max_dimensions', 'preview_hardware_dimensions', 'preview_software_dimensions'):
            try:
                dimensions_type(getattr(config, name))
            except argparse.ArgumentTypeError as e:
                raise ConfigError(f"{name} in {path}: {e}")

        return config

    #-------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _checked_value(path, config_field, value):
        expected = config_field.type

        # TOML booleans are Python ints, but are never a sensible number here.
        if isinstance(value, bool):
            valid = False
        elif expected is float:
            valid = isinstance(value, (int, float))
        elif expected == int | None:
            valid = isinstance(value, int)
        elif expected == list[str]:
            valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
        else:
            valid = isinstance(value, expected)

        if not valid:
            description = {int: 'a whole number', int | None: 'a whole number', float: 'a number',
                           str: 'a quoted string'}.get(expected, 'a list of quoted strings')
            raise ConfigError(f"{config_field.name} in {path} must be {description}, not {value!r}")

        return value

    #-------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _toml_value(value):
        if isinstance(value, str):
            # JSON string escapes are valid in TOML basic strings.
            return json.dumps(value)

        if isinstance(value, list):
            items = textwrap.wrap(' '.join(Config._toml_value(item) + ',' for item in value),
                                  width=Config.TEMPLATE_WIDTH - 6, break_long_words=False, break_on_hyphens=False)
            return '[\n' + ''.join(f"    {line}\n" for line in items) + ']'

        return repr(value)

    #-------------------------------------------------------------------------------------------------------------------

    # A configuration file with every setting commented out, so that it documents the settings without pinning their
    # current defaults. The user's file starts as this template; the reference copy is regenerated whenever it changes.
    @classmethod
    def template(cls, reference=False):
        defaults = cls()

        if reference:
            introduction = f"ffswak's current built-in defaults, for reference. ffswak does not read this file, and " \
                f"replaces it whenever the defaults or settings change. To change a setting, edit {cls.FILENAME} " \
                "in this directory instead."
        else:
            introduction = "ffswak configuration. Every setting below is commented out, so ffswak uses its built-in " \
                "default. To change a setting, uncomment it and edit its value. Settings left commented out follow " \
                "any future changes to the built-in defaults. Command-line options override these settings. " \
                f"{cls.REFERENCE_FILENAME} in this directory always shows the current defaults and settings."

        lines = cls._template_comment(introduction)

        for config_field in fields(cls):
            metadata = config_field.metadata

            # Documented along with another setting
            if not metadata.get('in_template', True):
                continue

            lines.append('')
            lines += cls._template_comment(metadata['doc'])

            if 'template_examples' in metadata:
                lines += metadata['template_examples']()
            else:
                setting = f"{config_field.name} = {cls._toml_value(getattr(defaults, config_field.name))}"
                lines += [f"# {line}" for line in setting.split('\n')]

        return '\n'.join(lines) + '\n'

    #-------------------------------------------------------------------------------------------------------------------

    @classmethod
    def _template_comment(cls, text):
        return textwrap.wrap(text, width=cls.TEMPLATE_WIDTH, initial_indent='# ', subsequent_indent='# ',
                             break_long_words=False, break_on_hyphens=False)

    #-------------------------------------------------------------------------------------------------------------------

    # A commented-out video_encoder and video_quality pair for each encoder, for the user to uncomment one. Encoders
    # that can be pointed at a GPU also show that setting.
    @classmethod
    def encoder_examples(cls):
        lines = []

        for encoder in VIDEO_ENCODERS.values():
            lines.append('')
            lines += cls._template_comment(encoder.template_doc)
            lines += [f"# video_encoder = {cls._toml_value(encoder.name)}",
                      f"# video_quality = {encoder.default_quality}"]

            if encoder.device_example is not None:
                lines.append(f"# video_encoder_device = {cls._toml_value(encoder.device_example)}")

        return lines

    #-------------------------------------------------------------------------------------------------------------------

    # A commented-out audio_encoder and audio_bitrate pair for each common audio encoder, for the user to uncomment one.
    # Lossless encoders have no bitrate.
    @classmethod
    def audio_encoder_examples(cls):
        lines = []

        for name, example in AUDIO_ENCODER_EXAMPLES.items():
            lines.append('')
            lines += cls._template_comment(example.doc)
            lines.append(f"# audio_encoder = {cls._toml_value(name)}")

            if example.bitrate is not None:
                lines.append(f"# audio_bitrate = {cls._toml_value(example.bitrate)}")

        return lines

    #-------------------------------------------------------------------------------------------------------------------

    # Write the template on first run, so that users can discover the settings. Never replace an existing file.
    @classmethod
    def write_template(cls, path):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)

            with open(path, 'x') as config_file:
                config_file.write(cls.template())
        except FileExistsError:
            return
        except OSError as e:
            eprint(f"[yellow1]WARNING[/]: Could not create the configuration file {escape(path)}: {e.strerror}")
            return

        cprint(f"Created the configuration file {escape(path)}. Edit it to change ffswak's defaults.")

    #-------------------------------------------------------------------------------------------------------------------

    # Keep a read-only copy of the current template beside the user's file, since the user's own copy goes stale as
    # defaults change and settings are added. It's compared by content rather than by version, so that a source checkout
    # also stays current.
    @classmethod
    def write_reference(cls, path):
        content = cls.template(reference=True)

        try:
            with open(path) as reference_file:
                if reference_file.read() == content:
                    return
        except FileNotFoundError:
            pass
        except OSError as e:
            eprint(f"[yellow1]WARNING[/]: Could not read {escape(path)}: {e.strerror}")
            return

        # Replace the file atomically, which works even though it's read-only, and never leaves a partial file behind.
        directory = os.path.dirname(path)

        try:
            os.makedirs(directory, exist_ok=True)
            descriptor, temporary_path = tempfile.mkstemp(dir=directory, prefix='.config.default.', suffix='.tmp')

            try:
                with os.fdopen(descriptor, 'w') as temporary_file:
                    temporary_file.write(content)

                os.chmod(temporary_path, 0o444)
                os.replace(temporary_path, path)
            except BaseException:
                os.unlink(temporary_path)
                raise
        except OSError as e:
            eprint(f"[yellow1]WARNING[/]: Could not write {escape(path)}: {e.strerror}")

    #-------------------------------------------------------------------------------------------------------------------

    # Create the user's configuration file on first run, refresh the reference copy, and load the user's settings.
    # Exits with an error message if the user's file is invalid.
    @classmethod
    def init_and_load(cls):
        cls.write_template(cls.path())
        cls.write_reference(cls.reference_path())

        try:
            return cls.load(cls.path())
        except ConfigError as e:
            eprint(f"[red]Error[/]: {escape(str(e))}")
            sys.exit(1)

#-----------------------------------------------------------------------------------------------------------------------

CONFIG = Config()

#-----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Dimensions:
    width: int
    height: int

    #-------------------------------------------------------------------------------------------------------------------

    def __post_init__(self):
        if not isinstance(self.width, int) or not isinstance(self.height, int):
            raise TypeError("Dimensions must be integers.")

        if self.width <= 0 or self.height <= 0:
            raise ValueError("Dimensions must be positive integers.")

    #-------------------------------------------------------------------------------------------------------------------

    # Allow "width, height = dimensions"
    def __iter__(self):
        return iter((self.width, self.height))

    #-------------------------------------------------------------------------------------------------------------------

    def __int__(self):
        return self.width * self.height

    #-------------------------------------------------------------------------------------------------------------------

    def __str__(self):
        return f"{self.width}x{self.height}"

    #-------------------------------------------------------------------------------------------------------------------

    def __repr__(self):
        return self.__str__()

    #-------------------------------------------------------------------------------------------------------------------

    def swap(self):
        return Dimensions(self.height, self.width)

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def aspect_ratio(self):
        return self.width / self.height

#-----------------------------------------------------------------------------------------------------------------------

class DimensionLimitType(Enum):
    PIXELS = 'pixels'
    RELATIVE = 'relative'
    ASPECT = 'aspect'

#-----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DimensionLimit:
    type: DimensionLimitType
    width: int | float
    height: int | float

    #-------------------------------------------------------------------------------------------------------------------

    def __post_init__(self):
        limit_type, width, height = self.type, self.width, self.height

        if not isinstance(limit_type, DimensionLimitType):
            raise TypeError("Dimension limit type must be a DimensionLimitType.")

        if not isinstance(width, (int, float)) or not isinstance(height, (int, float)):
            raise TypeError("Dimension limit values must be numbers.")

        if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
            raise ValueError("Dimension limit values must be finite and positive.")

        if limit_type == DimensionLimitType.PIXELS and (not isinstance(width, int) or not isinstance(height, int)):
            raise TypeError("Pixel dimension limits must be integers.")

        if limit_type == DimensionLimitType.RELATIVE and not (width <= 1 and height <= 1):
            raise ValueError("Relative dimension limits must not exceed 1.")

    #-------------------------------------------------------------------------------------------------------------------

    # Allow "type, width, height = limit"
    def __iter__(self):
        return iter((self.type, self.width, self.height))

    #-------------------------------------------------------------------------------------------------------------------

    def __str__(self):
        separator = {DimensionLimitType.PIXELS: 'x', DimensionLimitType.RELATIVE: ',',
                     DimensionLimitType.ASPECT: ':'}[self.type]
        return f"{self.width}{separator}{self.height}"

    #-------------------------------------------------------------------------------------------------------------------

    def __repr__(self):
        return self.__str__()

    #-------------------------------------------------------------------------------------------------------------------

    def swap(self):
        assert(self.type == DimensionLimitType.PIXELS)
        return DimensionLimit(self.type, self.height, self.width)

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def is_orientation_hint(self):
        return self.type == DimensionLimitType.PIXELS

    #-------------------------------------------------------------------------------------------------------------------

    def reduce(self, dimensions):
        if self.type != DimensionLimitType.PIXELS:
            return dimensions

        width, height = dimensions
        if width > self.width:
            height *= self.width / width
            width = self.width

        if height > self.height:
            width *= self.height / height
            height = self.height

        return Dimensions(int(round(width)), int(round(height)))

    #-------------------------------------------------------------------------------------------------------------------

    def resolve(self, max_width, max_height):
        if self.type == DimensionLimitType.ASPECT:
            scale = min(max_width / self.width, max_height / self.height)
            max_width, max_height = int(scale * self.width), int(scale * self.height)
        elif self.type == DimensionLimitType.RELATIVE:
            max_width, max_height = int(max_width * self.width), int(max_height * self.height)

        max_width -= max_width % 2
        max_height -= max_height % 2

        return Dimensions(max_width, max_height)

#-----------------------------------------------------------------------------------------------------------------------

class Fraction(FractionBase):
    def __repr__(self):
        return self.__str__() + f" ({float(self)})"

#-----------------------------------------------------------------------------------------------------------------------

class CropType(Enum):
    ASPECT = 'aspect'
    FRACTION = 'fraction'
    PIXELS = 'pixels'

#-----------------------------------------------------------------------------------------------------------------------

class InterlaceType(Enum):
    PROGRESSIVE = 'progressive'
    TFF = 'tff'
    BFF = 'bff'
    TELECINE = 'telecine'
    UNKNOWN = 'unknown'

#-----------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Crop:
    type: CropType
    width: int | float
    height: int | float
    # 'l', 'c' or 'r', or a fraction of the free width
    x: str | float
    # 't', 'm' or 'b', or a fraction of the free height
    y: str | float

    #-------------------------------------------------------------------------------------------------------------------

    def __post_init__(self):
        assert(self.x in ('l', 'c', 'r') or isinstance(self.x, float) and 0 <= self.x <= 1)
        assert(self.y in ('t', 'm', 'b') or isinstance(self.y, float) and 0 <= self.y <= 1)

        if self.type == CropType.FRACTION:
            assert(0 < self.width <= 1 and 0 < self.height <= 1)

        if self.type == CropType.PIXELS:
            assert(self.width == int(self.width) and self.height == int(self.height))

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def aspect_ratio(self):
        assert(self.type in (CropType.ASPECT, CropType.PIXELS))

        return self.width / self.height

    #-------------------------------------------------------------------------------------------------------------------

    def __str__(self):
        if self.type == CropType.ASPECT:
            sep = ':'
        elif self.type == CropType.FRACTION:
            sep = ','
        elif self.type == CropType.PIXELS:
            sep = 'x'
        else:
            raise AssertionError(f"Unknown crop type {self.type}")

        return f"[{self.type.value} {self.width}{sep}{self.height} {self.x}{self.y}]"

    #-------------------------------------------------------------------------------------------------------------------

    def __repr__(self):
        return self.__str__()

#-----------------------------------------------------------------------------------------------------------------------

class TimeRange(NamedTuple):
    start: float
    # None means the end of the input
    end: float | None

    #-------------------------------------------------------------------------------------------------------------------

    def __str__(self):
        return f"{in_hms(self.start)}-{in_hms(self.end)}"

#-----------------------------------------------------------------------------------------------------------------------

class Filter(NamedTuple):
    name: str
    args: list
    options: dict

#-----------------------------------------------------------------------------------------------------------------------

# Save originals (Rich replaces them when install_pretty_exceptions() is called)
ORIGINAL_SYS_HOOK = sys.excepthook
ORIGINAL_THREADING_HOOK = threading.excepthook

_debug = False

#-----------------------------------------------------------------------------------------------------------------------

def disable_pretty_exceptions():
    sys.excepthook = ORIGINAL_SYS_HOOK
    threading.excepthook = ORIGINAL_THREADING_HOOK

#-----------------------------------------------------------------------------------------------------------------------

def enable_pretty_exceptions():
    install_pretty_exceptions(show_locals=_debug)

#-----------------------------------------------------------------------------------------------------------------------

CONSOLE = Console()
ECONSOLE = Console(stderr=True)

enable_pretty_exceptions()

#-----------------------------------------------------------------------------------------------------------------------

# Monkey patch Rich's generic repr highlighter. Its hex rule mistakes the "0x1080" in 1920x1080 for a number, and its
# IPv6 and number rules split a timestamp such as 0:03.3 into separate tokens.
TIME_RANGE_HIGHLIGHTER_GUARD = r'(?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?\b'

for i, regex in enumerate(ReprHighlighter.highlights):
    if '0x' in regex and r'\b0x' not in regex:
        parts = regex.split('0x')
        regex = r'\b0x'.join(parts)

    if '(?P<ipv6>' in regex and TIME_RANGE_HIGHLIGHTER_GUARD not in regex:
        regex = regex.replace('(?P<ipv6>', f"(?P<ipv6>(?!{TIME_RANGE_HIGHLIGHTER_GUARD})")
        regex = regex.replace(r'(?P<number_complex>(?<!\w)', r'(?P<number_complex>(?<![\w.:])')
        regex = regex.replace(r'(?P<number>(?<!\w)',
                              rf"(?P<number>(?<![\w.:])(?!{TIME_RANGE_HIGHLIGHTER_GUARD})")

    ReprHighlighter.highlights[i] = regex

#-----------------------------------------------------------------------------------------------------------------------

# Rich.console pretty-printing to STDOUT and STDERR
def cprint(*args, **kwargs):
    CONSOLE.print(*args, **kwargs)

#-----------------------------------------------------------------------------------------------------------------------

def eprint(*args, **kwargs):
    ECONSOLE.print(*args, **kwargs)

#-----------------------------------------------------------------------------------------------------------------------

# Print each distinct warning only once, however many times the code that detects it runs.
@cache
def warn_once(message):
    cprint(message)

#-----------------------------------------------------------------------------------------------------------------------

# Debug printing
def dprint(*args, **kwargs):
    if not _debug:
        return

    if not hasattr(dprint, 'pending'):
        dprint.pending = ''

    sep = kwargs.pop('sep', ' ')
    end = kwargs.pop('end', '\n')

    text = sep.join(str(a) for a in args)

    dprint.pending += f"{text}{end}"

    if end != '\n':
        return

    lines = dprint.pending.splitlines(True)  # keep line breaks
    dprint.pending = ''

    prefix = kwargs.pop('prefix', '')
    paths = kwargs.pop('paths', ())

    for line in lines:
        if line.endswith('\n'):
            t = Text()
            t.append('DEBUG: ', style='yellow')

            do_highlight = '<' not in line

            line = prefix + line.rstrip('\n')
            highlighted = CONSOLE.render_str(line, markup=False, highlight=do_highlight)

            # Rich's syntax highlighter splits paths containing spaces into differently styled tokens.  Apply the path
            # style after highlighting so each requested path remains a single color while the rest stays highlighted.
            for path in paths:
                path = str(path)
                start = 0
                while (start := line.find(path, start)) != -1:
                    path_end = start + len(path)
                    highlighted.spans[:] = [span for span in highlighted.spans
                                            if span.end <= start or span.start >= path_end]
                    highlighted.stylize('repr.path', start, path_end)
                    start = path_end

            t += highlighted

            cprint(t, end=end, **kwargs, soft_wrap=True)
        else:
            # incomplete line stays in buffer
            dprint.pending = line

#-----------------------------------------------------------------------------------------------------------------------

# The output, as the sequence of clips that make it up. The output can be a video or audio-only.
class Timeline(list):
    # Made from the global options. Without --encoder and -D, the video encoder is the configured video_encoder and the
    # dimensions limit is max_dimensions. A preview picks its own instead.
    def __init__(self, global_args):
        output_dir = global_args.output_dir
        requested_output_file = global_args.output_file
        preview = global_args.preview

        # "-o mp3" chooses only the container, and the filename is still generated.
        self._requested_container_extension = container_extension_only(requested_output_file)

        if self._requested_container_extension is not None:
            requested_output_file = None

        # An explicit filename is relative to cwd unless -O supplies a base.  The configured default directory applies
        # only to generated filenames.
        self.output_dir = output_dir if output_dir is not None else \
            (os.getcwd() if requested_output_file is not None else CONFIG.expanded_output_dir)
        self._requested_output_file = requested_output_file
        self._output_file = None
        self.frame_rate_limit = global_args.frame_rate_limit
        self.preview = preview

        encoder_name = global_args.encoder
        if encoder_name is None:
            encoder_name = VideoEncoder.fastest_working().name if preview else CONFIG.video_encoder

        self.video_encoder = VideoEncoder.named(encoder_name)

        dimensions_limit = global_args.dimensions_limit
        if dimensions_limit is None:
            dimensions_limit = dimensions_type(
                self.video_encoder.preview_dimensions if preview else CONFIG.max_dimensions)

        self.dimensions_limit = dimensions_limit

        self.video_quality = CONFIG.quality_for(encoder_name)
        self.video_encoder_device = CONFIG.device_for(encoder_name)
        self.audio_encoder = global_args.audio_encoder

        self.clips_adjusted = False
        self.output_dims = None

    #-------------------------------------------------------------------------------------------------------------------

    def adjust_clip_durations_for_transitions(self):
        old_time_ranges = [TimeRange(f.start, f.end) for f in self]
        old_clips = [copy.copy(clip) for clip in self]

        self._pad_clips_for_transitions()
        self._smooth_adjacent_ranges(old_time_ranges, old_clips)
        self._shorten_long_transitions()
        self._report_adjustments(old_time_ranges)

        self.clips_adjusted = True

    #-------------------------------------------------------------------------------------------------------------------

    # Extend each clip and the one before it to make room for the transition between them.
    def _pad_clips_for_transitions(self):
        dprint("Padding clip start and end times for transitions")

        for clip in self:
            if clip.index == 0:
                continue

            prev_clip = self[clip.index-1]
            transition_duration = clip.transition_duration

            dprint(f"- Before: {prev_clip} --> {clip.transition_duration} s transition --> {clip}",
                   paths=[os.path.basename(prev_clip.input_file), os.path.basename(clip.input_file)])

            # Extend the playback end of the previous clip. For a reversed clip,
            # playback reaches its source start last.
            if not prev_clip.reverse and \
                    prev_clip.end + transition_duration * prev_clip.speedup <= prev_clip.input_duration:
                prev_clip_adjusted_end = prev_clip.end + transition_duration * prev_clip.speedup
            elif prev_clip.reverse and prev_clip.start - transition_duration * prev_clip.speedup >= 0:
                prev_clip_adjusted_start = prev_clip.start - transition_duration * prev_clip.speedup
            else:
                boundary = prev_clip.start if prev_clip.reverse else prev_clip.input_duration - prev_clip.end
                direction = 'decrease the start time' if prev_clip.reverse else 'increase the end time'
                limit = 'start' if prev_clip.reverse else 'end'

                cprint(f"[yellow1]WARNING[/]: Cannot {direction} of clip {clip.index-1} past the {limit} "
                       f"of the input video. {transition_duration * prev_clip.speedup - boundary:.2f} "
                       "seconds of the desired time range will be in the transition.")

                if prev_clip.reverse:
                    prev_clip_adjusted_start = 0
                else:
                    prev_clip_adjusted_end = prev_clip.input_duration

            # Extend the playback start of the current clip. For a reversed clip,
            # playback begins at its source end.
            if not clip.reverse and clip.start - transition_duration * clip.speedup >= 0:
                clip_adjusted_start = clip.start - transition_duration * clip.speedup
            elif clip.reverse and clip.end + transition_duration * clip.speedup <= clip.input_duration:
                clip_adjusted_end = clip.end + transition_duration * clip.speedup
            else:
                boundary = clip.input_duration - clip.end if clip.reverse else clip.start
                direction = 'increase the end time' if clip.reverse else 'decrease the start time'
                limit = 'end' if clip.reverse else 'start'

                cprint(f"[yellow1]WARNING[/]: Cannot {direction} of clip {clip.index} past the {limit} "
                       f"of the input video. {transition_duration * clip.speedup - boundary:.2f} "
                       "seconds of the desired time range will be in the transition.")

                if clip.reverse:
                    clip_adjusted_end = clip.input_duration
                else:
                    clip_adjusted_start = 0

            if prev_clip.reverse:
                prev_clip.start = prev_clip_adjusted_start
            else:
                prev_clip.end = prev_clip_adjusted_end

            if clip.reverse:
                clip.end = clip_adjusted_end
            else:
                clip.start = clip_adjusted_start

            dprint(f"- After: {prev_clip} --> {clip.transition_duration} s transition --> {clip}",
                   paths=[os.path.basename(prev_clip.input_file), os.path.basename(clip.input_file)])

    #-------------------------------------------------------------------------------------------------------------------

    # Smooth adjacent ranges from the same source. When two clips are right next to each other, the first clip's
    # transition can include part of the next clip, and vice versa. This creates a very odd effect. In this case,
    # shrink the transition between the two clips.
    def _smooth_adjacent_ranges(self, old_time_ranges, old_clips):
        for prev_clip, clip in zip(self, self[1:]):
            previous_range = old_time_ranges[prev_clip.index]
            current_range = old_time_ranges[clip.index]

            if clip.input_file != prev_clip.input_file or clip.reverse != prev_clip.reverse:
                continue

            if clip.reverse:
                if not (previous_range.start > current_range.start and previous_range.end > current_range.end):
                    continue
            else:
                if not (previous_range.start < current_range.start and previous_range.end < current_range.end):
                    continue

            # Align source times at the transition midpoint: each clip travels half the transition duration at its own
            # speed. Different speeds cannot align throughout the fade, but can meet at its center.  Both quantities are
            # source seconds. Never remove requested content: only retract the padding that
            # _pad_clips_for_transitions() added. With a zero transition both padding budgets are zero, so this same
            # arithmetic leaves ranges intact.
            overlap = clip.end - prev_clip.start if clip.reverse else prev_clip.end - clip.start
            combined_speed = prev_clip.speedup + clip.speedup
            desired_overlap = clip.transition_duration * combined_speed / 2
            end_padding = max(0, previous_range.start - prev_clip.start) if prev_clip.reverse \
                else max(0, prev_clip.end - previous_range.end)
            start_padding = max(0, clip.end - current_range.end) if clip.reverse \
                else max(0, current_range.start - clip.start)
            adjustment = min(max(0, overlap - desired_overlap), end_padding + start_padding)

            # Retract equal output durations where possible, redistributing any remainder when one side runs out of
            # padding.
            end_adjustment = min(adjustment * prev_clip.speedup / combined_speed, end_padding)
            start_adjustment = min(adjustment - end_adjustment, start_padding)
            end_adjustment = adjustment - start_adjustment

            if adjustment > 0:
                cprint(f"[yellow1]WARNING[/]: {old_clips[prev_clip.index]} is very close to "
                       f"{old_clips[clip.index]}. Consider merging them.")
                dprint("- Smoothing the transition")
                dprint(f"  - Before: {prev_clip} --> {clip.transition_duration} s transition --> {clip}",
                       paths=[os.path.basename(prev_clip.input_file), os.path.basename(clip.input_file)])

            if prev_clip.reverse:
                prev_clip.start += end_adjustment
            else:
                prev_clip.end -= end_adjustment

            if clip.reverse:
                clip.end -= start_adjustment
            else:
                clip.start += start_adjustment

            if adjustment > 0:
                dprint(f"  - After: {prev_clip} --> {clip.transition_duration} s transition --> {clip}",
                       paths=[os.path.basename(prev_clip.input_file), os.path.basename(clip.input_file)])

    #-------------------------------------------------------------------------------------------------------------------

    # xfade and acrossfade cannot run longer than either input. Padding can often make room for the requested
    # transition, but clips at file boundaries can still be shorter than it.
    def _shorten_long_transitions(self):
        for prev_clip, clip in zip(self, self[1:]):
            maximum_transition_duration = min(prev_clip.output_duration, clip.output_duration)
            if clip.transition_duration > maximum_transition_duration:
                cprint(f"[yellow1]WARNING[/]: Shortening the transition between clips {prev_clip.index} and "
                       f"{clip.index} from {clip.transition_duration:.2f} s to {maximum_transition_duration:.2f} s "
                       "because one of the clips is too short.")
                clip.transition_duration = maximum_transition_duration

    #-------------------------------------------------------------------------------------------------------------------

    def _report_adjustments(self, old_time_ranges):
        for clip in self:
            new_time_range = TimeRange(clip.start, clip.end)
            old_time_range = old_time_ranges[clip.index]

            if old_time_range == new_time_range:
                continue

            transition_durations = []

            if clip.index > 0:
                transition_durations += [f"previous transition with duration {clip.transition_duration} s"]

            if clip.index < len(self)-1:
                transition_durations += [f"next transition with duration {self[clip.index+1].transition_duration} s"]

            speedup_str = '' if clip.speedup == 1 else f"a speedup of {clip.speedup}x and "
            transition_durations_str = ' and '.join(transition_durations)

            dprint(f"- Adjusted time for clip {clip.index} from {old_time_range} to {new_time_range} based on "
                   f"{speedup_str}{transition_durations_str}")

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def can_copy_video(self):
        if len(self) != 1 or self.max_video_bitrate is None:
            return False

        clip = self[0]

        non_rotation_filters = [f for f in clip.video_filters if f.name != 'transpose']

        if non_rotation_filters:
            return False

        if not self.output_container_supports_video_codec:
            return False

        return True

        # The following gets more into "should encode". I did some testing to see if there was a good heuristic for when
        # we should re-encode an h265 video. Unfortunately, even videos with bits/pixel of .13 sometimes got a lot
        # smaller with re-encoding. Nothing more than .17 failed to benefit from re-encoding. This makes me think that
        # the strategy should be to always re-encode, and if the resulting file is larger, then fast copy to avoid
        # quality loss. This is what I implemented

#        if codec != 'hevc':
#            return False
#
#        input_bit_depth = parse_pixel_format(clip.pixel_format)['depth']
#
#        bits_per_pixel = clip.video_bitrate / clip.input_dims.width / clip.input_dims.height / clip.avg_frame_rate
#
#        # Adjust for bit depth
#        bits_per_pixel *= 10/input_bit_depth
#
#        if bits_per_pixel < REENCODE_THRESHOLD:
#            return False
#
#        return True

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def output_container_supports_video_codec(self):
        return self.output_container.can_copy_video_codec(self[0].video_codec)

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def can_copy_audio(self):
        if len(self) != 1 or self.max_audio_bitrate is None:
            return False

        for clip in self:
            if clip.audio_filters:
                return False

        container = self.output_container

        # Lossless outputs never shrink by re-encoding, so copying a compatible stream is always better.
        if self.max_audio_bitrate > 192 * 1024 and not container.lossless:
            return False

        return container.can_copy_audio_codec(self[0].audio_codec)

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def requested_extension(self):
        if self._requested_container_extension is not None:
            return self._requested_container_extension

        if self._requested_output_file is None:
            return None

        return os.path.splitext(self._requested_output_file)[1].lower()

    #-------------------------------------------------------------------------------------------------------------------

    # True when -o names an audio-only container, in which case any input video is ignored. Unlike audio_only_output,
    # this is known before the inputs are probed.
    @property
    def audio_only_requested(self):
        requested_container = OUTPUT_CONTAINERS.get(self.requested_extension)
        return requested_container is not None and requested_container.audio_only

    #-------------------------------------------------------------------------------------------------------------------

    # True when the output will have no video: either -o names an audio-only container, or every input is audio-only.
    @property
    def audio_only_output(self):
        return self.audio_only_requested or (self.max_video_bitrate is None and self.max_audio_bitrate is not None)

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def output_extension(self):
        if self.audio_only_requested:
            return self.requested_extension

        # Audio-only inputs written without an audio-only extension use M4A.
        if self.audio_only_output:
            return '.m4a'

        if self.requested_extension is not None:
            return self.requested_extension

        return CONFIG.output_container_extension

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def output_container(self):
        return OUTPUT_CONTAINERS[self.output_extension]

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def output_file(self):
        if self._output_file is not None:
            return self._output_file

        assert(self.clips_adjusted)

        output_file = self._requested_output_file

        if output_file is None:
            filenames = [os.path.splitext(os.path.basename(clip.input_file))[0] for clip in self]
            merged_filename = '-'.join(filenames)
            suffix = '-preview' if self.preview else ''
            output_file = os.path.join(self.output_dir, f"{merged_filename}{suffix}{self.output_extension}")
        else:
            # os.path.join leaves an absolute requested filename unchanged.
            output_file = os.path.join(self.output_dir, output_file)

        output_file = os.path.abspath(output_file)

        root, requested_extension = os.path.splitext(output_file)
        extension = self.output_extension
        if requested_extension.lower() != extension:
            cprint(f"[yellow1]WARNING[/]: Audio-only output. Changing filename extension from {requested_extension} "
                   f"to {extension}.")
            output_file = f"{root}{extension}"

        ensure_output_directory(output_file)

        while os.path.lexists(output_file):
            output_file = f"{root}-{random.randrange(16**3):03x}{extension}"

        self._output_file = output_file

        return self._output_file

    #-------------------------------------------------------------------------------------------------------------------

    # Null value implies that there should be no video in the output.
    @property
    def max_pixel_format(self):
        parsed = [parse_pixel_format(clip.pixel_format) for clip in self if clip.video_bitrate is not None]

        if not parsed:
            return None

        # If every input has the same canonical format, preserve it exactly. This includes harmless layout
        # canonicalizations such as NV12 -> yuv420p and RGB24 -> gbrp; neither changes chroma sampling or bit depth.
        output_formats = {p['output_format'] for p in parsed}
        if len(output_formats) == 1:
            output_format = output_formats.pop()
        else:
            # Use the richest common representation when all inputs share a color family. Increasing subsampling or
            # bit depth does not discard samples, although it can increase the encoded file size and encoder workload.
            families = {p['family'] for p in parsed}
            if len(families) == 1:
                family = families.pop()
            else:
                # There is no lossless common pixel format for different color families. Convert to YUV because it is
                # widely supported by video encoders. This can lose information: RGB/GBR-to-YUV conversion is
                # quantized, and full-range YUV (yuvj) must be converted to limited-range YUV when combined with
                # ordinary YUV.
                warn_once(f"[yellow1]WARNING[/]: Found mixed pixel families {families}. Converting to yuv.")

                family = 'yuv'

            # Take the maximum of each
            max_sub = max(p['subsampling'] for p in parsed)
            max_depth = max(p['depth'] for p in parsed)
            # Prefer little-endian storage for high-bit-depth formats. This is a byte-order conversion, not a
            # bit-depth reduction, so choosing it does not lose image information.
            endian = 'le' if max_depth > 8 else ''

            # FFmpeg's planar GBR and grayscale names omit a subsampling component.
            if max_depth == 8:
                max_depth = ''

            if family == 'gbr':
                output_format = f"gbrp{max_depth}{endian}"
            elif family == 'gray':
                output_format = f"gray{max_depth}{endian}"
            else:
                output_format = f"{family}{max_sub}p{max_depth}{endian}"

        supported_pixel_formats = self.video_encoder.pixel_formats(CONFIG.ffmpeg)

        if output_format in supported_pixel_formats:
            return output_format

        computed_format = parse_pixel_format(output_format)

        parsed_candidates = []

        for pixel_format_name in supported_pixel_formats:
            try:
                parsed_candidates.append((pixel_format_name, parse_pixel_format(pixel_format_name)))
            except ValueError:
                # FFmpeg may advertise hardware surfaces or layouts we cannot compare for quality.
                continue

        # First try to find an encoder-supported format from the same color family.
        candidates = [candidate for candidate in parsed_candidates
                      if candidate[1]['family'] == computed_format['family']]

        # If that fails, fall back to yuv
        if not candidates:
            candidates = [candidate for candidate in parsed_candidates if candidate[1]['family'] == 'yuv']

        if not candidates:
            sys.exit(f"Cannot select a pixel format for encoder {self.video_encoder.name!r}: "
                     f"no compatible format recognized by ffswak for {output_format}.")

        # Sort the candidates and choose the best. The sort order first avoids chroma downsampling, then avoids
        # bit-depth reduction, and finally minimizes any remaining layout difference. This fallback can still lose
        # quality when no supported format retains the requested chroma or bit depth.
        output_format, selected_format = min(candidates, key=lambda candidate: (
            max(0, computed_format['subsampling'] - candidate[1]['subsampling']),
            max(0, computed_format['depth'] - candidate[1]['depth']),
            abs(computed_format['subsampling'] - candidate[1]['subsampling']),
            abs(computed_format['depth'] - candidate[1]['depth'])))

        losses = []

        if computed_format['family'] == 'yuva':
            if selected_format['family'] != 'yuva':
                losses += ['discard alpha']
        elif selected_format['family'] != computed_format['family']:
            losses += ['convert the color model']

        if selected_format['subsampling'] < computed_format['subsampling']:
            losses += ['reduce chroma detail']

        if selected_format['depth'] < computed_format['depth']:
            losses += ['reduce bit depth']

        if losses:
            if len(losses) == 1:
                loss_description = losses[0]
            elif len(losses) == 2:
                loss_description = ' and '.join(losses)
            else:
                loss_description = ', '.join(losses[:-1]) + f", and {losses[-1]}"

            warn_once(f"[yellow1]WARNING[/]: {self.video_encoder.name} cannot encode "
                      f"{computed_format['output_format']}. Using {output_format}, which may {loss_description}.")

        return output_format

    #-------------------------------------------------------------------------------------------------------------------

    # Null value implies that there should be no video in the output.
    @property
    def max_video_bitrate(self):
        video_bitrates = [f.video_bitrate for f in self if f.video_bitrate is not None]
        return max(video_bitrates) if video_bitrates else None

    #-------------------------------------------------------------------------------------------------------------------

    # Null value implies that there should be no video in the output.
    @property
    def max_avg_frame_rate(self):
        avg_frame_rates = [f.avg_frame_rate for f in self if f.avg_frame_rate is not None]
        return min(max(avg_frame_rates), self.frame_rate_limit) if avg_frame_rates else None

    #-------------------------------------------------------------------------------------------------------------------

    # Null value implies that there should be no audio in the output.
    @property
    def max_audio_bitrate(self):
        audio_bitrates = [f.audio_bitrate for f in self if f.audio_bitrate is not None]
        return max(audio_bitrates) if audio_bitrates else None

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def output_creation_time(self):
        creation_times = []

        for clip in self:
            creation_time = clip.source_metadata.get('creation_time') or file_creation_time_iso8601(clip.input_file)

            # Sanity check. Sometimes file timestamps are garbage. Each selected clip represents a different moment
            # in its source, so apply its own start offset before choosing the earliest output moment.
            if creation_time > '1971':
                creation_times += [adjust_iso8601_time(creation_time, clip.start)]

        if not creation_times:
            return None

        return min(creation_times)

    #-------------------------------------------------------------------------------------------------------------------

    # Command construction can inspect metadata more than once (for debug output and execution). Cache the result so
    # that a conflict warning is emitted once per output, not once per compiled command.
    @cached_property
    def output_metadata(self):
        metadata = {}
        conflicting_keys = []

        for key in CONFIG.preserved_metadata_keys:
            values = []

            for clip in self:
                for source_key, value in clip.source_metadata.items():
                    if str(source_key).lower() == key.lower() and value is not None and str(value).strip():
                        values += [(str(value).strip(), str(value))]

            normalized_values = {value[0] for value in values}
            if len(normalized_values) == 1:
                # Preserve the first source spelling and value after comparing trimmed values.
                metadata[key] = values[0][1]
            elif len(normalized_values) > 1:
                conflicting_keys += [key]

        if conflicting_keys:
            cprint(f"[yellow1]WARNING[/]: Not preserving source metadata with conflicting values: "
                   f"{', '.join(conflicting_keys)}.")

        if self.output_creation_time is not None:
            metadata['creation_time'] = self.output_creation_time

        return metadata

    #-------------------------------------------------------------------------------------------------------------------

    @cached_property
    def output_duration(self):
        assert(self.clips_adjusted)

        dprint("Computing output duration")

        output_duration = 0

        for clip in self:
            dprint(f"- {clip}", paths=[os.path.basename(clip.input_file)])

            # Don't double-count the transitions
            next_transition_duration = 0 if clip.index == len(self)-1 else self[clip.index+1].transition_duration

            adjusted_duration = clip.output_duration - next_transition_duration

            dprint(f"  - Adding duration {adjusted_duration:.2f} s (adjusted by {next_transition_duration} s "
                   "to avoid double-counting the transition to the next clip)")

            output_duration += adjusted_duration

        dprint(f"Final output duration = {output_duration:.2f} s")

        return output_duration

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def estimated_file_size(self):
        assert(self.clips_adjusted)

        dprint("Estimating output file size")

        estimated_file_size = 0

        for clip in self:
            dprint(f"- {clip}", paths=[os.path.basename(clip.input_file)])

            # Don't double-count the transitions
            next_transition_duration = 0 if clip.index == len(self)-1 else self[clip.index+1].transition_duration

            adjusted_duration = clip.output_duration - next_transition_duration

            dprint(f"  - Adding estimated file size {humanize.naturalsize(clip.overall_bitrate*adjusted_duration)}")

            estimated_clip_size = clip.overall_bitrate * adjusted_duration

            if self.output_dims is not None and clip.filtered_dims is not None:
                estimated_clip_size *= int(self.output_dims) / int(clip.filtered_dims)
#            else:
#                # TODO: Use crop information to estimate.
#                estimated_clip_size *= int(self.output_dims) / int(clip.filtered_dims)

            estimated_file_size += estimated_clip_size

        dprint(f"Final estimated file size = {humanize.naturalsize(estimated_file_size)}")

        return estimated_file_size

    #-------------------------------------------------------------------------------------------------------------------

    def __str__(self):
        text = ''

        text += f"output_file: {self.output_file}\n"
        text += f"output_duration: {self.output_duration}\n"
        text += f"estimated_file_size: {self.estimated_file_size}\n"
        text += f"max_pixel_format: {self.max_pixel_format}\n"
        text += f"max_video_bitrate: {self.max_video_bitrate}\n"
        text += f"max_avg_frame_rate: {repr(self.max_avg_frame_rate)}\n"
        text += f"max_audio_bitrate: {self.max_audio_bitrate}\n"
        text += f"dimensions_limit: {self.dimensions_limit}\n"
        text += f"frame_rate_limit: {self.frame_rate_limit}\n"
        text += f"output_creation_time: {self.output_creation_time}\n"

        if text.endswith('\n'):
            text = text[:-1]

        return text

#-----------------------------------------------------------------------------------------------------------------------

class Clip:
    def __init__(self, ignore_video=False, **kwargs):
        self.__dict__.update(kwargs)
        self.ignore_video = ignore_video

        # Set later, while building and running the ffmpeg commands
        self.filtered_dims = None
        self.output_dims = None
        self.encode_video_input = None
        self.encode_audio_input = None
        self.source_packet_size = None

        self._set_attributes()

        # We have to do this after _set_attributes(), when the input duration becomes known
        self._normalize_end_time()

        self._set_stabilization_parameters()

        self.video_filters = None
        self.audio_filters = None

        self.video_transition_filter = None
        self.audio_transition_filter = None

    #-------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _probe_metadata_error(input_file, detail):
        cprint(f'[red]Cannot use input file "{input_file}"[/]: ffprobe did not provide a valid {detail}.')
        sys.exit(1)

    #-------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _probe_string(value, input_file, description):
        if not isinstance(value, str) or not value:
            Clip._probe_metadata_error(input_file, description)

        return value

    #-------------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _probe_int(value, input_file, description):
        try:
            return int(value)
        except (TypeError, ValueError):
            Clip._probe_metadata_error(input_file, description)

    #-------------------------------------------------------------------------------------------------------------------

    def _set_attributes(self):
        self.input_dims, self.input_duration, self.source_metadata = None, None, None
        self.video_bitrate, self.audio_bitrate, self.avg_frame_rate = None, None, None
        self.audio_stream_index, self.audio_codec = None, None
        self.video_codec, self.pixel_format, self.color_space = None, None, None
        self.color_primaries, self.color_transfer = None, None
        self.interlace_type, self.presentation_rotation = None, None

        try:
            probe_result = ffprobe(self.input_file)

            format_info = probe_result.get('format') or {}

            try:
                self.input_duration = float(format_info.get('duration'))
            except (TypeError, ValueError):
                self._probe_metadata_error(self.input_file, 'format duration')

            self.source_metadata = dict(format_info.get('tags') or {})

            # Get the streams information
            streams = probe_result.get('streams', [])

        except ffmpeg.Error as e:
            cprint(f"[red]Error probing file[/]: {e.stderr.decode('utf-8')}")
            sys.exit(1)

        audio_stream_index = 0

        for stream in streams:
            if stream.get('codec_type') == 'video':
                # Audio-only outputs don't use the video, so don't spend time probing or analyzing it.
                if self.ignore_video:
                    continue

                # Let's ignore the album art stream from audio files
                disposition = stream.get('disposition', {})
                if disposition.get('attached_pic') or disposition.get('album_art'):
                    continue

                self.interlace_type = detect_interlacing(self.interlace_test, self.input_file)
                self.input_dims = Dimensions(
                    self._probe_int(stream.get('width'), self.input_file, 'video width'),
                    self._probe_int(stream.get('height'), self.input_file, 'video height'))

                # mkv files sometimes don't have the per-stream bit rate. Fall back to the overall file's bitrate in
                # that case. (It's an overestimate.)
                video_bitrate = stream.get('bit_rate', format_info.get('bit_rate'))
                self.video_bitrate = self._probe_int(video_bitrate, self.input_file, 'video bitrate')

                self.video_codec = stream.get('codec_name')
                self.pixel_format = self._probe_string(stream.get('pix_fmt'), self.input_file, 'video pixel format')
                self.color_space = stream.get('color_space')
                self.color_primaries = stream.get('color_primaries')
                self.color_transfer = stream.get('color_transfer')

                # Parse frame rate
                fps_str = self._probe_string(stream.get('avg_frame_rate'), self.input_file, 'average frame rate')

                try:
                    if '/' in fps_str:
                        numerator, denominator = map(int, fps_str.split('/'))
                        self.avg_frame_rate = Fraction(numerator, denominator)
                    else:
                        self.avg_frame_rate = float(fps_str)
                except (TypeError, ValueError, ZeroDivisionError):
                    self._probe_metadata_error(self.input_file, f"frame rate {fps_str!r}")

                # Check for rotation in side data (e.g., from mobile phones)
                side_data_list = stream.get('side_data_list', [])
                for data in side_data_list:
                    if data['side_data_type'] == 'Display Matrix' and 'rotation' in data:
                        self.presentation_rotation = int(data['rotation'])
                        break

                # Fallback to tags for rotation
                if self.presentation_rotation is None:
                    tags = stream.get('tags', {})
                    self.presentation_rotation = int(tags.get('rotate', 0))

                self.presentation_rotation %= 360

                # Change the dimensions immediately, because that's how video players and ffmpeg behave, and we don't
                # want to confuse the user
                self._fix_dimensions_for_rotation()

                # XXX: clip.presentation_rotation is informational only, and only used later with the fast-copy
                # optimization. Don't use it to apply any rotation filter!

            elif stream['codec_type'] == 'audio' and self.volume != 0:
                # Some Apple videos include an APAC spatial-audio stream that ffmpeg can identify but cannot decode.
                # Choose the first audio stream with a recognized codec, rather than mapping every audio stream during
                # the encoding process
                if stream.get('codec_name'):
                    if self.audio_stream_index is None:
                        # Matroska files commonly omit per-stream bit rates. Keep the stream without treating the
                        # container's total bit rate as though it belonged entirely to audio.
                        audio_bitrate = stream.get('bit_rate')
                        self.audio_bitrate = UNKNOWN_AUDIO_BITRATE if audio_bitrate is None else self._probe_int(
                            audio_bitrate, self.input_file, 'audio bitrate')
                        self.audio_stream_index = audio_stream_index
                        self.audio_codec = stream['codec_name']
                    else:
                        cprint(f"[yellow1]WARNING[/]: Ignoring additional audio stream #{audio_stream_index} with"
                               f" codec {stream.get('codec_name')}.")

                audio_stream_index += 1

            if self.video_bitrate is not None and self.audio_bitrate is not None:
                break

    #-------------------------------------------------------------------------------------------------------------------

    # One of the LUT_INPUTS keys
    @property
    def dynamic_range(self):
        return HDR_TRANSFERS.get(self.color_transfer, 'sdr')

    #-------------------------------------------------------------------------------------------------------------------

    @cached_property
    def transforms_file(self):
        return _temporary_files.create(self.input_file, extension='.trf')

    #-------------------------------------------------------------------------------------------------------------------

    # Include overhead
    @property
    def overall_bitrate(self):
        return os.path.getsize(self.input_file) / self.input_duration

    #-------------------------------------------------------------------------------------------------------------------

    @property
    def output_duration(self):
        if self.end is None or self.start is None or self.speedup is None:
            return None

        return (self.end - self.start) / self.speedup

    #-------------------------------------------------------------------------------------------------------------------

    def _normalize_end_time(self):
        if self.end is None:
            self.end = self.input_duration
        elif self.end > self.input_duration:
            raise argparse.ArgumentTypeError(f"End time {self.end} cannot be after the video length "
                                             f'{self.input_duration} for input "{self.input_file}".')
        elif self.start >= self.end:
            raise argparse.ArgumentTypeError("Start time must be before end time.")

    #-------------------------------------------------------------------------------------------------------------------

    def _set_stabilization_parameters(self):
        # A tripod reference frame is a stabilization mode, so -t also enables stabilization.
        if self.tripod is not None:
            self.stabilize = True

        # Detection phase options
        self.mincontrast = CONFIG.vidstab_mincontrast
        self.shakiness = CONFIG.vidstab_shakiness

        # Transformation phase options
        self.smoothing = CONFIG.vidstab_smoothing
        self.zoom = CONFIG.vidstab_zoom
        self.optzoom = CONFIG.vidstab_zoom_option

        if not self.stabilize:
            return

        if self.ignore_video:
            raise argparse.ArgumentTypeError("Cannot stabilize when the output file is audio-only.")

        if self.video_bitrate is None:
            raise argparse.ArgumentTypeError("Cannot stabilize a movie with no video stream.")

    #-------------------------------------------------------------------------------------------------------------------

    # Cell phones will report a vertical video as 1920x1080 with a rotation of -90 degrees. Let's correct that.
    def _fix_dimensions_for_rotation(self):
        if self.presentation_rotation % 180 == 0:
            return

        if self.presentation_rotation % 180 == 90:
            self.input_dims = self.input_dims.swap()

            return

        # Phones should not have a rotation that is not a multiple of 90 degrees
        raise AssertionError(f"Rotation {self.presentation_rotation} is not a multiple of 90 degrees")

    #-------------------------------------------------------------------------------------------------------------------

    def __str__(self):
        speedup_str = '' if self.speedup == 1 else f" {self.speedup}x"
        time_range = TimeRange(self.end, self.start) if self.reverse else TimeRange(self.start, self.end)

        return f"Clip {self.index} ({os.path.basename(self.input_file)} {time_range}{speedup_str})"

#-----------------------------------------------------------------------------------------------------------------------

def parse_pixel_format(format_string):
    # These formats use a packed or semi-planar memory layout. Each maps to a planar format with the same
    # color model, chroma sampling, and bit depth, so this canonicalization itself does not reduce quality.
    packed_formats = {
        'gray': ('gray', 400, 8, '', 'gray'),
        'gray10le': ('gray', 400, 10, 'le', 'gray10le'),
        'gray12le': ('gray', 400, 12, 'le', 'gray12le'),
        'gray16le': ('gray', 400, 16, 'le', 'gray16le'),
        'gray16be': ('gray', 400, 16, 'be', 'gray16be'),
        'nv12': ('yuv', 420, 8, '', 'yuv420p'),
        'nv21': ('yuv', 420, 8, '', 'yuv420p'),
        'p010le': ('yuv', 420, 10, 'le', 'yuv420p10le'),
        'p010be': ('yuv', 420, 10, 'be', 'yuv420p10le'),
        'p016le': ('yuv', 420, 16, 'le', 'yuv420p16le'),
        'p016be': ('yuv', 420, 16, 'be', 'yuv420p16be'),
        'yuyv422': ('yuv', 422, 8, '', 'yuv422p'),
        'uyvy422': ('yuv', 422, 8, '', 'yuv422p'),
        # RGB/BGR are also 4:4:4. Reordering packed channels into planar GBR does not resample or quantize them.
        'rgb24': ('gbr', 444, 8, '', 'gbrp'),
        'bgr24': ('gbr', 444, 8, '', 'gbrp'),
        'rgb48le': ('gbr', 444, 16, 'le', 'gbrp16le'),
        'rgb48be': ('gbr', 444, 16, 'be', 'gbrp16be'),
        'bgr48le': ('gbr', 444, 16, 'le', 'gbrp16le'),
        'bgr48be': ('gbr', 444, 16, 'be', 'gbrp16be'),
    }

    if format_string in packed_formats:
        family, subs, depth, endian, output_format = packed_formats[format_string]
        return {'family': family, 'subsampling': subs, 'depth': depth, 'endian': endian,
                'output_format': output_format}

    pattern = re.compile(r'^(yuvj?|yuva)(\d{3})p(\d+)?(le|be)?$')

    m = pattern.match(format_string)

    if m:
        family, subs, depth, endian = m.groups()
        depth = int(depth) if depth else 8
        endian = endian or ''

        # Prefer little-endian high-bit-depth planes. Byte order is only a memory-layout detail, so
        # converting big-endian input to little-endian preserves every sample.
        output_format = format_string if endian != 'be' else \
            f"{family}{subs}p{depth}le"
        return {
            'family': family,
            'subsampling': int(subs),
            'depth': depth,
            'endian': endian,
            'output_format': output_format
        }

    m = re.match(r'^gbrp(\d+)?(le|be)?$', format_string)

    if not m:
        raise ValueError(f"Unrecognized format: {format_string}")

    depth, endian = m.groups()

    depth = int(depth) if depth else 8
    endian = endian or ''

    return {
        'family': 'gbr',
        'subsampling': 444,
        'depth': depth,
        'endian': endian,
        'output_format': f"gbrp{depth}le" if endian == 'be' else format_string
    }

#-----------------------------------------------------------------------------------------------------------------------

@lru_cache
def encoder_pixel_formats(ffmpeg_command, encoder):
    command = [ffmpeg_command, '-hide_banner', '-h', f"encoder={encoder}"]

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Cannot query pixel formats for encoder {encoder!r}: {error}")

    # Some FFmpeg versions report an unknown encoder with exit status zero.
    match = re.search(r'^\s*Supported pixel formats:[ \t]*([^\r\n]*)',
                      result.stdout + '\n' + result.stderr, re.MULTILINE)

    if match is None or not match.group(1).split():
        sys.exit(f"FFmpeg did not report supported pixel formats for encoder {encoder!r}. "
                 f"Check with: {' '.join(shlex.quote(arg) for arg in command)}")

    return tuple(match.group(1).split())

#-----------------------------------------------------------------------------------------------------------------------

# FFmpeg 7.1 and newer can copy Dolby Vision metadata from the input into the video they encode, for encoders that have
# a dolbyvision option.
@lru_cache
def encoder_has_dolby_vision_option(ffmpeg_command, encoder):
    command = [ffmpeg_command, '-hide_banner', '-h', f"encoder={encoder}"]

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Cannot query the options of encoder {encoder!r}: {error}")

    return re.search(r'^\s*-dolbyvision\b', result.stdout, re.MULTILINE) is not None

#-----------------------------------------------------------------------------------------------------------------------

# The codec an encoder produces, such as "hevc" for libx265.
def encoder_codec(ffmpeg_command, encoder):
    encoders = available_encoders(ffmpeg_command)

    if encoder not in encoders:
        eprint(f'[red]Error[/]: FFmpeg has no {escape(encoder)} encoder. "ffmpeg -encoders" lists the ones it has.')
        sys.exit(1)

    return encoders[encoder]

#-----------------------------------------------------------------------------------------------------------------------

# The encoders FFmpeg has, mapped to the codecs they produce.
@lru_cache
def available_encoders(ffmpeg_command):
    command = [ffmpeg_command, '-hide_banner', '-encoders']

    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Cannot list FFmpeg encoders: {error}")

    # Encoder lines look like " A....D libmp3lame           libmp3lame MP3 (MPEG audio layer 3) (codec mp3)". An encoder
    # without "(codec ...)" is named after its codec, such as " V....D mpeg4                MPEG-4 part 2".
    encoders = {}

    for line in result.stdout.splitlines():
        if len(fields := line.split()) >= 2 and re.fullmatch(r'[VAS][A-Z.]{5}', fields[0]):
            match = re.search(r'\(codec (\S+)\)\s*$', line)
            encoders[fields[1]] = match.group(1) if match else fields[1]

    return encoders

#-----------------------------------------------------------------------------------------------------------------------

def require_encoder(encoder, output_extension):
    if encoder not in available_encoders(CONFIG.ffmpeg):
        eprint(f"[red]Error[/]: FFmpeg is missing the {encoder} encoder, which is needed to write audio to a "
               f"{output_extension} file. Install an FFmpeg build that includes it.")
        sys.exit(1)

#-----------------------------------------------------------------------------------------------------------------------

@lru_cache
def ffprobe(input_file):
    dprint(f"  - Calling ffprobe to fetch video properties from {input_file}", style='violet', paths=[input_file])

    return ffmpeg.probe(input_file)

#-----------------------------------------------------------------------------------------------------------------------

# The classification policy is adapted from https://github.com/mpv-player/mpv/blob/master/TOOLS/idet.sh
@lru_cache
def detect_interlacing(interlace_test, input_file):
    if not interlace_test:
        return None

    cprint(f"[violet]Calling ffmpeg to analyze interlacing of {input_file}")

    try:
        interlace_type, counts = run_idet(input_file, 'idet')
    except ValueError as e:
        cprint(f"[red]Error during parsing interlacing report[/]: {e}")
        sys.exit(1)

    count_summary = ', '.join(f"{name}: {value}" for name, value in counts.items())

    if interlace_type in (InterlaceType.TFF, InterlaceType.BFF):
        try:
            pullup_type, _ = run_idet(input_file, f"setfield={interlace_type.value},pullup,idet")
        except ValueError as e:
            cprint(f"[red]Error during pullup interlace test[/]: {e}")
            sys.exit(1)

        if pullup_type == InterlaceType.PROGRESSIVE:
            cprint(f"[yellow1]WARNING[/]: Detected telecine in {input_file} ({count_summary}). "
                   "Leaving it unchanged.")
            return InterlaceType.TELECINE

    if interlace_type == InterlaceType.UNKNOWN:
        cprint(f"[yellow1]WARNING[/]: Could not confidently classify interlacing in {input_file} ({count_summary}). "
               "Leaving it unchanged.")
        return interlace_type

    if interlace_type in (InterlaceType.TFF, InterlaceType.BFF):
        cprint(f"Detected {interlace_type.value.upper()} interlacing in {input_file} ({count_summary}). "
               "Continuing in 10 seconds. CTRL-c to abort.")

        time.sleep(10)

    return interlace_type

#-----------------------------------------------------------------------------------------------------------------------

def run_idet(input_file, filter_string):
    command = [CONFIG.ffmpeg, '-i', input_file, '-filter:v', filter_string, '-frames:v',
               str(CONFIG.interlaced_frame_sample), '-an', '-f', 'null', '-']

    dprint_command("Test video for interlacing command", command)

    _, ffmpeg_stderr = run_ffmpeg(command, None)

    return classify_idet_output('\n'.join(ffmpeg_stderr))

#-----------------------------------------------------------------------------------------------------------------------

def classify_idet_output(output):
    reports = re.findall(r'Multi frame detection: ([^\n]*)', output)

    if not reports:
        raise ValueError("No multi-frame idet report found")

    counts = {}

    for name in ('TFF', 'BFF', 'Progressive', 'Undetermined'):
        match = re.search(rf"{name}:\s+(\d+)", reports[-1])
        if match is None:
            raise ValueError(f"No {name} count found")

        counts[name.lower()] = int(match.group(1))

    interlaced = counts['tff'] + counts['bff']
    determined = interlaced + counts['progressive']

    if counts['undetermined'] > determined or determined < CONFIG.interlaced_min_determined_frames:
        return InterlaceType.UNKNOWN, counts

    # mpv treats as few as 5% interlaced frames as meaningful. Require a 10:1 majority before choosing field order;
    # wrong parity makes motion judder.
    if interlaced * 20 <= counts['progressive']:
        return InterlaceType.PROGRESSIVE, counts

    if counts['tff'] > counts['bff'] * 10:
        return InterlaceType.TFF, counts

    if counts['bff'] > counts['tff'] * 10:
        return InterlaceType.BFF, counts

    return InterlaceType.UNKNOWN, counts

#=======================================================================================================================

def package_version():
    try:
        return version('ffswak')
    except PackageNotFoundError:
        # Support running a source checkout before installing the package.
        with open(os.path.join(os.path.dirname(__file__), 'pyproject.toml'), 'rb') as metadata:
            return tomllib.load(metadata)['project']['version']

#-----------------------------------------------------------------------------------------------------------------------

def output_dir_description():
    return 'the current directory' if os.path.normpath(CONFIG.output_dir) == '.' else CONFIG.output_dir

#-----------------------------------------------------------------------------------------------------------------------

def global_options_parser():
    usage = "%(prog)s [global options] -- [per-file options] input_file [time_ranges ...] " \
        "[ [per-file options] input_file [time_ranges... ] ... ]"

    parser = argparse.ArgumentParser(
        prog='ffswak', usage=usage, formatter_class=argparse.RawDescriptionHelpFormatter,
        description="A Python wrapper for ffmpeg that simplifies common video and audio editing tasks.\n\n"
                    "TIME FORMAT is [[HH:]MM:]SS[.frac] or NNN[.frac] or .frac. Time ranges do not include\n"
                    "transition times. A warning will be issued if the end of an input file requires the transition "
                    "to\n"
                    "include part of the specified time range.\n\n"
                    "Global options apply to all files. Per-file options override global options for a specific\n"
                    'file. "--" can be omitted if there are no per-file options.',
        epilog="Generally speaking, bitrate, frame rate, etc. will be chosen to avoid degrading the quality.\n"
               "Width and height will be automatically adjusted (with a warning) when it's obvious that they are\n"
               "wrong. e.g. Width and height will be swapped when all the inputs are portrait instead of landscape."
               "\n\n"
               f"Default settings, such as the output directory and encoders, are in {Config.path()}.",
        add_help=False)

    # These options can't be used at the per-file level. Timeline.__init__() reads them.
    global_group = parser.add_argument_group('Global-Only Options',
                                             description="General options, and options for the output file.")

    global_group.add_argument('-F', '--frame-rate-limit', type=positive_float_type, default=60.0,
                              help="Maximum frame rate.")
    global_group.add_argument('-D', '--dimensions-limit', type=dimensions_type, default=None,
                              help="Maximum dimensions. .5 means 50%% as wide and tall; .5,1 means half as wide, full "
                                   "height; 16:9 means the largest possible video with that aspect ratio; 1280x720 "
                                   f"means exactly that size. Default: {CONFIG.max_dimensions}, or for --preview, "
                                   f"{CONFIG.preview_hardware_dimensions} with a hardware encoder and "
                                   f"{CONFIG.preview_software_dimensions} with a software one.")
    global_group.add_argument('--preview', default=False, action='store_true',
                              help="Make a quick, lower-quality version to check the edits, at least 10x as fast as a "
                                   "normal encode. It uses the first hardware encoder that works here "
                                   "(hevc_videotoolbox, hevc_nvenc or hevc_vaapi) with its fastest settings, or "
                                   "libx265 at its fastest preset if there's none, and makes the video smaller. "
                                   "--encoder and -D override its choices.")
    global_group.add_argument('--encoder', default=None,
                              help="Video encoder, such as libx265, hevc_videotoolbox, hevc_nvenc or hevc_vaapi. It "
                                   "uses video_quality from the configuration file if it's the configured "
                                   "video_encoder. Otherwise the common encoders use a quality that roughly matches "
                                   "libx265 at 20, and others use their own default. The configuration file documents "
                                   f"the common encoders. Default: {CONFIG.video_encoder}, or for --preview, ffswak's "
                                   "choice")
    global_group.add_argument('--audio-encoder', default=CONFIG.audio_encoder,
                              help="Audio encoder for video containers and .m4a, such as aac, aac_at (macOS) or alac "
                                   "(lossless). Default: %(default)s")
    global_group.add_argument('-o', '--output-file',
                              help="Output file. The extension chooses the container: .mp4, .mov, .m4v or .mkv for "
                                   "video, or .m4a, .mp3, .opus, .flac or .wav for audio only (any video is dropped). "
                                   'An extension alone, such as "-o mp3", chooses the container but keeps the '
                                   "generated filename. Relative paths use -O if specified, otherwise the current "
                                   "directory. Absolute paths override -O. Existing filenames get a random suffix.")
    global_group.add_argument('-O', '--output-dir', default=None,
                              help=f"Output directory, also used as the base for relative -o paths. "
                                   f"Without -o, defaults to {output_dir_description()}.")
    global_group.add_argument('-d', '--debug', default=False, action='store_true', help="Enable debugging messages")

    global_group.add_argument('--help', action='help', help="Show this help message and exit.")
    global_group.add_argument('--version', action='version', version=f"%(prog)s {package_version()}",
                              help="Show the package version and exit.")

    clip_group = parser.add_argument_group('Per-File Options',
                                           description="Options for each input file. Can be specified at the global "
                                                       "or per-file level.")

    add_clip_options(clip_group)

    return parser

#-----------------------------------------------------------------------------------------------------------------------

class ClipArgumentParser(argparse.ArgumentParser):
    def __init__(self, global_parser, global_args, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._global_parser = global_parser

        add_clip_options(self, global_args)

        # These options are per-file only
        self.add_argument('input_file', type=video_file_type)
        self.add_argument('time_ranges', type=time_range_type, nargs='*',
                          help="Format is start-end, where the times are in TIME FORMAT, or empty to indicate the "
                               "start or end of the video")

    #-------------------------------------------------------------------------------------------------------------------

    def format_usage(self):
        return self._global_parser.format_usage()

    #-------------------------------------------------------------------------------------------------------------------

    def format_help(self):
        return self._global_parser.format_help()

#-----------------------------------------------------------------------------------------------------------------------

def dimensions_type(arg_value):
    try:
        if 'x' in arg_value:
            width, height = map(int, arg_value.split('x'))
            limit_type = DimensionLimitType.PIXELS
        elif ':' in arg_value:
            width, height = map(float, arg_value.split(':'))
            limit_type = DimensionLimitType.ASPECT
        elif ',' in arg_value:
            width, height = map(float, arg_value.split(','))
            limit_type = DimensionLimitType.RELATIVE
        else:
            width = height = float(arg_value)
            limit_type = DimensionLimitType.RELATIVE

        return DimensionLimit(limit_type, width, height)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f'Invalid dimensions format: "{arg_value}". Expected format is ".5", '
                                         '".5,1", "16:9", or "1280x720"')

#-----------------------------------------------------------------------------------------------------------------------

# Returns (CropType, int, int) or (CropType, float, float)
def crop_size_type(arg_value):
    try:
        if ':' in arg_value:
            width, height = map(float, arg_value.split(':'))
            crop_type = CropType.ASPECT
        elif 'x' in arg_value:
            width, height = map(int, arg_value.split('x'))
            crop_type = CropType.PIXELS
        else:
            if ',' in arg_value:
                width, height = map(float, arg_value.split(','))
            else:
                width, height = float(arg_value), float(arg_value)

            crop_type = CropType.FRACTION

        if not math.isfinite(width) or not math.isfinite(height) or width <= 0 or height <= 0:
            raise ValueError

        if crop_type == CropType.FRACTION and (width > 1 or height > 1):
            raise ValueError

        return (crop_type, width, height)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f'Invalid crop format: "{arg_value}". '
                                         'Expected format is ".5", ".5,.9", "16:9", or "1280x720"')

#-----------------------------------------------------------------------------------------------------------------------

def crop_location_type(arg_value):
    try:
        if ',' in arg_value:
            x, y = map(float, arg_value.split(','))

            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError

            return (x, y)

        if len(arg_value) != 2:
            raise ValueError

        (x, y) = arg_value[0:2]

        # User got it backwards. Switch them.
        if x not in ('l', 'c', 'r'):
            x, y = y, x

        if x not in ('l', 'c', 'r') or y not in ('t', 'm', 'b'):
            raise ValueError

        return (x, y)
    except ValueError:
        raise argparse.ArgumentTypeError(f'Invalid crop location: "{arg_value}". Expected format is "lt", "ct", '
                                         '"rt", "lm", "cm", "rm", "lb", "cb", "rb", or "x,y"')

#-----------------------------------------------------------------------------------------------------------------------

def nonnegative_time_type(arg_value):
    try:
        return in_seconds(arg_value)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a finite, non-negative time.')

#-----------------------------------------------------------------------------------------------------------------------

def is_time_range(arg_value):
    parts = arg_value.split('-')
    if len(parts) != 2:
        return False

    start_string, end_string = parts

    if start_string != '' and not is_time_string(start_string):
        return False

    if end_string != '' and not is_time_string(end_string):
        return False

    return True

#-----------------------------------------------------------------------------------------------------------------------

def is_time_string(string):
    try:
        in_seconds(string)
        return True
    except ValueError:
        pass

    return False

#-----------------------------------------------------------------------------------------------------------------------

def in_seconds(time_string):
    if time_string.count('.') > 1:
        raise ValueError(f'{time_string} has more than one "."')

    rest, _, fraction_digits = time_string.partition('.')

    if fraction_digits and not fraction_digits.isdigit():
        raise ValueError(f"{time_string} has an invalid fractional second")

    if rest.count(':') > 2:
        raise ValueError(f'{time_string} has more than two ":"')

    hours, minutes, seconds = (['0', '0'] + rest.split(':'))[-3:]

    seconds = seconds or '0'

    hours = int(hours)
    minutes = int(minutes)
    seconds = int(seconds)
    fraction = 0 if fraction_digits == '' else float('.'+fraction_digits)

    if hours < 0 or minutes < 0 or seconds < 0 or \
            hours > 0 and minutes > 59 or minutes > 0 and seconds > 59:
        raise ValueError(f"{time_string} is not a valid [[HH:]MM:]SS value")

    total_seconds = 3600 * hours + 60 * minutes + seconds + fraction
    if not math.isfinite(total_seconds) or total_seconds < 0:
        raise ValueError(f"{time_string} is not a finite, non-negative time")

    return total_seconds

#-----------------------------------------------------------------------------------------------------------------------

def in_hms(total_seconds, precision=2):
    # Round before splitting into components so that binary floating-point
    # artifacts do not leak into output, and 59.999 seconds carries correctly.
    total_seconds = round(total_seconds, precision)
    hours, remaining_seconds = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remaining_seconds, 60)

    if precision:
        seconds_string = f"{seconds:0{precision + 3}.{precision}f}".rstrip('0').rstrip('.')
    else:
        seconds_string = f"{seconds:02.0f}"

    hms = f"{int(hours)}:{int(minutes):02d}:{seconds_string}"

    # Remove "00:" values from the start. But leave one 0: so that we get 0:05
    hms = hms.removeprefix('0:').removeprefix('0')

    hms = hms or '0'

    return hms

#-----------------------------------------------------------------------------------------------------------------------

# Returns None for the end time to indicate the end of the video. We replace that with the video's duration in
# post-processing
def time_range_type(arg_value):
    try:
        if not is_time_range(arg_value):
            raise ValueError

        start_string, end_string = arg_value.split('-')

        start = 0.0 if start_string == '' else in_seconds(start_string)
        end = None if end_string == '' else in_seconds(end_string)

        # We do this once the None has been resolved.
#        if start >= end: raise
    except ValueError:
        raise argparse.ArgumentTypeError(f'Invalid time range format: "{arg_value}". Expected format is start-end, '
                                         "where the times are as described in the help, or empty to indicate the "
                                         "start or end of the video")

    return TimeRange(start, end)

#-----------------------------------------------------------------------------------------------------------------------

def video_file_type(arg_value):
    if not os.path.isfile(arg_value):
        raise argparse.ArgumentTypeError(f'File "{arg_value}" does not exist or is not a regular file.')

    return arg_value

#-----------------------------------------------------------------------------------------------------------------------

def lut_file_type(arg_value):
    if not os.path.isfile(arg_value):
        raise argparse.ArgumentTypeError(f'LUT file "{arg_value}" does not exist or is not a regular file.')

    # FFmpeg's lut3d filter reads these formats, choosing by extension.
    extension = os.path.splitext(arg_value)[1].lower()
    if extension not in ('.cube', '.3dl', '.dat', '.m3d', '.csp'):
        raise argparse.ArgumentTypeError(f'LUT file "{arg_value}" must be a .cube, .3dl, .dat, .m3d or .csp file.')

    return os.path.abspath(arg_value)

#-----------------------------------------------------------------------------------------------------------------------

def positive_int_type(arg_value):
    try:
        value = int(arg_value)

        if value <= 0:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a positive integer.')

    return value

#-----------------------------------------------------------------------------------------------------------------------

def positive_float_type(arg_value):
    try:
        value = float(arg_value)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a finite, positive number.')

    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a finite, positive number.')

    return value

#-----------------------------------------------------------------------------------------------------------------------

def nonnegative_float_type(arg_value):
    try:
        value = float(arg_value)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a finite, non-negative number.')

    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a finite, non-negative number.')

    return value

#-----------------------------------------------------------------------------------------------------------------------

def rotation_type(arg_value):
    try:
        angle = float(arg_value)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a finite number of degrees.')

    if not math.isfinite(angle):
        raise argparse.ArgumentTypeError(f'"{arg_value}" must be a finite number of degrees.')

    angle %= 360

    return angle

#-----------------------------------------------------------------------------------------------------------------------

# These options can be specified globally for all files, or separately for each file. Use the global values as the
# defaults for the per-file arguments.
def add_clip_options(parser, global_args=None):
    def default(name, value):
        return value if global_args is None else getattr(global_args, name)

    parser.add_argument('-cl', '--crop-location', type=crop_location_type,
                        default=default('crop_location', ('c', 'm')),
                        help='Cropped portion should be in the top/middle/bottom and left/center/right. ".2,.3" means '
                             "20%% over from the left, and 30%% down from the top. 100%% means the right side of the "
                             "crop window will be aligned with the right side of the original video.")
    parser.add_argument('-cs', '--crop-size', type=crop_size_type,
                        default=default('crop_size', (CropType.FRACTION, 1.0, 1.0)),
                        help="Cropped portion size. .5 means 50%% as wide and tall; .5,1 means half as wide, full "
                             "height; 1280x720 means exactly that size")
    parser.add_argument('-p', '--speedup', type=positive_float_type, default=default('speedup', 1.0),
                        help="Change the speed. 2 means twice as fast. Audio tempo is adjusted to match.")
    parser.add_argument('-r', '--rotate', type=rotation_type, default=default('rotate', 0),
                        help="Rotate the video, cropping as needed. Positive values are clockwise.")
    parser.add_argument('-v', '--volume', type=nonnegative_float_type, default=default('volume', 1.0),
                        help="Modify volume level. 2 means twice as loud. 0 means omit the audio track.")
    parser.add_argument('-s', '--stabilize', action='store_true', default=default('stabilize', False),
                        help="Stabilize the video")
    parser.add_argument('-t', '--tripod', type=nonnegative_time_type, default=default('tripod', None),
                        help="Enable tripod-mode stabilization, using the frame at the specified time as the "
                             "reference.")
    parser.add_argument('-R', '--reverse', action='store_true', default=default('reverse', False),
                        help="Reverse the clip.")
    parser.add_argument('-T', '--transition-duration', type=nonnegative_time_type,
                        default=default('transition_duration', 0.5),
                        help="Transition duration when concatenating ranges, in TIME FORMAT.")
    parser.add_argument('-I', '--interlace-test', action='store_true', default=default('interlace_test', False),
                        help="Enable testing the video for interlacing.")
    parser.add_argument('-L', '--lut', type=lut_file_type, default=default('lut', None),
                        help="Apply a 3D LUT, such as a .cube file, to grade the colors.")
    parser.add_argument('--lut-input', choices=LUT_INPUTS, default=default('lut_input', CONFIG.lut_input),
                        help="The kind of video the LUT is made for: hlg (iPhone HDR), pq (HDR10) or sdr. ffswak "
                             "warns when a clip is a different kind. Default: %(default)s")

#-----------------------------------------------------------------------------------------------------------------------

# Per-file options whose value is a file
FILE_VALUED_OPTIONS = {'-L', '--lut'}

#-----------------------------------------------------------------------------------------------------------------------

def split_clip_args(remainder_args, global_parser):
    blocks = []
    current_block = []
    found_file = False
    previous_arg = None

    for arg in remainder_args:
        # A file given as an option's value, such as a LUT, isn't an input file.
        is_input_file = os.path.isfile(arg) and previous_arg not in FILE_VALUED_OPTIONS
        previous_arg = arg

        # Finalize if we saw the file already and (1) it's a file, or (2) it's a flag (not a time string)
        if found_file and (is_input_file or not is_time_range(arg)):
            blocks += [current_block]
            current_block = []
            found_file = False

        if is_input_file:
            found_file = True

        current_block += [arg]

    if current_block:
        if found_file:
            blocks += [current_block]
        else:
            global_parser.error(f"Extra arguments found while parsing multi-file input. (Does the input file exist?): "
                                f"{current_block}")

    return blocks

#-----------------------------------------------------------------------------------------------------------------------

# Flatten the structure so that the video is a series of clips, each with a start and end
def make_clips(clip_args, timeline):
    if len(clip_args.time_ranges) == 0:
        time_ranges = [TimeRange(0, None)]
    else:
        time_ranges = clip_args.time_ranges
        del clip_args.time_ranges

    clip_args.crop = Crop(*clip_args.crop_size, *clip_args.crop_location)

    del clip_args.crop_size
    del clip_args.crop_location

    for time_range in time_ranges:
        attrs = vars(clip_args)

        attrs['start'] = time_range.start
        attrs['end'] = time_range.end
        attrs['index'] = len(timeline)
        attrs['ignore_video'] = timeline.audio_only_requested

        timeline += [Clip(**attrs)]

#-----------------------------------------------------------------------------------------------------------------------

# Returns the extension when the -o value is only a supported container, such as "mp3" or ".MP3", without a filename.
def container_extension_only(output_file):
    if output_file is None:
        return None

    extension = '.' + output_file.lower().removeprefix('.')

    return extension if extension in OUTPUT_CONTAINERS else None

#-----------------------------------------------------------------------------------------------------------------------

def validate_output_extension(parser, output_file):
    supported = ', '.join(OUTPUT_CONTAINERS)

    if container_extension_only(output_file) is not None:
        return

    # Config.load() validated the configured output_extension used for generated filenames.
    if output_file is None:
        return

    extension = os.path.splitext(output_file)[1].lower()

    if extension in OUTPUT_CONTAINERS:
        return

    description = f"extension {extension}" if extension else 'no extension'
    parser.error(f"Output file {output_file} has {description}. Supported extensions: {supported}")

#-----------------------------------------------------------------------------------------------------------------------

def parse_arguments():
    global_parser = global_options_parser()

    # There's the single input and multi-input syntaxes. The latter can be identified by "--"
    if '--' in sys.argv:
        global_argv = sys.argv[1:sys.argv.index('--')]
        clips_argv = sys.argv[sys.argv.index('--')+1:]

        global_args = global_parser.parse_args(global_argv)
    else:
        original_args = list(sys.argv)

        global_args, clips_argv = global_parser.parse_known_args()

        if clips_argv < original_args[-len(clips_argv):]:
            cprint('[red]Found options within the input files and time ranges. Please use "--"'
                   "to specify per-file options, or place global options before input files.[/]")
            sys.exit(1)

    if global_args.debug:
        global _debug
        _debug = True

        # Re-enable to add local vars to stack traces
        disable_pretty_exceptions()
        enable_pretty_exceptions()

    validate_output_extension(global_parser, global_args.output_file)

    timeline = Timeline(global_args)

    dprint(f"Parsing remaining arguments {clips_argv}")

    # Process per-input options and time ranges
    for file_number, arg_block in enumerate(split_clip_args(clips_argv, global_parser)):
        dprint(f"- Parsed argument block {arg_block}")
        file_parser = ClipArgumentParser(global_parser, global_args)
        clip_args, remaining_args = file_parser.parse_known_args(arg_block)

        clip_args.file_number = file_number

        # Parse ones that look like -1:20 (an option)
        for arg_value in remaining_args:
            time_range = time_range_type(arg_value)
            clip_args.time_ranges.append(time_range)

        make_clips(clip_args, timeline)

    if timeline.audio_only_requested and timeline.max_audio_bitrate is None:
        global_parser.error(f"Cannot write an audio-only {timeline.requested_extension} file: no input has an audio "
                            "track to use.")

    timeline.adjust_clip_durations_for_transitions()

#    dprint(f'Global args:')
#    dprint(pformat(vars(global_args)))

    # To force debug output to go before the "Timeline information" line below
    timeline.output_duration

    dprint("Timeline information:")
    dprint(str(timeline), prefix='- ', paths=[timeline.output_file])

    dprint("Timeline clips:")
    dprint(pformat([vars(f) for f in timeline], width=CONSOLE.width))

    return timeline

#-----------------------------------------------------------------------------------------------------------------------

def dprint_command(text, command):
    if not _debug:
        return

    print_command(text, command)

#-----------------------------------------------------------------------------------------------------------------------

def print_command(text, command):
    if text:
        cprint(f"[violet]{text}[/]:")

    if command is None:
        str_command = str(command)
    else:
        str_command = ' '.join([command[0]] + [shlex.quote(j) for j in command[1:]])

    cprint(str_command, style='royal_blue1', highlight=False, markup=False, soft_wrap=True)

#-----------------------------------------------------------------------------------------------------------------------

def encoded_file_not_much_smaller(timeline):
    if _debug:
        return True

    output_size = os.path.getsize(timeline.output_file)

    if len(timeline) == 1 and (timeline[0].start, timeline[0].end) == (0, timeline[0].input_duration):
        input_size = os.path.getsize(timeline[0].input_file)
        comparison = 'original size'
    elif all(clip.source_packet_size is not None for clip in timeline) and \
            sum(clip.source_packet_size for clip in timeline) > 0:
        input_size = sum(clip.source_packet_size for clip in timeline)
        comparison = 'source media size, excluding container overhead,'
    else:
        input_size = timeline.estimated_file_size
        comparison = 'estimated original size'

    if output_size > input_size:
        smaller_or_larger = 'larger'
        percent_difference = -100 * (input_size - output_size) / input_size
    else:
        smaller_or_larger = 'smaller'
        percent_difference = 100 * (input_size - output_size) / input_size

    percent_difference_text = f" ({percent_difference:.0f}% {smaller_or_larger} than " \
        f"the {comparison} of {humanize.naturalsize(input_size)})"

    cprint(f"[violet]Output file size is {humanize.naturalsize(output_size)}{percent_difference_text}[/]")

    if output_size > input_size:
        cprint(f"[yellow1]WARNING[/]: Output file size is LARGER than the {comparison} "
               f"({humanize.naturalsize(output_size)} > {humanize.naturalsize(input_size)})")
    elif percent_difference < CONFIG.warning_threshold:
        cprint(f"[yellow1]WARNING[/]: Output file size is only {percent_difference:.0f}% smaller than "
               f"the {comparison} "
               f"({humanize.naturalsize(output_size)} > {humanize.naturalsize(input_size)})")

    return output_size > input_size or percent_difference < CONFIG.copy_threshold

#-----------------------------------------------------------------------------------------------------------------------

def build_video_stream_filters(timeline, clip, kind, skip_stabilization):
    # Clear out the filters from the prep run
    clip.video_filters = []

    if timeline.max_video_bitrate is None:
        return

    if clip.video_bitrate is None:
        clip.video_filters += blank_video(timeline, clip, kind)
        return

    # First start with the transformative stuff that would affect the stabilization data.
    clip.video_filters += compute_trim(clip, 'video', kind, skip_stabilization)
    clip.video_filters += compute_video_speedup(clip)
    clip.video_filters += compute_deinterlace(clip)
    clip.video_filters += compute_rotation(clip)
    clip.video_filters += compute_crop(clip.crop)
    clip.video_filters += compute_reverse(clip.reverse, 'video')

    # Force every clip to use the max fps, so that xfade will work. Also normalize the timebase, for the same reason
    clip.video_filters += compute_fps(timeline, clip, timeline.max_avg_frame_rate)
    clip.video_filters += compute_timebase(timeline)

    # Boost red for underwater
#    clip.video_filters += [Filter('curves', [], {'red': '0/.75 .25/1 1/1'})]

    clip.video_filters += compute_stabilize(clip, kind, skip_stabilization)

    # Now add in the stuff that shouldn't be used for stabilization detection
    if kind == 'encode':
        clip.video_filters += compute_lut(clip)
        clip.video_filters += compute_color(clip, timeline)
        clip.video_filters += compute_scale(clip, timeline)
        clip.video_filters += compute_unsharp(clip)

#-----------------------------------------------------------------------------------------------------------------------

def blank_video(timeline, clip, kind):
    if kind == 'prep':
        return []

    return [Filter('color', [], {
        'color':'black',
        'size': timeline.output_dims,
        'duration': clip.end-clip.start,
        'rate': timeline.max_avg_frame_rate
    })]

#-----------------------------------------------------------------------------------------------------------------------

def compute_trim(clip, video_or_audio, kind, skip_stabilization=False):
    prefix = 'a' if video_or_audio == 'audio' else ''

    trim_params = {}

    # Dimension-only preparation needs one frame, but motion detection must see the
    # same complete time range that will be passed to vidstabtransform during encoding.
    if kind == 'prep' and (skip_stabilization or not clip.stabilize):
        trim_params['start_frame'] = 1
        trim_params['end_frame'] = 2
    else:
        if clip.start > 0:
            trim_params['start'] = clip.start

        if clip.end != clip.input_duration:
            trim_params['end'] = clip.end

    if not trim_params:
        return []

    trim_filters = []

    trim_filters += [Filter(f"{prefix}trim", [], trim_params)]
    trim_filters += [Filter(f"{prefix}setpts", ['PTS-STARTPTS'], {})]

    return trim_filters

#-----------------------------------------------------------------------------------------------------------------------

def compute_video_speedup(clip):
    if clip.speedup == 1.0:
        return []

    return [Filter('setpts', [f"PTS/{clip.speedup}"], {})]

#-----------------------------------------------------------------------------------------------------------------------

def compute_audio_speedup(clip):
    filters = []
    speedup = clip.speedup

    # atempo only works between 0.5 and 2.0
    while speedup < 0.5:
        filters += [Filter('atempo', [0.5], {})]
        speedup /= 0.5

    while speedup > 2.0:
        filters += [Filter('atempo', [2], {})]
        speedup /= 2

    if speedup != 1.0:
        filters += [Filter('atempo', [speedup], {})]

    return filters

#-----------------------------------------------------------------------------------------------------------------------

def compute_deinterlace(clip):
    if clip.interlace_type not in (InterlaceType.TFF, InterlaceType.BFF):
        return []

    return [Filter('yadif', [], {'parity': clip.interlace_type.value})]

#-----------------------------------------------------------------------------------------------------------------------

def compute_rotation(clip):
    # Clockwise 90 degrees
    if clip.rotate == 0:
        return []
    elif clip.rotate == 90:
        return [Filter('transpose', [], {'dir': 'clock'})]
    elif clip.rotate == 270:
        return [Filter('transpose', [], {'dir': 'cclock'})]
    elif clip.rotate == 180:
        return [Filter('transpose', [], {'dir': 'cclock'}), Filter('transpose', [], {'dir': 'cclock'})]

    # Here we go. Thanks to ChatGPT for helping me finish the initial derivation.
    in_angle = clip.rotate % 180
    in_width, in_height = clip.input_dims.width, clip.input_dims.height

    angle_1 = in_angle % 180
    normalized_angle = angle_1 if angle_1 <= 90 else 180-angle_1
    angle = math.radians(normalized_angle)

    if normalized_angle < 45:
        s_h = in_height / (in_height * math.cos(angle) + in_width * math.sin(angle))
        s_w = in_width / (in_width * math.cos(angle) + in_height * math.sin(angle))

        s = min(s_h, s_w)

        width, height = int(in_width * s), int(in_height * s)
    else:
        normalized_angle = 90 - normalized_angle
        angle = math.radians(normalized_angle)

        s_h = in_width / (in_width * math.cos(angle) + in_height * math.sin(angle))
        s_w = in_height / (in_height * math.cos(angle) + in_width * math.sin(angle))

        s = min(s_h, s_w)

        width, height = int(in_height * s), int(in_width * s)

    crop = Crop(CropType.PIXELS, width, height, 'c', 'm')
    ogar = math.radians(clip.rotate)

    # Make it even for the encoder, rounding up
    return [Filter('rotate', [ogar], {'ow': f"ceil(rotw({ogar})/2)*2", 'oh': f"ceil(roth({ogar})/2)*2"}),
            Filter('pad', ['iw+2', 'ih+2'], {})] + compute_crop(crop)

#-----------------------------------------------------------------------------------------------------------------------

def compute_crop(crop):
    if crop.width == 1 and crop.height == 1 and crop.type == CropType.FRACTION:
        return []

    if crop.x == 'l':
        x_pos = '0'
    elif crop.x == 'c':
        x_pos = '(iw-ow)/2'
    elif crop.x == 'r':
        x_pos = 'iw-ow'
    else:
        # it's a fractional offset
        x_pos = f"(iw-ow)*{crop.x}"

    if crop.y == 't':
        y_pos = '0'
    elif crop.y == 'm':
        y_pos = '(ih-oh)/2'
    elif crop.y == 'b':
        y_pos = 'ih-oh'
    else:
        # it's a fractional offset
        y_pos = f"(ih-oh)*{crop.y}"

    # Make it even for the encoder. Round down
    if crop.type == CropType.PIXELS:
        width = f"trunc({crop.width}/2)*2"
        height = f"trunc({crop.height}/2)*2"
    elif crop.type == CropType.ASPECT:
        ar = crop.aspect_ratio

        width = f"trunc((if(gte(iw/ih,{ar}),ih*{ar},iw))/2)*2"
        height = f"trunc((if(gte(iw/ih,{ar}),ih,iw/{ar}))/2)*2"
    elif crop.type == CropType.FRACTION:
        width = f"trunc({crop.width}*iw/2)*2"
        height = f"trunc({crop.height}*ih/2)*2"
    else:
        raise AssertionError(f"Unknown crop type {crop.type}")

    return [Filter('crop', [], {'w': width, 'h': height, 'x': x_pos, 'y': y_pos})]

#-----------------------------------------------------------------------------------------------------------------------

def compute_reverse(is_reversed, video_or_audio):
    if not is_reversed:
        return []

    prefix = 'a' if video_or_audio == 'audio' else ''

    reverse_filters = []

    reverse_filters += [Filter(f"{prefix}reverse", [], {})]
    reverse_filters += [Filter(f"{prefix}setpts", ['PTS-STARTPTS'], {})]

    return reverse_filters

#-----------------------------------------------------------------------------------------------------------------------

# xfade needs an FPS filter even when each input already has the target rate. A single clip only needs one when -F
# changes its rate; otherwise preserving an empty filter chain permits the direct-copy path.
def compute_fps(timeline, clip, max_avg_frame_rate):
    if len(timeline) == 1 and clip.avg_frame_rate == max_avg_frame_rate:
        return []

    return [Filter('fps', [], {'fps': max_avg_frame_rate})]

#-----------------------------------------------------------------------------------------------------------------------

def compute_timebase(timeline):
    if len(timeline) == 1:
        return []

    return [Filter('settb', ['AVTB'], {})]

#-----------------------------------------------------------------------------------------------------------------------

def compute_stabilize(clip, kind, skip_stabilization):
    if not clip.stabilize:
        return []

    if skip_stabilization:
        return []

    stabilization_options = {}

    if kind == 'prep':
        if clip.tripod is not None:
            stabilization_options['tripod'] = int(clip.tripod * clip.avg_frame_rate)

        stabilization_options['mincontrast'] = clip.mincontrast
        stabilization_options['shakiness'] = clip.shakiness
        stabilization_options['result'] = clip.transforms_file

        return [Filter('vidstabdetect', [], stabilization_options)]
    else:
        stabilization_options['input'] = clip.transforms_file

        if clip.tripod is not None:
            stabilization_options['tripod'] = True
        else:
            stabilization_options['smoothing'] = clip.smoothing

        return [Filter('vidstabtransform', [], stabilization_options)]

#-----------------------------------------------------------------------------------------------------------------------

# Apply the LUT to the clip's own RGB values, without converting between HDR and SDR. Matching LumaFusion on iPhone HLG
# footage, this left the video HLG HDR. lut3d needs RGB, so convert YUV to it and back, then restore the color tags,
# which the conversion can lose.
def compute_lut(clip):
    if clip.lut is None:
        return []

    pixel_format = parse_pixel_format(clip.pixel_format)
    is_rgb = pixel_format['family'] == 'gbr'

    # Let scale read the matrix from the frames when ffprobe didn't report it.
    matrix = {} if clip.color_space in (None, 'unknown') else {'in_color_matrix': clip.color_space}

    filters = []

    if not is_rgb:
        filters += [Filter('scale', [], matrix)]

    filters += [Filter('format', [], {'pix_fmts': 'gbrpf32le'}),
                Filter('lut3d', [], {'file': clip.lut, 'interp': 'tetrahedral'})]

    if is_rgb:
        filters += [Filter('format', [], {'pix_fmts': pixel_format['output_format']})]
    else:
        out_matrix = {} if not matrix else {'out_color_matrix': clip.color_space}
        out_range = 'full' if pixel_format['family'] == 'yuvj' else 'limited'
        filters += [Filter('scale', [], {**out_matrix, 'out_range': out_range}),
                    Filter('format', [], {'pix_fmts': pixel_format['output_format']})]

    tags = {name: value for name, value in (('color_primaries', clip.color_primaries),
                                            ('color_trc', clip.color_transfer), ('colorspace', clip.color_space))
            if value not in (None, 'unknown')}

    if tags:
        filters += [Filter('setparams', [], tags)]

    return filters

#-----------------------------------------------------------------------------------------------------------------------

def compute_color(clip, timeline):
    clip_pxl_fmt = parse_pixel_format(clip.pixel_format)
    video_pxl_fmt = parse_pixel_format(timeline.max_pixel_format)

    # Older FFmpeg versions negotiate pixel formats across concat/xfade, but not
    # color matrices. Normalize explicitly when joining differently tagged SDR
    # YUV clips, using the first clip's matrix. Leave unknown and HDR matrices alone.
    visual_clips = [item for item in timeline if item.video_bitrate is not None]
    matrices = [item.color_space for item in visual_clips]
    sdr_matrices = {'bt709', 'bt470bg', 'smpte170m', 'smpte240m', 'fcc'}
    if (len(set(matrices)) > 1 and all(matrix in sdr_matrices for matrix in matrices)
        and all(parse_pixel_format(item.pixel_format)['family'] in ('yuv', 'yuvj', 'yuva')
                for item in visual_clips)):
        target = matrices[0]
        return [Filter('scale', [], {'in_color_matrix': clip.color_space, 'out_color_matrix': target,
                                     'out_range': 'limited'}),
                Filter('format', [], {'pix_fmts': timeline.max_pixel_format}),
                Filter('setparams', [], {'colorspace': target, 'range': 'limited'})]

    if clip_pxl_fmt['family'] == video_pxl_fmt['family']:
        return []

    return [Filter('scale', [], {'out_range': 'limited'})]

#-----------------------------------------------------------------------------------------------------------------------

def compute_scale(clip, timeline):
    if clip.filtered_dims == timeline.output_dims:
        return []

    filters = [Filter('scale', [], {'w': clip.output_dims.width, 'h': clip.output_dims.height,
                                    'force_original_aspect_ratio': 'decrease'})]

    if clip.output_dims != timeline.output_dims:
        x = int((timeline.output_dims.width - clip.output_dims.width) / 2)
        y = int((timeline.output_dims.height - clip.output_dims.height) / 2)

        filters += [Filter('pad', [], {'w': timeline.output_dims.width, 'h': timeline.output_dims.height,
                                       'x': x, 'y': y})]

    return filters

#-----------------------------------------------------------------------------------------------------------------------

def compute_unsharp(clip):
    if not clip.stabilize:
        return []

    # Recommended by vid.stab documentation
    return [Filter('unsharp', [5, 5, 0.8, 3, 3, 0.4], {})]

#-----------------------------------------------------------------------------------------------------------------------

def build_audio_stream_filters(timeline, clip, kind):
    # Clear out the filters from the prep run
    clip.audio_filters = []

    if kind == 'prep' or timeline.max_audio_bitrate is None:
        return

    if clip.audio_bitrate is None:
        clip.audio_filters += blank_audio(clip)
        return

    clip.audio_filters += compute_trim(clip, 'audio', kind)
    clip.audio_filters += compute_reverse(clip.reverse, 'audio')
    clip.audio_filters += compute_audio_speedup(clip)
    clip.audio_filters += compute_volume(clip)

#-----------------------------------------------------------------------------------------------------------------------

def blank_audio(clip):
    return [Filter('anullsrc', [], {'sample_rate': 44100, 'channel_layout': 'stereo',
                                    'duration': clip.output_duration})]

#-----------------------------------------------------------------------------------------------------------------------

def compute_volume(clip):
    if clip.volume == 1:
        return []

    return [Filter('volume', [clip.volume], {})]

#-----------------------------------------------------------------------------------------------------------------------

def build_video_transition(clip, offset):
    assert(offset >= 0)

    if clip.transition_duration == 0:
        clip.video_transition_filter = Filter('concat', [], {'n': 2, 'v': 1, 'a': 0})
    else:
        clip.video_transition_filter = Filter('xfade', [], {
            'transition': 'fade', 'duration': clip.transition_duration, 'offset': offset})

#-----------------------------------------------------------------------------------------------------------------------

def build_audio_transition(clip, offset):
    assert(offset >= 0)

    if clip.transition_duration == 0:
        clip.audio_transition_filter = Filter('concat', [], {'n': 2, 'v': 0, 'a': 1})
    else:
        clip.audio_transition_filter = Filter('acrossfade', [], {'duration': clip.transition_duration})

#-----------------------------------------------------------------------------------------------------------------------

def build_av_filters(timeline, kind, skip_stabilization):
    # Video clips
    if timeline.max_video_bitrate is not None:
        for clip in timeline:
            build_video_stream_filters(timeline, clip, kind, skip_stabilization)

    # Audio clips
    if timeline.max_audio_bitrate is not None:
        for clip in timeline:
            build_audio_stream_filters(timeline, clip, kind)

    # Video and audio cross-fade transitions
    if kind == 'encode':
        offset = 0

        for clip in timeline:
            # Transition starts before the end of the previous clip.
            if offset != 0:
                offset -= clip.transition_duration

                build_video_transition(clip, offset)
                build_audio_transition(clip, offset)

            offset += clip.output_duration

    for clip in timeline:
        dprint(f"Clip {clip.index}:")
        dprint("- Video filters:")
        dprint(pformat(clip.video_filters), prefix='  ')
        dprint("- Audio filters:")
        dprint(pformat(clip.audio_filters), prefix='  ')
        dprint("- Video transition filter:")
        dprint(pformat(clip.video_transition_filter), prefix='  ')
        dprint("- Audio transition filter:")
        dprint(pformat(clip.audio_transition_filter), prefix='  ')

#-----------------------------------------------------------------------------------------------------------------------

try:
    psutil.Process().nice(10)
except (psutil.AccessDenied, PermissionError):
    pass

#-----------------------------------------------------------------------------------------------------------------------

class TemporaryFiles:
    def __init__(self):
        self.paths = []

    #-------------------------------------------------------------------------------------------------------------------

    def create(self, input_file, extension=None, directory=None):
        basename = os.path.basename(input_file)
        root, input_extension = os.path.splitext(basename)
        suffix = extension if extension is not None else input_extension

        temporary_file = tempfile.NamedTemporaryFile(mode='w+', prefix=f"{root}-", suffix=suffix, delete=False,
                                                     dir=directory)
        temporary_file.close()
        self.paths.append(temporary_file.name)
        os.remove(temporary_file.name)

        return temporary_file.name

    #-------------------------------------------------------------------------------------------------------------------

    def cleanup(self):
        for path in self.paths:
            if os.path.exists(path):
                os.remove(path)

#-----------------------------------------------------------------------------------------------------------------------

_temporary_files = TemporaryFiles()
atexit.register(_temporary_files.cleanup)

#-----------------------------------------------------------------------------------------------------------------------

# Workaround for https://github.com/kkroening/ffmpeg-python/issues/880
def unique_input_file(input_file):
    temp_file = _temporary_files.create(input_file)

    os.symlink(os.path.abspath(input_file), temp_file)

    return temp_file

#-----------------------------------------------------------------------------------------------------------------------

def build_prep_command(timeline, skip_stabilization=False):
    build_av_filters(timeline, 'prep', skip_stabilization)

    f_outputs = []

    for clip in timeline:
        f_input = ffmpeg.input(unique_input_file(clip.input_file))

        if clip.video_filters != []:
            f_video = f_input.video

            for v_filter in clip.video_filters:
                f_video = ffmpeg.filter(f_video, v_filter.name, *v_filter.args, **v_filter.options)

            # For prep runs, dump output and don't add encoding options. Also add metadata so that I can know which
            # ffmpeg stream is which
            f_outputs += [ffmpeg.output(f_video, '-', **{'metadata:s:v:0': f"clip={clip.index}"}, f='null')]

    return f_outputs

#-----------------------------------------------------------------------------------------------------------------------

@lru_cache
def make_blank_1s_video(color=None, size=None, duration=1, rate=None):
    blank_video_file = _temporary_files.create('blank.mp4', extension='.mp4')

    # Ignore the requested duration and make it 1s, for speed and disk space
    command = [CONFIG.ffmpeg, '-f', 'lavfi', '-i', f"color=color={color}:size={size}:duration=1:rate={rate}",
               blank_video_file]

    dprint_command("Blank video command", command)

    run_ffmpeg(command, blank_video_file)

    return blank_video_file

#-----------------------------------------------------------------------------------------------------------------------

def build_video_encode_command(timeline):
    f_previous_video = None

    for clip in timeline:
        clip.encode_video_input = unique_input_file(clip.input_file)

        # A preview decodes with the hardware where that was measured to help, on the encoder's GPU. FFmpeg falls back
        # to software decoding for video the hardware can't decode.
        input_options = {}

        if timeline.preview and timeline.video_encoder.preview_hwaccel is not None:
            input_options['hwaccel'] = timeline.video_encoder.preview_hwaccel

            if timeline.video_encoder.device_option is not None and timeline.video_encoder_device is not None:
                input_options['hwaccel_device'] = timeline.video_encoder_device

        f_input = ffmpeg.input(clip.encode_video_input, **input_options)

        dprint(f"- Building video pipeline for clip {clip.index}")

        if clip.video_filters == [] or clip.video_filters[0].name != 'color':
            dprint(f"  - Video: Using input file {clip.input_file}", paths=[clip.input_file])

            f_video = f_input.video
            video_filters = clip.video_filters
        else:
            dprint("  - Video: Creating blank video file")

            # Convert the "color" input source in a real file because ffmpeg-python doesn't know how to do it in the
            # filtergraph
            blank_video_filename = make_blank_1s_video(**clip.video_filters[0].options)

            f_video = ffmpeg.input(blank_video_filename).video

            video_filters = [Filter('setpts', [f"PTS*{clip.output_duration}"], {})] + \
                            compute_fps(timeline, clip, timeline.max_avg_frame_rate) + compute_timebase(timeline) + \
                            clip.video_filters[1:]

        dprint("    - Video filters:")
        dprint(pformat(video_filters), prefix='      ')

        for v_filter in video_filters:
            f_video = ffmpeg.filter(f_video, v_filter.name, *v_filter.args, **v_filter.options)

        # Transitions
        if f_previous_video is not None:
            dprint(f"  - Applying video transition filter between clip {clip.index-1} and clip {clip.index}")
            dprint(pformat(clip.video_transition_filter), prefix='    ')

            transition = clip.video_transition_filter
            f_video = ffmpeg.filter([f_previous_video, f_video], transition.name, *transition.args,
                                    **transition.options)

        f_previous_video = f_video

    # Encoders that take hardware frames get the video uploaded to the device, in the pixel format chosen for it.
    if timeline.video_encoder.upload_pixel_formats is not None:
        f_previous_video = f_previous_video.filter('format', pix_fmts=timeline.max_pixel_format).filter('hwupload')

    return f_previous_video

#-----------------------------------------------------------------------------------------------------------------------

def build_audio_encode_command(timeline):
    f_previous_audio = None

    for clip in timeline:
        clip.encode_audio_input = unique_input_file(clip.input_file)
        f_input = ffmpeg.input(clip.encode_audio_input)

        dprint(f"- Building audio pipeline for clip {clip.index}")

        # Audio
        if timeline.max_audio_bitrate is None:
            continue

        if clip.audio_filters == [] or clip.audio_filters[0].name != 'anullsrc':
            dprint(f"  - Audio: Using input file {clip.input_file}", paths=[clip.input_file])

            f_audio = f_input[f"a:{clip.audio_stream_index}"]
            audio_filters = clip.audio_filters
        else:
            dprint("  - Audio: Generating silence from a lavfi input")

            # Use anullsrc as a lavfi input (-f lavfi -i anullsrc=...), rather than
            # constructing a source node inside ffmpeg-python's filtergraph. This
            # generates the full silent segment without an intermediate audio file.
            # anullsrc's own duration option gives the exact number of samples. (FFmpeg 9.1's aac encoder can still hang
            # on this silence when sound follows it; see check_aac_silence_hang.)
            silence = clip.audio_filters[0].options
            f_audio = ffmpeg.input(
                f"anullsrc=r={silence['sample_rate']}:cl={silence['channel_layout']}:d={silence['duration']}",
                f='lavfi').audio
            audio_filters = clip.audio_filters[1:]

        dprint("    - Audio filters:")
        dprint(pformat(audio_filters), prefix='      ')

        for a_filter in audio_filters:
            f_audio = ffmpeg.filter(f_audio, a_filter.name, *a_filter.args, **a_filter.options)

        # Transitions
        if f_previous_audio is not None:
            dprint(f"  - Applying audio transition filter between clip {clip.index-1} and clip {clip.index}")
            dprint(pformat(clip.audio_transition_filter), prefix='      ')

            transition = clip.audio_transition_filter
            f_audio = ffmpeg.filter([f_previous_audio, f_audio], transition.name, *transition.args,
                                    **transition.options)

        f_previous_audio = f_audio

    return f_previous_audio

#-----------------------------------------------------------------------------------------------------------------------

def parse_to_dtu(iso8601_time):
    if isinstance(iso8601_time, datetime.date):
        if iso8601_time.tzinfo is None:
            raise ValueError("Input datetime.datetime object must be timezone-aware (UTC)")

        return iso8601_time

    if isinstance(iso8601_time, str):
        if not iso8601_time.endswith('Z'):
            raise ValueError(f"Input time string must end with 'Z': {iso8601_time}")

        # Remove the 'Z' to allow strptime to parse the date/time components
        dt_str_no_z = iso8601_time.rstrip('Z')

        try:
            dt_naive = datetime.datetime.strptime(dt_str_no_z, '%Y-%m-%dT%H:%M:%S.%f')
            return dt_naive.replace(tzinfo=datetime.timezone.utc)
        except ValueError as e:
            raise ValueError(f"Could not parse time string '{iso8601_time}'. Original error: {e}")

    raise ValueError("unknown time format")

#-----------------------------------------------------------------------------------------------------------------------

def adjust_iso8601_time(iso8601_time, offset):
    dt_new = parse_to_dtu(iso8601_time) + datetime.timedelta(seconds=offset)

    return dt_new.strftime('%Y-%m-%dT%H:%M:%S.%f') + 'Z'

#-----------------------------------------------------------------------------------------------------------------------

def file_creation_time_iso8601(filepath, offset=0):
    timestamp_seconds = os.stat(filepath).st_ctime

    utc_dt = datetime.datetime.fromtimestamp(timestamp_seconds, tz=datetime.timezone.utc)

    return adjust_iso8601_time(utc_dt.strftime('%Y-%m-%dT%H:%M:%S.%fZ'), offset)

#-----------------------------------------------------------------------------------------------------------------------

def build_encode_command_with_parameters(timeline, f_previous_video, f_previous_audio, copy_video=False):
    input_streams = [f for f in (f_previous_video, f_previous_audio) if f is not None]

    if not input_streams:
        return None

    named_params = {}
    uploads_video = False

    if f_previous_video is not None:
        if copy_video and timeline.can_copy_video:
            named_params['vcodec'] = 'copy'
            named_params['strict'] = 'unofficial'
        else:
            # The encoder's options cap the bitrate at the source's where the encoder allows it, so that the
            # quality setting doesn't "over-quality" videos, ballooning the file size needlessly.
            encoder = timeline.video_encoder
            named_params['vcodec'] = encoder.name
            named_params.update(encoder.encode_options(timeline.max_pixel_format, timeline.video_quality,
                                                       timeline.max_video_bitrate, timeline.video_encoder_device,
                                                       preview=timeline.preview))
            uploads_video = encoder.upload_pixel_formats is not None

            # Needed for thumbnails to work on Mac
            if timeline.output_container.hvc1_tag and encoder_codec(CONFIG.ffmpeg, encoder.name) == 'hevc':
                named_params['tag:v'] = 'hvc1'

            # iPhone HDR video also carries Dolby Vision metadata, which describes the colors before grading. Players
            # that use it would undo the LUT's look, so leave it out and keep the plain HLG or PQ video.
            if any(clip.lut is not None for clip in timeline) and \
                    encoder_has_dolby_vision_option(CONFIG.ffmpeg, encoder.name):
                named_params['dolbyvision'] = 0

            # Helps prevent failures with some malformed input videos
            named_params['max_muxing_queue_size'] = 1024

    if f_previous_audio is not None:
        if timeline.can_copy_audio:
            named_params['acodec'] = 'copy'
        else:
            container = timeline.output_container
            audio_encoder, audio_bitrate = container.audio_encoding(timeline.audio_encoder)
            require_encoder(audio_encoder, container.extension)
            named_params['acodec'] = audio_encoder

            if audio_bitrate is not None:
                named_params['audio_bitrate'] = audio_bitrate

    if timeline.output_container.ffmpeg_format is not None:
        named_params['format'] = timeline.output_container.ffmpeg_format

    f_output = ffmpeg.output(*input_streams, timeline.output_file, **named_params)

    # The hwupload filter added by build_video_encode_command uploads to this device. Only VAAPI uploads.
    if uploads_video:
        f_output = f_output.global_args('-vaapi_device', timeline.video_encoder_device)

    return f_output

#-----------------------------------------------------------------------------------------------------------------------

def build_encode_command(timeline):
    build_av_filters(timeline, 'encode', skip_stabilization=False)

    dprint("Using ffmpeg-python to build the ffmpeg encode command line")

    f_previous_video = build_video_encode_command(timeline) if timeline.max_video_bitrate is not None else None
    f_previous_audio = build_audio_encode_command(timeline)

    return build_encode_command_with_parameters(timeline, f_previous_video, f_previous_audio)

#-----------------------------------------------------------------------------------------------------------------------

def add_output_metadata_options(command, output_file, metadata):
    # ffmpeg-python models output options as a dictionary, but FFmpeg needs one repeated -metadata:g option per tag.
    # Insert those narrowly scoped options after graph construction and immediately before the output filename.
    output_index = command.index(output_file)
    metadata_options = []

    for key, value in metadata.items():
        metadata_options += ['-metadata:g', f"{key}={value}"]

    return command[:output_index] + metadata_options + command[output_index:]

#-----------------------------------------------------------------------------------------------------------------------

def compile_output_command(f_output, timeline, overwrite_output=False):
    command = ffmpeg.compile(f_output, overwrite_output=overwrite_output)
    return add_output_metadata_options(command, timeline.output_file, timeline.output_metadata)

#-----------------------------------------------------------------------------------------------------------------------

def build_copy_command(timeline):
    assert(timeline.can_copy_video)

    clip = timeline[0]

    # Ignore the transpose filter. We'll handle it in metadata instead with the -display_rotation argument to the run
    # command
    # This is the reverse of what the user specified. Positive values are *counter-clockwise*
    params = {'filename': unique_input_file(clip.input_file)}

    if clip.rotate:
        params['display_rotation'] = int(-(-clip.presentation_rotation + clip.rotate))

    f_input = ffmpeg.input(**params)

    dprint(f"- Building video pipeline for clip {clip.index}")

    assert(all(video_filter.name == 'transpose' for video_filter in clip.video_filters))

    # Allow re-encoding of the audio, since it's fast
    f_previous_audio = build_audio_encode_command(timeline)

    return build_encode_command_with_parameters(timeline, f_input.video, f_previous_audio, True)

#-----------------------------------------------------------------------------------------------------------------------

# Example with audio only processing:
# size=   19309KiB time=00:13:22.90 bitrate= 197.0kbits/s speed=81.7x elapsed=0:00:09.82

def time_completion(line):
    match = re.search(r'\btime=\s*([0-9:.]+)', line)
    if match:
        return in_seconds(match.group(1))

    return None

#-----------------------------------------------------------------------------------------------------------------------

def ensure_output_directory(output_file):
    output_dir = os.path.dirname(output_file)

    if os.path.lexists(output_dir) and not os.path.isdir(output_dir):
        cprint(f'[red]Cannot use output directory "{output_dir}"[/]: it is not a directory.')
        sys.exit(1)

    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError as error:
        cprint(f'[red]Cannot create output directory "{output_dir}"[/]: {error}')
        sys.exit(1)

    if not os.path.isdir(output_dir):
        cprint(f'[red]Cannot use output directory "{output_dir}"[/]: it is not a directory.')
        sys.exit(1)

#-----------------------------------------------------------------------------------------------------------------------

def cleanup_output_file(output_file):
    if output_file is None or not os.path.lexists(output_file) or os.path.isdir(output_file):
        return

    try:
        os.remove(output_file)
    except OSError as error:
        cprint(f'[yellow1]WARNING[/]: Could not remove incomplete output file "{output_file}": {error}')

#-----------------------------------------------------------------------------------------------------------------------

class SourcePacketTally:
    """Count selected compressed media during encoding, without reopening the inputs.

    A stream-copy framecrc output per clip provides timestamped packet sizes. Separate
    pipes preserve attribution even when FFmpeg's input and muxer threads interleave.
    Checksums are ignored; packet records are consumed immediately, never kept in logs.
    """

    def __init__(self, timeline, command):
        self.timeline = timeline
        self.command = list(command)
        self.readers = {}
        self.writers = []
        self.timebases = {}
        self.sizes = [0] * len(timeline)
        self.invalid = set()
        self.expected_streams = {}
        self.seen_streams = {}
        self.intervals = [(FractionBase(str(clip.start)), FractionBase(str(clip.end))) for clip in timeline]
        # Source bytes per whole second of source time, and the latest source time seen, for live size estimates
        self.bytes_by_second = [{} for _ in timeline]
        self.latest_time = [None] * len(timeline)

        try:
            inputs = [command[i + 1] for i, arg in enumerate(command[:-1]) if arg == '-i']

            for index, clip in enumerate(timeline):
                clip.source_packet_size = None
                streams = []

                if clip.input_dims is not None and not (clip.video_filters and clip.video_filters[0].name == 'color'):
                    streams.append(('v:0', clip.encode_video_input))

                if clip.audio_stream_index is not None and \
                        not (clip.audio_filters and clip.audio_filters[0].name == 'anullsrc'):
                    streams.append((f"a:{clip.audio_stream_index}", clip.encode_audio_input))

                if not streams:
                    continue

                self.expected_streams[index] = len(streams)
                self.seen_streams[index] = set()
                reader, writer = os.pipe()
                self.readers[reader] = index
                self.writers.append(writer)

                for stream, input_path in streams:
                    # Reuse this clip's existing demuxer, rather than extending an earlier
                    # occurrence of the same file to a later clip's end time.
                    source_index = next(i for i, path in enumerate(inputs) if
                                        (path == input_path if input_path is not None else
                                         os.path.realpath(path) == os.path.realpath(clip.input_file)))
                    self.command += ['-map', f"{source_index}:{stream}"]

                self.command += ['-c', 'copy', '-t', str(clip.end), '-avoid_negative_ts', 'disabled',
                                 '-f', 'framecrc', f"pipe:{writer}"]
        except BaseException:
            self.close()
            raise

    #-------------------------------------------------------------------------------------------------------------------

    def consume(self, index, line):
        try:
            if line.startswith('#tb '):
                stream, timebase = line[4:].split(':', 1)
                self.timebases[index, int(stream)] = FractionBase(timebase.strip())
            elif line and not line.startswith('#'):
                stream, _, pts, duration, size, *_ = line.split(',')
                stream, pts, duration, size = int(stream), int(pts), int(duration), int(size)

                if pts == -(1 << 63) or size < 0:
                    raise ValueError("Missing timestamp or invalid packet size")

                timestamp = pts * self.timebases[index, stream]
                self.seen_streams[index].add(stream)
                # Prorate only boundary packets, assuming uniform bytes over their duration.
                # Keep rational byte totals until finish(), then round once per clip.
                start, end = self.intervals[index]
                packet_end = timestamp

                if duration > 0:
                    packet_duration = duration * self.timebases[index, stream]
                    packet_end = timestamp + packet_duration
                    overlap = max(0, min(end, packet_end) - max(start, timestamp))
                    counted = size * overlap / packet_duration
                elif start <= timestamp < end:
                    # Without a usable duration, retain the whole-packet PTS policy.
                    counted = size
                else:
                    counted = 0

                self.sizes[index] += counted

                if counted:
                    second = math.floor(max(start, timestamp))
                    self.bytes_by_second[index][second] = self.bytes_by_second[index].get(second, 0) + counted

                if self.latest_time[index] is None or packet_end > self.latest_time[index]:
                    self.latest_time[index] = packet_end
        except (ValueError, KeyError, ZeroDivisionError):
            self.invalid.add(index)

    #-------------------------------------------------------------------------------------------------------------------

    def bytes_before(self, index, source_time):
        """Approximate source bytes before source_time, spreading each second's bytes evenly over that second."""
        whole_second = math.floor(source_time)
        total = 0

        for second, size in self.bytes_by_second[index].items():
            if second < whole_second:
                total += size
            elif second == whole_second:
                total += size * (source_time - whole_second)

        return float(total)

    #-------------------------------------------------------------------------------------------------------------------

    def finish(self):
        for index, clip in enumerate(self.timeline):
            complete = len(self.seen_streams.get(index, ())) == self.expected_streams.get(index, 0)
            clip.source_packet_size = round(self.sizes[index]) if complete and index not in self.invalid else None

    #-------------------------------------------------------------------------------------------------------------------

    def close_writers(self):
        for fd in self.writers:
            os.close(fd)

        self.writers.clear()

    #-------------------------------------------------------------------------------------------------------------------

    def close(self):
        self.close_writers()

        for fd in self.readers:
            os.close(fd)

        self.readers.clear()

#-----------------------------------------------------------------------------------------------------------------------

def run_ffmpeg(command, output_file, progress=None, progress_callback=None, packet_tally=None):
    # Capture all output in a single buffer
    full_output_buffer = []

    process = subprocess.Popen(
        command,
        # Keep ffmpeg away from the terminal. Otherwise an accidental "q" makes ffmpeg stop early and exit successfully,
        # leaving a truncated output that looks like a complete encode.
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=tuple(packet_tally.writers) if packet_tally else (),
    )

    if packet_tally:
        packet_tally.close_writers()

    def sigint_handler(signum, frame):
        if progress:
            progress.stop()

        cprint("[red]Interrupted. Killing ffmpeg, cleaning up files, and exiting...[/]")

        process.send_signal(signal.SIGINT)

        cleanup_output_file(output_file)

        sys.exit(1)

    original_sigint_handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, sigint_handler)

    # Use a dictionary to map file descriptors to streams and a buffer to store output
    stdout_fd, stderr_fd = process.stdout.fileno(), process.stderr.fileno()
    pipes = {stdout_fd: 'stdout', stderr_fd: 'stderr', }

    if packet_tally:
        pipes.update({fd: index for fd, index in packet_tally.readers.items()})

    partial_lines = {fd: '' for fd in pipes}

    def handle_line(stream_type, line):
        if isinstance(stream_type, int):
            packet_tally.consume(stream_type, line)
            return

        full_output_buffer.append((line, stream_type))

        if progress_callback is not None:
            progress_callback(stream_type, line)

    try:
        # Keep polling until each pipe reaches EOF. Clearing the pipe list merely because ffmpeg has exited can lose
        # diagnostic output that the kernel has not reported as readable yet.
        while pipes:
            ready_to_read, _, _ = select.select(list(pipes.keys()), [], [], 0.1)

            for fd in ready_to_read:
                # ffmpeg diagnostic text is normally UTF-8, but a malformed filename or third-party codec can emit
                # arbitrary bytes. Replacement decoding ensures that reporting the original failure cannot fail too.
                chunk = os.read(fd, 4096).decode('utf-8', errors='replace')

                if not chunk:
                    # Flush the final record even when it has no trailing newline.
                    if partial_lines[fd]:
                        handle_line(pipes[fd], partial_lines[fd])
                        partial_lines[fd] = ''

                    pipes.pop(fd, None)

                    continue

                # So that I can process each line of the progress
                chunk = chunk.replace('\r', '\n')

                partial_lines[fd] += chunk

                lines = partial_lines[fd].split('\n')

                for line in lines[:-1]:
                    stream_type = pipes[fd]

                    handle_line(stream_type, line)

                partial_lines[fd] = lines[-1]

        return_code = process.wait()

        if return_code != 0:
            if progress:
                # Remove the live display before printing the failure report. Otherwise Rich renders its final progress
                # row after the report (or leaves the report on the same terminal line as the live display).
                progress.live.transient = True
                progress.live.stop()

            cleanup_output_file(output_file)
            print_ffmpeg_failure(command, full_output_buffer)
            sys.exit(return_code)

        return [f[0] for f in full_output_buffer if f[1] == 'stdout'], \
            [f[0] for f in full_output_buffer if f[1] == 'stderr']
    finally:
        signal.signal(signal.SIGINT, original_sigint_handler)
        process.stdout.close()
        process.stderr.close()

#-----------------------------------------------------------------------------------------------------------------------

# Show the failed command and its full output, given as (line, 'stdout' or 'stderr') pairs.
def print_ffmpeg_failure(command, output_buffer):
    cprint("[red]ffmpeg failed.[/] Command was:")
    print_command(None, command)

    cprint("[red]Full log:[/]")

    for line, stream_type in output_buffer:
        if line.endswith('\n'):
            line = line[:-1]

        rline = CONSOLE.render_str(line, markup=False, highlight=False)

        if stream_type == 'stdout':
            cprint(rline)
        else:
            eprint(rline, style='yellow')

#-----------------------------------------------------------------------------------------------------------------------

class TimeColumn(ProgressColumn):
    def render(self, task: 'Progress') -> Text:
        return Text(in_hms(task.completed, precision=0), style='progress.remaining')

#-----------------------------------------------------------------------------------------------------------------------

class TimeDescription(ProgressColumn):
    def render(self, task: 'Progress') -> Text:
        if task.finished:
            return Text('elapsed', style='progress.elapsed')
        else:
            return Text('remaining', style='progress.remaining')

#-----------------------------------------------------------------------------------------------------------------------

def output_size_completion(line):
    match = re.search(r'\bL?size=\s*([0-9.]+)\s*(B|kB|KiB|MB|MiB|GB|GiB)\b', line)
    if not match:
        return None

    # ffmpeg's historical "kB" also means 1024 bytes
    multipliers = {'B': 1, 'kB': 1024, 'KiB': 1024, 'MB': 1024**2, 'MiB': 1024**2, 'GB': 1024**3, 'GiB': 1024**3}
    return float(match.group(1)) * multipliers[match.group(2)]

#-----------------------------------------------------------------------------------------------------------------------

class OutputSizeEstimator:
    """Estimate the final output size while encoding.

    Compare the bytes written over a recent window with the source bytes for the same span, and assume the rest of the
    source compresses at that ratio. Content that is harder to compress is usually larger in the source too, so this
    ratio is steadier than extrapolating the output bitrate alone. Only single, forward clips are supported, since
    their output time maps directly onto source time.

    The first estimate appears after MIN_ENCODED_SECONDS. Until then, the encoder's warm-up and individual keyframes
    sway the ratio too much. The window then grows with the encode until it covers WINDOW_FRACTION of the video, and
    slides from there.
    """

    # Covers at least two of x265's default keyframe intervals (250 frames) at 30 fps.
    MIN_ENCODED_SECONDS = 20
    WINDOW_FRACTION = 0.05
    # Ignore the start, while the encoder fills its lookahead and before the muxer writes anything.
    WARMUP_SECONDS = 5
    # The packet tally trails ffmpeg's reported time by a second or so, and audio and video packets interleave. Stay
    # this far behind the latest counted packet so that every packet before the comparison point has been counted.
    TALLY_MARGIN_SECONDS = 1

    #-------------------------------------------------------------------------------------------------------------------

    def __init__(self, timeline, packet_tally):
        self.tally = packet_tally
        self.output_history = []
        self.samples = []
        self.estimate = None

        clip = timeline[0]
        self.window = max(self.MIN_ENCODED_SECONDS, self.WINDOW_FRACTION * timeline.output_duration)

        # Short videos encode quickly anyway, and the minimum would cover most of them.
        self.enabled = len(timeline) == 1 and not clip.reverse and 0 in packet_tally.expected_streams and \
            self.MIN_ENCODED_SECONDS <= timeline.output_duration / 2

        if not self.enabled:
            return

        self.start, self.speedup = clip.start, clip.speedup

        # Match the baseline that encoded_file_not_much_smaller() uses where possible.
        if (clip.start, clip.end) == (0, clip.input_duration):
            self.baseline = os.path.getsize(clip.input_file)
        else:
            self.baseline = clip.overall_bitrate * (clip.end - clip.start)

    #-------------------------------------------------------------------------------------------------------------------

    def update(self, output_time, output_bytes):
        if not self.enabled:
            return None

        self.output_history.append((output_time, output_bytes))

        latest = self.tally.latest_time[0]
        if latest is None:
            return self.estimate

        # Compare at the latest point both sides have fully reached, interpolating the output size there.
        aligned_time = min(output_time, (float(latest) - self.TALLY_MARGIN_SECONDS - self.start) / self.speedup)
        if aligned_time <= 0:
            return self.estimate

        aligned_output = self._output_bytes_at(aligned_time)
        source_bytes = self.tally.bytes_before(0, self.start + aligned_time * self.speedup)
        output_time, output_bytes = aligned_time, aligned_output

        if self.samples and output_time <= self.samples[-1][0]:
            return self.estimate

        self.samples.append((output_time, output_bytes, source_bytes))

        # Keep the newest sample at or before the start of the window as the window's starting point. Until the window
        # reaches its full size, it covers everything encoded since the warm-up.
        window_start = max(self.WARMUP_SECONDS, output_time - self.window)
        while len(self.samples) > 1 and self.samples[1][0] <= window_start:
            self.samples.pop(0)

        if output_time < self.MIN_ENCODED_SECONDS:
            return self.estimate

        first_time, first_output, first_source = self.samples[0]
        if source_bytes - first_source <= 0:
            return self.estimate

        ratio = (output_bytes - first_output) / (source_bytes - first_source)
        self.estimate = output_bytes + ratio * max(0, self.baseline - source_bytes)

        return self.estimate

    #-------------------------------------------------------------------------------------------------------------------

    def _output_bytes_at(self, output_time):
        previous_time, previous_bytes = 0, 0

        for sample_time, sample_bytes in self.output_history:
            if sample_time >= output_time:
                if sample_time == previous_time:
                    return sample_bytes

                fraction = (output_time - previous_time) / (sample_time - previous_time)
                return previous_bytes + fraction * (sample_bytes - previous_bytes)

            previous_time, previous_bytes = sample_time, sample_bytes

        return previous_bytes

    #-------------------------------------------------------------------------------------------------------------------

    def describe(self):
        if self.estimate is None:
            return Text('')

        difference = 100 * (self.estimate - self.baseline) / self.baseline
        if difference > 0:
            relation = f"{difference:.0f}% larger"
        else:
            relation = f"{-difference:.0f}% smaller"

        if -difference < CONFIG.copy_threshold:
            style = 'red'
        elif -difference < CONFIG.warning_threshold:
            style = 'yellow1'
        else:
            style = 'green'

        return Text(f"~{humanize.naturalsize(self.estimate)} ({relation})", style=style)

#-----------------------------------------------------------------------------------------------------------------------

class EstimatedSizeColumn(ProgressColumn):
    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator

    #-------------------------------------------------------------------------------------------------------------------

    def render(self, task: 'Progress') -> Text:
        description = self.estimator.describe()

        # Hide the estimate, and its separator, before there is one and once the actual size is known.
        if task.finished or not description.plain:
            return Text('')

        return Text('• ') + description

#-----------------------------------------------------------------------------------------------------------------------

def run_ffmpeg_with_progress(command, description, output_file, target_seconds, show_time, packet_tally=None,
                             size_estimator=None):
    columns = [TextColumn('[progress.description]{task.description}')] + \
        ([TimeColumn()] if show_time else []) + \
        [
            BarColumn(),
            TextColumn('[progress.percentage]{task.percentage:>3.0f}%'),
            '•',
            TimeRemainingColumn(elapsed_when_finished=True, compact=True),
            TimeDescription()
        ] + \
        ([EstimatedSizeColumn(size_estimator)] if size_estimator is not None and size_estimator.enabled else [])

    with Progress(*columns) as progress:
        task = progress.add_task(f"[violet]{description}", total=target_seconds)

        def progress_callback(stream_type, line):
            if stream_type != 'stderr':
                return

            completed = time_completion(line)

            if completed is None:
                return

            if size_estimator is not None:
                output_bytes = output_size_completion(line)
                if output_bytes is not None:
                    size_estimator.update(completed, output_bytes)

            progress.update(task, completed=completed)

        ffmpeg_stdout, ffmpeg_stderr = run_ffmpeg(command, output_file, progress, progress_callback, packet_tally)

        progress.update(task, completed=target_seconds)

        return ffmpeg_stdout, ffmpeg_stderr

#-----------------------------------------------------------------------------------------------------------------------

def prepare(timeline):
    # Audio-only inputs have no video filters to prepare and no dimensions to calculate.
    if timeline.max_video_bitrate is None:
        return

    for clip in timeline:
        if not clip.stabilize:
            continue

        # vidstabtransform's smoothing radius covers 2*smoothing+1 frames.
        # This is a quality warning, not a hard minimum imposed by libvidstab.
        # A single clip keeps its frames after speedup; multiple clips are resampled.
        analysis_fps = (clip.avg_frame_rate * clip.speedup if len(timeline) == 1 else timeline.max_avg_frame_rate)
        smoothing_frames = 1 if clip.tripod is not None else 2 * clip.smoothing + 1
        recommended_frames = max(2, smoothing_frames)
        recommended_duration = recommended_frames / analysis_fps
        if clip.output_duration < recommended_duration:
            cprint(f"[yellow1]WARNING[/]: Clip {clip.index} is too short for the full stabilization "
                   f"window: {clip.output_duration:.2f}s, approximately "
                   f"{clip.output_duration * analysis_fps:.0f} frames; "
                   f"{recommended_frames} frames ({recommended_duration:.2f}s at "
                   f"{float(analysis_fps):.2f} fps) are recommended. "
                   "Stabilization may be ineffective. Consider using a longer clip.")

    f_outputs = build_prep_command(timeline)
    command = ffmpeg.compile(f_outputs)

    dprint_command("Preparation command", command)

    longest_duration_stabilization = max([0] + [clip.output_duration for clip in timeline if clip.stabilize])

    # In debug mode, run without stabilization, since it's so slow
    if _debug and longest_duration_stabilization > 0:
        dprint("<Skipping long-running stabilization analysis for debug mode.>")
        f_outputs = build_prep_command(timeline, skip_stabilization=True)
        command = ffmpeg.compile(f_outputs)

        dprint_command("Running this preparation command", command)

    if not _debug and longest_duration_stabilization > 0:
        ffmpeg_stdout, ffmpeg_stderr = run_ffmpeg_with_progress(command, "Collecting motion information...",
                                                                None, longest_duration_stabilization, False)
    else:
        # Run quickly and quietly
        ffmpeg_stdout, ffmpeg_stderr = run_ffmpeg(command, None)

        for clip in timeline:
            if clip.stabilize:
                cprint(f"Motion detection data saved to {clip.transforms_file}")

    current_resolution = None

    for line in ffmpeg_stderr:
        # Look for resolution in the Stream line
        m = re.search(r'Stream #\d+:\d+.*?: Video: .*?, (\d+x\d+)', line)
        if m:
            width, height = m.group(1).split('x')
            current_resolution = Dimensions(int(width), int(height))

        # Look for clip metadata line, which comes later
        m = re.search(r'clip\s*:\s*(\d+)', line)
        if m:
            assert(current_resolution is not None)

            clip_index = int(m.group(1))
            timeline[clip_index].filtered_dims = current_resolution
            current_resolution = None

    dprint("Extracted dimensions from ffmpeg, after applying filters")

    for clip in timeline:
        dprint(f"- Clip {clip.index} has filtered dimensions of {clip.filtered_dims} "
               f"aspect ratio {clip.filtered_dims.aspect_ratio if clip.filtered_dims else None}")

    compute_output_dimensions(timeline)

#-----------------------------------------------------------------------------------------------------------------------

def encode_timeline(timeline):
    f_output = build_encode_command(timeline)

    dprint_command("Encode command", compile_output_command(f_output, timeline))

    if _debug:
        dprint("<Skipping ffmpeg encoding command>")
        return

    command = compile_output_command(f_output, timeline, overwrite_output=True)

    tally = SourcePacketTally(timeline, command)

    try:
        kind = 'audio' if timeline.audio_only_output else 'video'
        run_ffmpeg_with_progress(tally.command, f"Running ffmpeg to encode {kind}...",
                                 timeline.output_file, timeline.output_duration, True, packet_tally=tally,
                                 size_estimator=OutputSizeEstimator(timeline, tally))
        tally.finish()
    finally:
        tally.close()

    os.utime(timeline.output_file,
             (os.path.getatime(timeline[0].input_file), parse_to_dtu(timeline.output_creation_time).timestamp()))

#-----------------------------------------------------------------------------------------------------------------------

def copy_video(timeline):
    if _debug:
        return False

    if not timeline.can_copy_video:
        if timeline.max_video_bitrate is not None and not timeline.output_container_supports_video_codec:
            cprint(f"[violet]Keeping the encoded file, since {timeline[0].video_codec} video can't be copied into a "
                   f"{timeline.output_extension} file[/]")

        return True

    clip = timeline[0]

    # Literally copy the file if there are no changes.
    if clip.video_filters == [] and clip.audio_filters == [] and \
            os.path.splitext(clip.input_file)[1].lower() == os.path.splitext(timeline.output_file)[1].lower():
        cprint("[violet]Deleting the encoded file and copying the video (since there were no changes other than "
               "re-encoding) to avoid quality loss")

        os.remove(timeline.output_file)

        shutil.copy2(clip.input_file, timeline.output_file)
        return False

    # Write the copy beside the encoded file, and only replace the encoded file once the copy succeeds. That way a copy
    # failure still leaves the user with a usable (if larger) output.
    encoded_file = timeline.output_file
    copied_file = _temporary_files.create(encoded_file, directory=os.path.dirname(encoded_file))

    timeline._output_file = copied_file

    try:
        f_output = build_copy_command(timeline)
        command = compile_output_command(f_output, timeline, overwrite_output=True)
    finally:
        timeline._output_file = encoded_file

    dprint_command("Copy command", command)

    if _debug:
        dprint("<Skipping ffmpeg copy command>")
        return False

    cprint("[violet]Re-running ffmpeg, copying the video stream to avoid quality loss")

    try:
        run_ffmpeg(command, copied_file)
    except SystemExit:
        cprint("[yellow1]WARNING[/]: Copying the video stream failed. Keeping the encoded file.")
        return True

    os.replace(copied_file, encoded_file)

    os.utime(encoded_file,
             (os.path.getatime(timeline[0].input_file), parse_to_dtu(timeline.output_creation_time).timestamp()))

    return True

#-----------------------------------------------------------------------------------------------------------------------

# I'm declaring that no video will have unnecessary black bars. If all the videos are portrait, but the specified width
# is more than the height, flip them (and vice versa).
def adjust_video_orientation(timeline):
    # Relative dimensions describe independent scale factors; they are not an orientation hint that should be swapped to
    # match the inputs.
    if not timeline.dimensions_limit.is_orientation_hint:
        return

    clip_aspect_ratios = {'>1': 0, '<1': 0, '=1': 0}

    for clip in timeline:
        if clip.filtered_dims is None:
            continue

        if clip.filtered_dims.aspect_ratio > 1:
            clip_aspect_ratios['>1'] += 1

        if clip.filtered_dims.aspect_ratio < 1:
            clip_aspect_ratios['<1'] += 1

        if clip.filtered_dims.aspect_ratio == 1:
            clip_aspect_ratios['=1'] += 1

    if timeline.dimensions_limit.width > timeline.dimensions_limit.height and clip_aspect_ratios['>1'] == 0 and \
            clip_aspect_ratios['<1'] > 0:
        cprint(f"[yellow1]WARNING[/]: You specified a landscape width and height of {timeline.dimensions_limit}, "
               "but none of the videos are landscape. Swapping the height and width.")
        timeline.dimensions_limit = timeline.dimensions_limit.swap()

    if timeline.dimensions_limit.width < timeline.dimensions_limit.height and clip_aspect_ratios['<1'] == 0 and \
            clip_aspect_ratios['>1'] > 0:
        cprint(f"[yellow1]WARNING[/]: You specified a portrait width and height of {timeline.dimensions_limit}, "
               "but none of the videos are portrait. Swapping the height and width.")
        timeline.dimensions_limit = timeline.dimensions_limit.swap()

#-----------------------------------------------------------------------------------------------------------------------

def compute_reduced_clip_dimensions(timeline):
    clip_dims = []

    for clip in timeline:
        if clip.filtered_dims is None:
            continue

        old_dims = clip.filtered_dims
        new_dims = timeline.dimensions_limit.reduce(old_dims)
        clip_dims += [new_dims]

        if new_dims == old_dims:
            dprint(f"- Clip {clip.index}: {old_dims} (no reduction needed)")
        else:
            dprint(f"- Clip {clip.index}: {old_dims} -> {new_dims} (aspect ratio {new_dims.aspect_ratio})")

    return clip_dims

#-----------------------------------------------------------------------------------------------------------------------

def compute_output_clip_dimensions(timeline):
    for clip in timeline:
        if clip.filtered_dims is None:
            continue

        old_dims = clip.filtered_dims

        if clip.filtered_dims.aspect_ratio > timeline.output_dims.aspect_ratio:
            width = timeline.output_dims.width
            height = int(width * clip.filtered_dims.height / clip.filtered_dims.width)
        else:
            height = timeline.output_dims.height
            width = int(height * clip.filtered_dims.width / clip.filtered_dims.height)

        # Ensure the values are even for the encoder
        height -= height % 2
        width -= width % 2

        new_dims = Dimensions(width, height)

        clip.output_dims = new_dims

        if new_dims == old_dims:
            dprint(f"- Clip {clip.index}: {old_dims} (no reduction needed)")
        else:
            dprint(f"- Clip {clip.index}: {old_dims} -> {new_dims} (aspect ratio {new_dims.aspect_ratio})")

#-----------------------------------------------------------------------------------------------------------------------

def compute_final_dimensions(timeline):
    dprint("Simulating height and width restrictions")

    clip_dims = compute_reduced_clip_dimensions(timeline)

    max_width = max([d.width for d in clip_dims])
    max_height = max([d.height for d in clip_dims])

    dprint(f"Computed maximum output dimensions: {max_width}x{max_height}")

    # Make sure they're even for the encoder without exceeding the requested
    # maximum dimensions.
    max_width -= max_width % 2
    max_height -= max_height % 2

    timeline.output_dims = timeline.dimensions_limit.resolve(max_width, max_height)
    dprint(f"Maximum output dimensions: {timeline.output_dims} (based on {timeline.dimensions_limit})")

    # Now set the output dimensions
    compute_output_clip_dimensions(timeline)

#-----------------------------------------------------------------------------------------------------------------------

# Munge the final dimensions of the clips to all match, so that transitions will work. Honor the size limitations
# specified in the global arguments, while also invert height and width when it's obvious that the user meant the other
# way around.
def compute_output_dimensions(timeline):
    adjust_video_orientation(timeline)

    compute_final_dimensions(timeline)

#-----------------------------------------------------------------------------------------------------------------------

def check_external_programs():
    required_programs = (CONFIG.ffmpeg, 'ffprobe')
    missing_programs = [program for program in required_programs if shutil.which(program) is None]

    if missing_programs:
        eprint(f"[red]Error[/]: Required external program(s) not found on PATH: {', '.join(missing_programs)}. "
               "Install FFmpeg and ensure both ffmpeg and ffprobe are available on PATH.")
        sys.exit(1)

#-----------------------------------------------------------------------------------------------------------------------

def check_stabilization_support(timeline):
    if not any(clip.stabilize for clip in timeline):
        return

    try:
        result = subprocess.run([CONFIG.ffmpeg, '-hide_banner', '-filters'],
                                capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        eprint(f"[red]Error[/]: Cannot check FFmpeg stabilization support: {error}")
        sys.exit(1)

    filters = {fields[1] for line in result.stdout.splitlines() if len(fields := line.split()) >= 2}
    missing_filters = [name for name in ('vidstabdetect', 'vidstabtransform') if name not in filters]
    if missing_filters:
        eprint(f"[red]Error[/]: FFmpeg is missing stabilization filter(s): {', '.join(missing_filters)}. "
               "Stabilization (-s/--stabilize or -t/--tripod) requires FFmpeg built with libvidstab. "
               'On macOS, run "brew install ffmpeg-full" and put its bin directory first on PATH.')
        sys.exit(1)

#-----------------------------------------------------------------------------------------------------------------------

# The version FFmpeg reports, such as "9.1" or "N-128293-gb034eb5e7e" for a development build
@lru_cache
def ffmpeg_version(ffmpeg_command):
    try:
        result = subprocess.run([ffmpeg_command, '-version'], capture_output=True, text=True, check=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Cannot query the FFmpeg version: {error}")

    match = re.match(r'ffmpeg version (\S+)', result.stdout)
    return match.group(1) if match else ''

#-----------------------------------------------------------------------------------------------------------------------

# FFmpeg 9.1's native aac encoder can spin forever at 100% CPU on audio where digital silence is followed by sound
# (https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/25580). ffswak makes exactly that when it joins a clip that has no audio
# with a later clip that has audio, so stop before encoding rather than hang.
# TODO: Remove this check in December 2027, once FFmpeg releases with the fix are common. See TODO.md.
def check_aac_silence_hang(timeline):
    if timeline.max_audio_bitrate is None:
        return

    audio_encoder, _ = timeline.output_container.audio_encoding(timeline.audio_encoder)
    if audio_encoder != 'aac' or not re.match(r'n?9\.1(\D|$)', ffmpeg_version(CONFIG.ffmpeg)):
        return

    for index, clip in enumerate(timeline):
        if clip.audio_bitrate is None and any(later.audio_bitrate is not None for later in timeline[index + 1:]):
            eprint(f"[red]Error[/]: {escape(os.path.basename(clip.input_file))} has no audio, and a later clip has "
                   "audio. FFmpeg 9.1's aac encoder can hang forever on silence followed by sound "
                   "(https://code.ffmpeg.org/FFmpeg/FFmpeg/issues/25580). Use another audio encoder, such as "
                   "--audio-encoder aac_at on a Mac, or another FFmpeg version.")
            sys.exit(1)

#-----------------------------------------------------------------------------------------------------------------------

# Warn about LUTs applied to a different kind of video than they're made for, and about HDR video that won't survive
# into the output. Every video container ffswak writes can carry HDR color tags, so the container itself is never the
# problem.
def check_dynamic_range(timeline):
    visual_clips = [clip for clip in timeline if clip.video_bitrate is not None and not clip.ignore_video]

    for clip in visual_clips:
        if clip.lut is not None and clip.dynamic_range != clip.lut_input:
            warn_once(f"[yellow1]WARNING[/]: {escape(os.path.basename(clip.input_file))} is "
                      f"{LUT_INPUTS[clip.dynamic_range]} video, but the LUT {escape(os.path.basename(clip.lut))} is "
                      f"for {LUT_INPUTS[clip.lut_input]} video (--lut-input {clip.lut_input}), so its colors will "
                      "likely be wrong. If the LUT is made for this kind of video, use --lut-input "
                      f"{clip.dynamic_range}.")

    dynamic_ranges = {clip.dynamic_range for clip in visual_clips}

    if 'hlg' not in dynamic_ranges and 'pq' not in dynamic_ranges:
        return

    if len(dynamic_ranges) > 1:
        kinds = ' and '.join(sorted(LUT_INPUTS[dynamic_range] for dynamic_range in dynamic_ranges))
        warn_once(f"[yellow1]WARNING[/]: Joining {kinds} clips. The output can be tagged as only one kind, so some "
                  "clips will have the wrong brightness and colors.")

    output_format = timeline.max_pixel_format
    if parse_pixel_format(output_format)['depth'] < 10:
        warn_once(f"[yellow1]WARNING[/]: The output will be {output_format}, which has too few bits for HDR video, "
                  f"so it will show banding. Use a video_encoder that supports 10-bit video, such as libx265.")

#-----------------------------------------------------------------------------------------------------------------------

def main():
    # Load the configuration first: it supplies the defaults shown in --help and the ffmpeg command checked below.
    global CONFIG
    CONFIG = Config.init_and_load()

    # With no arguments at all, show the help rather than an error about missing inputs.
    if len(sys.argv) == 1:
        sys.argv.append('--help')

    # Let argparse render help and version without requiring FFmpeg to be installed.
    if not any(option in sys.argv for option in ('--help', '--version')):
        check_external_programs()

    timeline = parse_arguments()
    check_stabilization_support(timeline)
    check_dynamic_range(timeline)
    check_aac_silence_hang(timeline)

    prepare(timeline)

    if timeline.max_video_bitrate is None:
        cprint(f"[violet]Audio will be {in_hms(timeline.output_duration)}")
    else:
        if timeline.preview:
            cprint(f"[violet]Previewing with {timeline.video_encoder.name}")

        cprint(f"[violet]Video will be {timeline.output_dims}, {in_hms(timeline.output_duration)}")

    encode_timeline(timeline)

    kind = 'Audio' if timeline.audio_only_output else 'Video'
    cprint(f"[violet]{kind} encoded to {timeline.output_file}[/]")

    if encoded_file_not_much_smaller(timeline):
        copy_video(timeline)

#-----------------------------------------------------------------------------------------------------------------------

if __name__ == '__main__':
    main()
