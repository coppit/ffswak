#!/usr/bin/env python3
"""Calibrate hardware HEVC encoders against ffswak's software default (libx265 crf 20, preset medium).

For every clip, encode the libx265 baseline, then sweep one hardware encoder's quality setting. Each output is scored
against the source with VMAF, VMAF NEG, PSNR and SSIM (libvmaf). The recommended setting is the smallest file whose
scores stay within a tolerance of the baseline's on every clip.

Only the standard library is used, so the script runs wherever Python 3.11+ and an FFmpeg with libvmaf exist. FFmpeg
can run in a container: --ffmpeg and --ffprobe take a whole command prefix, as long as the clip and work paths are the
same inside and outside it.

  # Fetch 8-bit SDR test clips from the Xiph collection, as lossless FFV1
  calibrate.py fetch-xiph --dest clips

  # Sweep VideoToolbox
  calibrate.py sweep --clips clips --work work --encoder videotoolbox

  # Sweep AMD via VAAPI, with FFmpeg in a container
  calibrate.py sweep --clips /tmp/hwenc/clips --work /tmp/hwenc/work --encoder vaapi \\
      --ffmpeg 'docker run --rm -v /tmp/hwenc:/tmp/hwenc --device /dev/dri lscr.io/linuxserver/ffmpeg' \\
      --ffprobe 'docker run --rm -v /tmp/hwenc:/tmp/hwenc --entrypoint ffprobe lscr.io/linuxserver/ffmpeg'
"""
import argparse
import csv
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import time
import urllib.request

XIPH_URL = 'https://media.xiph.org/video/derf/y4m/{}.y4m'
# 1080p50 8-bit 4:2:0 SDR clips: crowds and water (motion and detail), foliage, and slow pans over fine texture.
XIPH_CLIPS = ['crowd_run_1080p50', 'park_joy_1080p50', 'ducks_take_off_1080p50', 'old_town_cross_1080p50']

# Sources above this bitrate are treated as lossless/raw, so no maxrate cap is applied, unlike ffswak's real-world
# inputs (camera files), where ffswak caps the output bitrate at the source's.
LOSSLESS_BITRATE = 200_000_000

TOLERANCE = 0.5


@dataclass
class Clip:
    path: Path
    ten_bit: bool
    bitrate: int | None
    color: dict = field(default_factory=dict)

    @property
    def maxrate(self):
        if self.bitrate is None or self.bitrate > LOSSLESS_BITRATE:
            return None
        return self.bitrate


@dataclass
class Encoder:
    name: str
    codec: str
    quality_option: str
    sweep: list[int]
    higher_is_better: bool = False
    upload: bool = False

    def options(self, clip, value, args, bitrate=None):
        profile = 'main10' if clip.ten_bit else 'main'
        hw_format = 'p010le' if clip.ten_bit else 'nv12'

        if self.name == 'libx265':
            options = ['-pix_fmt', 'yuv420p10le' if clip.ten_bit else 'yuv420p', '-preset', 'medium']
        elif self.name == 'videotoolbox':
            options = ['-profile:v', profile, '-pix_fmt', hw_format, '-prio_speed', '1']
        elif self.name == 'nvenc':
            options = ['-profile:v', profile, '-pix_fmt', hw_format, '-preset', 'p6', '-tune', 'hq', '-rc', 'vbr',
                       '-spatial-aq', '1', '-temporal-aq', '1', '-rc-lookahead', '32', '-bf', '3']
        elif self.name == 'qsv':
            options = ['-profile:v', profile, '-pix_fmt', hw_format, '-preset', 'slower', '-look_ahead_depth', '40',
                       '-extbrc', '1']
        elif self.name == 'vaapi':
            options = ['-profile:v', profile, '-rc_mode', 'CQP']
        elif self.name == 'amf':
            options = ['-profile:v', profile, '-pix_fmt', hw_format, '-usage', 'transcoding', '-quality', 'quality',
                       '-rc', 'qvbr', '-preanalysis', 'true', '-vbaq', 'true']
        else:
            raise AssertionError(self.name)

        if bitrate is not None:
            options = ['-c:v', self.codec, *options, '-b:v', str(bitrate)]
        else:
            options = ['-c:v', self.codec, *options, self.quality_option, str(value)]
            if self.name == 'nvenc':
                options += ['-b:v', '0']  # Otherwise NVENC's default bitrate target limits -cq

        # VideoToolbox switches to bitrate control when -maxrate is set, ignoring -q:v, so it gets no cap.
        if clip.maxrate is not None and self.name != 'videotoolbox' and bitrate is None:
            options += ['-maxrate', str(clip.maxrate), '-bufsize', str(2 * clip.maxrate)]

        return options + shlex.split(args.extra)


ENCODERS = {encoder.name: encoder for encoder in [
    Encoder('libx265', 'libx265', '-crf', [20]),
    Encoder('videotoolbox', 'hevc_videotoolbox', '-q:v', list(range(50, 81, 5)), higher_is_better=True),
    Encoder('nvenc', 'hevc_nvenc', '-cq', list(range(18, 33, 2))),
    Encoder('qsv', 'hevc_qsv', '-global_quality', list(range(16, 31, 2))),
    Encoder('vaapi', 'hevc_vaapi', '-qp', list(range(14, 29, 2)), upload=True),
    Encoder('amf', 'hevc_amf', '-qvbr_quality_level', list(range(20, 45, 3)), higher_is_better=True),
]}

BASELINE = ENCODERS['libx265']

#-----------------------------------------------------------------------------------------------------------------------

def run(command, **kwargs):
    print('  $ ' + shlex.join(command), file=sys.stderr)
    return subprocess.run(command, check=True, text=True, **kwargs)


def probe_clip(args, path):
    command = shlex.split(args.ffprobe) + ['-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=pix_fmt,bit_rate,color_primaries,color_transfer,color_space:format=bit_rate', '-of', 'json', str(path)]
    info = json.loads(run(command, capture_output=True).stdout)
    stream = info['streams'][0]
    bitrate = stream.get('bit_rate') or info.get('format', {}).get('bit_rate')
    color = {key: stream.get(key, 'unknown') for key in ('color_primaries', 'color_transfer', 'color_space')}
    return Clip(path, '10' in stream['pix_fmt'], int(bitrate) if bitrate else None, color)


def encode(args, encoder, clip, value, output, bitrate=None):
    command = shlex.split(args.ffmpeg) + ['-hide_banner', '-v', 'error', '-y']
    if encoder.upload:
        command += ['-vaapi_device', args.vaapi_device]
    command += ['-i', str(clip.path), '-an', '-sn', '-dn']
    if args.seconds:
        command += ['-t', str(args.seconds)]
    if encoder.upload:
        command += ['-vf', f'format={"p010" if clip.ten_bit else "nv12"},hwupload']
    # hevc_vaapi output tagged hvc1 in the same step decodes as garbage, so VAAPI keeps the default hev1 tag.
    tag = [] if encoder.upload else ['-tag:v', 'hvc1']
    command += encoder.options(clip, value, args, bitrate) + tag + [str(output)]

    start = time.monotonic()
    run(command)
    return time.monotonic() - start


def score(args, clip, output):
    log = output.with_suffix('.vmaf.json')
    # Filtergraph syntax treats backslashes and colons specially, which Windows paths contain.
    log_path = log.as_posix().replace(':', '\\:')
    pixel_format = 'yuv420p10le' if clip.ten_bit else 'yuv420p'
    # The quotes keep the filtergraph parser from consuming the \\: escapes meant for libvmaf's own option parser.
    vmaf = (f"libvmaf=model='version=vmaf_v0.6.1\\:name=vmaf|version=vmaf_v0.6.1neg\\:name=vmaf_neg'"
            f":feature='name=psnr|name=float_ssim':log_fmt=json:log_path={log_path}:n_threads={args.threads}")
    graph = (f'[0:v]format={pixel_format},setpts=PTS-STARTPTS[distorted];'
             f'[1:v]format={pixel_format},setpts=PTS-STARTPTS[reference];[distorted][reference]{vmaf}')
    command = shlex.split(args.ffmpeg) + ['-hide_banner', '-v', 'error', '-i', str(output)]
    if args.seconds:
        command += ['-t', str(args.seconds)]
    command += ['-i', str(clip.path), '-lavfi', graph, '-f', 'null', '-']
    run(command)

    pooled = json.loads(log.read_text())['pooled_metrics']
    log.unlink()
    return {'vmaf': pooled['vmaf']['mean'], 'vmaf_neg': pooled['vmaf_neg']['mean'], 'psnr_y': pooled['psnr_y']['mean'],
            'ssim': pooled['float_ssim']['mean']}


def video_bitrate(args, output):
    command = shlex.split(args.ffprobe) + ['-v', 'error', '-show_entries', 'format=bit_rate', '-of', 'json', str(output)]
    return int(json.loads(run(command, capture_output=True).stdout)['format']['bit_rate'])


def output_color(args, output):
    command = shlex.split(args.ffprobe) + ['-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=color_primaries,color_transfer,color_space', '-of', 'json', str(output)]
    stream = json.loads(run(command, capture_output=True).stdout)['streams'][0]
    return {key: stream.get(key, 'unknown') for key in ('color_primaries', 'color_transfer', 'color_space')}


def measure(args, encoder, clip, value, writer, bitrate=None):
    mode = 'pct' if bitrate is not None else 'q'
    output = args.work / f'{clip.path.stem}.{encoder.name}.{mode}{value}.mp4'
    seconds = encode(args, encoder, clip, value, output, bitrate)
    output_bitrate = video_bitrate(args, output)
    size = output.stat().st_size
    metrics = score(args, clip, output)
    color = output_color(args, output)
    if not args.keep:
        output.unlink()

    row = {'clip': clip.path.name, 'encoder': encoder.name, 'mode': mode, 'value': value, 'bytes': size,
           'kbps': round(output_bitrate / 1000), 'seconds': round(seconds, 2),
           **{key: round(metric, 4) for key, metric in metrics.items()},
           'color_ok': color == clip.color, 'color': '/'.join(color.values())}
    writer.writerow(row)
    print(f'{clip.path.name} {encoder.name} {value}: {size / 1e6:.1f} MB, {seconds:.1f} s, VMAF {metrics["vmaf"]:.2f}, '
          f'NEG {metrics["vmaf_neg"]:.2f}, colors {"ok" if row["color_ok"] else row["color"]}', file=sys.stderr)
    return row

#-----------------------------------------------------------------------------------------------------------------------

def recommend(rows, encoder):
    """The setting with the smallest total size whose VMAF and VMAF NEG are within TOLERANCE of the baseline on every
    clip."""
    baseline = {row['clip']: row for row in rows if row['encoder'] == BASELINE.name}
    candidates = {}
    for row in rows:
        if row['encoder'] != encoder.name:
            continue
        base = baseline[row['clip']]
        passes = row['vmaf'] >= base['vmaf'] - TOLERANCE and row['vmaf_neg'] >= base['vmaf_neg'] - TOLERANCE
        total, ok = candidates.get(row['value'], (0, True))
        candidates[row['value']] = (total + row['bytes'], ok and passes)

    passing = [(total, value) for value, (total, ok) in candidates.items() if ok]
    return min(passing)[1] if passing else None


def setting_label(encoder, row):
    return f'-b:v {row["value"]}% of x265' if row['mode'] == 'pct' else f'{encoder.quality_option} {row["value"]}'


def summary(rows, encoder):
    baseline = {row['clip']: row for row in rows if row['encoder'] == BASELINE.name}
    lines = ['| Clip | Setting | Size vs x265 | Speed vs x265 | VMAF (x265) | VMAF NEG (x265) | PSNR-Y (x265) | SSIM (x265) '
             '| Colors |', '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for row in rows:
        if row['encoder'] != encoder.name:
            continue
        base = baseline[row['clip']]
        lines.append(
            f'| {row["clip"]} | {setting_label(encoder, row)} | {row["bytes"] / base["bytes"]:.0%} '
            f'| {base["seconds"] / row["seconds"]:.1f}x | {row["vmaf"]:.2f} ({base["vmaf"]:.2f}) '
            f'| {row["vmaf_neg"]:.2f} ({base["vmaf_neg"]:.2f}) | {row["psnr_y"]:.2f} ({base["psnr_y"]:.2f}) '
            f'| {row["ssim"]:.4f} ({base["ssim"]:.4f}) | {"same as source" if row["color_ok"] else row["color"]} |')

    choice = recommend(rows, encoder)
    label = (f'{choice}% of the x265 bitrate' if rows[-1]['mode'] == 'pct' else f'{encoder.quality_option} {choice}')
    lines.append('')
    lines.append(f'Recommended: {label}' if choice is not None else
                 f'No setting stayed within {TOLERANCE} VMAF and VMAF NEG of x265 on every clip.')
    return '\n'.join(lines)


def sweep(args):
    encoder = ENCODERS[args.encoder]
    values = args.values or encoder.sweep
    clips = [probe_clip(args, path) for path in sorted(args.clips.iterdir())
             if path.suffix.lower() in ('.mov', '.mp4', '.mkv', '.y4m')]
    if not clips:
        sys.exit(f'No clips in {args.clips}')

    args.work.mkdir(parents=True, exist_ok=True)
    csv_path = args.work / f'results-{encoder.name}.csv'
    fields = ['clip', 'encoder', 'mode', 'value', 'bytes', 'kbps', 'seconds', 'vmaf', 'vmaf_neg', 'psnr_y', 'ssim', 'color_ok', 'color']
    rows = []
    with csv_path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for clip in clips:
            base = measure(args, BASELINE, clip, BASELINE.sweep[0], writer)
            rows.append(base)
            if args.bitrate_percent:
                for percent in args.bitrate_percent:
                    bitrate = base['kbps'] * 1000 * percent // 100
                    rows.append(measure(args, encoder, clip, percent, writer, bitrate))
            else:
                for value in values:
                    rows.append(measure(args, encoder, clip, value, writer))
            file.flush()

    report = args.work / f'summary-{encoder.name}.md'
    report.write_text(f'# {encoder.codec} vs libx265 crf 20 medium\n\nHost: {platform.node()} ({platform.platform()})\n\n'
                      f'{summary(rows, encoder)}\n')
    print(report.read_text())
    print(f'Raw results: {csv_path}', file=sys.stderr)


def fetch_xiph(args):
    args.dest.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        output = args.dest / f'{name}.mkv'
        if output.exists():
            continue
        print(f'Fetching {name} ({args.frames} frames)', file=sys.stderr)
        command = shlex.split(args.ffmpeg) + ['-hide_banner', '-v', 'error', '-y', '-f', 'yuv4mpegpipe', '-i', '-',
                                              '-frames:v', str(args.frames), '-c:v', 'ffv1', '-level', '3', str(output)]
        with urllib.request.urlopen(XIPH_URL.format(name)) as response, \
                subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                while chunk := response.read(1 << 20):
                    process.stdin.write(chunk)
            except BrokenPipeError:
                pass  # ffmpeg stops reading once it has enough frames
            finally:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass
        if process.returncode != 0:
            sys.exit(f'ffmpeg failed for {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ffmpeg', default='ffmpeg', help='FFmpeg command prefix (may include docker run ...)')
    parser.add_argument('--ffprobe', default='ffprobe', help='ffprobe command prefix')
    commands = parser.add_subparsers(dest='command', required=True)

    fetch = commands.add_parser('fetch-xiph', help='Download 8-bit SDR test clips as lossless FFV1')
    fetch.add_argument('--dest', type=Path, required=True)
    fetch.add_argument('--frames', type=int, default=250)
    fetch.add_argument('names', nargs='*', default=XIPH_CLIPS)

    run_sweep = commands.add_parser('sweep', help='Sweep one encoder against the libx265 baseline')
    run_sweep.add_argument('--clips', type=Path, required=True)
    run_sweep.add_argument('--work', type=Path, required=True)
    run_sweep.add_argument('--encoder', choices=[name for name in ENCODERS if name != BASELINE.name], required=True)
    run_sweep.add_argument('--values', type=int, nargs='+', help='Quality values to try instead of the default sweep')
    run_sweep.add_argument('--bitrate-percent', type=int, nargs='+',
                           help='Instead of sweeping quality, encode at these percentages of the x265 bitrate')
    run_sweep.add_argument('--seconds', type=float, help='Only use the first N seconds of each clip')
    run_sweep.add_argument('--extra', default='', help='Extra encoder options, e.g. "-rc_mode QVBR"')
    run_sweep.add_argument('--vaapi-device', default='/dev/dri/renderD128')
    run_sweep.add_argument('--threads', type=int, default=os.cpu_count())
    run_sweep.add_argument('--keep', action='store_true', help='Keep the encoded files')

    args = parser.parse_args()
    fetch_xiph(args) if args.command == 'fetch-xiph' else sweep(args)


if __name__ == '__main__':
    main()
