"""Targeted historical regressions for data that is awkward to encode on demand."""
import importlib.util
import signal
import sys
import threading
from types import SimpleNamespace

import pytest
from conftest import ROOT, timeline_for


@pytest.fixture
def app():
    # Import safely without running the CLI; restore the exception hooks installed by Rich.
    spec = importlib.util.spec_from_file_location('ffswak_under_test', ROOT / 'ffswak.py')
    module = importlib.util.module_from_spec(spec)
    old_sys, old_thread = sys.excepthook, threading.excepthook
    spec.loader.exec_module(module)
    yield module
    sys.excepthook = old_sys
    threading.excepthook = old_thread


@pytest.fixture
def probe_data():
    return {'format': {'duration': '2.0', 'bit_rate': '500000'}, 'streams': [
        {'codec_type': 'video', 'width': 320, 'height': 240, 'pix_fmt': 'yuv420p',
         'avg_frame_rate': '24000/1001'}]}


def test_encoder_pixel_formats_are_cached_per_encoder(app, monkeypatch):
    calls = []

    def query(command, **kwargs):
        calls.append(command)
        formats = 'yuv420p yuv420p10le' if command[-1] == 'encoder=libx265' else 'yuv422p10le'
        return SimpleNamespace(stdout=f'    Supported pixel formats: {formats}\n', stderr='')

    monkeypatch.setattr(app.subprocess, 'run', query)
    assert app.encoder_pixel_formats('ffmpeg', 'libx265') == ('yuv420p', 'yuv420p10le')
    assert app.encoder_pixel_formats('ffmpeg', 'libx265') == ('yuv420p', 'yuv420p10le')
    assert app.encoder_pixel_formats('ffmpeg', 'prores_ks') == ('yuv422p10le',)
    assert len(calls) == 2


def test_debug_output_applies_one_style_to_paths_with_spaces(app, monkeypatch):
    messages = []
    monkeypatch.setattr(app, '_debug', True)
    monkeypatch.delattr(app.dprint, 'pending', raising=False)
    monkeypatch.setattr(app, 'cprint', lambda text, **kwargs: messages.append((text, kwargs)))

    path = '/tmp/a file with spaces 2026.mp4'
    app.dprint(f'Calling ffprobe for {path}', paths=[path])

    message, kwargs = messages[0]
    path_start = message.plain.index(path)
    path_end = path_start + len(path)
    path_spans = [span for span in message.spans if span.start < path_end and span.end > path_start]
    assert any(span.start == path_start and span.end == path_end and span.style == 'repr.path'
               for span in message.spans)
    assert len(path_spans) == 1
    assert kwargs['end'] == '\n'


def test_encoder_without_pixel_formats_reports_error(app, monkeypatch):
    monkeypatch.setattr(app.subprocess, 'run', lambda *args, **kwargs:
        SimpleNamespace(stdout="Codec 'missing' is not recognized by FFmpeg.\n", stderr=''))
    with pytest.raises(SystemExit, match="did not report supported pixel formats.*missing"):
        app.encoder_pixel_formats('ffmpeg', 'missing')


def test_pixel_format_selection_uses_configured_encoder(app, monkeypatch):
    monkeypatch.setattr(app.CONFIG, 'video_encoder', 'hevc_nvenc')
    monkeypatch.setattr(app, 'encoder_pixel_formats', lambda command, encoder:
        ('yuv422p10le', 'yuva444p10le') if encoder == 'hevc_nvenc' else ('yuv420p',))
    timeline = timeline_for(app)
    timeline.append(SimpleNamespace(video_bitrate=500000, pixel_format='yuv420p'))
    assert timeline.max_pixel_format == 'yuv422p10le'


def test_hardware_encoder_options_avoid_known_pitfalls(app):
    def options(name):
        return app.VIDEO_ENCODERS[name].encode_options('yuv420p10le', 50, 4_000_000, '1')

    # VideoToolbox ignores -q:v when -maxrate is set.
    assert 'maxrate' not in options('hevc_videotoolbox')
    # NVENC needs -b:v 0 for -cq to work, and an explicit -maxrate instead of its implicit cap.
    assert options('hevc_nvenc')['b:v'] == 0 and options('hevc_nvenc')['maxrate'] == 4_000_000
    assert options('hevc_nvenc')['gpu'] == '1'
    # VAAPI encodes uploaded frames, and on AMD its hvc1 output breaks unless hvcC is rebuilt from the bitstream.
    assert 'pix_fmt' not in options('hevc_vaapi')
    assert options('hevc_vaapi')['bsf:v'] == 'extract_extradata'
    assert options('libx265')['crf'] == 50


@pytest.mark.parametrize('available,working,encoder,limit', [
    ({'libx265', 'hevc_nvenc', 'hevc_vaapi'}, {'hevc_vaapi'}, 'hevc_vaapi', '960x540'),
    ({'libx265', 'hevc_nvenc', 'hevc_vaapi'}, set(), 'libx265', '640x360'),
])
def test_preview_uses_the_first_working_hardware_encoder(app, monkeypatch, available, working, encoder, limit):
    # FFmpeg lists hardware encoders that the computer can't use, so each is tried before it's chosen.
    monkeypatch.setattr(app, 'available_encoders', lambda command: dict.fromkeys(available, 'hevc'))
    monkeypatch.setattr(app.VideoEncoder, 'works', staticmethod(lambda command, name, device: name in working))
    timeline = timeline_for(app, dimensions_limit=None, preview=True)
    assert timeline.video_encoder.name == encoder
    assert str(timeline.dimensions_limit) == limit

    # --encoder and -D override the preview's choices, and an explicit encoder isn't tried.
    timeline = timeline_for(app, dimensions_limit=app.dimensions_type('1280x720'), encoder='hevc_qsv',
                            preview=True)
    assert timeline.video_encoder.name == 'hevc_qsv' and str(timeline.dimensions_limit) == '1280x720'
    assert str(timeline_for(app, dimensions_limit=None, encoder='libx264', preview=True).dimensions_limit) == '640x360'


def clip(app):
    return app.Clip(input_file='synthetic.mov', start=0, end=None, speedup=1,
                    volume=1, stabilize=False, tripod=None, interlace_test=False)


def test_missing_stream_bitrate_uses_container_bitrate(app, monkeypatch, probe_data):
    # f6a93ca: an actual ffprobe-shaped record with no per-stream bit_rate.
    monkeypatch.setattr(app, 'ffprobe', lambda _: probe_data)
    result = clip(app)
    assert result.video_bitrate == 500000
    assert result.avg_frame_rate == app.Fraction(24000, 1001)


@pytest.mark.parametrize('field,value,diagnostic', [
    ('avg_frame_rate', '0/0', 'frame rate'),
    ('width', None, 'video width'),
    ('pix_fmt', None, 'video pixel format'),
    ('bit_rate', 'N/A', 'video bitrate'),
])
def test_invalid_probe_metadata_reports_field_instead_of_traceback(app, monkeypatch, probe_data, field, value, diagnostic):
    # d7688f8: malformed metadata should become a useful input error.
    probe_data['streams'][0][field] = value
    monkeypatch.setattr(app, 'ffprobe', lambda _: probe_data)
    messages = []
    monkeypatch.setattr(app, 'cprint', lambda message: messages.append(message))
    with pytest.raises(SystemExit) as error:
        clip(app)
    assert error.value.code == 1
    assert diagnostic in ' '.join(messages)
    assert 'synthetic.mov' in ' '.join(messages)


def test_audio_copy_decision_uses_its_own_video(app, monkeypatch):
    # cd34ef0 used the global video rather than self. Two different videos catch that.
    own = timeline_for(app)
    own.append(SimpleNamespace(video_bitrate=None, audio_bitrate=128000, audio_codec='aac', audio_filters=[]))
    other = timeline_for(app)
    other.append(SimpleNamespace(video_bitrate=None, audio_bitrate=300000, audio_codec='aac', audio_filters=[]))
    monkeypatch.setattr(app, 'timeline', other, raising=False)
    assert own.can_copy_audio
    assert not other.can_copy_audio
    own[0].audio_filters = [('volume', [0.5], {})]
    assert not own.can_copy_audio


def test_audio_copy_requires_a_codec_supported_by_the_output_container(app):
    timeline = timeline_for(app, output_file='output.m4a')
    timeline.append(SimpleNamespace(video_bitrate=None, audio_bitrate=64000, audio_codec='vorbis', audio_filters=[]))
    assert not timeline.can_copy_audio

    timeline._requested_output_file = 'output.mkv'
    timeline[0].video_bitrate = 500000
    assert timeline.can_copy_audio


def test_output_metadata_keeps_agreed_values_and_uses_each_clip_start_for_creation_time(app, monkeypatch):
    timeline = timeline_for(app, output_file='output.mp4')
    timeline.extend([
        SimpleNamespace(input_file='first.mov', start=10, source_metadata={
            'creation_time': '2024-01-02T03:04:05.000000Z', 'title': 'Shared title',
            'location': '+40.0-074.0/', 'comment': 'First'}),
        SimpleNamespace(input_file='second.mov', start=20, source_metadata={
            'creation_time': '2023-01-02T03:04:05.000000Z', 'title': 'Shared title',
            'location': '+40.0-074.0/', 'comment': 'Second'}),
    ])
    messages = []
    monkeypatch.setattr(app, 'cprint', lambda message: messages.append(message))

    assert timeline.output_creation_time == '2023-01-02T03:04:25.000000Z'
    assert timeline.output_metadata == {
        'title': 'Shared title',
        'location': '+40.0-074.0/',
        'creation_time': '2023-01-02T03:04:25.000000Z',
    }
    assert 'comment' in ' '.join(messages)


def test_output_metadata_treats_missing_values_as_dont_care(app):
    timeline = timeline_for(app, output_file='output.mp4')
    timeline.extend([
        SimpleNamespace(input_file='first.mov', start=0, source_metadata={
            'creation_time': '2024-01-02T03:04:05.000000Z', 'artist': 'A. Artist'}),
        SimpleNamespace(input_file='second.mov', start=0,
                        source_metadata={'creation_time': '2024-01-02T03:04:05.000000Z'}),
    ])

    assert timeline.output_metadata['artist'] == 'A. Artist'


def test_compiled_output_command_repeats_each_metadata_option(app):
    timeline = SimpleNamespace(output_file='output.mp4', output_metadata={'title': 'A title', 'artist': 'An artist'})
    output = app.ffmpeg.output(app.ffmpeg.input('input.mp4').video, timeline.output_file)

    command = app.compile_output_command(output, timeline)
    output_index = command.index(timeline.output_file)
    assert command[output_index-4:output_index] == [
        '-metadata:g', 'title=A title', '-metadata:g', 'artist=An artist']


@pytest.mark.parametrize('value,limit_type,width,height', [
    ('1280x720', 'PIXELS', 1280, 720),
    ('.5', 'RELATIVE', .5, .5),
    ('.5,1', 'RELATIVE', .5, 1),
    ('16:9', 'ASPECT', 16, 9),
])
def test_dimension_limit_parser_normalizes_every_supported_syntax(app, value, limit_type, width, height):
    limit = app.dimensions_type(value)
    assert limit.type == app.DimensionLimitType[limit_type]
    assert (limit.width, limit.height) == (width, height)


@pytest.mark.parametrize('parser,value', [
    ('dimensions_type', '1280xwide'),
    ('crop_size_type', '1xwide'),
    ('crop_location_type', 'sideways'),
    ('time_range_type', 'start-end'),
    ('positive_int_type', 'zero'),
])
def test_option_parsers_report_invalid_values(app, parser, value):
    with pytest.raises(app.argparse.ArgumentTypeError):
        getattr(app, parser)(value)


@pytest.mark.parametrize('parser,values', [
    ('positive_float_type', ['0', '-1', 'nan', 'inf', '-inf']),
    ('nonnegative_float_type', ['-1', 'nan', 'inf', '-inf']),
    ('nonnegative_time_type', ['-1', '1:-1', '.nan', '.inf', '1.2e3']),
    ('rotation_type', ['nan', 'inf', '-inf']),
    ('dimensions_type', ['0x10', 'nan:1', '.nan']),
    ('crop_size_type', ['0x10', '-1x10', 'nan:1', '.nan', '1.1']),
])
def test_numeric_option_parsers_reject_non_finite_and_out_of_range_values(app, parser, values):
    for value in values:
        with pytest.raises(app.argparse.ArgumentTypeError):
            getattr(app, parser)(value)


def test_numeric_option_parsers_accept_valid_boundary_values(app):
    assert app.positive_float_type('.1') == .1
    assert app.nonnegative_float_type('0') == 0
    assert app.nonnegative_time_type('0') == 0
    assert app.rotation_type('-90') == 270


def test_all_numeric_cli_options_use_validating_parsers(app):
    global_parser = app.global_options_parser()
    global_args = global_parser.parse_args([])
    clip_parser = app.ClipArgumentParser(global_parser, global_args)

    assert global_parser._option_string_actions['-F'].type is app.positive_float_type
    assert global_parser._option_string_actions['-D'].type is app.dimensions_type
    assert clip_parser._option_string_actions['-cs'].type is app.crop_size_type
    assert clip_parser._option_string_actions['-cl'].type is app.crop_location_type
    assert clip_parser._option_string_actions['-p'].type is app.positive_float_type
    assert clip_parser._option_string_actions['-r'].type is app.rotation_type
    assert clip_parser._option_string_actions['-v'].type is app.nonnegative_float_type
    assert clip_parser._option_string_actions['-t'].type is app.nonnegative_time_type
    assert clip_parser._option_string_actions['-T'].type is app.nonnegative_time_type


def test_video_file_parser_rejects_a_directory(app, tmp_path):
    with pytest.raises(app.argparse.ArgumentTypeError):
        app.video_file_type(str(tmp_path))


def test_temporary_file_owner_removes_paths_it_created(app):
    temporary_files = app.TemporaryFiles()
    path = temporary_files.create('input.mov')
    assert not app.os.path.exists(path)
    with open(path, 'w') as file:
        file.write('temporary data')
    temporary_files.cleanup()
    assert not app.os.path.exists(path)


def test_compute_fps_uses_the_supplied_video_not_module_state(app, monkeypatch):
    clip = SimpleNamespace(avg_frame_rate=24)
    monkeypatch.setattr(app, 'timeline', [object(), object()], raising=False)
    assert app.compute_fps([clip], clip, 24) == []
    filters = app.compute_fps([clip, object()], clip, 24)
    assert filters == [('fps', [], {'fps': 24})]
    assert isinstance(filters[0], app.Filter)


def test_missing_external_programs_produces_an_actionable_error(app, monkeypatch):
    messages = []
    monkeypatch.setattr(app.shutil, 'which', lambda program: '/usr/bin/ffmpeg' if program == 'ffmpeg' else None)
    monkeypatch.setattr(app, 'eprint', lambda message: messages.append(message))
    with pytest.raises(SystemExit) as error:
        app.check_external_programs()
    assert error.value.code == 1
    assert 'ffprobe' in messages[0]
    assert 'PATH' in messages[0]


@pytest.mark.parametrize('filters,missing', [
    ('', ['vidstabdetect', 'vidstabtransform']),
    ('vidstabdetect', ['vidstabtransform']),
    ('vidstabtransform', ['vidstabdetect']),
    ('vidstabdetect vidstabtransform', []),
])
def test_stabilization_check_requires_vidstab_when_requested(app, monkeypatch, filters, missing):
    messages = []
    monkeypatch.setattr(app.subprocess, 'run', lambda *args, **kwargs: SimpleNamespace(
        stdout='\n'.join(f' ... {name} V->V Stabilize video' for name in filters.split())))
    monkeypatch.setattr(app, 'eprint', messages.append)
    if missing:
        with pytest.raises(SystemExit) as error:
            app.check_stabilization_support([SimpleNamespace(stabilize=True)])
        assert error.value.code == 1
        assert len(messages) == 1
        assert ', '.join(missing) in messages[0]
        assert 'libvidstab' in messages[0]
        assert 'ffmpeg-full' in messages[0]
    else:
        app.check_stabilization_support([SimpleNamespace(stabilize=True)])
        assert messages == []


def test_stabilization_check_is_silent_when_not_requested(app, monkeypatch):
    messages = []
    monkeypatch.setattr(app.subprocess, 'run', lambda *args, **kwargs: pytest.fail('unexpected filter query'))
    monkeypatch.setattr(app, 'eprint', messages.append)

    app.check_stabilization_support([SimpleNamespace(stabilize=False)])

    assert messages == []


def test_stabilization_check_errors_if_filter_query_fails(app, monkeypatch):
    messages = []

    def fail(*args, **kwargs):
        raise app.subprocess.TimeoutExpired(args[0], 10)

    monkeypatch.setattr(app.subprocess, 'run', fail)
    monkeypatch.setattr(app, 'eprint', messages.append)
    with pytest.raises(SystemExit) as error:
        app.check_stabilization_support([SimpleNamespace(stabilize=True)])
    assert error.value.code == 1
    assert len(messages) == 1
    assert 'Cannot check FFmpeg stabilization support' in messages[0]


def test_tripod_implies_stabilization_and_uses_each_filter_option_type(app):
    clip = SimpleNamespace(stabilize=False, tripod=1, ignore_video=False, video_bitrate=100000, mincontrast=.1,
                           shakiness=8, avg_frame_rate=app.Fraction(24, 1), transforms_file='transforms.trf', smoothing=20)
    app.Clip._set_stabilization_parameters(clip)
    assert clip.stabilize
    assert app.compute_stabilize(clip, 'prep', False) == [
        ('vidstabdetect', [], {'tripod': 24, 'mincontrast': .1, 'shakiness': 8, 'result': 'transforms.trf'})]
    assert app.compute_stabilize(clip, 'encode', False) == [
        ('vidstabtransform', [], {'input': 'transforms.trf', 'tripod': True})]


@pytest.mark.parametrize('seconds,precision,expected', [
    (3.3, 2, '0:03.3'),
    (59.999, 2, '1:00'),
    (0.5, 2, '0:00.5'),
])
def test_time_display_rounds_float_artifacts_and_carries(app, seconds, precision, expected):
    assert app.in_hms(seconds, precision) == expected


def test_rich_highlighter_does_not_split_timestamps(app):
    timestamp = app.Text('0:03.3')
    ipv6 = app.Text('2001:db8::1')
    number = app.Text('0.5')
    highlighter = app.ReprHighlighter()

    highlighter.highlight(timestamp)
    highlighter.highlight(ipv6)
    highlighter.highlight(number)

    assert timestamp.spans == []
    assert any(span.style == 'repr.ipv6' for span in ipv6.spans)
    assert any(span.style == 'repr.number' for span in number.spans)


def test_clip_snapshot_preserves_the_requested_reversed_range(app):
    clip = app.Clip.__new__(app.Clip)
    clip.__dict__.update(index=0, input_file='a.mov', start=3.3, end=10, speedup=1, reverse=True)
    snapshot = app.copy.copy(clip)
    clip.start = 2.9
    assert str(snapshot) == 'Clip 0 (a.mov 0:10-0:03.3)'


@pytest.mark.parametrize('output,expected', [
    ('Multi frame detection: TFF:   360 BFF:     0 Progressive:     0 Undetermined:     0', 'TFF'),
    ('Multi frame detection: TFF:     0 BFF:   360 Progressive:     0 Undetermined:     0', 'BFF'),
    ('Multi frame detection: TFF:     0 BFF:     0 Progressive:   360 Undetermined:     0', 'PROGRESSIVE'),
    ('Multi frame detection: TFF:     8 BFF:     8 Progressive:     0 Undetermined:   344', 'UNKNOWN'),
    ('Multi frame detection: TFF:   150 BFF:   150 Progressive:    60 Undetermined:     0', 'UNKNOWN'),
])
def test_idet_classification_uses_both_parities_and_rejects_ambiguity(app, output, expected):
    interlace_type, counts = app.classify_idet_output(output)
    assert interlace_type == app.InterlaceType[expected]
    assert sum(counts.values()) == 360


@pytest.mark.parametrize('interlace_type,expected', [
    ('TFF', [('yadif', [], {'parity': 'tff'})]),
    ('BFF', [('yadif', [], {'parity': 'bff'})]),
    ('PROGRESSIVE', []),
    ('TELECINE', []),
    ('UNKNOWN', []),
])
def test_deinterlacing_uses_detected_field_order(app, interlace_type, expected):
    clip = SimpleNamespace(interlace_type=app.InterlaceType[interlace_type])
    assert app.compute_deinterlace(clip) == expected


@pytest.mark.integration
@pytest.mark.parametrize('filename,expected', [
    ('bt601-525_480_interlaced_tff.mkv', 'TFF'),
    ('bt601-525_480_interlaced_bff.mkv', 'BFF'),
    ('bt601-525_480_progressive.mkv', 'PROGRESSIVE'),
    ('bt601-525_480_telecined_hard.mkv', 'TELECINE'),
    ('bt601-525_480_telecined_soft.mkv', 'PROGRESSIVE'),
])
def test_upstream_interlace_patterns(app, monkeypatch, filename, expected):
    fixture = ROOT / 'tests' / 'fixtures' / 'interlacing' / filename
    monkeypatch.setattr(app.time, 'sleep', lambda _: None)
    app.detect_interlacing.cache_clear()
    assert app.detect_interlacing(True, str(fixture)) == app.InterlaceType[expected]


def test_subprocess_output_drains_both_pipes_and_retains_partial_lines(app):
    # b89aac7: exceed the read buffer, emit invalid UTF-8, end without newline, and exit fast.
    code = "import os; os.write(1, b'x'*20000+b'\\ntail'); os.write(2, b'progress\\rdiagnostic\\xff')"
    original = signal.getsignal(signal.SIGINT)
    stdout, stderr = app.run_ffmpeg([sys.executable, '-c', code], None)
    assert stdout == ['x'*20000, 'tail']
    assert stderr == ['progress', 'diagnostic\ufffd']
    assert signal.getsignal(signal.SIGINT) == original


def test_failed_subprocess_reports_final_diagnostic_and_exit_code(app, monkeypatch):
    messages = []
    monkeypatch.setattr(app, 'cprint', lambda *args, **kwargs: messages.extend(map(str, args)))
    monkeypatch.setattr(app, 'eprint', lambda *args, **kwargs: messages.extend(map(str, args)))
    original = signal.getsignal(signal.SIGINT)
    code = "import os; os.write(2, b'actual encoder failure'); raise SystemExit(7)"
    with pytest.raises(SystemExit) as error:
        app.run_ffmpeg([sys.executable, '-c', code], None)
    assert error.value.code == 7
    assert 'actual encoder failure' in '\n'.join(messages)
    assert signal.getsignal(signal.SIGINT) == original


def test_failed_subprocess_removes_its_incomplete_output(app, tmp_path, monkeypatch):
    output = tmp_path / 'incomplete.mp4'
    messages = []
    monkeypatch.setattr(app, 'cprint', lambda *args, **kwargs: messages.extend(map(str, args)))
    monkeypatch.setattr(app, 'eprint', lambda *args, **kwargs: messages.extend(map(str, args)))
    code = "from pathlib import Path; Path(__import__('sys').argv[1]).write_bytes(b'partial'); raise SystemExit(7)"

    with pytest.raises(SystemExit) as error:
        app.run_ffmpeg([sys.executable, '-c', code, str(output)], str(output))

    assert error.value.code == 7
    assert not output.exists()


def test_progress_display_stops_before_failure_diagnostics(app, monkeypatch):
    # ef9ffe7: assert ordering, not terminal escape sequences or cosmetic formatting.
    events = []
    live = SimpleNamespace(transient=False, stop=lambda: events.append('stop'))
    progress = SimpleNamespace(live=live)
    monkeypatch.setattr(app, 'cprint', lambda *args, **kwargs: events.append('diagnostic'))
    monkeypatch.setattr(app, 'eprint', lambda *args, **kwargs: events.append('diagnostic'))
    with pytest.raises(SystemExit):
        app.run_ffmpeg([sys.executable, '-c', 'raise SystemExit(2)'], None, progress)
    assert live.transient
    assert events[0] == 'stop'
    assert 'diagnostic' in events[1:]


def test_version_exits_without_input_or_ffmpeg(app, monkeypatch, capsys):
    monkeypatch.setattr(app, 'package_version', lambda: '1.2.3')
    monkeypatch.setattr(app.sys, 'argv', ['ffswak', '--version'])
    monkeypatch.setattr(app.shutil, 'which', lambda program: None)
    with pytest.raises(SystemExit) as result:
        app.main()
    assert result.value.code == 0
    assert capsys.readouterr().out == 'ffswak 1.2.3\n'


def test_no_arguments_shows_help_without_ffmpeg(app, monkeypatch, capsys):
    monkeypatch.setattr(app.sys, 'argv', ['ffswak'])
    monkeypatch.setattr(app.shutil, 'which', lambda program: None)
    with pytest.raises(SystemExit) as result:
        app.main()
    assert result.value.code == 0
    out = capsys.readouterr().out
    assert out.startswith('usage:')
    assert '--help' in out


def test_ffmpeg_does_not_read_keyboard_input(app, monkeypatch):
    # An accidental "q" made ffmpeg stop early and exit 0, so a truncated encode looked complete.
    launches = []
    real_popen = app.subprocess.Popen

    def recording_popen(*args, **kwargs):
        launches.append(kwargs)
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(app.subprocess, 'Popen', recording_popen)
    stdout, _ = app.run_ffmpeg([sys.executable, '-c', 'import sys; print(repr(sys.stdin.read()))'], None)
    assert launches[0]['stdin'] == app.subprocess.DEVNULL
    assert stdout == ["''"]


def test_version_falls_back_to_source_metadata(app, monkeypatch):
    import tomllib

    def not_installed(name):
        raise app.PackageNotFoundError(name)

    monkeypatch.setattr(app, 'version', not_installed)
    with (ROOT / 'pyproject.toml').open('rb') as metadata:
        expected = tomllib.load(metadata)['project']['version']
    assert app.package_version() == expected


def test_video_copy_requires_a_codec_supported_by_the_output_container(app):
    timeline = timeline_for(app, output_file='output.mp4')
    timeline.append(SimpleNamespace(video_bitrate=500000, audio_bitrate=None, video_codec='wmv2', video_filters=[],
        audio_filters=[]))
    assert not timeline.can_copy_video

    timeline[0].video_codec = 'h264'
    assert timeline.can_copy_video

    timeline[0].video_codec = 'wmv2'
    timeline._requested_output_file = 'output.mkv'
    assert timeline.can_copy_video


def test_incompatible_video_codec_keeps_the_encoded_file(app, monkeypatch, tmp_path):
    encoded = tmp_path / 'output.mp4'
    encoded.write_bytes(b'encoded')
    timeline = timeline_for(app, output_dir=str(tmp_path), output_file='output.mp4')
    timeline.append(SimpleNamespace(video_bitrate=500000, audio_bitrate=None, video_codec='wmv2', video_filters=[],
        audio_filters=[], input_file=str(tmp_path / 'input.wmv')))
    timeline._output_file = str(encoded)
    messages = []
    monkeypatch.setattr(app, 'cprint', lambda message: messages.append(message))
    monkeypatch.setattr(app, 'run_ffmpeg', lambda *args, **kwargs: pytest.fail('ffmpeg should not run'))
    app.copy_video(timeline)
    assert encoded.read_bytes() == b'encoded'
    assert "wmv2 video can't be copied" in ' '.join(messages)


def test_failed_video_copy_keeps_the_encoded_file(app, monkeypatch, tmp_path):
    encoded = tmp_path / 'output.mp4'
    encoded.write_bytes(b'encoded')
    timeline = timeline_for(app, output_dir=str(tmp_path), output_file='output.mp4')
    timeline.append(SimpleNamespace(video_bitrate=500000, audio_bitrate=None, video_codec='h264', video_filters=[],
        audio_filters=[], input_file=str(tmp_path / 'input.mov')))
    timeline._output_file = str(encoded)
    copy_targets = []

    def failing_ffmpeg(command, output_file, *args, **kwargs):
        copy_targets.append(output_file)
        with open(output_file, 'wb') as partial:
            partial.write(b'partial')
        app.cleanup_output_file(output_file)
        raise SystemExit(1)

    monkeypatch.setattr(app, 'cprint', lambda message: None)
    monkeypatch.setattr(app, 'build_copy_command', lambda timeline: timeline.output_file)
    monkeypatch.setattr(app, 'compile_output_command', lambda f_output, timeline, **kwargs: ['ffmpeg', f_output])
    monkeypatch.setattr(app, 'run_ffmpeg', failing_ffmpeg)
    app.copy_video(timeline)
    assert encoded.read_bytes() == b'encoded'
    assert copy_targets and copy_targets[0] != str(encoded)
    assert sorted(path.name for path in tmp_path.iterdir()) == ['output.mp4']


@pytest.mark.parametrize('line, expected', [
    ('frame=  10 fps=0.0 q=28.0 size=     256KiB time=00:00:01.00 bitrate=...', 256 * 1024),
    ('size=    1024kB time=00:00:02.00', 1024 * 1024),
    ('frame= 900 Lsize=    4259KiB time=00:00:30.00', 4259 * 1024),
    ('size=N/A time=00:00:01.00', None),
    ('Press [q] to stop', None),
])
def test_output_size_is_read_from_ffmpeg_progress(app, line, expected):
    assert app.output_size_completion(line) == expected


def test_packet_tally_reports_source_bytes_before_a_time(app):
    tally = SimpleNamespace(bytes_by_second=[{0: 100, 1: 200, 3: 400}])
    assert app.SourcePacketTally.bytes_before(tally, 0, 1.5) == 200
    assert app.SourcePacketTally.bytes_before(tally, 0, 10) == 700


def _estimator_video(app, tmp_path, duration=100):
    source = tmp_path / 'input.mp4'
    source.write_bytes(b'x' * 1000)
    timeline = timeline_for(app, output_dir=str(tmp_path), output_file='output.mp4')
    timeline.append(SimpleNamespace(input_file=str(source), start=0, end=duration, input_duration=duration, speedup=1,
        reverse=False, output_duration=duration, transition_duration=0, index=0))
    timeline.clips_adjusted = True
    return timeline


class _FakeTally:
    """Source bytes arrive at a steady 10 bytes per second."""

    def __init__(self):
        self.expected_streams = {0: 2}
        self.latest_time = [None]

    def bytes_before(self, index, source_time):
        return 10.0 * source_time


def test_size_estimate_extrapolates_the_recent_compression_ratio(app, tmp_path):
    timeline = _estimator_video(app, tmp_path)
    tally = _FakeTally()
    estimator = app.OutputSizeEstimator(timeline, tally)
    assert estimator.enabled and estimator.window == 20

    # The output uses 15 bytes per second of video, so the 1000-byte source should become about 1500 bytes.
    for second in range(1, 26):
        tally.latest_time[0] = second + estimator.TALLY_MARGIN_SECONDS
        estimator.update(second, 15.0 * second)

    assert estimator.estimate == pytest.approx(1500)
    assert '50% larger' in estimator.describe().plain


def test_size_estimate_waits_for_the_window_and_the_packet_tally(app, tmp_path):
    timeline = _estimator_video(app, tmp_path)
    tally = _FakeTally()
    estimator = app.OutputSizeEstimator(timeline, tally)

    # Before the tally has counted anything, nothing can be compared.
    assert estimator.update(5, 50) is None

    for second in range(1, estimator.MIN_ENCODED_SECONDS):
        tally.latest_time[0] = second + estimator.TALLY_MARGIN_SECONDS
        assert estimator.update(second, 5.0 * second) is None
    assert estimator.describe().plain == ''


def test_size_estimate_starts_before_long_videos_reach_the_full_window(app, tmp_path):
    # A two-hour video has a six-minute window, but an estimate should appear after the minimum.
    timeline = _estimator_video(app, tmp_path, duration=7200)
    timeline[0].input_file = str(tmp_path / 'long.mp4')
    (tmp_path / 'long.mp4').write_bytes(b'x' * 72000)
    tally = _FakeTally()
    estimator = app.OutputSizeEstimator(timeline, tally)
    assert estimator.window == 360

    for second in range(1, estimator.MIN_ENCODED_SECONDS + 1):
        tally.latest_time[0] = second + estimator.TALLY_MARGIN_SECONDS
        estimator.update(second, 5.0 * second)

    # Half the source's 10 bytes per second, so about half of the 72000-byte source.
    assert estimator.estimate == pytest.approx(36000)


def test_size_estimate_is_disabled_for_short_or_multi_clip_videos(app, tmp_path):
    assert not app.OutputSizeEstimator(_estimator_video(app, tmp_path, duration=15), _FakeTally()).enabled

    timeline = _estimator_video(app, tmp_path)
    timeline.append(SimpleNamespace(**{**vars(timeline[0]), 'index': 1}))
    assert not app.OutputSizeEstimator(timeline, _FakeTally()).enabled


# TODO: Remove in December 2027, with check_aac_silence_hang. See TODO.md.
@pytest.mark.parametrize('version, audio_encoder, audio_bitrates, hangs', [
    ('9.1', 'aac', [None, 128000], True),
    ('9.1-3ubuntu1', 'aac', [128000, None, 128000], True),
    ('9.1', 'aac', [128000, None], False),
    ('9.1', 'aac_at', [None, 128000], False),
    ('9.0.2', 'aac', [None, 128000], False),
    ('9.10', 'aac', [None, 128000], False),
])
def test_aac_silence_hang_check_stops_only_affected_joins(app, monkeypatch, version, audio_encoder, audio_bitrates,
                                                          hangs):
    messages = []
    monkeypatch.setattr(app, 'ffmpeg_version', lambda ffmpeg_command: version)
    monkeypatch.setattr(app, 'eprint', messages.append)
    monkeypatch.setattr(app, 'CONFIG', app.Config())
    timeline = timeline_for(app, output_file='out.mp4', audio_encoder=audio_encoder)
    timeline.extend(SimpleNamespace(input_file=f'clip{index}.mov', audio_bitrate=audio_bitrate, video_bitrate=500000)
                    for index, audio_bitrate in enumerate(audio_bitrates))
    if hangs:
        with pytest.raises(SystemExit):
            app.check_aac_silence_hang(timeline)
        assert 'has no audio' in messages[0] and '25580' in messages[0]
    else:
        app.check_aac_silence_hang(timeline)
        assert messages == []
