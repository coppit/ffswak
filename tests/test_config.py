"""The user's configuration file: built-in defaults, overrides, validation and the first-run template."""
import importlib.util
import os
import re
import stat
import subprocess
import sys
import threading
import tomllib

import pytest
from conftest import ROOT


@pytest.fixture
def app():
    # Import safely without running the CLI; restore the exception hooks installed by Rich.
    spec = importlib.util.spec_from_file_location('ffswak_config', ROOT / 'ffswak.py')
    module = importlib.util.module_from_spec(spec)
    old_sys, old_thread = sys.excepthook, threading.excepthook
    spec.loader.exec_module(module)
    yield module
    sys.excepthook = old_sys
    threading.excepthook = old_thread


def write(path, text):
    path.write_text(text)
    return path


def test_missing_file_uses_the_built_in_defaults(app, tmp_path):
    assert app.Config.load(tmp_path / 'missing.toml') == app.Config()


def test_file_overrides_only_the_settings_it_sets(app, tmp_path):
    config = app.Config.load(write(tmp_path / 'config.toml',
        'output_dir = "~/Movies"\nvideo_quality = 24\nwarning_threshold = 12.5\npreserved_metadata_keys = ["title"]\n'))
    assert config.output_dir == '~/Movies'
    assert config.expanded_output_dir == os.path.expanduser('~/Movies')
    assert config.video_quality == 24
    assert config.warning_threshold == 12.5
    assert config.preserved_metadata_keys == ['title']
    assert config.video_encoder == app.Config().video_encoder


def test_default_output_directory_is_the_current_directory(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert app.Config().expanded_output_dir == str(tmp_path)


def test_whole_numbers_are_accepted_for_decimal_settings(app, tmp_path):
    assert app.Config.load(write(tmp_path / 'config.toml', 'vidstab_mincontrast = 1\n')).vidstab_mincontrast == 1


@pytest.mark.parametrize('text, message', [
    ('video_quality = "20"', 'video_quality .* must be a whole number'),
    ('video_quality = 20.5', 'video_quality .* must be a whole number'),
    ('video_quality = true', 'video_quality .* must be a whole number'),
    ('copy_threshold = "2"', 'copy_threshold .* must be a number'),
    ('video_encoder = 265', 'video_encoder .* must be a quoted string'),
    ('video_encoder = "libx265"\nvideo_codec = "libx265"', 'sets both video_encoder and video_codec'),
    ('preserved_metadata_keys = "title"', 'preserved_metadata_keys .* must be a list of quoted strings'),
    ('preserved_metadata_keys = ["title", 1]', 'preserved_metadata_keys .* must be a list of quoted strings'),
    ('vidstab_shakyness = 8', "Unknown setting 'vidstab_shakyness'"),
    ('video_quality = ', 'is not valid TOML'),
    ('output_extension = "avi"', "output_extension 'avi' .* is not supported"),
    ('max_dimensions = "big"', 'max_dimensions .* Invalid dimensions format'),
])
def test_invalid_settings_name_the_file_and_setting(app, tmp_path, text, message):
    path = write(tmp_path / 'config.toml', text + '\n')
    with pytest.raises(app.ConfigError, match=message) as error:
        app.Config.load(path)
    assert str(path) in str(error.value)


def test_output_extension_may_have_a_dot_and_any_case(app, tmp_path):
    config = app.Config.load(write(tmp_path / 'config.toml', 'output_extension = ".MKV"\n'))
    assert config.output_container_extension == '.mkv'


def test_template_documents_every_setting_without_setting_any(app):
    template = app.Config.template()
    assert tomllib.loads(template) == {}
    assert all(len(line) <= app.Config.TEMPLATE_WIDTH for line in template.splitlines())

    # Uncommenting every setting reproduces the built-in defaults exactly. The encoder examples are alternatives, so
    # they're left out here.
    uncommented = re.sub(r'^# (?=[a-z_]+ = |    "|\])(?!video_encoder|video_quality|audio_encoder|audio_bitrate|video_encoder_device)', '', template,
        flags=re.MULTILINE)
    assert app.Config(**tomllib.loads(uncommented)) == app.Config()


def test_template_has_a_working_example_for_each_encoder(app, tmp_path):
    template = app.Config.template()
    pairs = re.findall(r'^# (video_encoder = .*)\n# (video_quality = .*)$', template, flags=re.MULTILINE)
    assert len(pairs) == len(app.VIDEO_ENCODERS)

    for encoder_line, quality_line in pairs:
        config = app.Config.load(write(tmp_path / 'config.toml', f'{encoder_line}\n{quality_line}\n'))
        assert config.video_quality == app.VIDEO_ENCODERS[config.video_encoder].default_quality


def test_old_setting_names_still_work(app, tmp_path):
    config = app.Config.load(write(tmp_path / 'config.toml', 'video_codec = "libx265"\ncrf = 24\n'))
    assert (config.video_encoder, config.video_quality) == ('libx265', 24)


def test_video_quality_applies_only_to_the_configured_encoder(app):
    config = app.Config(video_encoder='hevc_videotoolbox', video_quality=70)
    assert config.quality_for('hevc_videotoolbox') == 70
    assert config.quality_for('libx265') == 20
    assert app.Config(video_encoder='hevc_nvenc').quality_for('hevc_nvenc') == 26
    # Other encoders use their own default quality, unless video_quality is set for them.
    assert config.quality_for('libsvtav1') is None
    assert app.Config(video_encoder='libsvtav1', video_quality=30).quality_for('libsvtav1') == 30


def test_video_encoder_device_applies_only_to_the_configured_encoder(app):
    config = app.Config(video_encoder='hevc_nvenc', video_encoder_device='1')
    assert config.device_for('hevc_nvenc') == '1'
    assert config.device_for('hevc_vaapi') == '/dev/dri/renderD128'
    assert app.Config(video_encoder='hevc_nvenc').device_for('hevc_nvenc') is None


def test_template_is_written_once_and_never_replaced(app, tmp_path):
    path = tmp_path / 'ffswak' / 'config.toml'
    app.Config.write_template(str(path))
    assert path.read_text() == app.Config.template()

    path.write_text('video_quality = 24\n')
    app.Config.write_template(str(path))
    assert path.read_text() == 'video_quality = 24\n'


def test_reference_copy_is_read_only_and_kept_current(app, tmp_path):
    path = tmp_path / 'ffswak' / 'config.default.toml'
    app.Config.write_reference(str(path))
    assert path.read_text() == app.Config.template(reference=True)
    assert tomllib.loads(path.read_text()) == {}
    assert stat.S_IMODE(path.stat().st_mode) == 0o444

    # An unchanged copy is left alone.
    inode = path.stat().st_ino
    app.Config.write_reference(str(path))
    assert path.stat().st_ino == inode

    # A stale copy is replaced, though it's read-only, and no temporary file is left behind.
    path.chmod(0o644)
    path.write_text('# video_quality = 18\n')
    path.chmod(0o444)
    app.Config.write_reference(str(path))
    assert path.read_text() == app.Config.template(reference=True)
    assert stat.S_IMODE(path.stat().st_mode) == 0o444
    assert [entry.name for entry in path.parent.iterdir()] == ['config.default.toml']


def test_config_path_follows_xdg(app, tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_CONFIG_HOME', str(tmp_path))
    assert app.Config.path() == str(tmp_path / 'ffswak' / 'config.toml')

    # The XDG specification says to ignore relative paths.
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('XDG_CONFIG_HOME', 'relative')
    assert app.Config.path() == str(tmp_path / 'home' / '.config' / 'ffswak' / 'config.toml')


def test_video_containers_use_the_chosen_audio_encoder(app, monkeypatch):
    monkeypatch.setattr(app.CONFIG, 'audio_bitrate', '160k')
    assert app.OUTPUT_CONTAINERS['.mkv'].audio_encoding('libopus') == ('libopus', '160k')
    assert app.OUTPUT_CONTAINERS['.m4a'].audio_encoding('libopus') == ('libopus', '160k')
    assert app.OUTPUT_CONTAINERS['.mp3'].audio_encoding('libopus') == ('libmp3lame', '192k')
    assert app.OUTPUT_CONTAINERS['.flac'].audio_encoding('libopus') == ('flac', None)


def run_ffswak(config_home, *args):
    return subprocess.run([sys.executable, ROOT / 'ffswak.py', *args], capture_output=True, text=True,
        env={**os.environ, 'XDG_CONFIG_HOME': str(config_home), 'NO_COLOR': '1', 'COLUMNS': '200'})


def test_first_run_creates_the_template_and_help_shows_configured_defaults(tmp_path):
    result = run_ffswak(tmp_path, '--help')
    path = tmp_path / 'ffswak' / 'config.toml'
    assert result.returncode == 0
    assert path.exists()
    assert (tmp_path / 'ffswak' / 'config.default.toml').exists()
    assert 'Created the configuration file' in result.stdout
    assert 'defaults to the current directory' in result.stdout

    path.write_text('output_dir = "/srv/videos"\n')
    result = run_ffswak(tmp_path, '--help')
    assert 'Created the configuration file' not in result.stdout
    assert 'defaults to /srv/videos' in result.stdout


def test_invalid_configuration_stops_with_an_error(tmp_path):
    (tmp_path / 'ffswak').mkdir()
    (tmp_path / 'ffswak' / 'config.toml').write_text('video_quality = "high"\n')
    result = run_ffswak(tmp_path, '--help')
    assert result.returncode == 1
    assert 'video_quality' in result.stderr and 'must be a whole number' in result.stderr
