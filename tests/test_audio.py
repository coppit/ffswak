"""Regressions for stream selection, copy eligibility and missing-audio timelines."""
import subprocess
import sys

import numpy as np
import pytest
from conftest import FPS, ROOT, run, silence_join_options
from test_video import quadrants, assert_timeline, assert_color, COLORS

pytestmark = pytest.mark.integration


def segment(audio, start, end):
  return audio[round(start * 48000):round(end * 48000)]


def rms(audio):
  assert len(audio)
  return np.sqrt(np.mean(audio ** 2))


def assert_tone(audio, start, end, frequency):
  samples = segment(audio, start, end)
  assert rms(samples) > .03
  spectrum = abs(np.fft.rfft(samples * np.hanning(len(samples))))
  peak = np.argmax(spectrum) * 48000 / len(samples)
  assert peak == pytest.approx(frequency, abs=4)


@pytest.mark.parametrize('unsupported_first', [False, True], ids=['aac-before-unknown', 'unknown-before-aac'])
def test_selects_aac_while_ignoring_unsupported_track(media, unsupported_first):
  # b5b19db: model the observed iPhone stream layout using only synthetic data.
  source = media.mux_audio(media.encode('scene.mov', quadrants()),
                           unsupported_first=unsupported_first)
  tracks = [s for s in media.streams(source) if s['codec_type'] == 'audio']
  assert len(tracks) == 2
  unknown = tracks[0 if unsupported_first else 1]
  assert unknown['codec_tag_string'] == 'zzzz'
  assert not unknown.get('codec_name')
  # Negative control: this fixture really rejects decoding all audio streams.
  all_audio = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(source),
                              '-map', '0:a', '-f', 'null', '-'],
                             capture_output=True, timeout=30)
  assert all_audio.returncode != 0
  assert b'decoder' in all_audio.stderr.lower()
  output = media.process('-cs', '.5', '-cl', '0,0', '-v', '.5', source)
  assert_timeline(media, output, 2, (160, 120))
  assert_color(media.decode(output)[:, 8:-8, 8:-8], COLORS[0])
  assert len([s for s in media.streams(output) if s['codec_type'] == 'audio']) == 1
  # Half volume is deliberately applied to force decoding rather than stream copy.
  samples = media.audio(output)
  assert_tone(samples, .2, 1.8, 440)
  assert rms(segment(samples, .2, 1.8)) == pytest.approx(.044, abs=.007)


def test_multiple_recognized_audio_tracks_selects_first_tone(media):
  source = media.mux_audio(media.encode('scene.mov', quadrants()), (440, 880))
  output = media.process('-cs', '.5', source)
  assert len([s for s in media.streams(output) if s['codec_type'] == 'audio']) == 1
  assert_tone(media.audio(output), .2, 1.8, 440)


@pytest.mark.parametrize('audible_first', [True, False])
def test_join_with_missing_audio_preserves_silence_and_sync(media, audible_first):
  silent = media.encode('silent.mov', quadrants())
  audible = media.mux_audio(media.encode('audible.mov', quadrants()), (660,))
  clips = [audible, silent] if audible_first else [silent, audible]
  output = media.process('-T', '0', *silence_join_options(), *clips)
  assert_timeline(media, output, 4, (320, 240))
  samples = media.audio(output)
  assert len(samples) / 48000 == pytest.approx(4, abs=.05)
  tone_start, silence_start = (0, 2) if audible_first else (2, 0)
  assert_tone(samples, tone_start + .2, tone_start + 1.8, 660)
  assert rms(segment(samples, silence_start + .2, silence_start + 1.8)) < .002


def test_join_with_audio_only_input_creates_a_black_video_segment(media):
  visual = media.encode('visual.mov', quadrants())
  audio_only = media.directory / 'audio-only.m4a'
  run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=660:sample_rate=48000:duration=2',
       '-c:a', 'aac', audio_only], cwd=media.directory)
  output = media.process('-T', '0', *silence_join_options(), visual, audio_only)
  assert_timeline(media, output, 4, (320, 240))
  frames = media.decode(output)
  for y, x, color in [(60, 80, 0), (60, 240, 1), (180, 80, 2), (180, 240, 3)]:
    assert_color(frames[:2*FPS, y-16:y+16, x-16:x+16], COLORS[color])
  assert_color(frames[2*FPS:, :, :], np.zeros(3))
  audio = media.audio(output)
  assert rms(segment(audio, .2, 1.8)) < .002
  assert_tone(audio, 2.2, 3.8, 660)


def test_audio_only_input_keeps_audio_and_uses_an_audio_container(media):
  source = media.directory / 'audio-only.m4a'
  run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=660:sample_rate=48000:duration=2',
       '-c:a', 'aac', source], cwd=media.directory)
  requested_output = media.directory / 'output.mp4'
  output = requested_output.with_suffix('.m4a')
  stdout = run([sys.executable, ROOT / 'ffswak.py', '-o', requested_output, '-v', '.5', source], cwd=media.directory)
  assert b'Changing filename extension from .mp4 to .m4a' in stdout
  assert output.is_file()
  streams = media.streams(output)
  assert [stream['codec_type'] for stream in streams] == ['audio']
  assert_tone(media.audio(output), .2, 1.8, 660)
  assert rms(segment(media.audio(output), .2, 1.8)) == pytest.approx(.044, abs=.007)


def test_incompatible_audio_is_reencoded_for_m4a_output(media):
  # Built-in PCM needs no optional encoder library and cannot be copied to M4A.
  source = media.directory / 'audio-only.mka'
  output = media.directory / 'output.m4a'
  run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i',
       'sine=frequency=660:sample_rate=48000:duration=2', '-c:a', 'pcm_s16le', source], cwd=media.directory)
  assert [stream['codec_name'] for stream in media.streams(source)] == ['pcm_s16le']

  run([sys.executable, ROOT / 'ffswak.py', '-o', output, source], cwd=media.directory)

  streams = media.streams(output)
  assert [stream['codec_name'] for stream in streams] == ['aac']
  assert_tone(media.audio(output), .2, 1.8, 660)


@pytest.mark.parametrize('volume', [1, .5])
def test_audio_copy_and_volume_filter_preserve_tone(media, volume):
  # cd34ef0: no audio filter permits copy; volume changes must actually be applied.
  source = media.mux_audio(media.encode('scene.mov', quadrants()))
  output = media.process('-cs', '.5', '-v', str(volume), source)
  original, actual = media.audio(source), media.audio(output)
  assert_tone(actual, .2, 1.8, 440)
  ratio = rms(segment(actual, .2, 1.8)) / rms(segment(original, .2, 1.8))
  assert ratio == pytest.approx(volume, abs=.025)
  if volume == 1:
    np.testing.assert_array_equal(actual, original)


def test_trim_audio_matches_selected_video_seconds(media):
  # Cut a two-tone sequence and check the audio change occurs with the color change.
  from conftest import run
  first = media.mux_audio(media.encode('red.mov', np.broadcast_to(COLORS[0], (2*FPS,240,320,3))), (440,))
  second = media.mux_audio(media.encode('blue.mov', np.broadcast_to(COLORS[2], (2*FPS,240,320,3))), (880,))
  source = media.directory / 'sequence.mov'
  run(['ffmpeg', '-v', 'error', '-i', first, '-i', second, '-filter_complex',
       '[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]', '-map', '[v]', '-map', '[a]',
       '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', source], cwd=media.directory)
  output = media.process(source, '1-3')
  assert_timeline(media, output, 2, (320,240))
  audio = media.audio(output)
  assert_tone(audio, .2, .8, 440)
  assert_tone(audio, 1.2, 1.8, 880)
  frames = media.decode(output)
  assert_color(frames[:FPS, 16:-16,16:-16], COLORS[0])
  assert_color(frames[FPS:, 16:-16,16:-16], COLORS[2])


@pytest.mark.parametrize('extension,codec', [('mp3', 'mp3'), ('opus', 'opus'), ('flac', 'flac'), ('wav', 'pcm_s16le'),
                                             ('m4a', 'aac')])
def test_audio_only_extension_drops_video_and_uses_its_codec(media, extension, codec):
  source = media.mux_audio(media.encode('source.mov', quadrants()), (660,))
  output = media.process('-v', '.5', source, name=f'output.{extension}')
  streams = media.streams(output)
  assert [(stream['codec_type'], stream['codec_name']) for stream in streams] == [('audio', codec)]
  assert_tone(media.audio(output), .2, 1.8, 660)
  assert rms(segment(media.audio(output), .2, 1.8)) == pytest.approx(.044, abs=.007)


def test_audio_only_input_keeps_a_requested_audio_extension(media):
  source = media.directory / 'audio-only.m4a'
  run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=660:sample_rate=48000:duration=2',
       '-c:a', 'aac', source], cwd=media.directory)
  output = media.process('-R', source, name='output.mp3')
  assert [stream['codec_name'] for stream in media.streams(output)] == ['mp3']
  assert not (media.directory / 'output.m4a').exists()
  assert_tone(media.audio(output), .2, 1.8, 660)


def test_lossless_audio_is_copied_into_a_matching_container(media):
  # High-bitrate lossy audio is re-encoded to save space, but re-encoding lossless audio never helps. Re-encoding
  # this 24-bit PCM would reduce it to 16 bits.
  source = media.directory / 'source.wav'
  run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'sine=frequency=660:sample_rate=48000:duration=2',
       '-c:a', 'pcm_s24le', source], cwd=media.directory)
  assert int(media.streams(source)[0]['bit_rate']) > 192 * 1024
  output = media.process(source, name='output.wav')
  assert [stream['codec_name'] for stream in media.streams(output)] == ['pcm_s24le']
  assert_tone(media.audio(output), .2, 1.8, 660)


@pytest.mark.parametrize('args,message', [
    (['-o', 'output.webm'], b'Supported extensions'),
    (['-o', 'output'], b'has no extension'),
    (['-o', 'output.mp3', '-v', '0'], b'no input has an audio'),
    (['-o', 'output.mp3', '-s'], b'audio-only'),
])
def test_unusable_output_choices_fail_before_encoding(media, args, message):
  source = media.mux_audio(media.encode('source.mov', quadrants()))
  result = subprocess.run([sys.executable, ROOT / 'ffswak.py', *args, source], cwd=media.directory,
                          capture_output=True)
  assert result.returncode != 0
  assert message in result.stdout + result.stderr
  assert not list(media.directory.glob('output*'))


@pytest.mark.parametrize('choice', ['mp3', '.MP3'])
def test_extension_alone_chooses_the_container_and_keeps_the_generated_name(media, choice):
  source = media.mux_audio(media.encode('source.mov', quadrants()), (660,))
  outputs = media.directory / 'outputs'
  run([sys.executable, ROOT / 'ffswak.py', '-O', outputs, '-o', choice, source], cwd=media.directory)
  output = outputs / f'{source.stem}.mp3'
  assert [stream['codec_name'] for stream in media.streams(output)] == ['mp3']
  assert_tone(media.audio(output), .2, 1.8, 660)



@pytest.mark.integration
def test_muted_audio_stays_out_when_the_input_is_copied(media):
  # With no filters, an encode that isn't smaller is replaced by a copy of the input file. That copy would restore the
  # audio that -v 0 removes. The source's video is HEVC near the encode's quality, so the encode isn't smaller.
  source = media.directory / 'source.mp4'
  run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=320x240:r=24:d=4', '-f', 'lavfi',
       '-i', 'sine=d=4:sample_rate=8000', '-c:v', 'libx265', '-crf', '28', '-tag:v', 'hvc1', '-c:a', 'aac',
       '-b:a', '8k', '-ac', '1', '-shortest', source], cwd=media.directory)
  output = media.process('-v', '0', source)
  assert [stream['codec_type'] for stream in media.streams(output)] == ['video']
