# ffswak_ffmpeg

A copy of [ffmpeg-python](https://github.com/kkroening/ffmpeg-python) 0.2.0, tag `v0.2.0`, by Karl Kroening and
contributors, under the Apache License 2.0 in `LICENSE`. ffmpeg-python hasn't had a release since 2019, so ffswak
carries its own copy with these changes, each marked "Patched for ffswak" in the code:

- Each `input()` call makes its own `-i`, even for the same file and options
  ([issue 880](https://github.com/kkroening/ffmpeg-python/issues/880)).
- A list or tuple option value repeats the option once per item, such as `-metadata:g`.
- No dependency on the `future` package.
