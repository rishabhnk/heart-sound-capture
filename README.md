# Heart sound capture

A feasibility prototype for recording heart sounds through a phone microphone held against the chest. It shows the phonocardiogram with S1/S2 marked, a spectrogram, heart rate, rhythm regularity and a signal-quality grade.

Research prototype only. It does not diagnose anything. Audio is processed in the browser and never uploaded.

- `index.html`: the page (recording, display, playback, export)
- `dsp.js`: signal processing (filtering, envelope, autocorrelation, S1/S2 labelling, quality heuristics, synthetic test signals)
