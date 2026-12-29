<p align="center">
  <img src="crates/tendril-ui/ui/tendril-icon-128.png" width="128" height="128" alt="Tendril">
</p>

<h1 align="center">Tendril</h1>

<p align="center">
  Audio stem separation — vocals, drums, bass, and instrumentals.<br>
  Search YouTube or drop in a local file.
</p>

<p align="center">
  <a href="#install">Install</a> &middot;
  <a href="#models">Models</a> &middot;
  <a href="#how-it-works">How It Works</a> &middot;
  <a href="#building-from-source">Build</a> &middot;
  <a href="#license">License</a>
</p>

---

## What It Does

Tendril is a desktop app that splits audio tracks into individual stems using Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) or [Demucs](https://github.com/adefossez/demucs).

- **Search YouTube** or paste a video link, or process local files
- **Separate into 4 stems**: vocals, drums, bass, other. Together they add back up to the original mix
- **Choose a model**: Stem Fission for quality, Demucs FT or Demucs for speed
- **Create an instrumental mix** (drums + bass + other), optional
- **Loudness-normalize** every output to a target LUFS (default -14, EBU R128) with one fixed gain, capped so peaks stay below -1.5 dBTP
- **Export** to WAV, FLAC, ALAC, MP3, or AAC
- **GPU-accelerated** — MPS on Apple Silicon, CUDA on NVIDIA GPUs, automatic detection
- **Self-contained** — manages its own dependencies at runtime

## Install

Download the latest release for your platform from the [GitHub Releases](https://github.com/danczar/tendril/releases) page, or [build from source](#building-from-source).

> **macOS:** the app isn't notarized by Apple, so macOS blocks it the first time you open it. Go to **System Settings → Privacy & Security** and click **Open Anyway**.

On first launch, Tendril will automatically download:
- **ffmpeg** — audio format conversion (skipped if a working system ffmpeg is installed; Tendril never modifies it)
- **yt-dlp** — YouTube audio downloads
- **Deno** — JavaScript runtime yt-dlp needs for YouTube

Click the download icon in the app header to install the heavier dependencies:
- **Python** (standalone, won't touch your system install)
- **PyTorch** (the CUDA build on Windows and Linux, which also runs on the CPU)
- The model selected in the settings (see [Models](#models))

How each dependency stays current:
- **yt-dlp** updates itself in the background, at most once a day, since YouTube changes break old releases.
- Only the model selected in the settings is installed and kept current. Switching models leaves the other one's files in place.
- **demucs** shows an update arrow when a new release is out. Updates never change PyTorch; if a new demucs needs a different PyTorch, or fails to load after updating, Tendril stays on (or rolls back to) the working version.
- **Python**, **PyTorch**, **Stem Fission**, **Deno** and the bundled ffmpeg are fixed per Tendril release. If one is missing or at the wrong version, the panel offers **Install** or **Repair**. An interrupted Stem Fission download picks up where it left off.

Dependency changes never happen mid-job: an install or update waits for the running job to finish.

Everything is stored in your platform's standard data directory — nothing is installed globally. To delete it all, click **Remove all downloads** at the bottom of the dependency panel. That removes Python, PyTorch, every model, and the bundled ffmpeg, yt-dlp and Deno, and keeps your settings and songs. If you open Tendril again afterwards, it downloads ffmpeg, yt-dlp and Deno again.

### Upgrading to 2.0

- **macOS 14 or newer is required**, because the new PyTorch needs it. On macOS 12 or 13, stay on [1.7.0](https://github.com/danczar/tendril/releases/tag/v1.7.0).
- **Open the dependency panel and click Install or Repair** before splitting anything. 2.0 uses a newer PyTorch.
- **Hybrid HQ is gone.** Stem Fission replaces it, and its old model file is deleted. If you had Demucs or Demucs FT selected, that stays selected.
- **Don't switch back and forth with 1.x.** Both share the same data, and 1.x resets your settings when Stem Fission is selected.

## Models

| Model | Quality | Download | Time for a 4-minute song* |
|---|---|---|---|
| **Stem Fission** (default) | Highest | 1.8 GB | about 85 s |
| **Demucs FT** | Better | 340 MB | about 40 s |
| **Demucs** | Good | 85 MB | about 20 s |

\* On an M4 Pro GPU, once the audio is downloaded.

- **Stem Fission** is the v1-Small version of [Meta's model](https://github.com/facebookresearch/stem-fission).
- **Demucs FT** is `htdemucs_ft`, which runs four fine-tuned models, one per stem. **Demucs** is `htdemucs`, a single model. Their model files download the first time you split a song.
- **Without a supported GPU, use Demucs or Demucs FT.** Stem Fission takes about four times as long as Demucs FT on a CPU.

## How It Works

1. **Search** for a song, paste a YouTube video link, or drop an audio file onto the window
2. **Click +** to add a search result to the processing queue; dropped files are added right away
3. Tendril downloads the audio, sets its loudness to your target LUFS, and splits it with the selected model. It then converts each stem to your chosen format and optionally builds an instrumental mix
4. Output lands in `~/Music/Tendril/` (configurable in settings)
5. Completed jobs stay in the queue for the session — click a Done item to open its output folder

Each output folder contains:
```
Song Name (video_id)/
├── vocals.flac
├── drums.flac
├── bass.flac
├── other.flac
├── instrumental.flac    # if "Create instrumental" is on (default)
└── full_mix.flac        # if "Preserve full mix" is on
```

Folders for local files are named after the file, without an ID.

If a song has already been processed, the result shows a folder icon instead of + to open the output directly. Hover over it for a redo button, which splits the song again and replaces the files in that folder.

If a job fails, its row shows why and has a retry button.

## Settings

| Setting | Options | Default |
|---|---|---|
| Output format | WAV, FLAC, ALAC, MP3, AAC | FLAC |
| GPU backend | Auto, CPU | Auto |
| Model | Stem Fission, Demucs FT, Demucs (see [Models](#models)) | Stem Fission |
| Preserve full mix | Saves the loudness-adjusted original alongside the stems | Off |
| Create instrumental | Renders drums + bass + other as `instrumental.{ext}` | On |
| Target loudness | EBU R128 LUFS target applied to every output, -30 to -6 | -14 LUFS |
| Output directory | Any folder | `~/Music/Tendril` |

**Auto** uses MPS on Apple Silicon, CUDA on NVIDIA GPUs, and CPU otherwise.

## Building from Source

### Requirements

- **Rust** 1.90+ ([rustup.rs](https://rustup.rs)) — edition 2024
- **Platform SDK**: Xcode Command Line Tools on macOS, Visual Studio Build Tools on Windows
- **Linux packages** (Debian/Ubuntu): `libgtk-3-dev libxkbcommon-dev libfontconfig1-dev`

### Build

```sh
git clone https://github.com/danczar/tendril.git
cd tendril
cargo build --release
```

The binary is at `target/release/Tendril` (`Tendril.exe` on Windows). On macOS, `./scripts/bundle-macos.sh` builds `target/bundle/Tendril.app`.

### Project Structure

```
tendril/
├── crates/
│   ├── tendril-core/    # Business logic — no UI dependency
│   │   └── src/
│   │       ├── audio/       # Loudness, conversion + mixing
│   │       ├── deps/        # Runtime dependency management
│   │       ├── pipeline/    # Job queue + orchestrator
│   │       ├── splitter/    # Stem Fission and Demucs subprocess runners
│   │       └── youtube/     # Search + download
│   └── tendril-ui/      # Desktop app (Slint)
│       ├── src/
│       │   ├── main.rs      # Entry point
│       │   ├── bridge.rs    # Rust ↔ Slint wiring
│       │   ├── models.rs    # Data adapters
│       │   └── state.rs     # Shared state
│       └── ui/
│           ├── main-window.slint
│           └── widgets/     # Theme, components
```

`tendril-core` has no UI dependency and can be used independently.

## Platforms

| Platform | GPU | Status |
|---|---|---|
| macOS 14+ (Apple Silicon) | MPS | Supported |
| macOS (Intel) | — | Not supported (no PyTorch builds for Intel Macs) |
| Windows (x64) | CUDA / CPU | Supported |
| Linux (x64) | CUDA / CPU | Build from source (CI-checked, no packaged release) |

AMD and Intel GPUs aren't used on Windows or Linux; Tendril runs on the CPU there. NVIDIA RTX 50-series cards aren't expected to work with the CUDA 12.6 build of PyTorch that Tendril installs; set **GPU backend** to **CPU** on those.

## License

[GPL-3.0-or-later](LICENSE)

The bundled Stem Fission model code (`crates/tendril-core/src/splitter/stem_fission.py`) and its weights are MIT licensed by Meta and the PupuM2D contributors; the notices are at the top of that file.
