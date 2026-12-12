# Media guide

> **Status:** images work with a multimodal embedding model. Audio and video are
> **experimental**. Media support is **not part of the default install**.

Text search works without any of this. The base `agent-memory` install is
keyword-only (FTS5); `agent-memory[semantic]` adds text vectors. Media indexing
is an opt-in extra on top of that.

## What works

| Modality | Folder | Extensions | How it is encoded |
|---|---|---|---|
| Images | `assets/images/` | `.jpg`, `.jpeg`, `.png`, `.webp` | Pillow opens the image; the model's image encoder embeds it |
| Audio | `assets/audio/` | `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`, `.opus` | `soundfile` + `librosa` decode to mono 16 kHz; the model's audio encoder embeds it |
| Video | `assets/videos/` | `.mp4`, `.mkv`, `.webm`, `.mov` | `ffmpeg` extracts up to 32 frames at 1 fps (scaled to 448 px); the model's vision encoder embeds the frame sequence |

Images are the supported path. Audio and video are usable, but their interfaces
and quality may change between releases.

## Install

The `media` extra contains only the media libraries. It does not contain the
embedding stack. Install both extras for text + media:

```bash
pipx install --force "agent-memory[media,semantic] @ git+https://github.com/aqa03009-ux/agent-memory.git"
```

From a checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-media.txt
```

`requirements-media.txt` installs:

- `pillow` for images
- `soundfile` and `librosa` for audio
- no Python video library — video uses the system `ffmpeg` binary

### ffmpeg

Video indexing shells out to `ffmpeg`, so it must be installed and on `PATH`:

```bash
command -v ffmpeg

# Debian / Ubuntu
sudo apt install ffmpeg

# Arch
sudo pacman -S ffmpeg

# macOS
brew install ffmpeg
```

Use your distribution's package manager if it differs. Images and audio do not
need ffmpeg; video does.

## Choose a multimodal model

The default model (`Qwen/Qwen3-Embedding-0.6B`) is text-only. The engine
recognizes Qwen models by name and, when a media flag is used, prints a warning
and skips media instead of failing the reindex. Other text-only models may not be
detected; use a model with the encoders you need. The repository's example is
`google/embeddinggemma-2`:

```bash
export AGENT_MEMORY_VAULT="$HOME/memory"
export AGENT_MEMORY_MODEL="google/embeddinggemma-2"

./memory.py reindex --with-images
```

Check the model card for the modalities it actually supports. The engine passes
images, audio, and video frames through the same `SentenceTransformer.encode`
interface; a model without an audio or video encoder cannot embed those inputs.

Changing `AGENT_MEMORY_MODEL` or `AGENT_MEMORY_DIM` changes the vector space; the
next reindex automatically forces a full rebuild. Do not mix vectors from
different models in one index.

## Commands

The commands below use the checkout form (`./memory.py`). With a pipx install,
use `agent-memory` instead; the subcommands and flags are the same.

```bash
export AGENT_MEMORY_VAULT="$PWD/examples/vault"

./memory.py reindex --with-images
./memory.py reindex --with-images --with-audio
./memory.py reindex --with-images --with-audio --with-video

./memory.py search "a diagram of the index" --semantic
./memory.py search "the decision about lazy loading" --semantic
./memory.py assets
./memory.py status
```

- `reindex` is incremental. Media flags are off by default; a plain reindex
  keeps existing asset rows and only deletes an asset when its file is gone.
- `--force` re-embeds documents and media even when mtimes have not changed.
- `--with-*` flags only apply to the current run. A later plain `reindex` will
  not throw away media vectors.
- `search --fts` never opens a model. Cross-modal search needs the semantic
  stream, so use `--semantic` (or let the hybrid confidence gate decide).
- `assets` lists the media files the engine can see under `assets/`.

## VRAM and runtime

The model is loaded for the command and released when the process exits, so an
idle vault costs no VRAM. Reindexing is the expensive step:

- **Video** is the heaviest path: up to 32 frames at 1 fps, roughly **5 GB of
  VRAM** in the reference setup. The frame cap means a video longer than about
  32 seconds is truncated, not fully scanned.
- **Audio** is decoded to mono 16 kHz before embedding; long recordings still
  become a single vector.
- **Images** are the lightest media path, but the model itself still needs its
  normal working memory.
- The engine defaults to `AGENT_MEMORY_DEVICE=cpu`. Set
  `AGENT_MEMORY_DEVICE=auto` (or a torch device such as `cuda:0`) to use an
  accelerator. Media indexing on CPU is possible but slow.
- `ffmpeg` failures and unreadable media files are reported and skipped; one bad
  file does not abort the whole reindex.

## One vector space

Text, images, audio, and video are embedded into the same vector space at the
same dimension. That is what makes queries like "the diagram about the index"
work across a Markdown note and an image. It also means:

- Switching the model or dimension invalidates every vector, so the engine
  rebuilds the index.
- A model that only understands text cannot fill the media slots; its media
  flags are skipped.
- Keep one model per index. Merging indexes produced by different models will
  produce meaningless distances.

## Caveats

- Audio and video are experimental. Expect changes in flags, decoding, and
  quality.
- Each media file becomes **one vector**. There is no frame-level or
  segment-level search; a long recording is compressed into a single embedding,
  and a video is represented by at most its first 32 one-second frames.
- Media support is not installed by default. The base package stays small and
  keyword-only.
- `ffmpeg` parses untrusted files. If you index media from outside your own
  vault, run the work in a sandbox or container.
- The MCP server is local-only and has no authentication. Do not expose it over
  a network, with or without media enabled.
- Media vectors live in the same disposable SQLite index as text. Deleting
  `.vectors/` and reindexing is always safe; the source files remain the source
  of truth.
