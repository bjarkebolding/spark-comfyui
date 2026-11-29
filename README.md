<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg">
  <img alt="spark-comfyui — ComfyUI on the NVIDIA DGX Spark (GB10 Grace Blackwell)" src="docs/banner-light.svg" width="760">
</picture>

**One script to install, run, update, and maintain [ComfyUI](https://github.com/Comfy-Org/ComfyUI) on the NVIDIA DGX Spark (GB10 Grace Blackwell), fully containerized.**

[![CI](https://github.com/bjarkebolding/spark-comfyui/actions/workflows/ci.yml/badge.svg)](https://github.com/bjarkebolding/spark-comfyui/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/bjarkebolding/spark-comfyui?label=release&color=76B900)](https://github.com/bjarkebolding/spark-comfyui/releases)
[![License](https://img.shields.io/github/license/bjarkebolding/spark-comfyui?color=76B900)](LICENSE)
![Platform](https://img.shields.io/badge/platform-DGX_Spark_%C2%B7_GB10_%C2%B7_sm__121-76B900)

<a href="https://www.star-history.com/#bjarkebolding/spark-comfyui&amp;Date">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=bjarkebolding/spark-comfyui&amp;type=Date&amp;theme=dark">
    <img alt="Star history for bjarkebolding/spark-comfyui" src="https://api.star-history.com/svg?repos=bjarkebolding/spark-comfyui&amp;type=Date" width="520">
  </picture>
</a>

</div>

- **One image, whole stack.** cu130 PyTorch, native sm_121 SageAttention, GPU onnxruntime and the GB10 mods, baked in and reproducible from this repo.
- **Your content stays plain.** Models, workflows, custom nodes and outputs live in a `data/` directory next to the script, bind-mounted in. No venv, no system Python changes.
- **Third-party code runs confined.** Custom nodes are arbitrary Python. They run non-root, with all capabilities dropped, seeing nothing but your content and the GPU.

## Contents

[Quick start](#quick-start) · [Commands](#commands) · [Configuration](#configuration) · [What it looks like](#what-it-looks-like) · [Mounts](#mounts) · [Patch list](#patch-list-optional) · [Node list](#node-list) · [Recipes](#recipes) · [Troubleshooting](#troubleshooting) · [Security notes](#security-notes)

## Quick start

Needs a DGX Spark (GB10) on DGX OS (docker, the NVIDIA Container Toolkit and the r580 driver ship with it), plus ~25 GB of disk before models.

```bash
git clone https://github.com/bjarkebolding/spark-comfyui.git
cd spark-comfyui
./spark-comfyui.sh install          # one-time image build, about 5 min
./spark-comfyui.sh tune --persist   # recommended: swap off, persistence mode
./spark-comfyui.sh run              # UI at http://<spark-ip>:8188
```

Models go in `data/models/checkpoints` (etc.). No venv, no system Python changes; `sudo` is only used by `tune`.

## Commands

| Command | What it does |
|---|---|
| `install` | Builds the image: ComfyUI at a pinned commit, cu130 PyTorch, SageAttention compiled for sm_121, GPU onnxruntime (sha256-pinned), GB10 mods. Idempotent. |
| `run [args...]` | Starts ComfyUI in the container, foreground. Every start installs custom-node requirements and live-verifies the GPU stack before serving. Extra args pass to `main.py`. |
| `service [args...] \| --disable` | Same, detached with a docker restart policy: survives crashes and reboots. Extra args pass to `main.py` as with `run`, and stay in effect across restarts until you `stop` and start the service again; `status` shows them. `docker ps` reports `healthy` once the server actually answers, not merely once the process exists. |
| `stop` | Stops ComfyUI. |
| `update [--torch] [--rollback] [--keep[=NAME]]` | Self-updates the tool, then rebuilds the image on current ComfyUI master (cached layers: minutes). The old image stays as `:previous`; `--rollback` swaps back instantly. `--torch` forces fresh PyTorch wheels. `--keep` also pins the image you are leaving as `:keep-NAME` (default: today's date), which survives every later update and `prune`. |
| `doctor [--cold]` | Health check: tool and host (driver, docker, image, swap, backups), then the live GPU gates (torch CUDA, sm_121 SageAttention kernel, onnxruntime provider, NVFP4) inside a throwaway container. Every failure names its fix. `--cold` additionally rebuilds the ComfyUI stage against upstream master as it stands right now, which is what a fresh install would get and what your cached layers otherwise hide. Adds about 3 minutes. |
| `status [--watch [SEC]]` | One-page glance, or a live sparkline dashboard with generation telemetry and a `session:` A/B summary. Every sample lands in `thermal_monitor.log`, the post-mortem trail for silent hard-reboots. |
| `tune [--clock-cap MHZ] [--persist]` <br> `tune --revert` | Host stability: swap off, persistence mode, optional clock cap (~2100 fixes overcurrent hard-reboots). `--revert` puts all of it back: swap on, clocks unlocked, persistence off, the boot unit and the sysctl line removed. |
| `backup [--with-output] [FILE]` | Small tgz of workflows, settings, inputs, configs and the custom-node set. Models are manifested, never archived. Safe while running. |
| `restore FILE` | Rebuilds from a backup: image if missing, content into `data/`, custom nodes re-cloned at pinned commits, missing models listed with sizes. |
| `prune [--yes]` | Reclaims disk: drops leftover image tags and trims the BuildKit cache to its age and size limits. Keeps `:latest`, `:previous` and every `keep-*` pin, and never rebuilds. Shows what goes before it goes. |
| `reset [--yes]` | Removes the container, all image tags and the cache volume; rebuilds from scratch. `data/` is never touched. Unlike `prune`, this does drop `keep-*` pins. |
| `recipe list\|show\|check\|install\|capture` | Everything a workflow needs, as data: the workflow, its custom nodes, and every model with a destination, size and sha256. `install` downloads what is missing (resumable, hash-verified) and wires up the rest. `capture` authors one from a workflow that already runs here. |
| `shell` | Opens a bash shell inside the running container. For inspecting the venv or a custom node. The image is immutable, so nothing you change there survives a restart. |

## Configuration

Everything is an environment variable, so nothing needs editing to try something.

### Runtime

Set at `run` or `service` time. A variable set in the shell lasts until the container is next created, which `update` asks you to do. To make one stick, put it in `spark-comfyui.conf` next to the script as `KEY = VALUE`. `install` and `update` seed a commented template, and a variable set in the shell still wins for that one command.

| Variable | Default | What it does |
|---|---|---|
| `SPARK_ATTENTION` | `sage` | Attention backend: `sage`, `sdpa`, or `ck` for upstream's Comfy Kitchen INT8. Whichever you pick is verified with a real kernel run before the server starts, and a failure refuses to launch rather than quietly serving on another backend. |
| `SPARK_RESERVE_VRAM` | unset | Keeps that many GB of the unified pool free. Hardens against the overcommit freeze when pushing large models, and leaves room for a co-resident process. |
| `SPARK_BF16` | `1` | The bf16 fast path. `0` disables it. |
| `SPARK_BF16_VAE` | `1` | Keeps the fast path but takes the VAE off bf16 when set to `0`. |
| `SPARK_STATIC_VRAM` | `0` | `1` disables DynamicVRAM. |
| `SPARK_CUDA_MALLOC` | `0` | `1` brings back the cudaMallocAsync allocator ComfyUI picks on its own. The native allocator we use instead is 1 to 2 percent faster on heavy work, with identical output. |
| `SHM_SIZE` | `16g` | The container's `/dev/shm` ceiling. The Spark figure for large tensor transfers. |
| `PORT` | `8188` | Host port. |
| `BIND_ADDR` | unset | Host interface the port is published on. Empty is docker's own behaviour and means every interface, because a Spark is a headless box you reach from a laptop. |

```bash
BIND_ADDR=127.0.0.1 ./spark-comfyui.sh service   # this box only, until the next create
SPARK_ATTENTION=ck ./spark-comfyui.sh run        # try Comfy Kitchen INT8
```

```
# spark-comfyui.conf: kept across every update and recreate
BIND_ADDR = 127.0.0.1
SPARK_BF16_VAE = 0
```

`status` lists what the file sets, and warns when the running container differs from what the next launch would use.

`status` reads the binding back from the running container rather than from your environment, so it always prints a URL that actually works. Reaching a loopback-bound UI from elsewhere is then an SSH tunnel: `ssh -N -L 8188:127.0.0.1:8188 you@spark`.

> [!NOTE]
> On this hardware the attention backend only matters once the workload is compute-bound. At 1024x1024 all three land inside the noise band; at 1536x1536 SDPA costs about 4 percent while `sage` and `ck` tie.

The VAE one has a flag form, `--no-bf16-vae`, which works with any command:

```bash
./spark-comfyui.sh service --no-bf16-vae          # LTX-2.3 audio workflows
./spark-comfyui.sh run --no-bf16-vae --fp32-vae   # or pick your own precision
```

### Build pins

| Variable | Default | What it does |
|---|---|---|
| `TORCH_VERSION` | `2.14.0` | Pinned so a PyTorch release can never change your stack without you asking. |
| `TORCHVISION_VERSION` | `0.29.0` | Pinned alongside torch. |
| `TORCHAUDIO_VERSION` | `2.11.0` | Pinned alongside torch. |

`doctor` tells you when a newer torch is on the index, and `update --torch` builds against it, ignoring the pin. If that passes `doctor` and a generation, move the pin.

### Disk

Applied by `update` and `prune`. Either at `0` disables that pass.

| Variable | Default | What it does |
|---|---|---|
| `CACHE_KEEP_DAYS` | `7` | Drops build cache untouched for that long. |
| `CACHE_MAX_GB` | `40` | Caps total build cache size. |

The cap is the one that matters if you rebuild often, because the age filter measures last use and a frequent rebuild keeps every layer fresh.

## What it looks like

`status --watch` during a run. Heat-colored timeseries; rows appear only when they carry information:

```console
$ ./spark-comfyui.sh status --watch 3

  ─ GPU ──────────────────────────────────────────────────────────────────────
  temp         57°C ↗                   ▁▁▁▃▅▅▅▁▁▁▅▆▆▆▁▁▁▁▅▅▆█▃▁▁  46–61 ~53
  power      77.40W ↗                   ▁▁▁▇███▁▁▁████▁▁▁▁███▅▁▁▁  10.4–77.4 ~32.5
  sm clk    2411MHz                     ▂▂▅█▆▆▆▂▂▂▆▅▅▅▂▂▂▂▅▅▅▅▂▂▂  2398–2463 ~2421 P0
  gpu           96%                     ▁▁▄▇███▁▁▁████▁▁▁▁████▁▁▁  0–96 ~33.6
  ─ SYSTEM ───────────────────────────────────────────────────────────────────
  unified     22.7G                     ▁▁▃██████████████████████  4.1–23.6 ~20.9 of 122G
  cpu            5%                      ▁▃█▅▆▅▃▁▁▄▅▅▅▂▁▁▁▅▅▅▆▁▁▁  1–10 ~3.1
  disk io   0.0MB/s                      ▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁█▁▁▁▁▁▁█▁  0–0.4 ~0.04
  ─ GENERATION · SageAttention ───────────────────────────────────────────────
  gen         13.1s                             ███████▁▁▁▁▁▁▁▁▁▁  13.1–29.8 ~17.3
  it/s         0.63                         ▁▃▃▄   █▃▃▄    █▃▃     0.4–1.36 ~0.72
  latency       13s                             ███████▅▅▅▅▅▅▅▁▁▁  13–30 ~17.4
  queue           0                     ▁▁▁█████▁▁▁████▁▁▁▁███▁▁▁  0–1 ~0.34
  hit rate      77%                             ▁▁▁▁▁▁▁██████████  0–77 ~57.8
  session: 4 gens · first 29.8s · steady ~13.6s (13.6–13.6) · ~0.63 it/s
```

> [!TIP]
> The `session:` line is made for A/B tests: run one watch per condition and compare. That is how the container itself was validated: native steady 13.59s vs container 13.61s on the same workflow and seeds, every seed-matched output pair bit-identical.

A healthy `doctor` looks like this. The gates run inside a throwaway container from the exact image `run` uses:

<div align="center">
  <img alt="spark-comfyui.sh doctor: all GPU gates pass" src="docs/doctor.svg" width="720">
</div>

## Mounts

Everything lives under `data/` by default. To relocate entries or add extra mounts, edit `spark-mounts.conf` next to the script (a commented template is seeded on install):

```
models = /mnt/fast-ssd/models
output = /mnt/nas/comfyui-output
mount = /mnt/nas/sdxl-models:/opt/ComfyUI/models/nas:ro
```

`status` always prints the resolved table. A typo in a `mount =` line dies loudly instead of silently shadowing your data with an empty directory. Point `extra_model_paths.yaml` entries at the container side of `mount =` lines.

Absolute paths are used as given and `~` is expanded. A configured directory does not have to exist yet, but its parent must, so a typo or an unmounted share fails loudly instead of quietly mounting an empty directory. Relative paths resolve against the config file's own directory.

For several setups, keep one file each and pick one per invocation with `--mounts`:

```bash
./spark-comfyui.sh --mounts ./nas-profile.conf run
./spark-comfyui.sh --mounts ./nas-profile.conf status   # check what it resolves to
```

The flag works with every command and must name a file that exists, so a typo fails loudly instead of quietly mounting the defaults. `MOUNTS_CONF=PATH` does the same thing as an environment variable. Use it on `backup` and `restore` too so they act on that setup. To run two setups at once, add `CONTAINER_NAME` and `PORT` overrides.

## Patch list (optional)

`comfyui-patches.list` next to the script merges upstream PRs or fork branches (`pr:12345`, `branch:name`, `remote:<url> <branch>`) on top of ComfyUI inside the image build. A conflict fails the build loudly. Empty list means plain master tracking.

## Node list

`comfyui-nodes.list` next to the script declares which [Comfy Registry](https://registry.comfy.org) nodes you want. The container installs them on every start, one per line, in order:

```
comfyui-workflow-models-downloader     # latest release
some-node-id@1.2.3                     # pinned version
some-node-id@nightly                   # git HEAD
https://github.com/user/repo.git       # direct clone
```

It is the run-time counterpart to the patch list. Patches are a build input baked into the image; custom nodes live in the bind-mounted `custom_nodes` directory, so they can only be reconciled at launch. Manager's own `cm-cli` does the install, which is why every format it understands works here. ComfyUI-Manager itself is already in the image (the Manager button in the UI), so it does not belong in the list; the launch skips it if it is there.

A start without internet works too. The launch notices, installs node requirements from the local package cache, puts Manager in offline mode, and leaves any node not yet installed for the next online start.

Nodes already on disk are skipped without a network call, so a normal start costs nothing. A node that fails to install warns and the server still starts, and the next start retries it. Removing a line stops future installs; it does not uninstall a node you already have.

`install` and `update` both seed the file with one active entry, `comfyui-workflow-models-downloader`. Comment it out if you would rather start with nothing.

## Recipes

A workflow file does not say what it needs. It names models by bare filename, with no path, no URL and no hash, and the destination folder is only implied by the loader node, which breaks entirely for subgraphs. A recipe says all of it.

```bash
./spark-comfyui.sh recipe list                            # what is available
./spark-comfyui.sh recipe check image_krea2_turbo_t2i     # what is missing, downloads nothing
./spark-comfyui.sh recipe install image_krea2_turbo_t2i
```

```console
$ ./spark-comfyui.sh recipe check image_krea2_turbo_t2i

== image_krea2_turbo_t2i ==
  [want] loras/krea2_darkbrush.safetensors (448M)
  [want] diffusion_models/krea2_turbo_fp8_scaled.safetensors (13G)
  [want] text_encoders/qwen3vl_4b_fp8_scaled.safetensors (4.9G)
  [want] vae/qwen_image_vae.safetensors (243M)

  Krea-2 Turbo text-to-image
  models: 0 of 4 present, 4 to download (18G)
  [info] sizes checked, not hashes — full verification: ./spark-comfyui.sh recipe check image_krea2_turbo_t2i --verify

  [info] checking 4 source(s)

  Install it: ./spark-comfyui.sh recipe install image_krea2_turbo_t2i
```

Models already on disk show as `[have]`. The `checking N source(s)` step is a preflight: one HEAD request per missing model, which catches a gated file, a rotted URL or a recipe whose sizes have drifted before a single byte is downloaded. `check` reports them; `install` refuses to start.

`install` downloads what is missing, merges the recipe's custom nodes into `comfyui-nodes.list`, and drops the workflow into your workflows directory. Downloads resume, every model is checked against its sha256, and a file only moves into `models/` after it verifies, so a partial download can never look installed. A model already on disk that disagrees with the recipe is reported and **left alone**; `--force` re-downloads it.

Each recipe is a single self-contained `recipes/<name>.json` with the workflow embedded, so you can paste one into a gist or an issue and someone else can install from it. They are tracked in this repo, which makes a recipe the executable form of a forum post. Gated downloads read `HF_TOKEN` and `CIVITAI_TOKEN` from the environment; a token never belongs in a recipe.

To author one from a workflow that already runs on your box, name the workflow as you saved it:

```bash
./spark-comfyui.sh recipe capture my_workflow
```

A path to a `.json` file works too, and `--name` overrides the recipe name, which otherwise matches the workflow.

It finds each model under `models/`, records the destination, size and sha256, and fills in the URLs. Those come from recipes you already have, matched on sha256 so a URL is only reused for provably identical bytes, and failing that from ComfyUI-Manager's model list. Anything still blank you fill in yourself; a recipe with a blank URL refuses to install. For a HuggingFace file the hash to match is `lfs.sha256` from `https://huggingface.co/api/models/<repo>?blobs=true`.

## Troubleshooting

Start with `./spark-comfyui.sh doctor`; every failure names its fix. Common ones:

- **An update broke generation**: `update --rollback`, restart.
- **A custom node will not load**: check the start log; the entrypoint installs each node's requirements and warns per node. It uses `uv` when the venv has it and falls back to `pip`, so a node with pins too sloppy for uv's resolver still installs. A node needing a system library the image lacks is worth an issue.
- **The container is up but the UI does not load**: `doctor`. A hung server still looks `Up` to docker, whose restart policy only reacts to an exit, so the image carries an HTTP health check. `doctor` turns that into a pass or a fail, and `status` says `NOT ANSWERING` next to the process line.
- **Silent hard-reboot during video generation**: `status --watch`, reproduce, read the last logged lines. A power spike right before death is overcurrent; fix with `tune --clock-cap 2100`.
- **`run` fails with permission errors on your own content**: the container runs as whoever launched it, so this means the files belong to someone else. An image built before 2026.08.23 baked uid 1000 and wrote as that user no matter who you were, which broke every host whose account was not uid 1000. Update, then clear the residue once with `sudo chown -R "$(id -u):$(id -g)" data/`. `doctor` names the directory and the owning uid.
- **Machine freezes near memory limit**: swap thrash on unified memory; run `tune`.
- **Docker is eating the disk**: `prune`. Images and BuildKit cache are the two things that grow silently, and a full filesystem stops a rebuild dead. It keeps `:latest`, `:previous` and every `keep-*` pin, shows exactly what goes first, and never rebuilds. `doctor` reports both numbers on every run.

  ```console
  $ ./spark-comfyui.sh prune --yes

    Leftover image tags (nothing references these):
      spark-comfyui:2026.07.26                       11.3GB
      spark-comfyui:2026.07.27                       11.3GB
      spark-comfyui:2026.07.28                       11.3GB
      spark-comfyui:2026.07.29                       11.4GB
      spark-comfyui:2026.07.31                       11.4GB
      spark-comfyui:2026.08.02                       11.4GB
    Untagged spark-comfyui images (matched by image label):
      906dbbaf56d4                                   11.3GB
    Build cache: 95 GB reclaimable, trimming to 7d / 40 GB

    Kept: spark-comfyui:latest, :previous, and every keep-* pin.
    Your content (data/) and the run-time cache volume are not touched.

  ==> Removed 7 leftover image(s)
    Disk now: 273G free of 917G (69% used)
  ```
- **LTX-2.3 audio workflows fail with `Input type (float) and bias type (c10::BFloat16)`**: the audio VAE never casts the input waveform to the VAE dtype, so it cannot run under `--bf16-vae`. This affects every LTX-2.3 audio workflow, including the templates ComfyUI ships. Start with `--no-bf16-vae`; the unet and text-encoder speedups are kept. You cannot fix this by passing `--fp32-vae` instead, because ComfyUI's VAE precision flags are mutually exclusive and the entrypoint has already added `--bf16-vae`.
- **Not sure SageAttention is really active?**: on this build it cannot silently fall back to plain attention, the failure mode most Spark guides warn about. The image compiles a native sm_121 kernel, and every start runs a live multi-shape kernel test that refuses to launch if it fails. `doctor` runs the same gate on demand.

> [!NOTE]
> The `sm_121 exceeds torch's supported maximum` line at startup is expected on GB10 and harmless. PyTorch JITs the kernels through PTX.

## Security notes

- Custom nodes run as a non-root user with all capabilities dropped and only your content directories and the GPU visible. A malicious node cannot read your SSH keys or anything else on the host.
- The image is reproducible from this repo: both base images pinned by digest as well as tag, pinned ComfyUI commit, pinned SageAttention commit, sha256-pinned onnxruntime wheel from PyPI. `update --rollback` returns to the previous image atomically.
- **`install` and `update` seed `comfyui-nodes.list` with one active entry**, so a fresh install, and an upgrade of an existing one, downloads and runs one third-party node from the Comfy Registry ([comfyui-workflow-models-downloader](https://registry.comfy.org/publishers/slahiri/nodes/comfyui-workflow-models-downloader)). Both print the file when they write it. Comment the line out before your next `run` if you want an install that executes no third-party node code. Everything the containment above says still applies to it.
- The UI is published on every interface by default, so anything on your LAN can reach it. `BIND_ADDR = 127.0.0.1` in `spark-comfyui.conf` restricts it to the box itself; reach it from elsewhere over an SSH tunnel. Set only in the shell, the restriction is gone at the next container create.

> [!WARNING]
> ComfyUI has no authentication. Manager's `personal_cloud` mode is fine on a trusted LAN. Do not expose the port to the internet.

---

MIT, see [LICENSE](LICENSE). The GB10 knowledge here comes from the NVIDIA DGX Spark developer forums, the [dgx-spark-playbooks](https://github.com/NVIDIA/dgx-spark-playbooks), and the community projects that mapped this hardware in public.
