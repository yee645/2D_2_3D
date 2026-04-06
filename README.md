# Gait Analysis Research Pipeline -- Batch Processing Tool

A modular, stage-based CLI tool for batch processing gait test videos (`.mkv`, `.mp4`) as part of a sarcopenia classification research pipeline using 3D poses and Vision-Language Models.

Designed to run inside a **WSL2 (Ubuntu) Conda environment**, with seamless cross-system command execution for both Linux-native tools and Windows executables.

---

## Table of Contents

- [Features](#features)
- [Pipeline Overview](#pipeline-overview)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Usage](#usage)
- [Output Structure](#output-structure)
- [Error Handling & Logging](#error-handling--logging)
- [Cross-System Path Handling](#cross-system-path-handling)
- [Output Mode Control](#output-mode-control)
- [Adding a New Module](#adding-a-new-module)
- [FAQ](#faq)

---

## Features

- **Stage-based pipeline** -- 4 sequential stages (Kinect -> WHAM -> Alignment -> CLIP), with flexible selection of which stages to run.
- **Modular plugin architecture** -- each processing pipeline is an independent module. Modules can be added, removed, or replaced without affecting others.
- **Persistent configuration** -- paths and settings are stored in `config.json`. First-run setup wizard; re-configure anytime with `--reconfig`. Skipped modules are remembered and won't be asked again.
- **Subject-centric output** -- all outputs are organized by subject/video name (e.g., `Output/Patient_001/kinect/`), not by algorithm.
- **Robust error handling** -- per-video `try/except` with full traceback logging to `error.log`. Both subprocess failures and Python exceptions are captured. One failed video never crashes the entire batch.
- **Automatic path conversion** -- accepts both Windows (`D:\Gait\...`) and Linux (`/mnt/d/Gait/...`) paths as input. Each module declares its `path_style`, and the main loop converts paths automatically.
- **Per-module output mode** -- WHAM uses `passthrough` mode (progress bars render natively), Kinect uses `summary` mode (verbose frame output condensed to one updating line).
- **Windows desktop launch** -- includes `launch.bat` to start the pipeline from a Windows shortcut.
- **Zero external dependencies** -- uses only Python built-in libraries.

---

## Pipeline Overview

The research pipeline follows a strict logical sequence:

```
Stage 1: Kinect              Stage 2: WHAM            Stage 3: Alignment       Stage 4: Classification
+-------------------+       +------------------+      +------------------+      +-------------------+
| Azure Kinect      |       | WHAM / 3D Pose   |      | Data Alignment   |      | VLM / CLIP        |
| offline_processor |  -->  | Skeleton         |  --> | (DTW Sync)       |  --> | Sarcopenia        |
| (Depth + Body     |       | Extraction       |      |                  |      | Classification    |
|  Tracking)        |       |                  |      | [Placeholder]    |      | [Placeholder]     |
+-------------------+       +------------------+      +------------------+      +-------------------+
   Default: ON                 Default: ON              Default: ON              Default: OFF
```

Users can select exactly which stages to run:
- **Mode (a)**: "Run up to Stage N" -- e.g., input `2` to run Stage 1 and 2 only.
- **Mode (b)**: Individually toggle each stage on/off.

Stage 4 (VLM / CLIP) is **disabled by default** because it is highly time-consuming.

---

## Architecture

```
batch_process.py
|
+-- Utilities
|   +-- Terminal output (print_header, print_status, prompt_*)
|   +-- Path conversion (to_windows_path, to_linux_path, normalize_path)
|   +-- Error logging (init_error_logger, log_error)
|   +-- Command executor (run_command) with output_mode support
|
+-- Config Manager
|   +-- load_config() / save_config()
|   +-- ensure_config() -- first-run wizard + validation + skip memory
|
+-- ProcessingModule (ABC)
|   +-- module_id, display_name, description
|   +-- requires_config -> bool
|   +-- path_style -> "linux" | "windows"
|   +-- output_mode -> "stream" | "passthrough" | "summary"
|   +-- setup_config() -> dict
|   +-- validate_config(cfg) -> (bool, str)
|   +-- prompt_options() -> dict
|   +-- process(video_path, subject_output_dir, module_cfg, options) -> dict
|
+-- Stage 1: KinectModule         (path_style=windows, output_mode=summary)
+-- Stage 2: WhamModule           (path_style=linux,   output_mode=passthrough)
+-- Stage 3: DataAlignmentModule  (placeholder, requires_config=False)
+-- Stage 4: CLIPClassificationModule (placeholder, requires_config=False)
|
+-- PIPELINE_STAGES  -- ordered list of (stage_num, name, module, default_on)
+-- select_pipeline_stages() -- interactive stage selection menu
+-- main() -- CLI entry point & orchestration
```

### ProcessingModule Interface

| Property / Method    | Purpose                                                           |
|----------------------|-------------------------------------------------------------------|
| `module_id`          | Unique key for `config.json` and output directory naming          |
| `requires_config`    | Whether the module needs path setup (default: `True`)             |
| `path_style`         | `"linux"` or `"windows"` -- main loop auto-converts paths        |
| `output_mode`        | `"stream"`, `"passthrough"`, or `"summary"` -- controls terminal output |
| `setup_config()`     | Interactive first-time path setup                                 |
| `validate_config()`  | Check if saved config is still valid (warns, does not block)      |
| `prompt_options()`   | Ask for per-run options (e.g., `--visualize`)                     |
| `process()`          | Execute the pipeline on a single video                            |

---

## Prerequisites

| Component               | Requirement                                                        |
|--------------------------|--------------------------------------------------------------------|
| OS                       | WSL2 (Ubuntu) on Windows 10/11                                    |
| Python                   | 3.8+, inside a Conda environment                                  |
| WHAM (optional)          | Cloned and set up in the WSL filesystem                           |
| Azure Kinect SDK         | Installed on the **Windows** side, `offline_processor.exe` accessible |
| wslpath                  | Pre-installed on all WSL distributions (used for path conversion) |

---

## Installation

No installation required. Clone the repository:

```bash
git clone https://github.com/<your-username>/2D_2_3D.git
cd 2D_2_3D
```

---

## Quick Start

**Option A: From WSL terminal**
```bash
conda activate wham
cd /mnt/d/2D_2_3D/
python batch_process.py
```

**Option B: From Windows desktop**

Double-click `launch.bat`. Edit the file to match your WSL distro name and Conda environment:
```bat
wsl -d Ubuntu -- bash -ic "conda activate wham && cd /mnt/d/2D_2_3D && python batch_process.py"
```

---

## Configuration

### First Run

On the first run, `config.json` does not exist. The script enters setup mode and asks for each module's paths. You may skip modules you don't need -- they will be remembered as skipped and won't be asked again.

```
================================================================
  首次執行 -- 初始設定
================================================================
  偵測到尚未建立設定檔，將引導您完成各模組的路徑設定。

  是否現在設定 Azure Kinect offline_processor？ [Y/n]:
  是否現在設定 WHAM (3D 骨架擷取)？ [Y/n]:
```

Placeholder modules (Stage 3, 4) do not require configuration and are skipped automatically.

### Generated `config.json`

```json
{
  "kinect": {
    "exe_path": "/mnt/d/Azure Kinect Build/bin/Release/offline_processor.exe"
  },
  "wham": {
    "wham_dir": "/home/user/WHAM",
    "entry_script": "demo.py"
  }
}
```

Skipped modules are stored as `"_skipped"` and will not prompt again unless you use `--reconfig`.

### Re-configuration

```bash
# Re-configure ALL modules
python batch_process.py --reconfig

# Re-configure only the kinect module
python batch_process.py --reconfig kinect

# Re-configure only WHAM
python batch_process.py --reconfig wham
```

### Config Validation

On each launch, saved paths are validated. If invalid, a warning is printed but **the script does not block** -- you can still run other modules:

```
[WARN] 模組「WHAM (3D 骨架擷取)」設定可能無效: WHAM 目錄不存在: /home/user/WHAM
[WARN] 如需修正，請執行: python batch_process.py --reconfig wham
```

---

## Usage

### Step-by-step Walkthrough

1. **Load configuration** from `config.json` (or run setup if missing).
2. **Prompt for the source directory** -- accepts both Windows and Linux paths.
3. **Prompt for the output root directory** (default: `<source>/Output/`).
4. **Scan and list** all `.mkv` / `.mp4` files found.
5. **Present the pipeline stage menu**:
   - Choose mode (a) "run up to Stage N" or mode (b) "toggle each stage".
   - Per-stage options are prompted (e.g., WHAM `--visualize`).
   - Stage 4 defaults to OFF.
6. **Show a confirmation summary** before starting.
7. **Execute** each selected stage on every video, with per-video error isolation.
8. **Display a results summary table** with per-subject, per-stage status.

### Example Session

```
================================================================
  步態分析研究管線 -- 批次處理工具
================================================================

  請輸入影片來源資料夾路徑 (Windows 或 Linux 路徑皆可): D:\Gait\Trial_01
  請輸入輸出根目錄路徑 [/mnt/d/Gait/Trial_01/Output]:

  掃描: /mnt/d/Gait/Trial_01
  找到 3 個影片:

      1. Patient_001.mkv                                       1024.3 MB
      2. Patient_002.mkv                                        987.6 MB
      3. Patient_003.mkv                                       1102.1 MB

----------------------------------------------------------------
  研究管線階段:

    Stage 1: Kinect 深度/骨架擷取                   [可用]  (預設開啟)
    Stage 2: WHAM / 3D Pose 擷取                    [可用]  (預設開啟)
    Stage 3: Data Alignment (DTW 對齊)              [可用]  (預設開啟)
    Stage 4: VLM / CLIP 分類                        [可用]  (預設關閉)

  請選擇 (a/b) [a]: a
  執行到第幾階段？(1~4) [2]: 2

  確認開始？ [Y/n]: y
```

### Command-Line Arguments

| Argument                      | Description                          |
|-------------------------------|--------------------------------------|
| (none)                        | Normal execution                     |
| `--reconfig`                  | Re-configure all modules             |
| `--reconfig wham`             | Re-configure WHAM only               |
| `--reconfig kinect`           | Re-configure Kinect only             |
| `--reconfig wham kinect`      | Re-configure specified modules       |
| `-h`, `--help`                | Show help message                    |

---

## Output Structure

All outputs are organized by **subject (video filename without extension)**, not by algorithm:

```
Output/
+-- error.log                          # Unified error log for the entire batch
+-- Patient_001/
|   +-- kinect/                        # Stage 1 output
|   |   +-- (offline_processor results)
|   +-- wham/                          # Stage 2 output
|   |   +-- (WHAM 3D skeleton data)
|   +-- alignment/                     # Stage 3 output (placeholder)
|   +-- clip/                          # Stage 4 output (placeholder)
+-- Patient_002/
|   +-- kinect/
|   +-- wham/
|   +-- ...
```

---

## Error Handling & Logging

### Dual Error Capture

The system captures **both** types of failures:

1. **Subprocess failures** -- when a tool exits with non-zero return code (e.g., `offline_processor.exe` returns error 1). The return code, command, and full output are logged.
2. **Python exceptions** -- when an unexpected error occurs (e.g., `FileNotFoundError`, `UnicodeDecodeError`). The full traceback is logged.

### Per-Video Isolation

Each video's processing is wrapped in `try/except`. If a module fails on a specific video:

1. The error is caught -- **the batch does not crash**.
2. Details are written to `error.log` in the output root directory.
3. A brief summary is printed to the terminal.
4. Processing continues to the next video/stage.

### `error.log` Format

```
[2026-04-04 14:38:21,382] ERROR
模組: Azure Kinect offline_processor
影片: /mnt/d/Gait/Trial_01/Patient_002.mkv
類型: 子程序失敗
回傳碼: 1
指令: /mnt/d/Azure Kinect Build/bin/Release/offline_processor.exe ...
輸出:
(full subprocess output captured here)
```

### Summary Table

```
================================================================
  處理結果摘要
================================================================
  狀態    階段      模組                          受試者                    耗時
----------------------------------------------------------------
  [ OK ]  S1        Azure Kinect offline_proc...  Patient_001              45.2s
  [ OK ]  S2        WHAM (3D 骨架擷取)             Patient_001             120.3s
  [FAIL]  S2        WHAM (3D 骨架擷取)             Patient_002               0.0s
----------------------------------------------------------------
  合計: 3 項  |  成功: 2  |  失敗: 1  |  總耗時: 165.4 秒
  [WARN] 共 1 個例外已記錄至 .../Output/error.log
```

---

## Cross-System Path Handling

The script runs in WSL2 but interacts with both Linux and Windows tools. Path conversion is handled automatically at multiple levels:

### Input Layer

`normalize_path()` converts any user input to Linux format:
- `D:\Gait\Trial_01` -> `/mnt/d/Gait/Trial_01`
- `/mnt/d/Gait/Trial_01` -> unchanged
- Quotes are automatically stripped (e.g., `"D:\path"` -> `D:\path`)

### Module Layer

Each module declares `path_style`:

| Module           | `path_style` | Receives paths like             |
|------------------|--------------|---------------------------------|
| WhamModule       | `"linux"`    | `/mnt/d/Gait/Patient_001.mkv`  |
| KinectModule     | `"windows"`  | `D:\Gait\Patient_001.mkv`      |
| (default)        | `"linux"`    | Linux format                    |

The main loop converts `video_path` and `subject_output_dir` automatically before passing them to `process()`. Module authors do not need to handle path conversion.

### Execution Layer

- **Linux-native tools** (WHAM): called via `shell=True` with Linux paths.
- **Windows executables** (Kinect): called via WSL interop -- the `.exe` is invoked using its Linux path (`/mnt/d/...`), but receives Windows-format arguments. Uses `subprocess.Popen([exe, arg1, arg2])` (no shell) to avoid quoting issues.

---

## Output Mode Control

Each module declares an `output_mode` property that controls how subprocess output is displayed:

| Mode            | Behavior                                                              | Use Case                  |
|-----------------|-----------------------------------------------------------------------|---------------------------|
| `"stream"`      | Print each line as it arrives (default)                               | General tools             |
| `"passthrough"` | Don't capture stdout; let the subprocess control the terminal directly | Tools with progress bars (WHAM) |
| `"summary"`     | Capture all output but display only one updating status line via `\r` | Verbose tools (Kinect frame-by-frame) |

- **WHAM** uses `passthrough` -- its progress bar renders natively in the terminal.
- **Kinect** uses `summary` -- thousands of frame lines are condensed to: `[1523 行] Processing frame 1523...`

In `passthrough` mode, subprocess output is not captured for `error.log` (only the return code is logged). In `summary` mode, all output is captured and available for error logging.

---

## Adding a New Module

To add a new processing pipeline (e.g., replacing WHAM with MotionBERT):

### Step 1: Create the Module Class

```python
class MotionBertModule(ProcessingModule):

    @property
    def module_id(self):
        return "motionbert"

    @property
    def display_name(self):
        return "MotionBERT (3D Pose)"

    @property
    def description(self):
        return "使用 MotionBERT 進行 3D 姿態估計"

    @property
    def output_mode(self):
        return "passthrough"  # MotionBERT has its own progress bar

    def setup_config(self):
        print(f"\n  -- {self.display_name} 設定 --")
        model_dir = prompt_input("MotionBERT 根目錄路徑")
        return {"model_dir": model_dir}

    def validate_config(self, cfg):
        d = cfg.get("model_dir", "")
        if not d or not os.path.isdir(d):
            return False, f"目錄不存在: {d}"
        return True, ""

    def process(self, video_path, subject_output_dir, module_cfg, options):
        model_dir = module_cfg["model_dir"]
        cmd = f"cd \"{model_dir}\" && python infer.py --video \"{video_path}\" --output \"{subject_output_dir}\""
        success, elapsed, rc, output = run_command(
            cmd, f"MotionBERT -> {get_subject_name(video_path)}",
            output_mode=self.output_mode
        )
        return {"success": success, "elapsed": elapsed,
                "return_code": rc, "cmd": cmd, "output": output}
```

### Step 2: Register in `PIPELINE_STAGES`

```python
PIPELINE_STAGES = [
    (1, "Kinect 深度/骨架擷取",        KinectModule(),            True),
    (2, "MotionBERT / 3D Pose 擷取",   MotionBertModule(),        True),   # replaced WHAM
    (3, "Data Alignment (DTW 對齊)",    DataAlignmentModule(),     True),
    (4, "VLM / CLIP 分類",             CLIPClassificationModule(), False),
]
```

### Step 3: Run

```bash
python batch_process.py
# The script will detect the new unconfigured module and prompt you to set it up.
```

No other code changes required. The config manager, pipeline selector, error logger, path converter, and output structure all adapt automatically.

---

## FAQ

### Q: What if WHAM is not installed?

Skip it during setup (answer "n"). It will be marked as `"_skipped"` in `config.json` and won't prompt again. Use `--reconfig wham` later when ready.

### Q: Can I run only Stage 2 without Stage 1?

Yes. In mode (b) of the stage selector, toggle each stage individually. The pipeline does not enforce dependencies.

### Q: What if a video is corrupted and causes WHAM to crash?

The error is caught, logged to `error.log`, and the batch continues. The failure appears in the summary table.

### Q: Can I edit `config.json` manually?

Yes. It is a standard JSON file. Ensure the structure matches what `validate_config()` expects for each module.

### Q: What video formats are supported?

By default: `.mkv` and `.mp4`. Modify the `VIDEO_EXTENSIONS` tuple near the top of the script to add more.

### Q: The script keeps asking me to configure a module I don't have.

This was fixed. Skipped modules are stored as `"_skipped"` in config. If you have an old config, re-run with `--reconfig` or manually set the module's value to `"_skipped"` in `config.json`.

### Q: How do I implement the placeholder modules?

Replace the placeholder `process()` body with your actual logic. For Data Alignment (Stage 3), implement DTW between the Kinect and WHAM outputs found in the sibling directories (`../kinect/` and `../wham/`). For CLIP (Stage 4), load the aligned features and run your VLM classifier.
