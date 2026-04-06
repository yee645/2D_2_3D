#!/usr/bin/env python3
"""
步態分析研究管線 -- 批次處理工具
==================================
在 WSL2 (Ubuntu) Conda 環境中執行。
以模組化、分階段架構對步態測試影片批次執行多種處理管線。

管線階段:
    Stage 1: Azure Kinect offline_processor（深度 + 骨架）
    Stage 2: WHAM / 3D Pose（3D 骨架擷取）
    Stage 3: Data Alignment（DTW 資料對齊，預留）
    Stage 4: VLM Classification（CLIP 肌少症分類，預留）

用法:
    python batch_process.py                        # 一般執行
    python batch_process.py --reconfig             # 重新設定所有模組路徑
    python batch_process.py --reconfig wham kinect # 僅重設指定模組
"""

import os
import sys
import abc
import glob
import json
import time
import logging
import argparse
import datetime
import traceback
import subprocess

# ============================================================
# 常數
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(SCRIPT_DIR, "config.json")
VIDEO_EXTENSIONS = (".mkv", ".mp4")
TERM_WIDTH = 64


# ============================================================
# 終端輸出工具
# ============================================================
def print_header(title):
    print()
    print("=" * TERM_WIDTH)
    print(f"  {title}")
    print("=" * TERM_WIDTH)


def print_divider(char="-"):
    print(char * TERM_WIDTH)


def print_status(tag, msg, indent=2):
    """格式化狀態訊息，tag 如 INFO, OK, FAIL, RUN 等"""
    pad = " " * indent
    print(f"{pad}[{tag}] {msg}")


def prompt_yes_no(question, default="y"):
    """互動式 y/n 提示"""
    hint = "[Y/n]" if default == "y" else "[y/N]"
    while True:
        ans = input(f"  {question} {hint}: ").strip().lower()
        if ans == "":
            return default == "y"
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        print("    -> 請輸入 y 或 n")


def prompt_input(question, default=None, validator=None):
    """
    通用輸入提示。
    validator: callable，接收輸入字串，回傳 (是否合法, 錯誤訊息)。
    """
    hint = f" [{default}]" if default else ""
    while True:
        ans = input(f"  {question}{hint}: ").strip()
        # 去除使用者貼上路徑時可能夾帶的引號
        ans = ans.strip("\"'")
        if ans == "" and default is not None:
            ans = default
        if ans == "":
            print("    -> 不可為空，請重新輸入")
            continue
        if validator:
            ok, err = validator(ans)
            if not ok:
                print(f"    -> {err}")
                continue
        return ans


def progress_display(current, total, label=""):
    """顯示進度文字（非覆蓋式，避免日誌混亂）"""
    bar_len = 25
    frac = current / total if total > 0 else 1.0
    filled = int(bar_len * frac)
    bar = "#" * filled + "-" * (bar_len - filled)
    print(f"  [{bar}] {current}/{total}  {label}")


# ============================================================
# 錯誤日誌
# ============================================================
_error_logger = None


def init_error_logger(output_dir):
    """
    初始化 error.log 記錄器。
    日誌檔位於輸出根目錄下。
    """
    global _error_logger
    log_path = os.path.join(output_dir, "error.log")

    _error_logger = logging.getLogger("batch_process_error")
    _error_logger.setLevel(logging.ERROR)
    # 避免重複加入 handler（如重複呼叫時）
    _error_logger.handlers.clear()

    handler = logging.FileHandler(log_path, encoding="utf-8")
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s\n%(message)s\n"
    )
    handler.setFormatter(formatter)
    _error_logger.addHandler(handler)

    print_status("INFO", f"錯誤日誌: {log_path}")
    return log_path


def log_error(module_name, video_path, exception=None,
              return_code=None, cmd=None, stderr_output=None):
    """
    將單次處理失敗的完整資訊寫入 error.log。
    支援兩種情境：
      1. Python 例外 (exception != None)
      2. 子程序非零回傳碼 (return_code != None)
    """
    lines = [
        f"模組: {module_name}",
        f"影片: {video_path}",
    ]

    if exception is not None:
        tb_str = traceback.format_exc()
        lines.append(f"類型: Python 例外")
        lines.append(f"例外: {type(exception).__name__}: {exception}")
        lines.append(f"Traceback:\n{tb_str}")
        print_status("ERR", f"{type(exception).__name__}: {exception}")
    else:
        lines.append(f"類型: 子程序失敗")
        lines.append(f"回傳碼: {return_code}")
        if cmd:
            lines.append(f"指令: {cmd}")
        if stderr_output:
            lines.append(f"輸出:\n{stderr_output}")
        print_status("ERR", f"子程序回傳碼: {return_code}")

    msg = "\n".join(lines)
    if _error_logger:
        _error_logger.error(msg)
    print_status("ERR", "詳細資訊已寫入 error.log")


# ============================================================
# 路徑工具
# ============================================================
def _is_windows_path(path):
    """判斷路徑是否為 Windows 格式（如 D:\\Foo 或 D:/Foo）"""
    if len(path) >= 2 and path[1] == ":":
        return True
    if "\\" in path and not path.startswith("/"):
        return True
    return False


def to_windows_path(linux_path):
    """
    透過 wslpath -w 將 Linux 路徑轉為 Windows 路徑。
    若輸入已是 Windows 格式則直接回傳。
    若 wslpath 不可用，以回退邏輯處理 /mnt/X/... 格式。
    """
    if _is_windows_path(linux_path):
        return linux_path

    try:
        result = subprocess.run(
            ["wslpath", "-w", linux_path],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # 回退：手動轉換 /mnt/<drive>/... -> <DRIVE>:\...
    if linux_path.startswith("/mnt/"):
        parts = linux_path.split("/")
        drive = parts[2].upper()
        rest = "\\".join(parts[3:])
        return f"{drive}:\\{rest}"

    return linux_path


def to_linux_path(win_path):
    """
    透過 wslpath -u 將 Windows 路徑轉為 Linux 路徑。
    若輸入已是 Linux 格式則直接回傳。
    若 wslpath 不可用，以回退邏輯處理。
    """
    if win_path.startswith("/"):
        return win_path

    try:
        result = subprocess.run(
            ["wslpath", "-u", win_path],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # 回退：D:\Foo\Bar -> /mnt/d/Foo/Bar
    if len(win_path) >= 2 and win_path[1] == ":":
        drive = win_path[0].lower()
        rest = win_path[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"

    return win_path


def normalize_path(path):
    """
    統一將任何格式的路徑轉為 Linux 格式（WSL 內部使用）。
    接受 Windows 路徑 (D:\\Foo)、Linux 路徑 (/mnt/d/Foo) 或混合格式。
    """
    path = path.strip()
    path = os.path.expanduser(os.path.expandvars(path))
    if _is_windows_path(path):
        path = to_linux_path(path)
    return os.path.abspath(path)


def get_subject_name(video_path):
    """從影片完整路徑取得受試者名稱（檔名去除副檔名）"""
    return os.path.splitext(os.path.basename(video_path))[0]


def ensure_dir(path):
    """確保目錄存在，不存在則建立"""
    os.makedirs(path, exist_ok=True)
    return path


# ============================================================
# 指令執行器
# ============================================================
def run_command(cmd, description="", output_mode="stream"):
    """
    執行 shell 指令。
    output_mode:
      - "stream":      逐行印出 stdout（預設，適合一般工具）
      - "passthrough":  不捕捉 stdout，讓子程序直接控制終端
                        （適合有進度條/動態輸出的工具如 WHAM）
      - "summary":      靜默執行，僅顯示最後一行摘要
                        （適合輸出極多的工具如 Kinect 逐幀輸出）
    回傳 (成功: bool, 耗時: float, 回傳碼: int|None, 輸出: str)。
    """
    print()
    print_status("RUN", description)
    print_status("CMD", cmd)
    print_divider(".")

    start = time.time()

    try:
        if output_mode == "passthrough":
            # 不捕捉 stdout/stderr，讓子程序直接寫入終端
            # 進度條、色彩等終端控制碼都能正常渲染
            proc = subprocess.Popen(cmd, shell=True)
            proc.wait()
            elapsed = time.time() - start
            # passthrough 模式無法擷取輸出，僅記錄回傳碼
            output_text = f"(passthrough 模式，輸出未擷取)"
            if proc.returncode == 0:
                print_status("OK", f"完成，耗時 {elapsed:.1f} 秒")
                return True, elapsed, 0, output_text
            else:
                print_status("FAIL", f"回傳碼 {proc.returncode}，耗時 {elapsed:.1f} 秒")
                return False, elapsed, proc.returncode, output_text

        # stream 與 summary 都擷取 stdout
        output_lines = []
        last_line = ""
        proc = subprocess.Popen(
            cmd, shell=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
            encoding="utf-8", errors="replace",
        )

        if output_mode == "summary":
            # 靜默累積，用 \r 覆蓋顯示最新一行
            line_count = 0
            for line in proc.stdout:
                output_lines.append(line)
                last_line = line.rstrip()
                line_count += 1
                # 每行覆蓋更新，不換行
                print(f"\r    [{line_count} 行] {last_line[:60]}", end="", flush=True)
            print()  # 結束覆蓋行
        else:
            # stream: 逐行印出
            for line in proc.stdout:
                print(f"    {line}", end="")
                output_lines.append(line)

        proc.wait()
        elapsed = time.time() - start
        output_text = "".join(output_lines)

        if proc.returncode == 0:
            print_status("OK", f"完成，耗時 {elapsed:.1f} 秒")
            return True, elapsed, 0, output_text
        else:
            print_status("FAIL", f"回傳碼 {proc.returncode}，耗時 {elapsed:.1f} 秒")
            return False, elapsed, proc.returncode, output_text

    except Exception as e:
        elapsed = time.time() - start
        print_status("ERR", str(e))
        return False, elapsed, None, str(e)


# ============================================================
# 設定檔管理
# ============================================================
def load_config():
    """讀取 config.json，若不存在則回傳空 dict"""
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_config(cfg):
    """寫入 config.json"""
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print_status("INFO", f"設定已儲存至 {CONFIG_PATH}")


# ============================================================
# 處理模組基底類別
# ============================================================
class ProcessingModule(abc.ABC):
    """
    所有處理模組的抽象基底類別。
    新增模組時，繼承此類別並實作所有抽象方法，
    再將實例加入 PIPELINE_STAGES 對應階段即可。
    """

    @property
    @abc.abstractmethod
    def module_id(self) -> str:
        """模組唯一識別碼，用於 config.json 的 key"""
        ...

    @property
    @abc.abstractmethod
    def display_name(self) -> str:
        """顯示於選單的名稱"""
        ...

    @property
    @abc.abstractmethod
    def description(self) -> str:
        """模組功能簡述"""
        ...

    @property
    def requires_config(self) -> bool:
        """此模組是否需要外部路徑設定。預留模組可回傳 False。"""
        return True

    @property
    def path_style(self) -> str:
        """
        此模組需要的路徑格式。
        - "linux": Linux 原生路徑（預設，適用 WSL 內的工具如 WHAM）
        - "windows": Windows 路徑（適用 Windows .exe 如 offline_processor）
        主迴圈會根據此屬性自動轉換 video_path 與 subject_output_dir。
        """
        return "linux"

    @property
    def output_mode(self) -> str:
        """
        子程序輸出的顯示模式（供 run_command 使用）。
        - "stream":      逐行印出（預設）
        - "passthrough":  不捕捉，讓子程序直接控制終端（適合有進度條的工具）
        - "summary":      靜默執行，僅覆蓋顯示最新一行（適合輸出極多的工具）
        """
        return "stream"

    # ---- 設定相關 ----

    def setup_config(self) -> dict:
        """
        互動式引導使用者輸入此模組所需的設定值。
        回傳 dict，將被存入 config.json[module_id]。
        不需要設定的模組可維持預設實作（回傳空 dict）。
        """
        return {}

    def validate_config(self, cfg: dict) -> tuple:
        """
        驗證已載入的設定是否完整且可用。
        回傳 (是否合法: bool, 錯誤訊息: str)。
        不需要設定的模組可維持預設實作（永遠通過）。
        """
        return True, ""

    # ---- 執行選項 ----

    def prompt_options(self) -> dict:
        """
        執行前詢問此模組的額外選項（如 --visualize）。
        回傳選項 dict，預設為空。
        """
        return {}

    # ---- 執行 ----

    @abc.abstractmethod
    def process(self, video_path: str, subject_output_dir: str,
                module_cfg: dict, options: dict) -> dict:
        """
        對單一影片執行處理。
        - video_path: 影片路徑，已根據 path_style 屬性自動轉換格式
          （"linux" -> /mnt/d/...，"windows" -> D:\\...）。
        - subject_output_dir: 該受試者的模組專屬輸出目錄，同樣已自動轉換，
          格式為 <output_root>/<subject_name>/<module_id>/。
        - module_cfg: 此模組在 config.json 中的設定。
        - options: prompt_options() 的回傳值。
        回傳 dict，包含:
          success (bool): 是否成功
          elapsed (float): 耗時秒數
          return_code (int|None): 子程序回傳碼（僅限使用 run_command 的模組）
          cmd (str|None): 執行的指令
          output (str|None): 子程序輸出
        """
        ...


# ============================================================
# 模組實作：Stage 1 -- Azure Kinect offline_processor
# ============================================================
class KinectModule(ProcessingModule):

    @property
    def module_id(self):
        return "kinect"

    @property
    def display_name(self):
        return "Azure Kinect offline_processor"

    @property
    def description(self):
        return "使用 Azure Kinect SDK 處理深度與骨架資料"

    @property
    def path_style(self):
        # Windows 執行檔，需要 Windows 路徑
        return "windows"

    @property
    def output_mode(self):
        # 逐幀輸出量極大，僅顯示摘要行
        return "summary"

    def setup_config(self):
        print(f"\n  -- {self.display_name} 設定 --")
        print("  請輸入 offline_processor.exe 的完整路徑。")
        print("  可使用 Windows 路徑或 Linux 路徑皆可（會自動轉換）。")
        print("  範例: C:\\Program Files\\Azure Kinect SDK v1.4.1\\tools\\offline_processor.exe")
        print("  範例: /mnt/c/Program Files/Azure Kinect SDK v1.4.1/tools/offline_processor.exe")

        exe_path = prompt_input("offline_processor.exe 路徑")

        # 統一儲存為 Linux 路徑以利後續判斷
        if _is_windows_path(exe_path):
            exe_path = to_linux_path(exe_path)

        return {"exe_path": exe_path}

    def validate_config(self, cfg):
        exe_path = cfg.get("exe_path", "")
        if not exe_path:
            return False, "exe_path 未設定"
        # 在 WSL 中，Windows .exe 檔可能無法用 os.path.isfile 偵測
        # 因此僅做基本格式檢查
        if not exe_path.strip():
            return False, "exe_path 為空白"
        return True, ""

    def process(self, video_path, subject_output_dir, module_cfg, options):
        # WSL 可直接用 Linux 路徑呼叫 .exe（WSL interop），
        # 只有傳給 .exe 的參數需要 Windows 路徑（已由主迴圈轉換）。
        exe_linux = module_cfg["exe_path"]

        label = f"offline_processor -> {os.path.splitext(os.path.basename(video_path))[0]}"
        cmd_display = f"{exe_linux} \"{video_path}\" \"{subject_output_dir}\""

        print()
        print_status("RUN", label)
        print_status("CMD", cmd_display)
        print_divider(".")

        output_lines = []
        start = time.time()
        try:
            # 使用 list 形式 + shell=False，避免 shell 解析引號/反斜線問題
            proc = subprocess.Popen(
                [exe_linux, video_path, subject_output_dir],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
                encoding="utf-8", errors="replace",
            )
            # summary 模式：用 \r 覆蓋顯示最新狀態，不逐行灌滿終端
            line_count = 0
            for line in proc.stdout:
                output_lines.append(line)
                line_count += 1
                print(f"\r    [{line_count} 行] {line.rstrip()[:60]}", end="", flush=True)
            print()  # 結束覆蓋行

            proc.wait()
            elapsed = time.time() - start
            output_text = "".join(output_lines)

            if proc.returncode == 0:
                print_status("OK", f"完成，共 {line_count} 行輸出，耗時 {elapsed:.1f} 秒")
                return {"success": True, "elapsed": elapsed,
                        "return_code": 0, "cmd": cmd_display, "output": output_text}
            else:
                print_status("FAIL", f"回傳碼 {proc.returncode}，耗時 {elapsed:.1f} 秒")
                return {"success": False, "elapsed": elapsed,
                        "return_code": proc.returncode, "cmd": cmd_display, "output": output_text}

        except Exception as e:
            elapsed = time.time() - start
            print_status("ERR", str(e))
            return {"success": False, "elapsed": elapsed,
                    "return_code": None, "cmd": cmd_display, "output": str(e)}


# ============================================================
# 模組實作：Stage 2 -- WHAM (3D 骨架擷取)
# ============================================================
class WhamModule(ProcessingModule):

    @property
    def module_id(self):
        return "wham"

    @property
    def display_name(self):
        return "WHAM (3D 骨架擷取)"

    @property
    def description(self):
        return "使用 WHAM 從影片中擷取 3D 人體骨架資料"

    @property
    def output_mode(self):
        # WHAM 有自己的進度條，需要直接控制終端才能正常渲染
        return "passthrough"

    def setup_config(self):
        print(f"\n  -- {self.display_name} 設定 --")
        print("  WHAM 需要指定其根目錄路徑（包含 demo.py 的資料夾）。")
        print("  範例: /home/user/WHAM")

        wham_dir = prompt_input(
            "WHAM 根目錄路徑 (Linux 路徑)",
            validator=lambda p: (
                os.path.isdir(os.path.expanduser(p)),
                f"找不到資料夾: {p}"
            ),
        )
        wham_dir = os.path.expanduser(wham_dir)

        # 進入點腳本，預設為 demo.py，可自訂
        entry_script = prompt_input(
            "WHAM 進入點腳本名稱",
            default="demo.py",
        )

        return {
            "wham_dir": wham_dir,
            "entry_script": entry_script,
        }

    def validate_config(self, cfg):
        wham_dir = cfg.get("wham_dir", "")
        entry = cfg.get("entry_script", "demo.py")
        if not wham_dir:
            return False, "wham_dir 未設定"
        if not os.path.isdir(wham_dir):
            return False, f"WHAM 目錄不存在: {wham_dir}"
        script_path = os.path.join(wham_dir, entry)
        if not os.path.isfile(script_path):
            return False, f"找不到進入點腳本: {script_path}"
        return True, ""

    def prompt_options(self):
        vis = prompt_yes_no("啟用 WHAM --visualize（輸出視覺化影片）？", default="n")
        return {"visualize": vis}

    def process(self, video_path, subject_output_dir, module_cfg, options):
        wham_dir = module_cfg["wham_dir"]
        entry = module_cfg.get("entry_script", "demo.py")
        script_path = os.path.join(wham_dir, entry)

        # 組裝指令：先 cd 到 WHAM 目錄再執行，確保相對路徑正確
        # WHAM demo.py 的參數為 --video 和 --output_pth
        cmd = (
            f"cd \"{wham_dir}\" && "
            f"python \"{script_path}\" "
            f"--video \"{video_path}\" "
            f"--output_pth \"{subject_output_dir}\""
        )
        if options.get("visualize"):
            cmd += " --visualize"

        label = f"WHAM -> {get_subject_name(video_path)}"
        if options.get("visualize"):
            label += " (+visualize)"
        success, elapsed, rc, output = run_command(
            cmd, description=label, output_mode=self.output_mode
        )
        return {"success": success, "elapsed": elapsed,
                "return_code": rc, "cmd": cmd, "output": output}


# ============================================================
# 模組實作：Stage 3 -- Data Alignment（預留）
# ============================================================
class DataAlignmentModule(ProcessingModule):
    """
    資料對齊模組（預留）。
    未來將實作 Dynamic Time Warping (DTW)，
    用於同步 WHAM 與 Kinect 產出的骨架時間序列。
    """

    @property
    def module_id(self):
        return "alignment"

    @property
    def display_name(self):
        return "Data Alignment (DTW)"

    @property
    def description(self):
        return "對齊 WHAM 與 Kinect 骨架資料的時間序列（預留）"

    @property
    def requires_config(self):
        return False

    def process(self, video_path, subject_output_dir, module_cfg, options):
        subject = get_subject_name(video_path)
        start = time.time()

        print()
        print_status("RUN", f"Data Alignment -> {subject}")
        print_divider(".")
        print(f"    Aligning WHAM and Kinect data for {subject}...")
        print(f"    [預留] DTW 演算法尚未實作，此階段目前僅為佔位。")
        print(f"    輸出目錄: {subject_output_dir}")

        elapsed = time.time() - start
        print_status("OK", f"完成（預留），耗時 {elapsed:.1f} 秒")
        return {"success": True, "elapsed": elapsed,
                "return_code": None, "cmd": None, "output": None}


# ============================================================
# 模組實作：Stage 4 -- VLM Classification（預留）
# ============================================================
class CLIPClassificationModule(ProcessingModule):
    """
    VLM 分類模組（預留）。
    未來將實作以 CLIP 等 Vision-Language Model
    對 3D 骨架特徵進行肌少症分類。
    """

    @property
    def module_id(self):
        return "clip"

    @property
    def display_name(self):
        return "VLM / CLIP Classification"

    @property
    def description(self):
        return "使用 CLIP 進行肌少症步態分類（預留）"

    @property
    def requires_config(self):
        return False

    def process(self, video_path, subject_output_dir, module_cfg, options):
        subject = get_subject_name(video_path)
        start = time.time()

        print()
        print_status("RUN", f"CLIP Classification -> {subject}")
        print_divider(".")
        print(f"    Running CLIP classification for {subject}...")
        print(f"    [預留] VLM 分類器尚未實作，此階段目前僅為佔位。")
        print(f"    輸出目錄: {subject_output_dir}")

        elapsed = time.time() - start
        print_status("OK", f"完成（預留），耗時 {elapsed:.1f} 秒")
        return {"success": True, "elapsed": elapsed,
                "return_code": None, "cmd": None, "output": None}


# ============================================================
# 管線階段定義
# ============================================================
# 每個階段為 (階段編號, 階段名稱, 模組實例, 預設是否啟用)
# 順序即為執行順序，不可跳過前置階段的邏輯已在選單中體現。
PIPELINE_STAGES = [
    (1, "Kinect 深度/骨架擷取",        KinectModule(),            True),
    (2, "WHAM / 3D Pose 擷取",         WhamModule(),              True),
    (3, "Data Alignment (DTW 對齊)",    DataAlignmentModule(),     True),
    (4, "VLM / CLIP 分類",             CLIPClassificationModule(), False),
]

# 從 PIPELINE_STAGES 導出扁平的模組清單（供設定管理使用）
ALL_MODULES = [mod for (_, _, mod, _) in PIPELINE_STAGES]


# ============================================================
# 影片掃描
# ============================================================
def scan_videos(directory):
    """掃描目錄下的影片檔（非遞迴），回傳排序後的絕對路徑清單"""
    videos = []
    for ext in VIDEO_EXTENSIONS:
        videos.extend(glob.glob(os.path.join(directory, f"*{ext}")))
    return sorted(set(os.path.abspath(v) for v in videos))


# ============================================================
# 設定流程
# ============================================================
def ensure_config(reconfig_modules=None):
    """
    確保 config.json 存在且所有需要設定的模組皆已設定。
    - reconfig_modules: None 表示不強制重設；
      list（可能為空）表示 --reconfig 被觸發，空清單=全部重設。
    回傳完整 config dict。
    """
    cfg = load_config()
    first_run = not os.path.isfile(CONFIG_PATH)

    if first_run:
        print_header("首次執行 -- 初始設定")
        print("  偵測到尚未建立設定檔，將引導您完成各模組的路徑設定。")
        print("  之後可用 --reconfig 重新設定。")

    need_save = False

    for mod in ALL_MODULES:
        mid = mod.module_id

        # 不需要設定的模組直接跳過
        if not mod.requires_config:
            continue

        # 判斷是否需要強制重設此模組
        force = False
        if reconfig_modules is not None:
            if len(reconfig_modules) == 0 or mid in reconfig_modules:
                force = True

        existing = cfg.get(mid)

        if force:
            cfg[mid] = mod.setup_config()
            need_save = True
        elif existing is None:
            # 從未見過此模組，詢問一次
            if first_run:
                want = prompt_yes_no(f"是否現在設定 {mod.display_name}？")
            else:
                print_status("INFO", f"偵測到新模組「{mod.display_name}」尚未設定。")
                want = prompt_yes_no(f"是否設定 {mod.display_name}？")
            if want:
                cfg[mid] = mod.setup_config()
            else:
                # 記錄「已略過」，避免每次啟動重複詢問
                cfg[mid] = "_skipped"
                print(f"    -> 略過。稍後可用 --reconfig {mid} 設定。")
            need_save = True
        elif existing == "_skipped":
            # 曾經略過，靜默跳過不再詢問
            pass
        else:
            ok, err = mod.validate_config(existing)
            if not ok:
                # 僅警告，不中斷啟動流程；使用者可用 --reconfig <id> 修正
                print_status("WARN", f"模組「{mod.display_name}」設定可能無效: {err}")
                print_status("WARN", f"如需修正，請執行: python batch_process.py --reconfig {mid}")

    if need_save:
        save_config(cfg)

    return cfg


# ============================================================
# 管線階段選擇（互動式選單）
# ============================================================
def select_pipeline_stages(cfg):
    """
    顯示管線階段清單，讓使用者選擇要執行的階段。
    支援兩種選擇方式：
      (a) 輸入「執行到第 N 階段」
      (b) 逐一確認每個階段
    回傳: [(stage_num, stage_name, module, options), ...]
    """
    print()
    print_divider()
    print("  研究管線階段:\n")

    # 先判斷各階段的可用狀態
    stage_availability = []
    for stage_num, stage_name, mod, default_on in PIPELINE_STAGES:
        if mod.requires_config:
            mod_cfg = cfg.get(mod.module_id)
            if mod_cfg is None or mod_cfg == "_skipped":
                stage_availability.append("未設定")
            else:
                ok, _ = mod.validate_config(mod_cfg)
                stage_availability.append("可用" if ok else "設定無效")
        else:
            stage_availability.append("可用")

    # 列出所有階段
    for i, (stage_num, stage_name, mod, default_on) in enumerate(PIPELINE_STAGES):
        avail = stage_availability[i]
        default_tag = "(預設開啟)" if default_on else "(預設關閉)"
        status = avail if avail == "可用" else f"** {avail} **"
        print(f"    Stage {stage_num}: {stage_name:<34s}  [{status}]  {default_tag}")

    print()
    print_divider()
    print("  選擇執行範圍:\n")
    print("    (a) 執行到第 N 階段（例如輸入 2 = 執行 Stage 1~2）")
    print("    (b) 逐一選擇各階段")
    print()

    while True:
        choice = input("  請選擇 (a/b) [a]: ").strip().lower()
        if choice in ("", "a"):
            # 模式 (a)：執行到第 N 階段
            max_stage = len(PIPELINE_STAGES)
            while True:
                n_str = input(f"  執行到第幾階段？(1~{max_stage}) [2]: ").strip()
                if n_str == "":
                    n = 2
                else:
                    try:
                        n = int(n_str)
                    except ValueError:
                        print("    -> 請輸入數字")
                        continue
                if 1 <= n <= max_stage:
                    break
                print(f"    -> 請輸入 1 ~ {max_stage}")

            selected = []
            for i, (stage_num, stage_name, mod, default_on) in enumerate(PIPELINE_STAGES):
                if stage_num > n:
                    break
                if stage_availability[i] != "可用":
                    print_status("WARN", f"Stage {stage_num} ({mod.display_name}) 不可用，將跳過")
                    continue
                opts = mod.prompt_options()
                selected.append((stage_num, stage_name, mod, opts))
            return selected

        elif choice == "b":
            # 模式 (b)：逐一選擇
            selected = []
            for i, (stage_num, stage_name, mod, default_on) in enumerate(PIPELINE_STAGES):
                if stage_availability[i] != "可用":
                    print_status("INFO", f"Stage {stage_num} ({mod.display_name}) 不可用，已跳過")
                    continue
                yn_default = "y" if default_on else "n"
                if prompt_yes_no(f"執行 Stage {stage_num}: {stage_name}？", default=yn_default):
                    opts = mod.prompt_options()
                    selected.append((stage_num, stage_name, mod, opts))
            return selected

        else:
            print("    -> 請輸入 a 或 b")


# ============================================================
# 主流程
# ============================================================
def main():
    # ---- 解析命令列參數 ----
    all_ids = ", ".join(m.module_id for m in ALL_MODULES if m.requires_config)
    parser = argparse.ArgumentParser(
        description="步態分析研究管線 -- 批次處理工具",
    )
    parser.add_argument(
        "--reconfig", nargs="*", metavar="MODULE_ID",
        help="重新設定模組路徑。不帶參數=全部重設；帶模組 ID=僅重設指定模組。"
             f" 可用 ID: {all_ids}",
    )
    args = parser.parse_args()

    # ---- 標題 ----
    print_header("步態分析研究管線 -- 批次處理工具")
    print(f"  版本日期: 2026-04-02")
    print(f"  管線階段: {len(PIPELINE_STAGES)} 個（{sum(1 for *_, d in PIPELINE_STAGES if d)} 個預設啟用）")

    # ---- 設定檔 ----
    cfg = ensure_config(reconfig_modules=args.reconfig)

    # 如果只是 --reconfig 且沒有其他操作意圖，詢問是否繼續
    if args.reconfig is not None:
        if not prompt_yes_no("設定完成，是否繼續執行批次處理？", default="n"):
            print("  結束。")
            return

    # ---- 輸入目標目錄 ----
    # 接受 Windows 或 Linux 路徑，自動轉換為 Linux 格式
    print()
    target_dir = prompt_input(
        "請輸入影片來源資料夾路徑 (Windows 或 Linux 路徑皆可)",
        validator=lambda p: (
            os.path.isdir(normalize_path(p)),
            f"找不到資料夾: {p} (轉換後: {normalize_path(p)})",
        ),
    )
    target_dir = normalize_path(target_dir)

    # ---- 輸入輸出目錄 ----
    default_output = os.path.join(target_dir, "Output")
    output_root = prompt_input(
        "請輸入輸出根目錄路徑 (Windows 或 Linux 路徑皆可)",
        default=default_output,
    )
    output_root = normalize_path(output_root)
    ensure_dir(output_root)

    # ---- 初始化錯誤日誌 ----
    log_path = init_error_logger(output_root)

    # ---- 掃描影片 ----
    print(f"\n  掃描: {target_dir}")
    videos = scan_videos(target_dir)

    if not videos:
        print_status("ERR", f"找不到影片檔（支援: {', '.join(VIDEO_EXTENSIONS)}）")
        sys.exit(1)

    print(f"  找到 {len(videos)} 個影片:\n")
    for i, v in enumerate(videos, 1):
        size_mb = os.path.getsize(v) / (1024 * 1024)
        print(f"    {i:3d}. {os.path.basename(v):<50s}  {size_mb:>8.1f} MB")

    # ---- 管線階段選擇 ----
    selected_stages = select_pipeline_stages(cfg)

    if not selected_stages:
        print("\n  未選擇任何階段，結束。")
        return

    # ---- 執行前確認 ----
    print()
    print_divider()
    print("  即將執行:\n")
    print(f"    影片來源  : {target_dir}")
    print(f"    輸出根目錄: {output_root}")
    print(f"    影片數量  : {len(videos)}")
    print(f"    輸出結構  : <輸出根目錄>/<受試者名稱>/<模組名稱>/")
    print(f"    錯誤日誌  : {log_path}")
    print(f"    執行階段  :")
    for stage_num, stage_name, mod, opts in selected_stages:
        opt_str = ""
        if opts:
            opt_str = "  (" + ", ".join(f"{k}={v}" for k, v in opts.items()) + ")"
        print(f"      Stage {stage_num}: {stage_name}{opt_str}")
    print()

    if not prompt_yes_no("確認開始？"):
        print("  已取消。")
        return

    # ---- 批次執行 ----
    results = []
    total = len(videos) * len(selected_stages)
    task_num = 0
    error_count = 0

    print_header("開始批次處理")
    batch_start = time.time()

    for vid_idx, video in enumerate(videos, 1):
        subject = get_subject_name(video)
        print(f"\n  ==== 受試者 [{vid_idx}/{len(videos)}]: {subject} ====")

        for stage_num, stage_name, mod, opts in selected_stages:
            task_num += 1
            progress_display(task_num, total, label=f"Stage {stage_num}: {subject}")

            # 建立以受試者為中心的輸出目錄: <output_root>/<subject>/<module_id>/
            # 先以 Linux 路徑建立資料夾
            subject_output_dir_linux = ensure_dir(
                os.path.join(output_root, subject, mod.module_id)
            )

            # 根據模組的 path_style 轉換路徑
            if mod.path_style == "windows":
                mod_video_path = to_windows_path(video)
                mod_output_dir = to_windows_path(subject_output_dir_linux)
            else:
                mod_video_path = video
                mod_output_dir = subject_output_dir_linux

            # 取得模組設定（無需設定的模組給空 dict）
            module_cfg = cfg.get(mod.module_id, {})

            # try-except 包裹：單一影片失敗不中斷整批
            try:
                result = mod.process(
                    mod_video_path, mod_output_dir, module_cfg, opts
                )
                success = result["success"]
                elapsed = result["elapsed"]

                # 子程序回傳非零時，記錄至 error.log
                if not success:
                    error_count += 1
                    log_error(
                        mod.display_name, video,
                        return_code=result.get("return_code"),
                        cmd=result.get("cmd"),
                        stderr_output=result.get("output"),
                    )

            except Exception as e:
                success = False
                elapsed = 0.0
                error_count += 1
                log_error(mod.display_name, video, exception=e)

            results.append({
                "stage": stage_num,
                "module": mod.display_name,
                "subject": subject,
                "success": success,
                "elapsed": elapsed,
            })

    batch_elapsed = time.time() - batch_start

    # ---- 結果摘要 ----
    print()
    print_header("處理結果摘要")

    ok_count = sum(1 for r in results if r["success"])
    fail_count = len(results) - ok_count

    # 表頭
    fmt = "  {:<6s}  {:<8s}  {:<28s}  {:<24s}  {:>8s}"
    print(fmt.format("狀態", "階段", "模組", "受試者", "耗時"))
    print_divider()

    for r in results:
        tag = " OK " if r["success"] else "FAIL"
        print(fmt.format(
            f"[{tag}]",
            f"S{r['stage']}",
            r["module"],
            r["subject"],
            f"{r['elapsed']:.1f}s",
        ))

    print_divider()
    print(f"  合計: {len(results)} 項  |  成功: {ok_count}  |  失敗: {fail_count}  |  總耗時: {batch_elapsed:.1f} 秒")

    if error_count > 0:
        print_status("WARN", f"共 {error_count} 個例外已記錄至 {log_path}")

    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  使用者中斷，結束程式。")
        sys.exit(130)
