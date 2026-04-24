"""
SpectraFROG GUI
  Tab 1 – Live spectra, stage controls, calibration, background, averages
  Tab 2 – FROG measurement: stage scan, dual live plots, data saving
  Tab 3 – Post-processing - stiching = ration in small overlap area then crossfade with smooth hermite like function
  Tab 4 – FROG retrival - added general frog retrival algorithm 
  Tab 5 – Asymmetry (reserved)
  
  - added compatibility of saved data with FROG3 software this software itself still works with the old
    format as previous versions just added a converter back and forth to keep all the functions intact
  - corrected file location for post processing and frog retrival
  
    TODO notes - 
    1. maybe think of integration if frog3 file format in this to avoid conversion all the time.
    2. zipping of data maybe? - can reduce file size by 3 times approx
    3. check if integration time started before stage stopped
    4. tab seperation
    5. invert column and rows
    

Requirements:
    pip install oceandirect matplotlib pyserial
"""

import tkinter as tk
from tkinter import ttk, filedialog
import threading
import time
import queue
import os
import shutil
import datetime
import numpy as np
import serial
from scipy.interpolate import interp1d
from scipy.signal import windows

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
import matplotlib.style as mplstyle

from oceandirect.OceanDirectAPI import OceanDirectAPI, OceanDirectError


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette
# ─────────────────────────────────────────────────────────────────────────────
BG      = "#0d1117"
PANEL   = "#161b22"
BORDER  = "#21262d"
ACCENT1 = "#58a6ff"
ACCENT2 = "#3fb950"
TEXT    = "#e6edf3"
SUBTEXT = "#8b949e"
TAB_ACT = "#1f2937"
RED     = "#f85149"
YELLOW  = "#e3b341"
ORANGE  = "#f0883e"
PURPLE  = "#bc8cff"
MSGBG   = "#0a0f15"


# ─────────────────────────────────────────────────────────────────────────────
# Agilis stage driver
# ─────────────────────────────────────────────────────────────────────────────
class AgilisStage:
    BAUD         = 921600
    MOVE_TIMEOUT = 60

    def __init__(self, port="COM5", channel=1):
        self.port    = port
        self.channel = channel
        self._ser    = None
        self._lock   = threading.Lock()

    def connect(self):
        self._ser = serial.Serial(self.port, self.BAUD,
            bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE, timeout=0.5)
        time.sleep(0.2)
        self._write(f"{self.channel}OR\r\n")
        time.sleep(0.3)

    def disconnect(self):
        if self._ser and self._ser.is_open:
            try: self._write(f"{self.channel}ST\r\n")
            except Exception: pass
            self._ser.close()
        self._ser = None

    @property
    def connected(self):
        return self._ser is not None and self._ser.is_open

    def _write(self, cmd):
        if not (self._ser and self._ser.is_open):
            raise RuntimeError("Stage not connected")
        self._ser.write(cmd.encode())

    def _readline(self):
        if not (self._ser and self._ser.is_open):
            raise RuntimeError("Stage not connected")
        return self._ser.readline().decode(errors="replace").rstrip()

    def _query(self, cmd):
        with self._lock:
            self._write(cmd)
            return self._readline()

    def is_moving(self):
        resp = self._query(f"{self.channel}MS?\r\n")
        try: return int(resp[-1]) == 1
        except (ValueError, IndexError): return False

    def get_current_position(self):
        resp   = self._query(f"{self.channel}TP\r\n")
        prefix = f"{self.channel}TP"
        if resp.startswith(prefix):
            return float(resp[len(prefix):])
        raise RuntimeError(f"Unexpected TP response: {resp!r}")

    def get_target_position(self):
        resp   = self._query(f"{self.channel}TH\r\n")
        prefix = f"{self.channel}TH"
        if resp.startswith(prefix):
            return float(resp[len(prefix):])
        raise RuntimeError(f"Unexpected TH response: {resp!r}")

    def is_on_target(self):
        if self.is_moving(): return False
        try: return abs(self.get_current_position() - self.get_target_position()) < 0.005
        except Exception: return False

    def move_relative(self, dx):
        with self._lock: self._write(f"{self.channel}PR{dx}\r\n")

    def move_absolute(self, x):
        with self._lock: self._write(f"PA{x}\r\n")

    def move_relative_blocking(self, dx):
        self.move_relative(dx)
        self._wait_on_target()

    def move_absolute_blocking(self, x):
        self.move_absolute(x)
        self._wait_on_target()

    def _wait_on_target(self):
        deadline = time.time() + self.MOVE_TIMEOUT
        time.sleep(0.15)
        while time.time() < deadline:
            if self.is_on_target(): return
            time.sleep(0.05)
        raise RuntimeError("Stage move timeout")

    def stop(self):
        with self._lock: self._write(f"{self.channel}ST\r\n")

    def set_velocity(self, val):
        if not (0.6 <= val <= 15): val = 7.0
        with self._lock: self._write(f"{self.channel}VA{val}\r\n")


# ─────────────────────────────────────────────────────────────────────────────
# Helper: apply calibration + background to a raw spectrum array
# ─────────────────────────────────────────────────────────────────────────────
def _process_spectrum(raw, cal, bg, n_raw):
    """
    raw  : list[float] – raw spectrum from device
    cal  : np.ndarray or None – calibration intensity array (same length)
    bg   : np.ndarray or None – background array (same length)
    n_raw: int – expected pixel count
    Returns np.ndarray of processed values.
    """
    sp = np.array(raw, dtype=float)
    if bg is not None and len(bg) == n_raw:
        sp = sp - bg
    if cal is not None and len(cal) == n_raw:
        sp = sp * cal
    return sp


# ─────────────────────────────────────────────────────────────────────────────
# Main application
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# Femtosoft FROG3 file format  (compatible with FROG 3.x / Femtosoft)
# ─────────────────────────────────────────────────────────────────────────────
def _write_frog3_file(filepath, wl_nm, delays_pos, matrix,
                      opt_factor=2.0, comment_lines=None):
    """
    Write a Femtosoft FROG 3.x compatible data file.

    Header line:  n_delays  n_wl  fs_per_pixel  nm_per_pixel  center_wl_nm
    Data lines:   one row per delay step, n_wl space-separated intensities (0-1 norm).

    Parameters
    ----------
    wl_nm       : 1-D wavelength array in nm
    delays_pos  : 1-D stage positions (mm). Converted to fs via opt_factor.
    matrix      : 2-D (n_delays x n_wl) intensity array
    opt_factor  : 2 = retro-reflector (double pass), 1 = transmission
    """
    wl_nm    = np.asarray(wl_nm,    dtype=float)
    delays   = np.asarray(delays_pos, dtype=float)
    matrix   = np.asarray(matrix,   dtype=float).copy()
    n_delays, n_wl = matrix.shape

    # Normalise 0-1
    peak = matrix.max()
    if peak > 0:
        matrix /= peak

    center_wl = float(wl_nm.mean())
    nm_per_px = float((wl_nm[-1] - wl_nm[0]) / max(n_wl - 1, 1))

    # Stage position (mm) -> femtoseconds
    C_mm_per_fs = 2.998e-1          # speed of light in mm/fs
    delays_fs   = opt_factor * delays / C_mm_per_fs
    fs_per_px   = float((delays_fs[-1] - delays_fs[0]) / max(n_delays - 1, 1))

    with open(filepath, "w") as fh:
        if comment_lines:
            for cl in comment_lines:
                fh.write(f"# {cl}\n")
        # Femtosoft header
        fh.write(f"{n_delays}  {n_wl}  {fs_per_px:.6f}  {nm_per_px:.6f}  {center_wl:.4f}\n")
        for row in matrix:
            fh.write("  ".join(f"{v:.6f}" for v in row) + "\n")


def _read_frog3_file(filepath):
    """
    Read a Femtosoft FROG3 compatible .frog file.

    Returns dict: n_delays, n_wl, fs_per_pixel, nm_per_pixel, center_wl_nm,
                  matrix (n_delays x n_wl), wl_nm, delays_fs.
    """
    with open(filepath) as fh:
        lines = [l.rstrip() for l in fh if not l.startswith("#") and l.strip()]
    parts    = lines[0].split()
    n_delays = int(parts[0])
    n_wl     = int(parts[1])
    fs_per_px= float(parts[2])
    nm_per_px= float(parts[3])
    center_wl= float(parts[4])

    rows   = [[float(v) for v in l.split()] for l in lines[1:] if l.strip()]
    matrix = np.array(rows, dtype=float)
    if matrix.shape != (n_delays, n_wl):
        matrix = matrix.flatten()[:n_delays * n_wl].reshape(n_delays, n_wl)

    wl_nm     = center_wl + (np.arange(n_wl)     - n_wl     / 2) * nm_per_px
    delays_fs = (           (np.arange(n_delays)  - n_delays / 2) * fs_per_px)
    return dict(n_delays=n_delays, n_wl=n_wl,
                fs_per_pixel=fs_per_px, nm_per_pixel=nm_per_px,
                center_wl_nm=center_wl,
                matrix=matrix, wl_nm=wl_nm, delays_fs=delays_fs)

class SpectrometerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SpectraFROG")
        self.geometry("1480x940")
        self.configure(bg=BG)
        self.minsize(1100, 720)

        # ── Spectrometer state ────────────────────────────────────────────────
        self.od      = None
        self.device1 = None
        self.device2 = None
        self._dtype1 = "-"      # get_device_type() result
        self._dtype2 = "-"

        self.running    = False
        self.acq_thread = None
        self.data_queue = queue.Queue(maxsize=4)

        self._integ1_min_us = 1000;  self._integ1_max_us = 10_000_000
        self._integ2_min_us = 1000;  self._integ2_max_us = 10_000_000
        self._integ1_us = 100_000;   self._integ2_us = 100_000

        self.integ1_entry_var = tk.StringVar(value="100.0")
        self.integ2_entry_var = tk.StringVar(value="100.0")
        self.avg1_var         = tk.StringVar(value="1")
        self.avg2_var         = tk.StringVar(value="1")

        self.serial1_var = tk.StringVar(value="-")
        self.serial2_var = tk.StringVar(value="-")
        self.model1_var  = tk.StringVar(value="-")
        self.model2_var  = tk.StringVar(value="-")

        self.wl1 = []; self.wl2 = []

        # ── Calibration state ─────────────────────────────────────────────────
        self._cal1      = None        # np.ndarray or None
        self._cal2      = None
        self._cal1_path = ""
        self._cal2_path = ""
        self.cal1_label_var = tk.StringVar(value="None")
        self.cal2_label_var = tk.StringVar(value="None")

        # ── Background subtraction state ──────────────────────────────────────
        self._bg1         = None      # np.ndarray or None
        self._bg2         = None
        self._bg1_active  = tk.BooleanVar(value=False)
        self._bg2_active  = tk.BooleanVar(value=False)
        self.bg1_label_var = tk.StringVar(value="None")
        self.bg2_label_var = tk.StringVar(value="None")

        # ── Stage state ───────────────────────────────────────────────────────
        self.stage          = AgilisStage(port="COM5", channel=1)
        self.stage_pos_var  = tk.StringVar(value="-")
        self.stage_port_var = tk.StringVar(value="COM5")
        self.stage_ch_var   = tk.StringVar(value="1")
        self.stage_step_var = tk.StringVar(value="0.1")
        self.stage_abs_var  = tk.StringVar(value="0.0")

        # ── FROG state ────────────────────────────────────────────────────────
        self.frog_running    = False
        self.frog_thread     = None
        self.frog_abort_flag = threading.Event()

        self.frog_folder_var   = tk.StringVar(value="frog_data")
        self.frog_savedir_var  = tk.StringVar(value=os.getcwd())
        self.frog_start_var    = tk.StringVar(value="0.0")
        self.frog_stop_var     = tk.StringVar(value="1.0")
        self.frog_step_var     = tk.StringVar(value="0.01")
        self.frog_nsteps_var   = tk.StringVar(value="101")  # n-steps alternative
        self.frog_integ1_var   = tk.StringVar(value="100.0")
        self.frog_integ2_var   = tk.StringVar(value="100.0")
        self.frog_avg1_var     = tk.StringVar(value="1")
        self.frog_avg2_var     = tk.StringVar(value="1")
        self.frog_progress_var = tk.StringVar(value="Idle")
        self.frog_steps_var    = tk.StringVar(value="-")
        self.frog_dummy_var    = tk.BooleanVar(value=False)

        # Wire start/stop/step → n-steps and vice-versa
        for v in (self.frog_start_var, self.frog_stop_var, self.frog_step_var):
            v.trace_add("write", self._frog_sync_nsteps)
        self.frog_nsteps_var.trace_add("write", self._frog_sync_step)
        self._frog_syncing = False  # guard against re-entry

        # FROG plot handles
        self._frog_ax1 = self._frog_cbar1 = self._frog_canvas1 = None
        self._frog_ax2 = self._frog_cbar2 = self._frog_canvas2 = None

        # FROG image data
        self._frog_img_queue      = queue.Queue(maxsize=0)
        self._frog_img_delays_dev1 = []; self._frog_img_rows_dev1 = []
        self._frog_img_delays_dev2 = []; self._frog_img_rows_dev2 = []
        self._frog_img_wl         = []

        # ── Post-processing state ───────────────────────────────
        self._pp_data1       = None
        self._pp_data2       = None
        self._pp_folder      = tk.StringVar(value="")
        self._pp_k_var       = tk.StringVar(value="20")
        self._pp_res_var     = tk.StringVar(value="1.0")
        self._pp_status_var  = tk.StringVar(value="No data loaded")
        self._pp_delays      = []
        self._pp_combined_wl = None
        self._pp_combined    = None
        self._pp_savedir_var   = tk.StringVar(value=os.getcwd())
        self._last_frog_folder = ""   # updated after every real FROG scan

        # ── FROG Retrieval state ───────────────────────────────
        self._fr_trace          = None
        self._fr_wl_nm          = None
        self._fr_delays         = None
        self._fr_result         = None
        self._fr_running        = False
        self._fr_abort_flag     = threading.Event()
        self._fr_folder_var     = tk.StringVar(value="")
        self._fr_savedir_var    = tk.StringVar(value=os.getcwd())
        self._fr_niter_var      = tk.StringVar(value="500")
        self._fr_wlmin_var      = tk.StringVar(value="")
        self._fr_wlmax_var      = tk.StringVar(value="")
        self._fr_optfactor_var  = tk.StringVar(value="2")
        self._fr_gridsize_var   = tk.StringVar(value="256")
        self._fr_status_var     = tk.StringVar(value="No data loaded")
        self._fr_prog_label_var = tk.StringVar(value="Idle")

        # ── UI helpers ────────────────────────────────────────────────────────
        self.status_var    = tk.StringVar(value="  Disconnected  ")
        self.fps_var       = tk.StringVar(value="0.0 Hz")
        self.msg_var       = tk.StringVar(value="")
        self._msg_clear_id = None
        self._last_ts      = time.time()
        self._frame_cnt    = 0

        self._build_fonts()
        self._build_styles()
        self._build_layout()
        self._init_plots()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ─────────────────────────────────────────────────────────────────────────
    # FROG step ↔ n-steps sync
    # ─────────────────────────────────────────────────────────────────────────
    def _frog_sync_nsteps(self, *_):
        if self._frog_syncing: return
        self._frog_syncing = True
        try:
            start = float(self.frog_start_var.get())
            stop  = float(self.frog_stop_var.get())
            step  = float(self.frog_step_var.get())
            if step > 0 and stop > start:
                n = int(round((stop - start) / step)) + 1
                self.frog_nsteps_var.set(str(n))
        except ValueError:
            pass
        finally:
            self._frog_syncing = False

    def _frog_sync_step(self, *_):
        if self._frog_syncing: return
        self._frog_syncing = True
        try:
            start = float(self.frog_start_var.get())
            stop  = float(self.frog_stop_var.get())
            n     = int(self.frog_nsteps_var.get())
            if n > 1 and stop > start:
                step = (stop - start) / (n - 1)
                self.frog_step_var.set(f"{step:.6g}")
        except ValueError:
            pass
        finally:
            self._frog_syncing = False

    # ─────────────────────────────────────────────────────────────────────────
    # Fonts & styles
    # ─────────────────────────────────────────────────────────────────────────
    def _build_fonts(self):
        self.font_title = ("Courier New", 15, "bold")
        self.font_label = ("Courier New", 9)
        self.font_mono  = ("Courier New", 10)
        self.font_small = ("Courier New", 8)
        self.font_big   = ("Courier New", 22, "bold")

    def _build_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TNotebook", background=BG, borderwidth=0, tabmargins=[0,0,0,0])
        s.configure("TNotebook.Tab", background=PANEL, foreground=SUBTEXT,
            padding=[16,8], font=("Courier New",8,"bold"), borderwidth=0, relief="flat")
        s.map("TNotebook.Tab",
            background=[("selected", TAB_ACT)], foreground=[("selected", TEXT)])
        s.configure("TFrame", background=BG)
        s.configure("Frog.Horizontal.TProgressbar",
            troughcolor=BORDER, background=ACCENT2,
            lightcolor=ACCENT2, darkcolor=ACCENT2, bordercolor=BORDER)

    # ─────────────────────────────────────────────────────────────────────────
    # Top-level layout
    # ─────────────────────────────────────────────────────────────────────────
    def _build_layout(self):
        topbar = tk.Frame(self, bg=PANEL, height=48)
        topbar.pack(fill="x", side="top"); topbar.pack_propagate(False)
        tk.Label(topbar, text="  SpectraFROG  ", font=self.font_title,
                 fg=ACCENT1, bg=PANEL).pack(side="left", padx=20)
        tk.Label(topbar, text="LIVE SPECTRA MEASUREMENT AND FROG RETRIVAL",
                 font=("Courier New",9), fg=SUBTEXT, bg=PANEL).pack(side="left")
        tk.Label(topbar, textvariable=self.fps_var,
                 font=self.font_small, fg=SUBTEXT, bg=PANEL).pack(side="right", padx=16)
        self._status_lbl = tk.Label(topbar, textvariable=self.status_var,
            font=self.font_small, fg=BG, bg=RED, padx=8, pady=2)
        self._status_lbl.pack(side="right", padx=4)

        # Message bar
        msgbar = tk.Frame(self, bg=MSGBG, height=26)
        msgbar.pack(fill="x", side="bottom"); msgbar.pack_propagate(False)
        self._msg_lbl = tk.Label(msgbar, textvariable=self.msg_var,
            font=("Courier New",8), fg=TEXT, bg=MSGBG, anchor="w", padx=12)
        self._msg_lbl.pack(fill="x", side="left", expand=True)
        tk.Button(msgbar, text="x", command=self._clear_msg,
            font=("Courier New",7), fg=SUBTEXT, bg=MSGBG,
            activebackground=MSGBG, bd=0, padx=6, relief="flat", cursor="hand2"
        ).pack(side="right")

        self._nb = ttk.Notebook(self)
        self._nb.pack(fill="both", expand=True)

        self.tab_live     = ttk.Frame(self._nb)
        self.tab_frog     = ttk.Frame(self._nb)
        self.tab_post     = ttk.Frame(self._nb)
        self.tab_retrieval= ttk.Frame(self._nb)
        self.tab_asym     = ttk.Frame(self._nb)

        self._nb.add(self.tab_live,      text="  LIVE SPECTRA  ")
        self._nb.add(self.tab_frog,      text="  FROG MEASUREMENT  ")
        self._nb.add(self.tab_post,      text="  POSTPROCESSING  ")
        self._nb.add(self.tab_retrieval, text="  FROG RETRIEVAL  ")
        self._nb.add(self.tab_asym,      text="  ASYMMETRY  ")

        self._build_tab_live()
        self._build_tab_frog()
        self._build_tab_post()
        self._build_tab_retrieval()
        self._build_tab_placeholder(self.tab_asym, "ASYMMETRY")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 1 – Live spectra
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab_live(self):
        root = self.tab_live
        sb_outer = tk.Frame(root, bg=PANEL, width=280)
        sb_outer.pack(side="left", fill="y"); sb_outer.pack_propagate(False)

        cvs = tk.Canvas(sb_outer, bg=PANEL, highlightthickness=0)
        vsb = ttk.Scrollbar(sb_outer, orient="vertical", command=cvs.yview)
        cvs.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y"); cvs.pack(side="left", fill="both", expand=True)
        sb = tk.Frame(cvs, bg=PANEL)
        sb_win = cvs.create_window((0,0), window=sb, anchor="nw")
        sb.bind("<Configure>", lambda e: cvs.configure(scrollregion=cvs.bbox("all")))
        cvs.bind("<Configure>", lambda e: cvs.itemconfig(sb_win, width=e.width))
        cvs.bind_all("<MouseWheel>", lambda e: cvs.yview_scroll(int(-1*(e.delta/120)), "units"))

        # Connection
        self._section(sb, "SPECTROMETERS")
        self._btn(sb, "  Connect Spectrometers", self._connect,   ACCENT1)
        self._btn(sb, "  Start Acquisition",     self._start_acq, ACCENT2)
        self._btn(sb, "  Stop Acquisition",      self._stop_acq,  RED)

        # Device 1
        self._section(sb, "DEVICE 1")
        self._info_row(sb, "Serial", self.serial1_var, ACCENT1)
        self._info_row(sb, "Model",  self.model1_var,  ACCENT1)
        self._integ_entry(sb, "integ1", self.integ1_entry_var, ACCENT1, self._apply_integ1)
        self._avg_row(sb, "Averages Dev1:", self.avg1_var, ACCENT1)

        # Dev1 calibration
        self._section(sb, "DEV 1  CALIBRATION")
        self._cal_row(sb, 1)

        # Dev1 background
        self._section(sb, "DEV 1  BACKGROUND")
        self._bg_row(sb, 1)

        # Device 2
        self._section(sb, "DEVICE 2")
        self._info_row(sb, "Serial", self.serial2_var, ACCENT2)
        self._info_row(sb, "Model",  self.model2_var,  ACCENT2)
        self._integ_entry(sb, "integ2", self.integ2_entry_var, ACCENT2, self._apply_integ2)
        self._avg_row(sb, "Averages Dev2:", self.avg2_var, ACCENT2)

        # Dev2 calibration
        self._section(sb, "DEV 2  CALIBRATION")
        self._cal_row(sb, 2)

        # Dev2 background
        self._section(sb, "DEV 2  BACKGROUND")
        self._bg_row(sb, 2)

        tk.Frame(sb, bg=BORDER, height=1).pack(fill="x", padx=12, pady=8)
        self._legend_chip(sb, ACCENT1, "Device 1")
        self._legend_chip(sb, ACCENT2, "Device 2")

        # Stage controls
        self._section(sb, "AGILIS STAGE")
        self._stage_widgets(sb)

        # Chart
        chart_frame = tk.Frame(root, bg=BG)
        chart_frame.pack(side="left", fill="both", expand=True)
        stats = tk.Frame(chart_frame, bg=PANEL, height=36)
        stats.pack(fill="x"); stats.pack_propagate(False)
        self.stat_vars = {}
        for key, lbl in [("peak1","Dev1 Peak"),("peak2","Dev2 Peak"),
                          ("snr1","Dev1 SNR"),("snr2","Dev2 SNR")]:
            v = tk.StringVar(value="-"); self.stat_vars[key] = v
            tk.Label(stats, text=lbl+":", font=self.font_small,
                     fg=SUBTEXT, bg=PANEL).pack(side="left", padx=(14,2))
            tk.Label(stats, textvariable=v, font=("Courier New",9,"bold"),
                     fg=TEXT, bg=PANEL).pack(side="left", padx=(0,10))
        self.chart_container = chart_frame

    # ─────────────────────────────────────────────────────────────────────────
    # Calibration row widget
    # ─────────────────────────────────────────────────────────────────────────
    def _cal_row(self, parent, dev: int):
        color     = ACCENT1 if dev == 1 else ACCENT2
        label_var = self.cal1_label_var if dev == 1 else self.cal2_label_var
        tk.Label(parent, textvariable=label_var, font=("Courier New",7),
                 fg=color, bg=PANEL, wraplength=220, anchor="w"
                 ).pack(anchor="w", padx=16, pady=(0,2))
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=12, pady=(0,6))
        tk.Button(row, text="Load Cal File",
            command=lambda d=dev: self._load_cal(d),
            font=("Courier New",8,"bold"), fg=BG, bg=color,
            activebackground=color, bd=0, padx=8, pady=4,
            relief="flat", cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(0,3))
        tk.Button(row, text="Clear",
            command=lambda d=dev: self._clear_cal(d),
            font=("Courier New",8), fg=color, bg=PANEL,
            activebackground=TAB_ACT, bd=0, padx=6, pady=4,
            relief="flat", cursor="hand2"
        ).pack(side="left")

    # ─────────────────────────────────────────────────────────────────────────
    # Background subtraction row widget
    # ─────────────────────────────────────────────────────────────────────────
    def _bg_row(self, parent, dev: int):
        color     = ACCENT1 if dev == 1 else ACCENT2
        label_var = self.bg1_label_var if dev == 1 else self.bg2_label_var
        active_var= self._bg1_active   if dev == 1 else self._bg2_active
        tk.Label(parent, textvariable=label_var, font=("Courier New",7),
                 fg=YELLOW, bg=PANEL, wraplength=220, anchor="w"
                 ).pack(anchor="w", padx=16, pady=(0,2))
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=12, pady=(0,2))
        tk.Button(row, text="Capture BG Now",
            command=lambda d=dev: self._capture_bg(d),
            font=("Courier New",8,"bold"), fg=BG, bg=YELLOW,
            activebackground=YELLOW, bd=0, padx=8, pady=4,
            relief="flat", cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(0,3))
        tk.Button(row, text="Clear",
            command=lambda d=dev: self._clear_bg(d),
            font=("Courier New",8), fg=YELLOW, bg=PANEL,
            activebackground=TAB_ACT, bd=0, padx=6, pady=4,
            relief="flat", cursor="hand2"
        ).pack(side="left")
        chk_row = tk.Frame(parent, bg=PANEL)
        chk_row.pack(fill="x", padx=16, pady=(0,6))
        tk.Checkbutton(chk_row, text=" Active", variable=active_var,
            font=("Courier New",8), fg=YELLOW, bg=PANEL,
            selectcolor=PANEL, activebackground=PANEL,
            highlightthickness=0
        ).pack(side="left")

    # ─────────────────────────────────────────────────────────────────────────
    # Averages row
    # ─────────────────────────────────────────────────────────────────────────
    def _avg_row(self, parent, label, var, color):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=16, pady=2)
        tk.Label(row, text=label, font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=14, anchor="w").pack(side="left")
        tk.Entry(row, textvariable=var,
            font=("Courier New",10,"bold"), fg=color, bg=BG,
            insertbackground=color, relief="flat",
            highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=color, width=5
        ).pack(side="left", ipady=3)

    # ─────────────────────────────────────────────────────────────────────────
    # Stage widget block (shared between Tab 1 sidebar and Tab 2 could use same)
    # ─────────────────────────────────────────────────────────────────────────
    def _stage_widgets(self, parent):
        pc_row = tk.Frame(parent, bg=PANEL)
        pc_row.pack(fill="x", padx=16, pady=2)
        tk.Label(pc_row, text="Port:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=5, anchor="w").pack(side="left")
        tk.Entry(pc_row, textvariable=self.stage_port_var,
            font=("Courier New",9), fg=ORANGE, bg=BG, insertbackground=ORANGE,
            relief="flat", highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=ORANGE, width=7
        ).pack(side="left", ipady=3, padx=(0,8))
        tk.Label(pc_row, text="Ch:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL).pack(side="left")
        tk.Entry(pc_row, textvariable=self.stage_ch_var,
            font=("Courier New",9), fg=ORANGE, bg=BG, insertbackground=ORANGE,
            relief="flat", highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=ORANGE, width=3
        ).pack(side="left", ipady=3, padx=(4,0))

        con_row = tk.Frame(parent, bg=PANEL)
        con_row.pack(fill="x", padx=12, pady=2)
        tk.Button(con_row, text="Connect", command=self._stage_connect,
            font=("Courier New",8,"bold"), fg=BG, bg=ORANGE,
            activebackground=ORANGE, bd=0, padx=8, pady=4, relief="flat", cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(0,3))
        tk.Button(con_row, text="Disconnect", command=self._stage_disconnect,
            font=("Courier New",8,"bold"), fg=RED, bg=PANEL,
            activebackground=TAB_ACT, activeforeground=RED,
            bd=0, padx=8, pady=4, relief="flat", cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(3,0))

        pos_row = tk.Frame(parent, bg=PANEL)
        pos_row.pack(fill="x", padx=16, pady=(6,2))
        tk.Label(pos_row, text="Pos:", font=self.font_small, fg=SUBTEXT, bg=PANEL).pack(side="left")
        tk.Label(pos_row, textvariable=self.stage_pos_var,
            font=("Courier New",11,"bold"), fg=ORANGE, bg=PANEL
        ).pack(side="left", padx=6)
        tk.Button(pos_row, text="Refresh", command=self._stage_refresh_pos,
            font=("Courier New",7), fg=SUBTEXT, bg=PANEL,
            activebackground=TAB_ACT, bd=0, padx=4, relief="flat", cursor="hand2"
        ).pack(side="right")

        self._section(parent, "ABSOLUTE MOVE")
        abs_row = tk.Frame(parent, bg=PANEL)
        abs_row.pack(fill="x", padx=16, pady=(0,4))
        tk.Label(abs_row, text="Target:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=7, anchor="w").pack(side="left")
        tk.Entry(abs_row, textvariable=self.stage_abs_var,
            font=("Courier New",10,"bold"), fg=ORANGE, bg=BG, insertbackground=ORANGE,
            relief="flat", highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=ORANGE, width=9
        ).pack(side="left", ipady=4)
        tk.Button(abs_row, text="Go", command=self._stage_move_abs,
            font=("Courier New",8,"bold"), fg=BG, bg=ORANGE,
            activebackground=ORANGE, bd=0, padx=10, pady=4, relief="flat", cursor="hand2"
        ).pack(side="left", padx=(6,0))

        self._section(parent, "JOG")
        step_row = tk.Frame(parent, bg=PANEL)
        step_row.pack(fill="x", padx=16, pady=(0,4))
        tk.Label(step_row, text="Step:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=5, anchor="w").pack(side="left")
        tk.Entry(step_row, textvariable=self.stage_step_var,
            font=("Courier New",10,"bold"), fg=ORANGE, bg=BG, insertbackground=ORANGE,
            relief="flat", highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=ORANGE, width=9
        ).pack(side="left", ipady=4)

        jog_row = tk.Frame(parent, bg=PANEL)
        jog_row.pack(fill="x", padx=12, pady=(0,4))
        tk.Button(jog_row, text="◀  Back", command=lambda: self._stage_jog(-1),
            font=("Courier New",9,"bold"), fg=BG, bg=ORANGE,
            activebackground=ORANGE, bd=0, padx=8, pady=6, relief="flat", cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(0,3))
        tk.Button(jog_row, text="Fwd  ▶", command=lambda: self._stage_jog(+1),
            font=("Courier New",9,"bold"), fg=BG, bg=ORANGE,
            activebackground=ORANGE, bd=0, padx=8, pady=6, relief="flat", cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(3,0))

        tk.Button(parent, text="■  STOP STAGE", command=self._stage_stop,
            font=("Courier New",8,"bold"), fg=BG, bg=RED,
            activebackground=RED, bd=0, padx=10, pady=5, relief="flat", cursor="hand2"
        ).pack(fill="x", padx=12, pady=(2,10))

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 2 – FROG measurement
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab_frog(self):
        root = self.tab_frog
        left = tk.Frame(root, bg=PANEL, width=330)
        left.pack(side="left", fill="y"); left.pack_propagate(False)

        cvs2 = tk.Canvas(left, bg=PANEL, highlightthickness=0)
        vsb2 = ttk.Scrollbar(left, orient="vertical", command=cvs2.yview)
        cvs2.configure(yscrollcommand=vsb2.set)
        vsb2.pack(side="right", fill="y"); cvs2.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(cvs2, bg=PANEL)
        inner_id = cvs2.create_window((0,0), window=inner, anchor="nw")
        inner.bind("<Configure>", lambda e: cvs2.configure(scrollregion=cvs2.bbox("all")))
        cvs2.bind("<Configure>", lambda e: cvs2.itemconfig(inner_id, width=e.width))

        # Scan parameters
        self._section(inner, "FROG SCAN PARAMETERS")
        self._frog_entry_row(inner, "Start position:", "frog_start_var", None, ACCENT1, var=self.frog_start_var)
        self._frog_entry_row(inner, "Stop position:",  "frog_stop_var",  None, ACCENT1, var=self.frog_stop_var)
        self._frog_entry_row(inner, "Step size:",      "frog_step_var",  None, ACCENT1, var=self.frog_step_var)
        self._frog_entry_row(inner, "N steps (alt):",  "frog_nsteps_var",None, PURPLE,  var=self.frog_nsteps_var)
        tk.Label(inner, text="  Edit N steps to auto-compute step size",
                 font=("Courier New",7), fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(0,4))

        # Spectrometer settings
        self._section(inner, "SPECTROMETER SETTINGS")
        self._frog_entry_row(inner, "Dev1 integ (ms):", "frog_integ1_var", None, ACCENT1, var=self.frog_integ1_var)
        self._frog_entry_row(inner, "Dev2 integ (ms):", "frog_integ2_var", None, ACCENT2, var=self.frog_integ2_var)
        self._frog_entry_row(inner, "Dev1 averages:",   "frog_avg1_var",   None, ACCENT1, var=self.frog_avg1_var)
        self._frog_entry_row(inner, "Dev2 averages:",   "frog_avg2_var",   None, ACCENT2, var=self.frog_avg2_var)

        # Data saving
        self._section(inner, "DATA SAVING")
        tk.Label(inner, text="Save location:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(4,0))
        dir_row = tk.Frame(inner, bg=PANEL)
        dir_row.pack(fill="x", padx=16, pady=(2,2))
        tk.Entry(dir_row, textvariable=self.frog_savedir_var,
            font=("Courier New",8), fg=TEXT, bg=BG, insertbackground=TEXT,
            relief="flat", highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=ACCENT1, width=20
        ).pack(side="left", fill="x", expand=True, ipady=3)
        tk.Button(dir_row, text="…", command=self._frog_pick_savedir,
            font=("Courier New",9,"bold"), fg=BG, bg=ACCENT1,
            activebackground=ACCENT1, bd=0, padx=8, pady=3,
            relief="flat", cursor="hand2"
        ).pack(side="left", padx=(4,0))

        tk.Label(inner, text="Folder name:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(6,0))
        tk.Entry(inner, textvariable=self.frog_folder_var,
            font=("Courier New",10), fg=TEXT, bg=BG, insertbackground=TEXT,
            relief="flat", highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=ACCENT1
        ).pack(fill="x", padx=16, pady=(2,6), ipady=4)

        tk.Label(inner,
            text="  Saved as:  <datetime>_<foldername>",
            font=("Courier New",7), fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(0,6))

        # Dummy run
        tk.Frame(inner, bg=BORDER, height=1).pack(fill="x", padx=12, pady=6)
        tk.Checkbutton(inner, text=" Dummy run  (display only, no saving)",
            variable=self.frog_dummy_var,
            font=("Courier New",8), fg=YELLOW, bg=PANEL,
            selectcolor=PANEL, activebackground=PANEL,
            activeforeground=YELLOW, highlightthickness=0
        ).pack(anchor="w", padx=16, pady=(0,6))

        tk.Button(inner, text="▶  START FROG SCAN", command=self._frog_start,
            font=("Courier New",10,"bold"), fg=BG, bg=ACCENT2,
            activebackground=ACCENT2, bd=0, padx=10, pady=8, relief="flat", cursor="hand2"
        ).pack(fill="x", padx=16, pady=2)
        tk.Button(inner, text="⚡  DUMMY RUN (no save)", command=self._frog_start_dummy,
            font=("Courier New",9,"bold"), fg=BG, bg=YELLOW,
            activebackground=YELLOW, bd=0, padx=10, pady=7, relief="flat", cursor="hand2"
        ).pack(fill="x", padx=16, pady=2)
        tk.Button(inner, text="■  ABORT SCAN", command=self._frog_abort,
            font=("Courier New",10,"bold"), fg=BG, bg=RED,
            activebackground=RED, bd=0, padx=10, pady=8, relief="flat", cursor="hand2"
        ).pack(fill="x", padx=16, pady=(2,12))

        # Right panel
        right = tk.Frame(root, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        prog_frame = tk.Frame(right, bg=PANEL, height=60)
        prog_frame.pack(fill="x"); prog_frame.pack_propagate(False)
        tk.Label(prog_frame, text="SCAN PROGRESS", font=("Courier New",7,"bold"),
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(6,2))
        self._frog_progress_bar = ttk.Progressbar(prog_frame,
            style="Frog.Horizontal.TProgressbar",
            orient="horizontal", mode="determinate", maximum=100)
        self._frog_progress_bar.pack(fill="x", padx=16, pady=(0,2))
        info_row = tk.Frame(prog_frame, bg=PANEL)
        info_row.pack(fill="x", padx=16)
        tk.Label(info_row, textvariable=self.frog_progress_var,
            font=("Courier New",9,"bold"), fg=ACCENT2, bg=PANEL).pack(side="left")
        tk.Label(info_row, textvariable=self.frog_steps_var,
            font=("Courier New",8), fg=SUBTEXT, bg=PANEL).pack(side="right")

        img_hdr = tk.Frame(right, bg=BG)
        img_hdr.pack(fill="x", padx=16, pady=(8,2))
        tk.Label(img_hdr, text="FROG TRACE", font=("Courier New",7,"bold"),
                 fg=SUBTEXT, bg=BG).pack(side="left")
        tk.Button(img_hdr, text="Clear", command=self._frog_clear_image,
            font=("Courier New",7), fg=SUBTEXT, bg=BG,
            activebackground=BG, bd=0, padx=6, relief="flat", cursor="hand2"
        ).pack(side="right")

        self._frog_img_frame = tk.Frame(right, bg=BG)
        self._frog_img_frame.pack(fill="both", expand=True)
        self._frog_img_frame1 = tk.Frame(self._frog_img_frame, bg=BG)
        self._frog_img_frame2 = tk.Frame(self._frog_img_frame, bg=BG)
        self._frog_img_frame1.pack(side="left", fill="both", expand=True)

        log_outer = tk.Frame(right, bg=BG, height=160)
        log_outer.pack(fill="x"); log_outer.pack_propagate(False)
        tk.Label(log_outer, text="  SCAN LOG", font=("Courier New",7,"bold"),
                 fg=SUBTEXT, bg=BG).pack(anchor="w", padx=16, pady=(6,2))
        log_inner = tk.Frame(log_outer, bg=BORDER)
        log_inner.pack(fill="both", expand=True, padx=16, pady=(0,8))
        self._frog_log = tk.Text(log_inner,
            font=("Courier New",8), fg=TEXT, bg=BG,
            relief="flat", bd=0, state="disabled", wrap="none", highlightthickness=0)
        log_sb = ttk.Scrollbar(log_inner, orient="vertical", command=self._frog_log.yview)
        self._frog_log.configure(yscrollcommand=log_sb.set)
        log_sb.pack(side="right", fill="y")
        self._frog_log.pack(fill="both", expand=True, padx=1, pady=1)
        for tag, col in [("ok",ACCENT2),("warn",YELLOW),("err",RED),("info",SUBTEXT)]:
            self._frog_log.tag_configure(tag, foreground=col)

        self._init_frog_plot()

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 3 – Post-processing
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab_post(self):
        root = self.tab_post
        left = tk.Frame(root, bg=PANEL, width=300)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        cvs = tk.Canvas(left, bg=PANEL, highlightthickness=0)
        vsb = ttk.Scrollbar(left, orient="vertical", command=cvs.yview)
        cvs.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        cvs.pack(side="left", fill="both", expand=True)
        sb = tk.Frame(cvs, bg=PANEL)
        sb_win = cvs.create_window((0, 0), window=sb, anchor="nw")
        sb.bind("<Configure>", lambda e: cvs.configure(scrollregion=cvs.bbox("all")))
        cvs.bind("<Configure>", lambda e: cvs.itemconfig(sb_win, width=e.width))

        # ── Data source ──────────────────────────────────────────────────────
        self._section(sb, "DATA SOURCE")
        tk.Label(sb, text="FROG folder:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(4, 0))
        dir_row = tk.Frame(sb, bg=PANEL)
        dir_row.pack(fill="x", padx=16, pady=(2, 2))
        tk.Entry(dir_row, textvariable=self._pp_folder,
                 font=("Courier New", 8), fg=TEXT, bg=BG, insertbackground=TEXT,
                 relief="flat", highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=ACCENT1, width=18
                 ).pack(side="left", fill="x", expand=True, ipady=3)
        tk.Button(dir_row, text="...", command=self._pp_pick_folder,
                  font=("Courier New", 9, "bold"), fg=BG, bg=ACCENT1,
                  activebackground=ACCENT1, bd=0, padx=8, pady=3,
                  relief="flat", cursor="hand2"
                  ).pack(side="left", padx=(4, 0))

        tk.Button(sb, text="Load Data from Folder", command=self._pp_load_folder,
                  font=("Courier New", 8, "bold"), fg=BG, bg=ACCENT1,
                  activebackground=ACCENT1, bd=0, padx=10, pady=5,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=4)

        tk.Button(sb, text="Use Current Session Data", command=self._pp_use_session,
                  font=("Courier New", 8, "bold"), fg=BG, bg=ACCENT2,
                  activebackground=ACCENT2, bd=0, padx=10, pady=5,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=(0, 4))

        tk.Label(sb, textvariable=self._pp_status_var,
                 font=("Courier New", 7), fg=YELLOW, bg=PANEL, wraplength=250
                 ).pack(anchor="w", padx=16, pady=(0, 4))

        # ── Stitch parameters ────────────────────────────────────────────────
        self._section(sb, "STITCH PARAMETERS")

        prow1 = tk.Frame(sb, bg=PANEL)
        prow1.pack(fill="x", padx=16, pady=2)
        tk.Label(prow1, text="k (overlap %):", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=16, anchor="w").pack(side="left")
        tk.Entry(prow1, textvariable=self._pp_k_var,
                 font=("Courier New", 10, "bold"), fg=PURPLE, bg=BG,
                 insertbackground=PURPLE, relief="flat",
                 highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=PURPLE, width=8
                 ).pack(side="left", ipady=4)

        prow2 = tk.Frame(sb, bg=PANEL)
        prow2.pack(fill="x", padx=16, pady=2)
        tk.Label(prow2, text="Resolution (nm):", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=16, anchor="w").pack(side="left")
        tk.Entry(prow2, textvariable=self._pp_res_var,
                 font=("Courier New", 10, "bold"), fg=PURPLE, bg=BG,
                 insertbackground=PURPLE, relief="flat",
                 highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=PURPLE, width=8
                 ).pack(side="left", ipady=4)

        tk.Label(sb,
                 text="  k = center % of overlap for ratio.\n  res = output wavelength step.",
                 font=("Courier New", 7), fg=SUBTEXT, bg=PANEL
                 ).pack(anchor="w", padx=16, pady=(2, 6))

        # ── Delay selector ───────────────────────────────────────────────────
        self._section(sb, "DELAY POSITION")
        tk.Label(sb, text="Select delay (click or navigate):",
                 font=self.font_small, fg=SUBTEXT, bg=PANEL
                 ).pack(anchor="w", padx=16, pady=(4, 2))

        lb_frame = tk.Frame(sb, bg=BORDER)
        lb_frame.pack(fill="x", padx=16, pady=(0, 4))
        self._pp_delay_listbox = tk.Listbox(
            lb_frame, font=("Courier New", 8), fg=TEXT, bg=BG,
            selectbackground=ACCENT1, selectforeground=BG,
            highlightthickness=0, bd=0, height=8, exportselection=False)
        lb_sb = ttk.Scrollbar(lb_frame, orient="vertical",
                              command=self._pp_delay_listbox.yview)
        self._pp_delay_listbox.configure(yscrollcommand=lb_sb.set)
        lb_sb.pack(side="right", fill="y")
        self._pp_delay_listbox.pack(side="left", fill="both", expand=True)
        self._pp_delay_listbox.bind("<<ListboxSelect>>", self._pp_on_delay_select)

        nav_row = tk.Frame(sb, bg=PANEL)
        nav_row.pack(fill="x", padx=12, pady=(0, 4))
        tk.Button(nav_row, text="< Prev", command=lambda: self._pp_step_delay(-1),
                  font=("Courier New", 8, "bold"), fg=ACCENT1, bg=PANEL,
                  activebackground=TAB_ACT, bd=0, padx=8, pady=4,
                  relief="flat", cursor="hand2"
                  ).pack(side="left", fill="x", expand=True, padx=(0, 2))
        tk.Button(nav_row, text="Next >", command=lambda: self._pp_step_delay(+1),
                  font=("Courier New", 8, "bold"), fg=ACCENT1, bg=PANEL,
                  activebackground=TAB_ACT, bd=0, padx=8, pady=4,
                  relief="flat", cursor="hand2"
                  ).pack(side="left", fill="x", expand=True, padx=(2, 0))

        # ── Process and save ─────────────────────────────────────────────────
        self._section(sb, "PROCESS & SAVE")
        tk.Button(sb, text="Process This Delay", command=self._pp_process_one,
                  font=("Courier New", 8, "bold"), fg=BG, bg=ORANGE,
                  activebackground=ORANGE, bd=0, padx=10, pady=6,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=2)

        tk.Button(sb, text="Process ALL Delays", command=self._pp_process_all,
                  font=("Courier New", 9, "bold"), fg=BG, bg=ACCENT2,
                  activebackground=ACCENT2, bd=0, padx=10, pady=7,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=2)

        tk.Frame(sb, bg=BORDER, height=1).pack(fill="x", padx=12, pady=8)

        tk.Label(sb, text="Save folder:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(4, 0))
        sdir_row = tk.Frame(sb, bg=PANEL)
        sdir_row.pack(fill="x", padx=16, pady=(2, 2))
        tk.Entry(sdir_row, textvariable=self._pp_savedir_var,
                 font=("Courier New", 8), fg=TEXT, bg=BG, insertbackground=TEXT,
                 relief="flat", highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=ACCENT2, width=18
                 ).pack(side="left", fill="x", expand=True, ipady=3)
        tk.Button(sdir_row, text="...", command=self._pp_pick_savedir,
                  font=("Courier New", 9, "bold"), fg=BG, bg=ACCENT2,
                  activebackground=ACCENT2, bd=0, padx=8, pady=3,
                  relief="flat", cursor="hand2"
                  ).pack(side="left", padx=(4, 0))

        tk.Button(sb, text="Save Combined FROG", command=self._pp_save_combined,
                  font=("Courier New", 8, "bold"), fg=BG, bg=ACCENT2,
                  activebackground=ACCENT2, bd=0, padx=10, pady=6,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=(4, 12))

        # ── Right: three plot panels ──────────────────────────────────────────
        right = tk.Frame(root, bg=BG)
        right.pack(side="left", fill="both", expand=True)
        self._pp_fig, self._pp_axes = self._make_pp_figure()
        self._pp_ax_dev1, self._pp_ax_dev2, self._pp_ax_comb = self._pp_axes
        self._pp_canvas = FigureCanvasTkAgg(self._pp_fig, master=right)
        self._pp_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._pp_canvas.draw()

    def _make_pp_figure(self):
        mplstyle.use("dark_background")
        fig = Figure(figsize=(10, 9), facecolor=BG)
        fig.subplots_adjust(left=0.09, right=0.94, top=0.94, bottom=0.07,
                            hspace=0.48, wspace=0.3)
        axes = []
        for i, (title, color) in enumerate([
                ("Dev 1 FROG Trace", ACCENT1),
                ("Dev 2 FROG Trace", ACCENT2),
                ("Combined FROG Trace", PURPLE)]):
            ax = fig.add_subplot(3, 1, i + 1)
            ax.set_facecolor(PANEL)
            ax.tick_params(colors=SUBTEXT, labelsize=7)
            ax.set_xlabel("Delay (stage position)", color=SUBTEXT, fontsize=8, labelpad=3)
            ax.set_ylabel("Wavelength (nm)", color=SUBTEXT, fontsize=8, labelpad=3)
            ax.set_title(title, color=color, fontsize=8,
                         fontfamily="monospace", loc="left")
            for sp in ax.spines.values():
                sp.set_edgecolor(BORDER)
            im = ax.imshow(np.zeros((2, 2)), aspect="auto", origin="lower",
                           cmap="inferno", interpolation="nearest")
            cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.025)
            cb.ax.tick_params(colors=SUBTEXT, labelsize=6)
            cb.outline.set_edgecolor(BORDER)
            ax._pp_im = im
            ax._pp_cb = cb
            ax._pp_color = color
            axes.append(ax)
        return fig, axes

    # ── pp helpers ─────────────────────────────────────────────────────────────
    def _pp_pick_folder(self):
        d = filedialog.askdirectory(title="Select FROG data folder")
        if d:
            self._pp_folder.set(d)

    def _pp_pick_savedir(self):
        d = filedialog.askdirectory(title="Select save directory",
                                    initialdir=self._pp_savedir_var.get())
        if d:
            self._pp_savedir_var.set(d)

    def _pp_load_folder(self):
        folder = self._pp_folder.get().strip()
        if not folder or not os.path.isdir(folder):
            self._post_msg("ERROR  Folder not found.", "error")
            return
        try:
            frog3   = sorted([f for f in os.listdir(folder) if f.endswith(".frog")])
            txt_sp  = sorted([f for f in os.listdir(folder)
                              if "_spectrogram_" in f and f.endswith(".txt")])
            use_f3  = bool(frog3)
            files   = frog3 if use_f3 else txt_sp
            if not files:
                self._post_msg("WARN  No .frog or spectrogram txt files in folder.", "warn")
                return

            data1 = {}
            data2 = {}
            C_mm_per_fs = 2.998e-1
            for fi, fname in enumerate(files):
                fpath  = os.path.join(folder, fname)
                target = data2 if fi % 2 == 1 else data1
                if use_f3:
                    info = _read_frog3_file(fpath)
                    wl_f = info["wl_nm"]
                    mat_f= info["matrix"]       # (n_delays, n_wl)
                    # Reconstruct stage-position keys from fs axis
                    d_mm = info["delays_fs"] * C_mm_per_fs
                    for di, dm in enumerate(d_mm):
                        target[float(dm)] = (wl_f.copy(), mat_f[di].copy())
                else:
                    with open(fpath) as fh:
                        hlines = [l for l in fh if l.startswith("#")]
                    delays_hdr = []
                    if hlines:
                        cols = hlines[-1].lstrip("# ").strip().split()
                        for c in cols[1:]:
                            try:
                                val = float(c.replace("pos_", "").replace("p", "."))
                                delays_hdr.append(val)
                            except ValueError:
                                pass
                    mat = np.loadtxt(fpath, comments="#", delimiter="\t")
                    if mat.ndim == 1: mat = mat.reshape(-1, 1)
                    wl_col   = mat[:, 0]
                    int_cols = mat[:, 1:] if mat.shape[1] > 1 else mat[:, :1]
                    for ci, dv in enumerate(delays_hdr[:int_cols.shape[1]]):
                        target[dv] = (wl_col.copy(), int_cols[:, ci].copy())

            self._pp_data1 = data1 if data1 else None
            self._pp_data2 = data2 if data2 else None
            self._pp_combined_wl = None
            self._pp_combined = None

            all_delays = sorted(set(list((data1 or {}).keys()) +
                                    list((data2 or {}).keys())))
            self._pp_delays = all_delays
            self._pp_populate_delay_list()

            n1 = len(data1)
            n2 = len(data2)
            self._pp_status_var.set(
                f"Loaded: {n1} delays dev1  |  {n2} delays dev2")
            self._post_msg(f"OK  Loaded from {os.path.basename(folder)}", "ok", 5000)
        except Exception as e:
            self._post_msg(f"PP LOAD ERROR  {e}", "error")

    def _pp_use_session(self):
        if not self._frog_img_rows_dev1 and not self._frog_img_rows_dev2:
            self._post_msg("WARN  No FROG data in current session.", "warn")
            return
        data1 = {}
        data2 = {}
        wl1 = np.array(self.wl1) if self.wl1 else None
        wl2 = np.array(self.wl2) if self.wl2 else None

        for delay, row in zip(self._frog_img_delays_dev1, self._frog_img_rows_dev1):
            data1[float(delay)] = (wl1, np.array(row))
        for delay, row in zip(self._frog_img_delays_dev2, self._frog_img_rows_dev2):
            data2[float(delay)] = (wl2, np.array(row))

        self._pp_data1 = data1 if data1 else None
        self._pp_data2 = data2 if data2 else None
        self._pp_combined_wl = None
        self._pp_combined = None

        all_delays = sorted(set(list(data1.keys()) + list(data2.keys())))
        self._pp_delays = all_delays
        self._pp_populate_delay_list()

        self._pp_status_var.set(
            f"Session: {len(data1)} dev1 delays  |  {len(data2)} dev2 delays")
        self._post_msg("OK  Session data loaded into postprocessor.", "ok", 4000)

    def _pp_populate_delay_list(self):
        self._pp_delay_listbox.delete(0, "end")
        for d in self._pp_delays:
            self._pp_delay_listbox.insert("end", f"{d:.6f}")
        if self._pp_delays:
            self._pp_delay_listbox.selection_set(0)

    def _pp_on_delay_select(self, event=None):
        sel = self._pp_delay_listbox.curselection()
        if sel:
            self._pp_process_one(delay_idx=sel[0])

    def _pp_step_delay(self, direction):
        sel = self._pp_delay_listbox.curselection()
        idx = (sel[0] if sel else 0) + direction
        idx = max(0, min(idx, len(self._pp_delays) - 1))
        self._pp_delay_listbox.selection_clear(0, "end")
        self._pp_delay_listbox.selection_set(idx)
        self._pp_delay_listbox.see(idx)
        self._pp_process_one(delay_idx=idx)

    def _pp_stitch(self, wl1, int1, wl2, int2, k, resolution):
        """
        Stitch two spectra with smooth crossfade blending.

        Auto-assigns which spectrum covers the lower wavelength range (vis)
        and which covers the higher range (NIR) regardless of the order they
        are passed in.  Then:
          1. Builds a common output wavelength grid at `resolution` nm.
          2. Calculates a scale ratio from the central k% of the overlap so
             that the NIR spectrum is brought onto the same scale as the vis
             spectrum in the overlap region.
          3. Blends across the full overlap with a smooth-step (Hermite /
             Hann-like) crossfade: vis dominates at the low end, NIR at the
             high end, with a smooth transition in between.

        Parameters
        ----------
        wl1, int1 : array-like  – first spectrometer (any range order)
        wl2, int2 : array-like  – second spectrometer (any range order)
        k         : float       – central percentage of overlap used for ratio
        resolution: float       – output wavelength step in nm

        Returns
        -------
        wavelength_res : np.ndarray  – common wavelength axis
        spectra        : np.ndarray  – stitched intensity
        """
        wl1 = np.asarray(wl1, dtype=float)
        int1 = np.asarray(int1, dtype=float)
        wl2 = np.asarray(wl2, dtype=float)
        int2 = np.asarray(int2, dtype=float)

        # ── Auto-assign: vis = lower range, nir = higher range ───────────────
        if np.min(wl1) <= np.min(wl2):
            wl_vis, int_vis = wl1, int1   # covers shorter wavelengths
            wl_nir, int_nir = wl2, int2   # covers longer wavelengths
        else:
            wl_vis, int_vis = wl2, int2
            wl_nir, int_nir = wl1, int1

        # ── Overlap and total range ───────────────────────────────────────────
        low  = max(np.min(wl_vis), np.min(wl_nir))   # overlap start
        high = min(np.max(wl_vis), np.max(wl_nir))   # overlap end
        if low >= high:
            raise ValueError("No wavelength overlap between the two spectra.")

        low_t  = int(min(np.min(wl_vis), np.min(wl_nir)))   # total range start
        high_t = int(max(np.max(wl_vis), np.max(wl_nir)))   # total range end

        # ── Interpolators ────────────────────────────────────────────────────
        f_vis = interp1d(wl_vis, int_vis, kind="linear",
                         bounds_error=False, fill_value=0.0)
        f_nir = interp1d(wl_nir, int_nir, kind="linear",
                         bounds_error=False, fill_value=0.0)

        # ── Common output wavelength grid ─────────────────────────────────────
        wavelength_res = np.linspace(low_t, high_t,
                                     1 + int((high_t - low_t) / resolution))

        # ── Ratio calculation in central k% of overlap ────────────────────────
        k_   = (100 - k) / 2          # percent to trim each side
        k_   = (k_ / 100) * (high - low)   # convert to nm
        idf  = (wavelength_res >= low + k_) & (wavelength_res <= high - k_)
        if idf.sum() == 0:
            raise ValueError("k too large – no overlap centre points remaining.")

        vis_overlap = f_vis(wavelength_res[idf])
        nir_overlap = f_nir(wavelength_res[idf])

        # Guard against near-zero vis values in the ratio calculation
        denom = np.where(np.abs(vis_overlap) < 1e-12, 1e-12, vis_overlap)
        ratio = np.mean(nir_overlap / denom)

        # ── Smooth crossfade (Hermite smooth-step) ────────────────────────────
        def crossfade(wl, low, high):
            """Returns weight 0→1 for NIR across the overlap (smooth-step)."""
            w = np.clip((wl - low) / (high - low), 0.0, 1.0)
            return w * w * (3.0 - 2.0 * w)

        alpha = crossfade(wavelength_res, low, high)

        # Outside the overlap: vis only (alpha=0) or NIR only (alpha=1).
        # Inside the overlap: smooth blend, NIR is scaled by ratio to match vis.
        spectra = (1.0 - alpha) * f_vis(wavelength_res) \
                + alpha * ratio * f_nir(wavelength_res)

        return wavelength_res, spectra

    def _pp_process_one(self, delay_idx=None):
        if not self._pp_delays:
            self._post_msg("WARN  No data loaded.", "warn")
            return
        if delay_idx is None:
            sel = self._pp_delay_listbox.curselection()
            delay_idx = sel[0] if sel else 0

        delay = self._pp_delays[delay_idx]

        try:
            k = float(self._pp_k_var.get())
            resolution = float(self._pp_res_var.get())
        except ValueError:
            self._post_msg("ERROR  Invalid k or resolution.", "error")
            return

        wl1 = int1 = wl2 = int2 = None
        if self._pp_data1 and delay in self._pp_data1:
            wl1, int1 = self._pp_data1[delay]
        if self._pp_data2 and delay in self._pp_data2:
            wl2, int2 = self._pp_data2[delay]

        # Redraw individual panels as 1D spectra
        self._pp_draw_spectrum(self._pp_ax_dev1,
                               wl1, int1,
                               f"Dev 1  delay {delay:.4f}", ACCENT1)
        self._pp_draw_spectrum(self._pp_ax_dev2,
                               wl2, int2,
                               f"Dev 2  delay {delay:.4f}", ACCENT2)

        # Combined
        if wl1 is not None and wl2 is not None:
            try:
                wl_c, sp_c = self._pp_stitch(wl1, int1, wl2, int2, k, resolution)
                self._pp_draw_spectrum(self._pp_ax_comb, wl_c, sp_c,
                                       f"Combined  delay {delay:.4f}", PURPLE)
            except Exception as e:
                self._post_msg(f"STITCH ERROR  {e}", "error")
                self._pp_ax_comb.set_title(f"Stitch error: {e}",
                                            color=RED, fontsize=7, loc="left")
        elif wl1 is not None:
            self._pp_draw_spectrum(self._pp_ax_comb, wl1, int1,
                                   f"Dev1 only  delay {delay:.4f}", ACCENT1)
        elif wl2 is not None:
            self._pp_draw_spectrum(self._pp_ax_comb, wl2, int2,
                                   f"Dev2 only  delay {delay:.4f}", ACCENT2)

        self._pp_canvas.draw_idle()

    def _pp_draw_spectrum(self, ax, wl, sp, title, color):
        ax.cla()
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUBTEXT, labelsize=7)
        ax.set_title(title, color=color, fontsize=8,
                     fontfamily="monospace", loc="left")
        ax.set_xlabel("Wavelength (nm)", color=SUBTEXT, fontsize=8, labelpad=3)
        ax.set_ylabel("Intensity",       color=SUBTEXT, fontsize=8, labelpad=3)
        for spe in ax.spines.values():
            spe.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, linewidth=0.5, alpha=0.5)
        if wl is not None and sp is not None:
            wl_a = np.asarray(wl)
            sp_a = np.asarray(sp)
            ax.plot(wl_a, sp_a, color=color, lw=1.2, alpha=0.9)
            ax.fill_between(wl_a, sp_a, alpha=0.12, color=color)

    def _pp_draw_frog_image(self, ax, rows, wl_axis, delays_arr, title, color):
        valid = [r for r in rows if r is not None]
        if not valid:
            return
        matrix = np.array(valid)
        ax.cla()
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUBTEXT, labelsize=7)
        ax.set_title(title, color=color, fontsize=8,
                     fontfamily="monospace", loc="left")
        ax.set_xlabel("Delay", color=SUBTEXT, fontsize=8, labelpad=3)
        ax.set_ylabel("Wavelength (nm)", color=SUBTEXT, fontsize=8, labelpad=3)
        for spe in ax.spines.values():
            spe.set_edgecolor(BORDER)
        w = np.asarray(wl_axis)
        d0 = delays_arr[0]
        d1 = delays_arr[-1] if len(delays_arr) > 1 else delays_arr[0] + 1e-9
        w0, w1 = (w[0], w[-1]) if len(w) >= 2 else (0, matrix.shape[1])
        im = ax.imshow(matrix.T, aspect="auto", origin="lower",
                       extent=[d0, d1, w0, w1],
                       cmap="inferno", interpolation="nearest")
        ax._pp_cb.update_normal(im)

    def _pp_process_all(self):
        if not self._pp_delays:
            self._post_msg("WARN  No data loaded.", "warn")
            return
        try:
            k = float(self._pp_k_var.get())
            resolution = float(self._pp_res_var.get())
        except ValueError:
            self._post_msg("ERROR  Invalid k or resolution.", "error")
            return

        def _run():
            try:
                rows1 = []
                rows2 = []
                rows_c = []
                wl_ref = None
                wl_comb_ref = None
                delays_arr = np.array(self._pp_delays)

                for delay in self._pp_delays:
                    wl1 = int1 = wl2 = int2 = None
                    if self._pp_data1 and delay in self._pp_data1:
                        wl1, int1 = self._pp_data1[delay]
                    if self._pp_data2 and delay in self._pp_data2:
                        wl2, int2 = self._pp_data2[delay]

                    # Interpolate dev1 onto a common wavelength axis
                    if wl1 is not None:
                        if wl_ref is None:
                            wl_ref = np.asarray(wl1)
                        f1 = interp1d(wl1, int1, kind="linear",
                                      bounds_error=False, fill_value=0.0)
                        rows1.append(f1(wl_ref))
                    else:
                        rows1.append(np.zeros(len(wl_ref)) if wl_ref is not None else None)

                    if wl2 is not None:
                        if wl_ref is None:
                            wl_ref = np.asarray(wl2)
                        f2 = interp1d(wl2, int2, kind="linear",
                                      bounds_error=False, fill_value=0.0)
                        rows2.append(f2(wl_ref))
                    else:
                        rows2.append(np.zeros(len(wl_ref)) if wl_ref is not None else None)

                    # Combined stitch
                    if wl1 is not None and wl2 is not None:
                        try:
                            wl_c, sp_c = self._pp_stitch(wl1, int1, wl2, int2, k, resolution)
                            if wl_comb_ref is None:
                                wl_comb_ref = wl_c
                            fc = interp1d(wl_c, sp_c, kind="linear",
                                         bounds_error=False, fill_value=0.0)
                            rows_c.append(fc(wl_comb_ref))
                        except Exception:
                            sz = len(wl_comb_ref) if wl_comb_ref is not None else 1
                            rows_c.append(np.zeros(sz))
                    elif wl1 is not None:
                        if wl_comb_ref is None:
                            wl_comb_ref = wl_ref
                        f1 = interp1d(wl1, int1, kind="linear",
                                      bounds_error=False, fill_value=0.0)
                        rows_c.append(f1(wl_comb_ref))
                    elif wl2 is not None:
                        if wl_comb_ref is None:
                            wl_comb_ref = wl_ref
                        f2 = interp1d(wl2, int2, kind="linear",
                                      bounds_error=False, fill_value=0.0)
                        rows_c.append(f2(wl_comb_ref))
                    else:
                        sz = len(wl_comb_ref) if wl_comb_ref is not None else 1
                        rows_c.append(np.zeros(sz))

                # Store combined for saving
                self._pp_combined_wl = wl_comb_ref
                valid_c = [r for r in rows_c if r is not None]
                self._pp_combined = np.array(valid_c) if valid_c else None

                # Draw all three FROG images on main thread
                ax1 = self._pp_ax_dev1
                ax2 = self._pp_ax_dev2
                axc = self._pp_ax_comb
                wl1_ref = wl_ref if wl_ref is not None else np.array([0, 1])
                wl2_ref = wl_ref if wl_ref is not None else np.array([0, 1])
                wlc_ref = wl_comb_ref if wl_comb_ref is not None else np.array([0, 1])

                self.after(0, lambda: (
                    self._pp_draw_frog_image(ax1, rows1, wl1_ref, delays_arr,
                                             "Dev 1 FROG Trace", ACCENT1),
                    self._pp_draw_frog_image(ax2, rows2, wl2_ref, delays_arr,
                                             "Dev 2 FROG Trace", ACCENT2),
                    self._pp_draw_frog_image(axc, rows_c, wlc_ref, delays_arr,
                                             "Combined FROG Trace", PURPLE),
                    self._pp_canvas.draw_idle(),
                    self._post_msg(
                        f"OK  Processed {len(self._pp_delays)} delays.", "ok", 5000)
                ))

            except Exception as e:
                self._post_msg(f"PP ERROR  {e}", "error")

        threading.Thread(target=_run, daemon=True).start()
        self._post_msg("INFO  Processing all delays...", "info")

    def _pp_save_combined(self):
        """Save combined FROG matrix in Femtosoft FROG3 format (.frog)."""
        if self._pp_combined is None or self._pp_combined_wl is None:
            self._post_msg("WARN  Run 'Process ALL Delays' first.", "warn")
            return
        try:
            savedir  = self._pp_savedir_var.get().strip() or os.getcwd()
            dt       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fname    = os.path.join(savedir, f"combined_FROG_{dt}.frog")
            delays   = np.array(self._pp_delays[:len(self._pp_combined)])
            wl       = np.asarray(self._pp_combined_wl)
            mat      = self._pp_combined
            opt_f    = float(self._fr_optfactor_var.get()) if hasattr(self, "_fr_optfactor_var") else 2.0
            cmts     = [f"Combined FROG  {dt}",
                        "OceanDirect GUI postprocessing tab",
                        f"n_delays={len(delays)}  n_wl={len(wl)}"]
            _write_frog3_file(fname, wl, delays, mat,
                              opt_factor=opt_f, comment_lines=cmts)
            self._post_msg(f"OK  Combined FROG3 saved: {os.path.basename(fname)}", "ok")
        except Exception as e:
            self._post_msg(f"SAVE ERROR  {e}", "error")

    # ─────────────────────────────────────────────────────────────────────────
    # TAB 4 – FROG Retrieval
    # ─────────────────────────────────────────────────────────────────────────
    def _build_tab_retrieval(self):
        root = self.tab_retrieval

        # ── Left control panel (scrollable) ───────────────────────────────────
        left = tk.Frame(root, bg=PANEL, width=310)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        cvs = tk.Canvas(left, bg=PANEL, highlightthickness=0)
        vsb = ttk.Scrollbar(left, orient="vertical", command=cvs.yview)
        cvs.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        cvs.pack(side="left", fill="both", expand=True)
        sb = tk.Frame(cvs, bg=PANEL)
        sb_win = cvs.create_window((0, 0), window=sb, anchor="nw")
        sb.bind("<Configure>", lambda e: cvs.configure(scrollregion=cvs.bbox("all")))
        cvs.bind("<Configure>", lambda e: cvs.itemconfig(sb_win, width=e.width))

        # ── Data source ──────────────────────────────────────────────────────
        self._section(sb, "DATA SOURCE")

        tk.Label(sb, text="FROG data folder:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(4, 0))
        dir_row = tk.Frame(sb, bg=PANEL)
        dir_row.pack(fill="x", padx=16, pady=(2, 2))
        tk.Entry(dir_row, textvariable=self._fr_folder_var,
                 font=("Courier New", 8), fg=TEXT, bg=BG, insertbackground=TEXT,
                 relief="flat", highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=ACCENT1, width=18
                 ).pack(side="left", fill="x", expand=True, ipady=3)
        tk.Button(dir_row, text="...", command=self._fr_pick_folder,
                  font=("Courier New", 9, "bold"), fg=BG, bg=ACCENT1,
                  activebackground=ACCENT1, bd=0, padx=8, pady=3,
                  relief="flat", cursor="hand2"
                  ).pack(side="left", padx=(4, 0))

        tk.Label(sb,
                 text="  Expects combined_FROG_*.txt or\n  any txt with wl / delay columns.",
                 font=("Courier New", 7), fg=SUBTEXT, bg=PANEL
                 ).pack(anchor="w", padx=16, pady=(0, 2))

        tk.Button(sb, text="Load Saved FROG File", command=self._fr_load_file,
                  font=("Courier New", 8, "bold"), fg=BG, bg=ACCENT1,
                  activebackground=ACCENT1, bd=0, padx=10, pady=5,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=2)

        tk.Button(sb, text="Use Session / PP Data",
                  command=self._fr_use_session,
                  font=("Courier New", 8, "bold"), fg=BG, bg=ACCENT2,
                  activebackground=ACCENT2, bd=0, padx=10, pady=5,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=(0, 4))

        tk.Label(sb, textvariable=self._fr_status_var,
                 font=("Courier New", 7), fg=YELLOW, bg=PANEL, wraplength=260
                 ).pack(anchor="w", padx=16, pady=(0, 4))

        # ── Retrieval parameters ─────────────────────────────────────────────
        self._section(sb, "RETRIEVAL PARAMETERS")

        self._fr_param_row(sb, "Iterations:", self._fr_niter_var, ACCENT1)
        self._fr_param_row(sb, "WL min (nm):", self._fr_wlmin_var, ACCENT2)
        self._fr_param_row(sb, "WL max (nm):", self._fr_wlmax_var, ACCENT2)
        tk.Label(sb, text="  Leave wl min/max blank for auto-range.",
                 font=("Courier New", 7), fg=SUBTEXT, bg=PANEL
                 ).pack(anchor="w", padx=16, pady=(0, 4))

        # Optical factor
        self._fr_param_row(sb, "Optical factor:", self._fr_optfactor_var, ORANGE)
        tk.Label(sb,
                 text="  2 = retro-reflector (double pass)\n  1 = transmission mode",
                 font=("Courier New", 7), fg=SUBTEXT, bg=PANEL
                 ).pack(anchor="w", padx=16, pady=(0, 4))

        # Grid interpolation
        self._section(sb, "GRID INTERPOLATION")
        tk.Label(sb,
                 text="  Interpolate data to a square grid\n"
                      "  (size must be a power of 2).\n"
                      "  Improves FFT performance.",
                 font=("Courier New", 7), fg=SUBTEXT, bg=PANEL
                 ).pack(anchor="w", padx=16, pady=(0, 4))

        gs_row = tk.Frame(sb, bg=PANEL)
        gs_row.pack(fill="x", padx=16, pady=2)
        tk.Label(gs_row, text="Grid size (N):", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=16, anchor="w").pack(side="left")
        grid_opts = ["64", "128", "256", "512", "1024"]
        self._fr_gridsize_menu = ttk.Combobox(
            gs_row, textvariable=self._fr_gridsize_var,
            values=grid_opts, width=7, state="readonly",
            font=("Courier New", 9, "bold"))
        self._fr_gridsize_menu.pack(side="left")

        # Run and abort
        self._section(sb, "RUN")
        tk.Button(sb, text="Run FROG Retrieval", command=self._fr_run,
                  font=("Courier New", 10, "bold"), fg=BG, bg=PURPLE,
                  activebackground=PURPLE, bd=0, padx=10, pady=8,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=4)

        tk.Button(sb, text="Abort", command=self._fr_abort,
                  font=("Courier New", 8, "bold"), fg=BG, bg=RED,
                  activebackground=RED, bd=0, padx=10, pady=5,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=(0, 4))

        # Progress
        self._fr_progress_bar = ttk.Progressbar(
            sb, style="Frog.Horizontal.TProgressbar",
            orient="horizontal", mode="determinate", maximum=100)
        self._fr_progress_bar.pack(fill="x", padx=16, pady=4)
        tk.Label(sb, textvariable=self._fr_prog_label_var,
                 font=("Courier New", 7), fg=ACCENT2, bg=PANEL
                 ).pack(anchor="w", padx=16)

        # Save
        self._section(sb, "SAVE RESULTS")
        tk.Label(sb, text="Save folder:", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(4, 0))
        sd_row = tk.Frame(sb, bg=PANEL)
        sd_row.pack(fill="x", padx=16, pady=(2, 2))
        tk.Entry(sd_row, textvariable=self._fr_savedir_var,
                 font=("Courier New", 8), fg=TEXT, bg=BG, insertbackground=TEXT,
                 relief="flat", highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=ACCENT2, width=18
                 ).pack(side="left", fill="x", expand=True, ipady=3)
        tk.Button(sd_row, text="...", command=self._fr_pick_savedir,
                  font=("Courier New", 9, "bold"), fg=BG, bg=ACCENT2,
                  activebackground=ACCENT2, bd=0, padx=8, pady=3,
                  relief="flat", cursor="hand2"
                  ).pack(side="left", padx=(4, 0))

        tk.Button(sb, text="Save Results (.npz + .png)",
                  command=self._fr_save_results,
                  font=("Courier New", 8, "bold"), fg=BG, bg=ACCENT2,
                  activebackground=ACCENT2, bd=0, padx=10, pady=6,
                  relief="flat", cursor="hand2"
                  ).pack(fill="x", padx=12, pady=(4, 12))

        # ── Right panel: 6 plots in 2×3 grid ─────────────────────────────────
        right = tk.Frame(root, bg=BG)
        right.pack(side="left", fill="both", expand=True)

        mplstyle.use("dark_background")
        self._fr_fig = Figure(figsize=(12, 8), facecolor=BG)
        self._fr_fig.subplots_adjust(
            left=0.07, right=0.97, top=0.93, bottom=0.07,
            hspace=0.52, wspace=0.38)

        # Create 6 axes in 2×3 layout
        self._fr_axes = []
        for r in range(2):
            for c in range(3):
                ax = self._fr_fig.add_subplot(2, 3, r * 3 + c + 1)
                self._fr_style_ax(ax)
                self._fr_axes.append(ax)

        titles  = ["Measured FROG trace", "Retrieved FROG trace",
                   "FROG G-error vs iteration",
                   "Temporal intensity & phase",
                   "Spectral intensity & phase",
                   "Intensity autocorrelation (IAC)"]
        for ax, title in zip(self._fr_axes, titles):
            ax.set_title(title, color=SUBTEXT, fontsize=8,
                         fontfamily="monospace", loc="left")

        self._fr_canvas = FigureCanvasTkAgg(self._fr_fig, master=right)
        self._fr_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)
        self._fr_canvas.draw()

    def _fr_param_row(self, parent, label, var, color):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=16, pady=2)
        tk.Label(row, text=label, font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=18, anchor="w").pack(side="left")
        tk.Entry(row, textvariable=var,
                 font=("Courier New", 10, "bold"), fg=color, bg=BG,
                 insertbackground=color, relief="flat",
                 highlightthickness=1, highlightbackground=BORDER,
                 highlightcolor=color, width=10
                 ).pack(side="left", ipady=4)

    def _fr_style_ax(self, ax):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUBTEXT, labelsize=7)
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER)

    # ── FROG retrieval data helpers ────────────────────────────────────────────
    def _fr_pick_folder(self):
        d = filedialog.askdirectory(title="Select FROG data folder")
        if d:
            self._fr_folder_var.set(d)

    def _fr_pick_savedir(self):
        d = filedialog.askdirectory(title="Select save directory",
                                    initialdir=self._fr_savedir_var.get())
        if d:
            self._fr_savedir_var.set(d)

    def _fr_load_file(self):
        """
        Load a combined FROG txt file (wavelength rows, delay columns)
        as produced by the postprocessing tab or any compatible format.
        """
        folder = self._fr_folder_var.get().strip()
        init = folder if folder and os.path.isdir(folder) else os.getcwd()
        path = filedialog.askopenfilename(
            title="Select FROG data file",
            initialdir=init,
            filetypes=[("FROG3 files", "*.frog"), ("Text files", "*.txt"),
                       ("NPZ files", "*.npz"), ("All files", "*.*")])
        if not path:
            return
        try:
            if path.endswith(".frog"):
                opt_f = float(self._fr_optfactor_var.get())
                C_mm  = 2.998e-1
                info  = _read_frog3_file(path)
                self._fr_trace   = info["matrix"].astype(float)
                self._fr_wl_nm   = info["wl_nm"].astype(float)
                self._fr_delays  = info["delays_fs"] * C_mm / opt_f
                self._fr_result  = None
                nd, nw = self._fr_trace.shape
                self._fr_status_var.set(
                    f"FROG3: {nd}x{nw}  "
                    f"wl {self._fr_wl_nm.min():.1f}-{self._fr_wl_nm.max():.1f} nm  "
                    f"fs/px={info['fs_per_pixel']:.2f}")
                self._post_msg(f"OK  FROG3 loaded: {os.path.basename(path)}", "ok", 5000)
                self._fr_preview()
                return
            elif path.endswith(".npz"):
                d = np.load(path)
                # expect keys: wavelength_nm, delays_mm (or delays_s), trace
                wl = d.get("wavelength_nm", d.get("x", None))
                delays = d.get("delays_mm", d.get("delays_s", d.get("delay", None)))
                trace = d.get("trace", d.get("frog_meas", None))
                if wl is None or delays is None or trace is None:
                    raise ValueError("NPZ missing expected keys (wavelength_nm/delays_mm/trace).")
                self._fr_trace   = trace.astype(float)
                self._fr_wl_nm   = wl.astype(float)
                self._fr_delays  = delays.astype(float)
                self._fr_result  = None
            else:
                # txt format: rows=wavelength, cols=delay
                with open(path) as f:
                    hlines = [l for l in f if l.startswith("#")]
                # Parse delay values from last header line
                delays_hdr = []
                if hlines:
                    cols = hlines[-1].lstrip("# ").strip().split()
                    for c in cols[1:]:
                        try:
                            v = float(c.replace("pos_", "").replace("p", "."))
                            delays_hdr.append(v)
                        except ValueError:
                            pass
                mat = np.loadtxt(path, comments="#", delimiter="\t")
                if mat.ndim == 1:
                    raise ValueError("File has only one column – not a FROG matrix.")
                wl  = mat[:, 0]
                imat = mat[:, 1:]   # rows=wl, cols=delay
                self._fr_trace   = imat.T.astype(float)   # (n_delays, n_wl)
                self._fr_wl_nm   = wl.astype(float)
                self._fr_delays  = np.array(delays_hdr, dtype=float) if delays_hdr else \
                                   np.arange(imat.shape[1], dtype=float)
                self._fr_result  = None

            nd, nw = self._fr_trace.shape
            self._fr_status_var.set(
                f"Loaded: {nd} delays x {nw} wavelengths\n"
                f"wl {self._fr_wl_nm.min():.1f}–{self._fr_wl_nm.max():.1f} nm")
            self._post_msg(f"OK  FROG data loaded from {os.path.basename(path)}", "ok", 5000)
            self._fr_preview()
        except Exception as e:
            self._post_msg(f"FR LOAD ERROR  {e}", "error")

    def _fr_use_session(self):
        """
        Pull the combined FROG matrix from the postprocessing tab if available,
        otherwise fall back to the raw session FROG data.
        """
        # Try combined from postprocessor first
        if self._pp_combined is not None and self._pp_combined_wl is not None:
            self._fr_trace  = self._pp_combined.copy()          # (n_delays, n_wl)
            self._fr_wl_nm  = np.asarray(self._pp_combined_wl, dtype=float)
            self._fr_delays = np.array(self._pp_delays[:len(self._pp_combined)], dtype=float)
            self._fr_result = None
            nd, nw = self._fr_trace.shape
            self._fr_status_var.set(
                f"Combined PP: {nd} delays x {nw} wl\n"
                f"wl {self._fr_wl_nm.min():.1f}–{self._fr_wl_nm.max():.1f} nm")
            self._post_msg("OK  Using combined PP FROG data.", "ok", 4000)
            self._fr_preview()
            return

        # Fall back to raw dev1 session data
        if not self._frog_img_rows_dev1:
            self._post_msg("WARN  No FROG data in current session.", "warn")
            return
        wl = np.array(self.wl1, dtype=float) if self.wl1 else None
        rows = [np.array(r, dtype=float) for r in self._frog_img_rows_dev1]
        self._fr_trace  = np.array(rows)   # (n_delays, n_wl)
        self._fr_wl_nm  = wl if wl is not None else np.arange(self._fr_trace.shape[1], dtype=float)
        self._fr_delays = np.array(self._frog_img_delays_dev1, dtype=float)
        self._fr_result = None
        nd, nw = self._fr_trace.shape
        self._fr_status_var.set(
            f"Session dev1: {nd} delays x {nw} wl\n"
            f"wl {self._fr_wl_nm.min():.1f}–{self._fr_wl_nm.max():.1f} nm")
        self._post_msg("OK  Using session Dev1 FROG data.", "ok", 4000)
        self._fr_preview()

    def _fr_preview(self):
        """Draw the measured trace in slot 0 as a quick preview."""
        if self._fr_trace is None:
            return
        ax = self._fr_axes[0]
        ax.cla()
        self._fr_style_ax(ax)
        ax.set_title("Measured FROG trace", color=ACCENT1, fontsize=8,
                     fontfamily="monospace", loc="left")
        nd, nw = self._fr_trace.shape
        ext = [self._fr_wl_nm.min(), self._fr_wl_nm.max(),
               self._fr_delays.min(), self._fr_delays.max()]
        ax.imshow(self._fr_trace, aspect="auto", origin="lower",
                  cmap="inferno", extent=ext, interpolation="nearest")
        ax.set_xlabel("Wavelength (nm)", color=SUBTEXT, fontsize=7)
        ax.set_ylabel("Delay",           color=SUBTEXT, fontsize=7)
        self._fr_canvas.draw_idle()

    # ── FROG retrieval core ────────────────────────────────────────────────────
    def _fr_run(self):
        if self._fr_trace is None:
            self._post_msg("ERROR  Load FROG data first.", "error")
            return
        if self._fr_running:
            self._post_msg("WARN  Retrieval already running.", "warn")
            return

        try:
            n_iter     = int(self._fr_niter_var.get())
            n_pts      = int(self._fr_gridsize_var.get())
            opt_factor = float(self._fr_optfactor_var.get())
        except ValueError as e:
            self._post_msg(f"ERROR  Invalid parameter: {e}", "error")
            return

        wl_min_s = self._fr_wlmin_var.get().strip()
        wl_max_s = self._fr_wlmax_var.get().strip()
        wl_range = None
        if wl_min_s and wl_max_s:
            try:
                wl_range = (float(wl_min_s), float(wl_max_s))
            except ValueError:
                self._post_msg("ERROR  Invalid wavelength range.", "error")
                return

        self._fr_running = True
        self._fr_abort_flag.clear()
        self._fr_result  = None

        self._fr_progress_bar["value"] = 0
        self._fr_prog_label_var.set("Preparing data...")

        t = threading.Thread(
            target=self._fr_retrieval_thread,
            kwargs=dict(n_iter=n_iter, n_pts=n_pts,
                        opt_factor=opt_factor, wl_range=wl_range),
            daemon=True)
        t.start()

    def _fr_abort(self):
        if self._fr_running:
            self._fr_abort_flag.set()
            self._post_msg("WARN  Retrieval abort requested...", "warn")

    def _fr_retrieval_thread(self, n_iter, n_pts, opt_factor, wl_range):
        try:
            # ── Step 1: crop wavelength range ─────────────────────────────────
            wl  = self._fr_wl_nm.copy()
            mat = self._fr_trace.copy()   # (n_delays, n_wl)
            delays_raw = self._fr_delays.copy()

            if wl_range:
                mask = (wl >= wl_range[0]) & (wl <= wl_range[1])
                if mask.sum() < 4:
                    raise ValueError("Wavelength range too narrow – fewer than 4 points.")
                wl  = wl[mask]
                mat = mat[:, mask]

            self.after(0, lambda: self._fr_prog_label_var.set(
                f"Interpolating to {n_pts}x{n_pts} grid..."))

            # ── Step 2: uniform wavelength grid ───────────────────────────────
            wl_grid = np.linspace(wl.min(), wl.max(), n_pts)
            matrix_wl = np.zeros((len(delays_raw), n_pts), dtype=float)
            for i, row in enumerate(mat):
                fi = interp1d(wl, row, kind="linear",
                              bounds_error=False, fill_value=0.0)
                matrix_wl[i] = np.clip(fi(wl_grid), 0, None)

            # ── Step 3: optical delay axis (stage position → seconds) ─────────
            # opt_factor: 2 for retro-reflector (double-pass), 1 for transmission
            C = 2.998e11   # mm/s  (speed of light)
            if np.max(np.abs(delays_raw)) < 1e3:
                # assume already in mm – convert to seconds
                delays_s = opt_factor * delays_raw / C
            else:
                # assume already in seconds
                delays_s = delays_raw

            # uniform delay grid
            delay_grid_s = np.linspace(delays_s.min(), delays_s.max(), n_pts)
            trace = np.zeros((n_pts, n_pts), dtype=float)
            for j in range(n_pts):
                fj = interp1d(delays_s, matrix_wl[:, j],
                              kind="linear", bounds_error=False, fill_value=0.0)
                trace[:, j] = np.clip(fj(delay_grid_s), 0, None)

            # ── Step 4: wavelength → angular frequency ────────────────────────
            c      = 2.998e8   # m/s
            wl_m   = wl_grid * 1e-9
            om_shg = 2.0 * np.pi * c / wl_m
            om_fun = om_shg / 2.0   # fundamental frequency

            sort_om = np.argsort(om_fun)
            om_fun  = om_fun[sort_om]
            trace   = trace[:, sort_om]

            om_grid = np.linspace(om_fun.min(), om_fun.max(), n_pts)
            trace_u = np.zeros((n_pts, n_pts), dtype=float)
            for i in range(n_pts):
                fi = interp1d(om_fun, trace[i, :],
                              kind="linear", bounds_error=False, fill_value=0.0)
                trace_u[i] = np.clip(fi(om_grid), 0, None)

            trace_u /= trace_u.max() + 1e-30

            self.after(0, lambda: self._fr_prog_label_var.set(
                "Running iterative retrieval..."))

            # ── Step 5: SHG-FROG iterative retrieval ─────────────────────────
            result = self._fr_pcgpa(
                delay_grid_s, om_grid, trace_u,
                n_iter=n_iter,
                progress_cb=self._fr_progress_cb,
                abort_flag=self._fr_abort_flag)

            if self._fr_abort_flag.is_set():
                self.after(0, lambda: (
                    self._fr_prog_label_var.set("Aborted."),
                    self._post_msg("WARN  Retrieval aborted.", "warn")))
                return

            self._fr_result = result
            self.after(0, self._fr_draw_results)

        except Exception as e:
            self._post_msg(f"FR ERROR  {e}", "error")
            self.after(0, lambda: self._fr_prog_label_var.set(f"Error: {e}"))
        finally:
            self._fr_running = False

    def _fr_progress_cb(self, it, n_iter, G):
        """Called from retrieval loop on main thread via after()."""
        pct = (it + 1) / n_iter * 100
        label = f"Iter {it+1}/{n_iter}   G = {G:.5f}"
        self.after(0, lambda p=pct, l=label: (
            self._fr_progress_bar.__setitem__("value", p),
            self._fr_prog_label_var.set(l)))

    def _fr_pcgpa(self, delay_grid_s, omega_grid, frog_meas,
                  n_iter, progress_cb, abort_flag, seed=42):
        """
        Vanilla GP / power-method SHG-FROG retrieval.
        Identical algorithm to the uploaded reference script.
        """
        N  = len(delay_grid_s)
        dt = (delay_grid_s[-1] - delay_grid_s[0]) / (N - 1)
        t  = np.arange(N) * dt
        t -= t.mean()

        rng = np.random.default_rng(seed)
        # initial guess
        marginal  = frog_meas.sum(axis=1)
        marginal /= marginal.max() + 1e-30
        ac_width  = np.sum(marginal > 0.5) * dt
        dt_hint   = max(ac_width / 1.414, 10e-15)
        sigma = dt_hint / (2 * np.sqrt(2 * np.log(2)))
        E = np.exp(-t**2 / (2 * sigma**2)).astype(complex)
        E *= np.exp(1j * rng.uniform(0, 0.1, N))

        frog_sqrt    = np.sqrt(np.clip(frog_meas, 0, None))
        delay_samp   = np.round(delay_grid_s / dt).astype(int)

        errors = []
        best_E, best_G = E.copy(), np.inf

        for it in range(n_iter):
            if abort_flag.is_set():
                break

            # 1. Signal matrix
            E_sig = np.zeros((N, N), dtype=complex)
            for k, ds in enumerate(delay_samp):
                E_sig[k] = E * np.roll(E, -ds)

            # 2. FT along t
            E_sig_f = np.fft.fftshift(
                np.fft.fft(np.fft.ifftshift(E_sig, axes=1), axis=1), axes=1)

            # 3. FROG error
            I_ret   = np.abs(E_sig_f)**2
            norm    = I_ret.max() + 1e-30
            I_ret_n = I_ret / norm
            G       = float(np.sqrt(np.mean((I_ret_n - frog_meas)**2)))
            errors.append(G)
            if G < best_G:
                best_G = G; best_E = E.copy()

            # 4. Magnitude replacement
            ph  = np.angle(E_sig_f)
            E_sig_f_new = frog_sqrt * np.sqrt(norm) * np.exp(1j * ph)

            # 5. IFT
            E_sig_new = np.fft.fftshift(
                np.fft.ifft(np.fft.ifftshift(E_sig_f_new, axes=1), axis=1), axes=1)

            # 6. Field update
            dE = np.zeros(N, dtype=complex)
            for k, ds in enumerate(delay_samp):
                E_shifted = np.roll(E, -ds)
                residual  = E_sig[k] - E_sig_new[k]
                dE += residual * np.conj(E_shifted)
                dE += np.roll(residual * np.conj(E), ds)

            mu = 0.05 / (np.max(np.abs(dE)) + 1e-30)
            E  = E - mu * dE
            E /= np.max(np.abs(E)) + 1e-30

            if (it + 1) % 10 == 0:
                progress_cb(it, n_iter, G)

        E = best_E / (np.max(np.abs(best_E)) + 1e-30)

        intensity = np.abs(E)**2
        phase_t   = np.unwrap(np.angle(E))
        phase_t[intensity < 1e-4] = np.nan

        E_f       = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(E)))
        omega_t   = np.fft.fftshift(np.fft.fftfreq(N, d=dt / (2 * np.pi)))
        spectrum  = np.abs(E_f)**2
        spectrum /= spectrum.max() + 1e-30
        phase_f   = np.unwrap(np.angle(E_f))
        phase_f[spectrum < 1e-4] = np.nan

        # Final retrieved trace
        E_sig_fin = np.zeros((N, N), dtype=complex)
        for k, ds in enumerate(delay_samp):
            E_sig_fin[k] = E * np.roll(E, -ds)
        E_sig_f_fin = np.fft.fftshift(
            np.fft.fft(np.fft.ifftshift(E_sig_fin, axes=1), axis=1), axes=1)
        frog_ret  = np.abs(E_sig_f_fin)**2
        frog_ret /= frog_ret.max() + 1e-30

        return {
            "t": t, "E": E,
            "intensity": intensity, "phase": phase_t,
            "omega": omega_t,
            "spectrum": spectrum, "spec_phase": phase_f,
            "frog_retrieved": frog_ret,
            "frog_meas":      frog_meas,
            "delay_grid_s":   delay_grid_s,
            "omega_grid":     omega_grid,
            "frog_error":     np.array(errors),
        }

    def _fr_draw_results(self):
        """Redraw all 6 panels from self._fr_result on the main thread."""
        if self._fr_result is None:
            return
        res = self._fr_result
        CYA = "#00d9ff"; ORG = "#ff6b35"; GRN = "#3fb950"
 
        t_fs   = res["t"] * 1e15
        om     = res["omega"]
        om_15  = om * 1e-15
        tau_fs = res["delay_grid_s"] * 1e15
        ext_t  = [tau_fs[0], tau_fs[-1]]
        ext_f  = [res["omega_grid"][0] * 1e-15, res["omega_grid"][-1] * 1e-15]
 
        axes = self._fr_axes
 
        # 0 – measured trace
        axes[0].cla(); self._fr_style_ax(axes[0])
        axes[0].imshow(res["frog_meas"], aspect="auto", origin="lower",
                       cmap="inferno",
                       extent=[ext_f[0], ext_f[1], ext_t[0], ext_t[1]])
        axes[0].set_title("Measured FROG trace", color=ACCENT1, fontsize=8,
                           fontfamily="monospace", loc="left")
        axes[0].set_xlabel("omega (x1e15 rad/s)", color=SUBTEXT, fontsize=7)
        axes[0].set_ylabel("Delay (fs)",           color=SUBTEXT, fontsize=7)
 
        # 1 – retrieved trace
        axes[1].cla(); self._fr_style_ax(axes[1])
        axes[1].imshow(res["frog_retrieved"], aspect="auto", origin="lower",
                       cmap="inferno",
                       extent=[ext_f[0], ext_f[1], ext_t[0], ext_t[1]])
        axes[1].set_title("Retrieved FROG trace", color=ACCENT2, fontsize=8,
                           fontfamily="monospace", loc="left")
        axes[1].set_xlabel("omega (x1e15 rad/s)", color=SUBTEXT, fontsize=7)
        axes[1].set_ylabel("Delay (fs)",           color=SUBTEXT, fontsize=7)
 
        # 2 – G-error
        axes[2].cla(); self._fr_style_ax(axes[2])
        axes[2].semilogy(res["frog_error"], color=CYA, lw=1.2)
        axes[2].set_title("FROG G-error vs iteration", color=CYA, fontsize=8,
                           fontfamily="monospace", loc="left")
        axes[2].set_xlabel("Iteration", color=SUBTEXT, fontsize=7)
        axes[2].set_ylabel("G",         color=SUBTEXT, fontsize=7)
        axes[2].tick_params(axis="y", colors=SUBTEXT, labelsize=7)
 
        # 3 – temporal intensity + phase
        # Remove any existing twin axis before creating a new one
        if getattr(self, "_fr_ax3b", None) is not None:
            try:
                self._fr_ax3b.remove()
            except Exception:
                pass
            self._fr_ax3b = None
        axes[3].cla(); self._fr_style_ax(axes[3])
        ax3b = axes[3].twinx()
        self._fr_ax3b = ax3b
        ax3b.tick_params(colors=ORG, labelsize=7)
        ax3b.spines["right"].set_edgecolor(ORG)
        axes[3].fill_between(t_fs, res["intensity"], alpha=0.25, color=CYA)
        axes[3].plot(t_fs, res["intensity"], color=CYA, lw=1.4)
        ax3b.plot(t_fs, res["phase"], color=ORG, lw=1.0, ls="--", alpha=0.85)
        axes[3].set_title("Temporal intensity & phase", color=CYA, fontsize=8,
                           fontfamily="monospace", loc="left")
        axes[3].set_xlabel("Time (fs)",          color=SUBTEXT, fontsize=7)
        axes[3].set_ylabel("Intensity (norm.)",  color=SUBTEXT, fontsize=7)
        ax3b.set_ylabel("Phase (rad)", color=ORG, fontsize=7)
        axes[3].set_xlim(t_fs[0], t_fs[-1])
        axes[3].set_ylim(0)
        # FWHM
        half  = res["intensity"].max() / 2
        above = t_fs[res["intensity"] >= half]
        if len(above) >= 2:
            fwhm = above[-1] - above[0]
            axes[3].axhline(half, color=GRN, lw=0.7, ls=":")
            axes[3].text(0.98, 0.92, f"FWHM ~ {fwhm:.1f} fs",
                         transform=axes[3].transAxes, ha="right",
                         color=GRN, fontsize=8)
 
        # 4 – spectral intensity + phase
        if getattr(self, "_fr_ax4b", None) is not None:
            try:
                self._fr_ax4b.remove()
            except Exception:
                pass
            self._fr_ax4b = None
        axes[4].cla(); self._fr_style_ax(axes[4])
        ax4b = axes[4].twinx()
        self._fr_ax4b = ax4b
        ax4b.tick_params(colors=ORG, labelsize=7)
        ax4b.spines["right"].set_edgecolor(ORG)
        axes[4].fill_between(om_15, res["spectrum"], alpha=0.25, color=CYA)
        axes[4].plot(om_15, res["spectrum"],   color=CYA, lw=1.4)
        ax4b.plot(om_15, res["spec_phase"], color=ORG, lw=1.0, ls="--", alpha=0.85)
        axes[4].set_title("Spectral intensity & phase", color=CYA, fontsize=8,
                           fontfamily="monospace", loc="left")
        axes[4].set_xlabel("omega (x1e15 rad/s)", color=SUBTEXT, fontsize=7)
        axes[4].set_ylabel("Intensity (norm.)",    color=SUBTEXT, fontsize=7)
        ax4b.set_ylabel("Spectral phase (rad)", color=ORG, fontsize=7)
        axes[4].set_xlim(om_15.min(), om_15.max())
        axes[4].set_ylim(0)
 
        # 5 – IAC
        axes[5].cla(); self._fr_style_ax(axes[5])
        I   = res["intensity"]
        iac = np.correlate(I, I, mode="full")
        iac_t = np.linspace(2 * t_fs[0], 2 * t_fs[-1], len(iac))
        iac /= iac.max() + 1e-30
        axes[5].fill_between(iac_t, iac, alpha=0.25, color=GRN)
        axes[5].plot(iac_t, iac, color=GRN, lw=1.4)
        axes[5].set_title("Intensity autocorrelation (IAC)", color=GRN, fontsize=8,
                           fontfamily="monospace", loc="left")
        axes[5].set_xlabel("Delay (fs)",   color=SUBTEXT, fontsize=7)
        axes[5].set_ylabel("IAC (norm.)",  color=SUBTEXT, fontsize=7)
        axes[5].set_xlim(iac_t[0], iac_t[-1])
        axes[5].set_ylim(0)
 
        self._fr_fig.suptitle("SHG-FROG  ·  Pulse Retrieval Results",
                               color=TEXT, fontsize=10, fontweight="bold", x=0.5)
        self._fr_canvas.draw_idle()
        self._fr_prog_label_var.set(
            f"Done.  Best G = {res['frog_error'].min():.5f}")
        self._post_msg(
            f"OK  FROG retrieval complete. Best G = {res['frog_error'].min():.5f}", "ok")

    def _fr_save_results(self):
        if self._fr_result is None:
            self._post_msg("WARN  Run retrieval first.", "warn")
            return
        try:
            savedir = self._fr_savedir_var.get().strip() or os.getcwd()
            dt_str  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            base    = os.path.join(savedir, f"frog_retrieval_{dt_str}")

            res = self._fr_result
            np.savez(base + ".npz",
                     t              = res["t"],
                     E_real         = res["E"].real,
                     E_imag         = res["E"].imag,
                     intensity      = res["intensity"],
                     phase          = res["phase"],
                     omega          = res["omega"],
                     spectrum       = res["spectrum"],
                     spec_phase     = res["spec_phase"],
                     frog_retrieved = res["frog_retrieved"],
                     frog_error     = res["frog_error"])

            self._fr_fig.savefig(base + ".png", dpi=150,
                                  bbox_inches="tight", facecolor=BG)
            self._post_msg(f"OK  Saved {os.path.basename(base)}.npz + .png", "ok")
        except Exception as e:
            self._post_msg(f"SAVE ERROR  {e}", "error")

    def _build_tab_placeholder(self, tab, label):
        f = tk.Frame(tab, bg=BG)
        f.pack(fill="both", expand=True)
        tk.Label(f, text=label, font=self.font_big,
                 fg=BORDER, bg=BG).place(relx=0.5, rely=0.45, anchor="center")
        tk.Label(f, text="Content coming soon", font=self.font_label,
                 fg=SUBTEXT, bg=BG).place(relx=0.5, rely=0.53, anchor="center")

    # ─────────────────────────────────────────────────────────────────────────
    # Shared widget helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _section(self, parent, title):
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=12, pady=(14,0))
        tk.Label(parent, text=title, font=("Courier New",7,"bold"),
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(4,6))

    def _btn(self, parent, text, cmd, color):
        tk.Button(parent, text=text, command=cmd,
            font=("Courier New",8,"bold"), fg=color, bg=PANEL,
            activebackground=TAB_ACT, activeforeground=color,
            bd=0, padx=10, pady=6, cursor="hand2", relief="flat", anchor="w"
        ).pack(fill="x", padx=12, pady=2)

    def _info_row(self, parent, label, var, color):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=16, pady=1)
        tk.Label(row, text=label+":", font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, width=7, anchor="w").pack(side="left")
        tk.Label(row, textvariable=var, font=("Courier New",8,"bold"),
                 fg=color, bg=PANEL).pack(side="left")

    def _integ_entry(self, parent, name, var, color, apply_cmd):
        tk.Frame(parent, bg=BORDER, height=1).pack(fill="x", padx=12, pady=(10,0))
        tk.Label(parent, text="INTEGRATION TIME", font=("Courier New",7,"bold"),
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(4,2))
        hint_var = tk.StringVar(value="range: connect first")
        setattr(self, f"_{name}_hint", hint_var)
        tk.Label(parent, textvariable=hint_var, font=("Courier New",7),
                 fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=16, pady=(0,4))
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=16, pady=(0,2))
        e = tk.Entry(row, textvariable=var,
            font=("Courier New",11,"bold"), fg=color, bg=BG,
            insertbackground=color, relief="flat",
            highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=color, width=9)
        e.pack(side="left", ipady=5)
        tk.Label(row, text=" ms", font=self.font_small, fg=SUBTEXT, bg=PANEL).pack(side="left")
        tk.Button(row, text="Apply", command=apply_cmd,
            font=("Courier New",8,"bold"), fg=BG, bg=color,
            activebackground=color, bd=0, padx=10, pady=5,
            cursor="hand2", relief="flat"
        ).pack(side="left", padx=(8,0))
        e.bind("<Return>", lambda ev: apply_cmd())
        fb_var = tk.StringVar(value="")
        setattr(self, f"_{name}_fb", fb_var)
        tk.Label(parent, textvariable=fb_var, font=("Courier New",7),
                 fg=YELLOW, bg=PANEL).pack(anchor="w", padx=16, pady=(0,4))

    def _legend_chip(self, parent, color, label):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(anchor="w", padx=16, pady=2)
        tk.Frame(row, bg=color, width=12, height=12).pack(side="left", padx=(0,6))
        tk.Label(row, text=label, font=self.font_small, fg=TEXT, bg=PANEL).pack(side="left")

    def _frog_entry_row(self, parent, label, attr_name, default, color, var=None):
        if var is None:
            var = tk.StringVar(value=default or "")
            setattr(self, attr_name, var)
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x", padx=16, pady=2)
        tk.Label(row, text=label, font=self.font_small,
                 fg=SUBTEXT, bg=PANEL, anchor="w", width=20).pack(side="left")
        tk.Entry(row, textvariable=var,
            font=("Courier New",10,"bold"), fg=color, bg=BG,
            insertbackground=color, relief="flat",
            highlightthickness=1, highlightbackground=BORDER,
            highlightcolor=color, width=12
        ).pack(side="left", ipady=4)

    # ─────────────────────────────────────────────────────────────────────────
    # Matplotlib – live spectra
    # ─────────────────────────────────────────────────────────────────────────
    def _init_plots(self):
        mplstyle.use("dark_background")
        self.fig = Figure(figsize=(8,7), facecolor=BG)
        self.fig.subplots_adjust(hspace=0.38, left=0.09, right=0.97, top=0.93, bottom=0.08)
        self.ax1 = self.fig.add_subplot(2,1,1)
        self._style_ax(self.ax1, "Device 1 - Intensity", ACCENT1)
        self.line1, = self.ax1.plot([], [], color=ACCENT1, lw=1.2, alpha=0.9)
        self.fill1  = self.ax1.fill_between([], [], alpha=0.12, color=ACCENT1)
        self.ax2 = self.fig.add_subplot(2,1,2)
        self._style_ax(self.ax2, "Device 2 - Intensity", ACCENT2)
        self.line2, = self.ax2.plot([], [], color=ACCENT2, lw=1.2, alpha=0.9)
        self.fill2  = self.ax2.fill_between([], [], alpha=0.12, color=ACCENT2)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_container)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.draw()
        self._anim = FuncAnimation(self.fig, self._animate,
                                    interval=80, blit=False, cache_frame_data=False)

    def _style_ax(self, ax, title, accent):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUBTEXT, labelsize=7)
        ax.set_xlabel("Wavelength (nm)", color=SUBTEXT, fontsize=8, labelpad=4)
        ax.set_ylabel("Intensity (counts)", color=SUBTEXT, fontsize=8, labelpad=4)
        ax.set_title(title, color=accent, fontsize=9, fontfamily="monospace", loc="left", pad=6)
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
        ax.grid(True, color=BORDER, linewidth=0.5, alpha=0.6)

    def _animate(self, _frame):
        try:
            wl1, in1, wl2, in2 = self.data_queue.get_nowait()
            if wl1 and in1:
                self.line1.set_data(wl1, in1)
                self.fill1.remove()
                self.fill1 = self.ax1.fill_between(wl1, in1, alpha=0.12, color=ACCENT1)
                self.ax1.set_xlim(wl1[0], wl1[-1])
                self.ax1.set_ylim(0, max(in1)*1.12+500)
                pk  = wl1[int(np.argmax(in1))]
                snr = np.max(in1) / (np.std(in1)+1e-9)
                self.stat_vars["peak1"].set(f"{pk:.2f} nm")
                self.stat_vars["snr1"].set(f"{snr:.1f}")
            if wl2 and in2:
                self.line2.set_data(wl2, in2)
                self.fill2.remove()
                self.fill2 = self.ax2.fill_between(wl2, in2, alpha=0.12, color=ACCENT2)
                self.ax2.set_xlim(wl2[0], wl2[-1])
                self.ax2.set_ylim(0, max(in2)*1.12+500)
                pk  = wl2[int(np.argmax(in2))]
                snr = np.max(in2) / (np.std(in2)+1e-9)
                self.stat_vars["peak2"].set(f"{pk:.2f} nm")
                self.stat_vars["snr2"].set(f"{snr:.1f}")
            self._frame_cnt += 1
            now = time.time()
            if now - self._last_ts >= 1.0:
                self.fps_var.set(f"{self._frame_cnt/(now-self._last_ts):.1f} Hz")
                self._frame_cnt = 0; self._last_ts = now
        except queue.Empty:
            pass

    # ─────────────────────────────────────────────────────────────────────────
    # Calibration handlers
    # ─────────────────────────────────────────────────────────────────────────
    def _load_cal(self, dev: int):
        path = filedialog.askopenfilename(
            title=f"Select calibration file for Device {dev}",
            filetypes=[("Text files","*.txt"),("All files","*.*")])
        if not path:
            return
        try:
            data = np.loadtxt(path)
            cal  = data[:, 1] if data.ndim == 2 else data
            if dev == 1:
                self._cal1 = cal; self._cal1_path = path
                self.cal1_label_var.set(os.path.basename(path))
            else:
                self._cal2 = cal; self._cal2_path = path
                self.cal2_label_var.set(os.path.basename(path))
            self._post_msg(f"OK  Dev{dev} calibration loaded: {os.path.basename(path)}", "ok", 5000)
        except Exception as e:
            self._post_msg(f"CAL ERROR  Dev{dev}: {e}", "error")

    def _clear_cal(self, dev: int):
        if dev == 1:
            self._cal1 = None; self._cal1_path = ""; self.cal1_label_var.set("None")
        else:
            self._cal2 = None; self._cal2_path = ""; self.cal2_label_var.set("None")
        self._post_msg(f"INFO  Dev{dev} calibration cleared.", "info", 3000)

    # ─────────────────────────────────────────────────────────────────────────
    # Background capture handlers
    # ─────────────────────────────────────────────────────────────────────────
    def _capture_bg(self, dev: int):
        device = self.device1 if dev == 1 else self.device2
        if device is None:
            self._post_msg(f"ERROR  Dev{dev} not connected.", "error"); return
        try:
            avg = max(1, int((self.avg1_var if dev == 1 else self.avg2_var).get()))
        except ValueError:
            avg = 1
        try:
            acc = None
            for _ in range(avg):
                sp  = np.array(device.get_formatted_spectrum(), dtype=float)
                acc = sp if acc is None else acc + sp
            bg = acc / avg
            # Apply calibration to background too
            cal = self._cal1 if dev == 1 else self._cal2
            n   = len(bg)
            if cal is not None and len(cal) == n:
                bg = bg * cal
            if dev == 1:
                self._bg1 = bg
                self.bg1_label_var.set(f"Captured at {datetime.datetime.now().strftime('%H:%M:%S')}")
                self._bg1_active.set(True)
            else:
                self._bg2 = bg
                self.bg2_label_var.set(f"Captured at {datetime.datetime.now().strftime('%H:%M:%S')}")
                self._bg2_active.set(True)
            self._post_msg(f"OK  Dev{dev} background captured and activated.", "ok", 4000)
        except Exception as e:
            self._post_msg(f"BG ERROR  Dev{dev}: {e}", "error")

    def _clear_bg(self, dev: int):
        if dev == 1:
            self._bg1 = None; self._bg1_active.set(False)
            self.bg1_label_var.set("None")
        else:
            self._bg2 = None; self._bg2_active.set(False)
            self.bg2_label_var.set("None")
        self._post_msg(f"INFO  Dev{dev} background cleared.", "info", 3000)

    # ─────────────────────────────────────────────────────────────────────────
    # Spectrometer connection
    # ─────────────────────────────────────────────────────────────────────────
    def _connect(self):
        try:
            self.od = OceanDirectAPI()
            self.od.find_usb_devices()
            time.sleep(1)
            ids = self.od.get_device_ids()
            if len(ids) == 0:
                self._post_msg("ERROR  No spectrometers found.", "error"); return

            self.device1 = self.od.open_device(ids[0])
            self.serial1_var.set(self.device1.get_serial_number())
            try: self.model1_var.set(self.device1.get_model())
            except Exception as e: self._post_msg(f"WARN  Dev1 model: {e}", "warn")
            try: self._dtype1 = self.device1.get_device_type()
            except Exception: self._dtype1 = "Dev1"
            self.wl1 = self.device1.get_wavelengths()
            try:
                self._integ1_min_us = self.device1.get_minimum_integration_time()
                self._integ1_max_us = self.device1.get_maximum_integration_time()
            except Exception as e: self._post_msg(f"WARN  Dev1 integ limits: {e}", "warn")

            if len(ids) >= 2:
                self.device2 = self.od.open_device(ids[1])
                self.serial2_var.set(self.device2.get_serial_number())
                try: self.model2_var.set(self.device2.get_model())
                except Exception as e: self._post_msg(f"WARN  Dev2 model: {e}", "warn")
                try: self._dtype2 = self.device2.get_device_type()
                except Exception: self._dtype2 = "Dev2"
                self.wl2 = self.device2.get_wavelengths()
                try:
                    self._integ2_min_us = self.device2.get_minimum_integration_time()
                    self._integ2_max_us = self.device2.get_maximum_integration_time()
                except Exception as e: self._post_msg(f"WARN  Dev2 integ limits: {e}", "warn")
            else:
                self.device2 = None
                self.serial2_var.set("not connected"); self.model2_var.set("-")
                self.wl2 = []

            self._update_integ_hints()
            self._apply_integ1()
            if self.device2: self._apply_integ2()

            # Rebuild FROG image plots for new device count
            self._frog_clear_image()
            for w in self._frog_img_frame1.winfo_children(): w.destroy()
            for w in self._frog_img_frame2.winfo_children(): w.destroy()
            self._frog_img_frame2.pack_forget()
            self._init_frog_plot()

            n     = len(ids)
            label = f"Connected ({n} device{'s' if n!=1 else ''})"
            self._set_status(label, ACCENT2)
            self._post_msg(f"OK  {label}", "ok", auto_clear_ms=5000)

        except OceanDirectError as e: self._post_msg(f"OCEAN ERROR  {e}", "error")
        except Exception as e:        self._post_msg(f"CONNECTION ERROR  {e}", "error")

    def _start_acq(self):
        if not self.device1:
            self._post_msg("ERROR  Connect at least one spectrometer first.", "error"); return
        if self.running: return
        self.running    = True
        self.acq_thread = threading.Thread(target=self._acq_loop, daemon=True)
        self.acq_thread.start()
        self._set_status("Acquiring", ACCENT1)

    def _stop_acq(self):
        self.running = False
        self._set_status("Idle", SUBTEXT)

    def _acq_loop(self):
        while self.running:
            try:
                avg1 = max(1, int(self.avg1_var.get())) if self.avg1_var.get().strip() else 1
                avg2 = max(1, int(self.avg2_var.get())) if self.avg2_var.get().strip() else 1
            except ValueError:
                avg1 = avg2 = 1

            try:
                # Dev1 acquire + process
                acc1 = None
                for _ in range(avg1):
                    sp = np.array(self.device1.get_formatted_spectrum(), dtype=float)
                    acc1 = sp if acc1 is None else acc1 + sp
                raw1 = acc1 / avg1
                bg1  = self._bg1 if (self._bg1_active.get() and self._bg1 is not None) else None
                in1  = list(_process_spectrum(raw1, self._cal1, bg1, len(raw1)))

                # Dev2 acquire + process
                if self.device2:
                    acc2 = None
                    for _ in range(avg2):
                        sp = np.array(self.device2.get_formatted_spectrum(), dtype=float)
                        acc2 = sp if acc2 is None else acc2 + sp
                    raw2 = acc2 / avg2
                    bg2  = self._bg2 if (self._bg2_active.get() and self._bg2 is not None) else None
                    in2  = list(_process_spectrum(raw2, self._cal2, bg2, len(raw2)))
                else:
                    in2 = []

                payload = (self.wl1, in1, self.wl2, in2)
                try:
                    self.data_queue.put_nowait(payload)
                except queue.Full:
                    try: self.data_queue.get_nowait()
                    except queue.Empty: pass
                    self.data_queue.put_nowait(payload)

                time.sleep(max(0.02, self._integ1_us / 1_000_000))
            except Exception as e:
                self._post_msg(f"ACQ ERROR  {e}", "error")
                time.sleep(0.5)

    # ─────────────────────────────────────────────────────────────────────────
    # Integration time helpers
    # ─────────────────────────────────────────────────────────────────────────
    def _apply_integ(self, device, entry_var, min_us, max_us, fb_attr):
        fb = getattr(self, fb_attr)
        try:    ms = float(entry_var.get().strip())
        except ValueError:
            fb.set("x  invalid number")
            self._post_msg("INTEG ERROR  Invalid integration time.", "error"); return None
        if ms <= 0:
            fb.set("x  must be > 0"); return None
        us = int(round(ms * 1000.0))
        us = max(min_us, min(max_us, us))
        entry_var.set(f"{us/1000.0:.3f}")
        if device is not None:
            try:
                device.set_integration_time(us)
                fb.set(f"ok  {us/1000.0:.3f} ms")
            except OceanDirectError as e:
                fb.set(f"x  {e}")
                self._post_msg(f"INTEG ERROR  {e}", "error"); return None
        else:
            fb.set("!  not connected")
            self._post_msg("WARN  Cannot set integ: not connected.", "warn")
        return us

    def _apply_integ1(self):
        us = self._apply_integ(self.device1, self.integ1_entry_var,
                               self._integ1_min_us, self._integ1_max_us, "_integ1_fb")
        if us is not None: self._integ1_us = us

    def _apply_integ2(self):
        us = self._apply_integ(self.device2, self.integ2_entry_var,
                               self._integ2_min_us, self._integ2_max_us, "_integ2_fb")
        if us is not None: self._integ2_us = us

    def _update_integ_hints(self):
        def fmt(us): ms=us/1000.0; return f"{ms:.3f}" if ms<10 else f"{ms:.1f}"
        self._integ1_hint.set(f"range: {fmt(self._integ1_min_us)} – {fmt(self._integ1_max_us)} ms")
        if self.device2:
            self._integ2_hint.set(f"range: {fmt(self._integ2_min_us)} – {fmt(self._integ2_max_us)} ms")
        else:
            self._integ2_hint.set("not connected")

    # ─────────────────────────────────────────────────────────────────────────
    # Stage controls
    # ─────────────────────────────────────────────────────────────────────────
    def _stage_connect(self):
        port = self.stage_port_var.get().strip()
        try:    ch = int(self.stage_ch_var.get().strip())
        except ValueError:
            self._post_msg("ERROR  Stage channel must be integer.", "error"); return
        self.stage.port = port; self.stage.channel = ch
        try:
            self.stage.connect()
            self._stage_refresh_pos()
            self._post_msg(f"OK  Stage on {port} ch{ch}", "ok", 5000)
        except Exception as e:
            self._post_msg(f"STAGE ERROR  {e}", "error")

    def _stage_disconnect(self):
        try:
            self.stage.disconnect()
            self.stage_pos_var.set("-")
            self._post_msg("INFO  Stage disconnected.", "info", 3000)
        except Exception as e:
            self._post_msg(f"STAGE ERROR  {e}", "error")

    def _stage_refresh_pos(self):
        if not self.stage.connected:
            self._post_msg("WARN  Stage not connected.", "warn"); return
        try:
            self.stage_pos_var.set(f"{self.stage.get_current_position():.4f}")
        except Exception as e:
            self._post_msg(f"STAGE ERROR  {e}", "error")

    def _stage_move_abs(self):
        if not self.stage.connected:
            self._post_msg("ERROR  Stage not connected.", "error"); return
        try:    target = float(self.stage_abs_var.get().strip())
        except ValueError:
            self._post_msg("ERROR  Target must be a number.", "error"); return
        def _run():
            try:
                self._post_msg(f"INFO  Moving to {target}…", "info")
                self.stage.move_absolute_blocking(target)
                self._stage_refresh_pos()
                self._post_msg(f"OK  Stage at {self.stage.get_current_position():.4f}", "ok", 4000)
            except Exception as e:
                self._post_msg(f"STAGE ERROR  {e}", "error")
        threading.Thread(target=_run, daemon=True).start()

    def _stage_jog(self, direction):
        if not self.stage.connected:
            self._post_msg("ERROR  Stage not connected.", "error"); return
        try:    step = float(self.stage_step_var.get().strip()) * direction
        except ValueError:
            self._post_msg("ERROR  Step must be a number.", "error"); return
        def _run():
            try:
                self.stage.move_relative_blocking(step)
                self._stage_refresh_pos()
                self._post_msg(f"OK  Jogged {step:+.4f}  →  {self.stage.get_current_position():.4f}",
                               "ok", 3000)
            except Exception as e:
                self._post_msg(f"STAGE ERROR  {e}", "error")
        threading.Thread(target=_run, daemon=True).start()

    def _stage_stop(self):
        try:
            self.stage.stop()
            self._post_msg("WARN  Stage stopped.", "warn", 3000)
        except Exception as e:
            self._post_msg(f"STAGE ERROR  {e}", "error")

    # ─────────────────────────────────────────────────────────────────────────
    # FROG image plots
    # ─────────────────────────────────────────────────────────────────────────
    def _init_frog_plot(self):
        mplstyle.use("dark_background")
        has2 = self.device2 is not None

        self._frog_fig1 = Figure(facecolor=BG)
        self._frog_fig1.subplots_adjust(left=0.12, right=0.90, top=0.90, bottom=0.14)
        self._frog_ax1  = self._frog_fig1.add_subplot(1,1,1)
        self._style_frog_ax(self._frog_ax1, "Dev 1")
        self._frog_im1  = self._frog_ax1.imshow(np.zeros((1,1)), aspect="auto",
            origin="lower", cmap="inferno", interpolation="nearest")
        self._frog_cbar1 = self._frog_fig1.colorbar(self._frog_im1, ax=self._frog_ax1, pad=0.02)
        self._frog_cbar1.ax.tick_params(colors=SUBTEXT, labelsize=7)
        self._frog_cbar1.outline.set_edgecolor(BORDER)
        self._frog_canvas1 = FigureCanvasTkAgg(self._frog_fig1, master=self._frog_img_frame1)
        self._frog_canvas1.get_tk_widget().pack(fill="both", expand=True)
        self._frog_canvas1.draw()

        self._frog_fig2 = self._frog_ax2 = self._frog_cbar2 = self._frog_canvas2 = None
        if has2:
            self._frog_img_frame2.pack(side="left", fill="both", expand=True)
            tk.Frame(self._frog_img_frame2, bg=BORDER, width=1).pack(side="left", fill="y")
            self._frog_fig2 = Figure(facecolor=BG)
            self._frog_fig2.subplots_adjust(left=0.12, right=0.90, top=0.90, bottom=0.14)
            self._frog_ax2  = self._frog_fig2.add_subplot(1,1,1)
            self._style_frog_ax(self._frog_ax2, "Dev 2")
            self._frog_im2  = self._frog_ax2.imshow(np.zeros((1,1)), aspect="auto",
                origin="lower", cmap="inferno", interpolation="nearest")
            self._frog_cbar2 = self._frog_fig2.colorbar(self._frog_im2, ax=self._frog_ax2, pad=0.02)
            self._frog_cbar2.ax.tick_params(colors=SUBTEXT, labelsize=7)
            self._frog_cbar2.outline.set_edgecolor(BORDER)
            self._frog_canvas2 = FigureCanvasTkAgg(self._frog_fig2, master=self._frog_img_frame2)
            self._frog_canvas2.get_tk_widget().pack(fill="both", expand=True)
            self._frog_canvas2.draw()

    def _style_frog_ax(self, ax, dev_label="Dev 1"):
        ax.set_facecolor(BG)
        ax.tick_params(colors=SUBTEXT, labelsize=7)
        ax.set_xlabel("Delay (stage position)", color=SUBTEXT, fontsize=8, labelpad=4)
        ax.set_ylabel("Wavelength (nm)",         color=SUBTEXT, fontsize=8, labelpad=4)
        ax.set_title(f"FROG Trace  ({dev_label})  — waiting for data",
                     color=SUBTEXT, fontsize=8, fontfamily="monospace", loc="left")
        for sp in ax.spines.values(): sp.set_edgecolor(BORDER)

    def _frog_push_row(self, delay_pos, spectrum, which):
        if spectrum is None: return
        self._frog_img_queue.put((delay_pos, np.asarray(spectrum, dtype=float), which))
        self.after(0, self._frog_drain_queue)

    def _frog_drain_queue(self):
        c1 = c2 = False
        while not self._frog_img_queue.empty():
            try:
                delay_pos, row, which = self._frog_img_queue.get_nowait()
            except queue.Empty: break
            if which == 1:
                self._frog_img_delays_dev1.append(delay_pos)
                self._frog_img_rows_dev1.append(row)
                c1 = True
            else:
                self._frog_img_delays_dev2.append(delay_pos)
                self._frog_img_rows_dev2.append(row)
                c2 = True
        if c1:
            self._frog_redraw_one(self._frog_ax1, self._frog_cbar1, self._frog_canvas1,
                self._frog_img_delays_dev1, self._frog_img_rows_dev1, self.wl1, "Dev 1")
        if c2 and self._frog_ax2 is not None:
            self._frog_redraw_one(self._frog_ax2, self._frog_cbar2, self._frog_canvas2,
                self._frog_img_delays_dev2, self._frog_img_rows_dev2, self.wl2, "Dev 2")

    def _frog_redraw_one(self, ax, cbar, canvas, delays, rows, wl, label):
        if not rows: return
        matrix     = np.array(rows)
        delays_arr = np.array(delays)
        wl_arr     = np.array(wl) if wl else np.arange(matrix.shape[1])
        ax.cla(); self._style_frog_ax(ax, label)
        d0 = delays_arr[0]
        d1 = delays_arr[-1] if len(delays_arr) > 1 else delays_arr[0] + 1e-9
        w0, w1 = (wl_arr[0], wl_arr[-1]) if len(wl_arr) >= 2 else (0, matrix.shape[1])
        im = ax.imshow(matrix.T, aspect="auto", origin="lower",
                       extent=[d0, d1, w0, w1], cmap="inferno", interpolation="nearest")
        cbar.update_normal(im)
        n = len(delays); pl = "s" if n != 1 else ""
        ax.set_title(f"FROG Trace  ({label})  —  {n} step{pl}",
                     color=TEXT, fontsize=8, fontfamily="monospace", loc="left")
        ax.set_xlabel("Delay (stage position)", color=SUBTEXT, fontsize=8, labelpad=4)
        ax.set_ylabel("Wavelength (nm)",         color=SUBTEXT, fontsize=8, labelpad=4)
        canvas.draw_idle()

    def _frog_redraw_image(self):
        self._frog_redraw_one(self._frog_ax1, self._frog_cbar1, self._frog_canvas1,
            self._frog_img_delays_dev1, self._frog_img_rows_dev1, self.wl1, "Dev 1")
        if self._frog_ax2 is not None:
            self._frog_redraw_one(self._frog_ax2, self._frog_cbar2, self._frog_canvas2,
                self._frog_img_delays_dev2, self._frog_img_rows_dev2, self.wl2, "Dev 2")

    def _frog_clear_image(self):
        self._frog_img_delays_dev1 = []; self._frog_img_rows_dev1 = []
        self._frog_img_delays_dev2 = []; self._frog_img_rows_dev2 = []
        self._frog_img_wl = []
        while not self._frog_img_queue.empty():
            try: self._frog_img_queue.get_nowait()
            except queue.Empty: break
        for ax, cbar, canvas, lbl in [
                (self._frog_ax1, self._frog_cbar1, self._frog_canvas1, "Dev 1"),
                (self._frog_ax2, self._frog_cbar2, self._frog_canvas2, "Dev 2")]:
            if ax is None: continue
            ax.cla(); self._style_frog_ax(ax, lbl)
            _im = ax.imshow(np.zeros((1,1)), aspect="auto", origin="lower", cmap="inferno")
            cbar.update_normal(_im)
            canvas.draw_idle()

    # ─────────────────────────────────────────────────────────────────────────
    # FROG scan controls
    # ─────────────────────────────────────────────────────────────────────────
    def _frog_log_write(self, text, tag="info"):
        def _do():
            self._frog_log.configure(state="normal")
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            self._frog_log.insert("end", f"[{ts}]  {text}\n", tag)
            self._frog_log.see("end")
            self._frog_log.configure(state="disabled")
        self.after(0, _do)

    def _frog_set_progress(self, pct, label, steps_label=""):
        def _do():
            self._frog_progress_bar["value"] = pct
            self.frog_progress_var.set(label)
            self.frog_steps_var.set(steps_label)
        self.after(0, _do)

    def _frog_pick_savedir(self):
        d = filedialog.askdirectory(title="Select save directory",
                                    initialdir=self.frog_savedir_var.get())
        if d: self.frog_savedir_var.set(d)

    def _frog_start_dummy(self):
        self.frog_dummy_var.set(True)
        self._frog_start()

    def _frog_start(self):
        if self.frog_running:
            self._post_msg("WARN  Scan already running.", "warn"); return
        if not self.device1:
            self._post_msg("ERROR  No spectrometer connected.", "error"); return
        if not self.stage.connected:
            self._post_msg("ERROR  Stage not connected.", "error"); return

        try:
            start  = float(self.frog_start_var.get())
            stop   = float(self.frog_stop_var.get())
            step   = float(self.frog_step_var.get())
            it1_ms = float(self.frog_integ1_var.get())
            it2_ms = float(self.frog_integ2_var.get())
            avg1   = max(1, int(self.frog_avg1_var.get()))
            avg2   = max(1, int(self.frog_avg2_var.get()))
        except ValueError as e:
            self._post_msg(f"ERROR  Invalid scan parameter: {e}", "error"); return

        if step <= 0:
            self._post_msg("ERROR  Step size must be > 0.", "error"); return
        if stop <= start:
            self._post_msg("ERROR  Stop must be > start.", "error"); return

        dummy_run = self.frog_dummy_var.get()

        if dummy_run:
            folder_path = None; base_name = "dummy"
        else:
            savedir   = self.frog_savedir_var.get().strip() or os.getcwd()
            base_name = self.frog_folder_var.get().strip() or "frog_data"
            dt_prefix = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            proposed  = os.path.join(savedir, f"{dt_prefix}_{base_name}")
            folder_path = proposed
            suffix = 1
            while os.path.exists(folder_path):
                folder_path = f"{proposed}_{suffix:03d}"; suffix += 1
            try:
                os.makedirs(folder_path)
            except Exception as e:
                self._post_msg(f"ERROR  Cannot create folder: {e}", "error"); return
            # Remember this folder so postprocessing and retrieval default to it
            self._last_frog_folder = os.path.abspath(folder_path)
            self._pp_savedir_var.set(self._last_frog_folder)
            self._fr_savedir_var.set(self._last_frog_folder)
            self._pp_folder.set(self._last_frog_folder)
            self._fr_folder_var.set(self._last_frog_folder)

        # Reset image
        self._frog_img_delays_dev1 = []; self._frog_img_rows_dev1 = []
        self._frog_img_delays_dev2 = []; self._frog_img_rows_dev2 = []
        self._frog_img_wl = []
        while not self._frog_img_queue.empty():
            try: self._frog_img_queue.get_nowait()
            except queue.Empty: break
        self.after(0, self._frog_clear_image)

        self.frog_running = True
        self.frog_abort_flag.clear()

        params = dict(start=start, stop=stop, step=step,
                      it1_ms=it1_ms, it2_ms=it2_ms, avg1=avg1, avg2=avg2,
                      folder=folder_path, base_name=base_name, dummy_run=dummy_run)
        self.frog_thread = threading.Thread(target=self._frog_loop, kwargs=params, daemon=True)
        self.frog_thread.start()

    def _frog_abort(self):
        if self.frog_running:
            self.frog_abort_flag.set()
            self.stage.stop()
            self._post_msg("WARN  Scan abort requested…", "warn")
        else:
            self._post_msg("INFO  No scan running.", "info", 2000)

    # ─────────────────────────────────────────────────────────────────────────
    # FROG scan loop
    # ─────────────────────────────────────────────────────────────────────────
    def _frog_loop(self, start, stop, step, it1_ms, it2_ms,
                   avg1, avg2, folder, base_name, dummy_run=False):
        try:
            n_steps   = int(round((stop - start) / step)) + 1
            positions = [start + i * step for i in range(n_steps)]
            n_total   = len(positions)
            mode_str  = "DUMMY (no save)" if dummy_run else f"→ {folder}"

            self._frog_log_write(
                f"Scan: {start} → {stop}, step {step}  ({n_total} pos)  [{mode_str}]", "ok")
            if not dummy_run:
                self._frog_log_write(f"Folder: {os.path.abspath(folder)}", "info")

            it1_us = int(it1_ms * 1000); it2_us = int(it2_ms * 1000)
            try: self.device1.set_integration_time(it1_us)
            except Exception as e: self._frog_log_write(f"WARN  Dev1 integ: {e}", "warn")
            if self.device2:
                try: self.device2.set_integration_time(it2_us)
                except Exception as e: self._frog_log_write(f"WARN  Dev2 integ: {e}", "warn")

            if not dummy_run:
                self._frog_save_settings(folder, base_name, start, stop, step,
                                         it1_ms, it2_ms, avg1, avg2, n_total)
                self._frog_save_cal_bg(folder, base_name)

            scan_start_dt = datetime.datetime.now()
            _rows1 = []; _pos1 = []
            _rows2 = []; _pos2 = []

            for idx, pos in enumerate(positions):
                if self.frog_abort_flag.is_set():
                    self._frog_log_write("Scan ABORTED.", "err")
                    self._post_msg("WARN  Scan aborted.", "warn")
                    self._frog_set_progress(0, "Aborted", ""); return

                pct = (idx / n_total) * 100
                self._frog_set_progress(pct, f"Step {idx+1}/{n_total}  pos {pos:.4f}", f"{pct:.0f}%")
                self._frog_log_write(f"Moving to {pos:.4f}…", "info")

                try:
                    self.stage.move_absolute_blocking(pos)
                except Exception as e:
                    self._frog_log_write(f"STAGE ERROR at {pos}: {e}", "err")
                    self._post_msg(f"STAGE ERROR  {e}", "error"); return

                try:    actual_pos = self.stage.get_current_position()
                except: actual_pos = pos

                # Acquire raw
                raw1 = self._frog_acquire_raw(self.device1, avg1, "Dev1")
                raw2 = self._frog_acquire_raw(self.device2, avg2, "Dev2") if self.device2 else None

                # Process (cal + bg)
                bg1 = self._bg1 if (self._bg1_active.get() and self._bg1 is not None) else None
                bg2 = self._bg2 if (self._bg2_active.get() and self._bg2 is not None) else None
                spec1 = list(_process_spectrum(raw1, self._cal1, bg1, len(raw1))) if raw1 is not None else None
                spec2 = list(_process_spectrum(raw2, self._cal2, bg2, len(raw2))) if raw2 is not None else None

                if spec1 is not None: self._frog_push_row(actual_pos, spec1, which=1)
                if spec2 is not None: self._frog_push_row(actual_pos, spec2, which=2)

                if self.frog_abort_flag.is_set(): continue

                if dummy_run:
                    self._frog_log_write(f"  pos {actual_pos:.4f}  displayed.", "info")
                else:
                    if spec1 is not None:
                        _rows1.append(np.array(spec1, dtype=float))
                        _pos1.append(actual_pos)
                    if spec2 is not None:
                        _rows2.append(np.array(spec2, dtype=float))
                        _pos2.append(actual_pos)
                    self._frog_log_write(f"  pos {actual_pos:.4f}  acquired.", "ok")

            # Write FROG3 files after scan
            if not dummy_run:
                opt_f = float(self._fr_optfactor_var.get()) if hasattr(self, "_fr_optfactor_var") else 2.0
                cmts = [f"FROG Measurement {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                        f"Folder: {base_name}"]
                if _rows1:
                    fp = os.path.join(folder, f"{base_name}_{self._dtype1}.frog")
                    _write_frog3_file(fp, self.wl1, _pos1, np.array(_rows1),
                                     opt_factor=opt_f, comment_lines=cmts)
                    self._frog_log_write(f"FROG3 saved: {os.path.basename(fp)}", "ok")
                if _rows2:
                    fp = os.path.join(folder, f"{base_name}_{self._dtype2}.frog")
                    _write_frog3_file(fp, self.wl2, _pos2, np.array(_rows2),
                                     opt_factor=opt_f, comment_lines=cmts)
                    self._frog_log_write(f"FROG3 saved: {os.path.basename(fp)}", "ok")

            elapsed = (datetime.datetime.now() - scan_start_dt).total_seconds()
            self._frog_set_progress(100, "Complete!", f"Done in {elapsed:.1f} s")
            self._frog_log_write(f"Scan complete — {n_total} steps in {elapsed:.1f} s", "ok")
            if dummy_run:
                self._post_msg(f"OK  Dummy scan done. {n_total} steps displayed.", "ok")
            else:
                # Keep pp/fr save dirs pointing at the completed scan folder
                if folder and os.path.isdir(folder):
                    abs_f = os.path.abspath(folder)
                    self.after(0, lambda f=abs_f: (
                        self._pp_savedir_var.set(f),
                        self._fr_savedir_var.set(f)))
                self._post_msg(f"OK  FROG scan done. Saved to '{folder}'.", "ok")

        except Exception as e:
            self._frog_log_write(f"FATAL: {e}", "err")
            self._post_msg(f"FROG ERROR  {e}", "error")
        finally:
            self.frog_running = False

    def _frog_acquire_raw(self, device, averages, label):
        """Return averaged raw numpy array (no cal/bg applied)."""
        try:
            acc = None
            for _ in range(averages):
                sp  = np.array(device.get_formatted_spectrum(), dtype=float)
                acc = sp if acc is None else acc + sp
            return acc / averages
        except Exception as e:
            self._frog_log_write(f"  ACQ ERROR {label}: {e}", "err")
            self._post_msg(f"ACQ ERROR  {label}: {e}", "error")
            return None

    def _frog_save_spectrum_step(self, filepath, wavelengths, intensities, pos, idx):
        """
        Save one step into a growing file.
        First call creates the file with a wavelength header column.
        Subsequent calls append the intensity column.
        Uses a tab-delimited matrix: rows=wavelength, cols=delay steps.
        """
        try:
            wl = np.array(wavelengths) if wavelengths else np.arange(len(intensities))
            it = np.array(intensities)

            if not os.path.exists(filepath):
                # First step: write wavelength + first intensity column
                header = f"# FROG spectrogram — delay steps as columns\n"
                header += f"# wavelength_nm\tpos_{pos:+.6f}"
                data = np.column_stack([wl, it])
                with open(filepath, "w") as f:
                    f.write(header + "\n")
                    np.savetxt(f, data, fmt="%.6f", delimiter="\t")
            else:
                # Load existing, append new column
                existing = np.loadtxt(filepath, comments="#", delimiter="\t")
                with open(filepath, "r") as f:
                    lines = f.readlines()
                header_lines = [l for l in lines if l.startswith("#")]
                header_lines[0] = header_lines[0].rstrip()  # keep first comment
                header_lines[-1] = header_lines[-1].rstrip() + f"\tpos_{pos:+.6f}\n"
                data = np.column_stack([existing, it])
                with open(filepath, "w") as f:
                    for h in header_lines:
                        f.write(h if h.endswith("\n") else h + "\n")
                    np.savetxt(f, data, fmt="%.6f", delimiter="\t")
        except Exception as e:
            self._frog_log_write(f"  SAVE ERROR: {e}", "err")
            self._post_msg(f"SAVE ERROR  {e}", "error")

    def _frog_save_cal_bg(self, folder, base_name):
        """Save copies of active background and calibration arrays into the scan folder."""
        def save_arr(arr, fname, wl):
            try:
                wl_arr = np.array(wl) if wl else np.arange(len(arr))
                data   = np.column_stack([wl_arr, arr])
                with open(fname, "w") as f:
                    f.write("# wavelength_nm\tintensity\n")
                    np.savetxt(f, data, fmt="%.6f", delimiter="\t")
            except Exception as e:
                self._frog_log_write(f"  AUX SAVE ERROR {fname}: {e}", "err")

        # Device 1
        if self._bg1 is not None and self._bg1_active.get():
            save_arr(self._bg1, os.path.join(folder, f"{base_name}_background_{self._dtype1}.txt"), self.wl1)
            self._frog_log_write(f"Dev1 background saved.", "info")
        if self._cal1 is not None:
            save_arr(self._cal1, os.path.join(folder, f"{base_name}_calibrationfile_{self._dtype1}.txt"), self.wl1)
            self._frog_log_write(f"Dev1 calibration saved.", "info")
        # Device 2
        if self._bg2 is not None and self._bg2_active.get():
            save_arr(self._bg2, os.path.join(folder, f"{base_name}_background_{self._dtype2}.txt"), self.wl2)
            self._frog_log_write(f"Dev2 background saved.", "info")
        if self._cal2 is not None:
            save_arr(self._cal2, os.path.join(folder, f"{base_name}_calibrationfile_{self._dtype2}.txt"), self.wl2)
            self._frog_log_write(f"Dev2 calibration saved.", "info")

    def _frog_save_settings(self, folder, base_name, start, stop, step,
                             it1_ms, it2_ms, avg1, avg2, n_positions):
        try:
            path = os.path.join(folder, f"{base_name}_settings.txt")
            now  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            lines = [
                "# FROG Measurement Settings",
                f"# Generated: {now}",
                "",
                f"folder_name            = {base_name}",
                f"actual_folder          = {os.path.abspath(folder)}",
                "",
                "# Scan parameters",
                f"start_position         = {start}",
                f"stop_position          = {stop}",
                f"step_size              = {step}",
                f"total_positions        = {n_positions}",
                "",
                "# Spectrometer settings",
                f"dev1_serial            = {self.serial1_var.get()}",
                f"dev1_model             = {self.model1_var.get()}",
                f"dev1_type              = {self._dtype1}",
                f"dev1_integration_ms    = {it1_ms}",
                f"dev1_averages          = {avg1}",
                f"dev1_calibration_file  = {self._cal1_path or 'none'}",
                f"dev1_background_active = {self._bg1_active.get()}",
                "",
                f"dev2_serial            = {self.serial2_var.get()}",
                f"dev2_model             = {self.model2_var.get()}",
                f"dev2_type              = {self._dtype2}",
                f"dev2_integration_ms    = {it2_ms}",
                f"dev2_averages          = {avg2}",
                f"dev2_calibration_file  = {self._cal2_path or 'none'}",
                f"dev2_background_active = {self._bg2_active.get()}",
                "",
                "# Stage settings",
                f"stage_port             = {self.stage.port}",
                f"stage_channel          = {self.stage.channel}",
                f"stage_baud             = {AgilisStage.BAUD}",
            ]
            with open(path, "w") as f:
                f.write("\n".join(lines) + "\n")
            self._frog_log_write(f"Settings → {path}", "info")
        except Exception as e:
            self._frog_log_write(f"  SETTINGS SAVE ERROR: {e}", "err")
            self._post_msg(f"SETTINGS SAVE ERROR  {e}", "error")

    # ─────────────────────────────────────────────────────────────────────────
    # Message bar
    # ─────────────────────────────────────────────────────────────────────────
    def _post_msg(self, text, level="info", auto_clear_ms=0):
        colour_map = {"info": TEXT, "ok": ACCENT2, "warn": YELLOW, "error": RED}
        color = colour_map.get(level, TEXT)
        def _do():
            self.msg_var.set(text)
            self._msg_lbl.configure(fg=color)
            if self._msg_clear_id is not None:
                self.after_cancel(self._msg_clear_id)
                self._msg_clear_id = None
            if auto_clear_ms > 0:
                self._msg_clear_id = self.after(auto_clear_ms, self._clear_msg)
        self.after(0, _do)

    def _clear_msg(self):
        self.msg_var.set(""); self._msg_clear_id = None

    def _set_status(self, text, color):
        self.status_var.set(f"  {text}  ")
        self._status_lbl.configure(bg=color, fg=BG)

    # ─────────────────────────────────────────────────────────────────────────
    # Shutdown
    # ─────────────────────────────────────────────────────────────────────────
    def _on_close(self):
        self.running = False
        if self.acq_thread: self.acq_thread.join(timeout=1)
        self.frog_abort_flag.set()
        if self.frog_thread: self.frog_thread.join(timeout=5)
        try:
            if self.device1: self.device1.close_device()
            if self.device2: self.device2.close_device()
        except Exception as e: print(f"[CLOSE ERROR] {e}")
        try: self.stage.disconnect()
        except Exception: pass
        self.destroy()


if __name__ == "__main__":
    app = SpectrometerApp()
    app.mainloop()