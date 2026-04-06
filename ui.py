import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from core import TIMEFRAME_TO_DAYS, fetch_xrp_market_chart, predict_future, make_trajectory_metrics
from patches import PATCHES, AppContext, apply_enabled_patches


APP_NAME = "XRP Predictor"
APP_VERSION = "1.0.0 (modular)"

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME} {APP_VERSION}")
        self.geometry("1250x780")
        self.minsize(1120, 700)

        # state
        self.df = pd.DataFrame()
        self.pred_df = pd.DataFrame()
        self.notes = []
        self.artifacts = {}

        # patch toggles
        self.patch_vars = {k: tk.BooleanVar(value=p.enabled_by_default) for k, p in PATCHES.items()}

        # settings
        self.timeframe_var = tk.StringVar(value="30 Days")
        self.method_var = tk.StringVar(value="Linear Trend")
        self.horizon_var = tk.IntVar(value=60)

        self.dark_mode_var = tk.BooleanVar(value=True)

        self.band_k_var = tk.DoubleVar(value=1.5)
        self.ma_fast_var = tk.IntVar(value=20)
        self.ma_slow_var = tk.IntVar(value=50)
        self.bb_period_var = tk.IntVar(value=20)
        self.bb_k_var = tk.DoubleVar(value=2.0)
        self.rsi_period_var = tk.IntVar(value=14)
        self.backtest_window_var = tk.IntVar(value=120)
        self.backtest_span_var = tk.IntVar(value=240)

        self._build_ui()
        self._build_chart()
        self.apply_theme(self.dark_mode_var.get())

        self.load_data()

    # ---------------- theme ----------------
    def apply_theme(self, dark: bool):
        style = ttk.Style(self)
        style.theme_use("clam")

        if dark:
            bg = "#111318"
            fg = "#E6E6E6"
            panel = "#161A22"
            entry = "#1B2030"
            accent = "#2A3147"
            grid_alpha = 0.25
            mpl_face = "#0F1116"
            mpl_axes = "#0F1116"
            mpl_text = "#E6E6E6"
        else:
            bg = "#F3F4F6"
            fg = "#111111"
            panel = "#FFFFFF"
            entry = "#FFFFFF"
            accent = "#E5E7EB"
            grid_alpha = 0.25
            mpl_face = "#FFFFFF"
            mpl_axes = "#FFFFFF"
            mpl_text = "#111111"

        self.configure(bg=bg)
        for frame in (self.left, self.right):
            frame.configure(style="Panel.TFrame")

        style.configure("Panel.TFrame", background=panel)
        style.configure("TFrame", background=panel)
        style.configure("TLabel", background=panel, foreground=fg)
        style.configure("TCheckbutton", background=panel, foreground=fg)
        style.configure("TButton", background=accent)
        style.configure("TCombobox", fieldbackground=entry, background=entry, foreground=fg)
        style.configure("TScale", background=panel)

        # Matplotlib theme
        self.fig.set_facecolor(mpl_face)
        self.ax_price.set_facecolor(mpl_axes)
        self.ax_rsi.set_facecolor(mpl_axes)

        for ax in (self.ax_price, self.ax_rsi):
            ax.tick_params(colors=mpl_text)
            ax.xaxis.label.set_color(mpl_text)
            ax.yaxis.label.set_color(mpl_text)
            ax.title.set_color(mpl_text)
            for spine in ax.spines.values():
                spine.set_color(mpl_text)
            ax.grid(True, alpha=grid_alpha)

        self._redraw()

    # ---------------- UI ----------------
    def _build_ui(self):
        root = ttk.Frame(self, padding=10, style="Panel.TFrame")
        root.pack(fill=tk.BOTH, expand=True)

        self.left = ttk.Frame(root, padding=10, style="Panel.TFrame")
        self.left.pack(side=tk.LEFT, fill=tk.Y)

        self.right = ttk.Frame(root, padding=10, style="Panel.TFrame")
        self.right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(self.left, text="XRP Predictor", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 6))

        # Dark mode toggle
        ttk.Checkbutton(
            self.left,
            text="Dark mode",
            variable=self.dark_mode_var,
            command=lambda: self.apply_theme(self.dark_mode_var.get())
        ).pack(anchor="w", pady=(0, 10))

        ttk.Separator(self.left).pack(fill="x", pady=8)

        ttk.Label(self.left, text="Timeframe").pack(anchor="w")
        ttk.Combobox(self.left, textvariable=self.timeframe_var, values=list(TIMEFRAME_TO_DAYS.keys()), state="readonly") \
            .pack(fill="x", pady=(2, 8))

        ttk.Label(self.left, text="Prediction method").pack(anchor="w")
        ttk.Combobox(self.left, textvariable=self.method_var, values=["Linear Trend", "EMA Drift"], state="readonly") \
            .pack(fill="x", pady=(2, 8))

        ttk.Label(self.left, text="Horizon (future points)").pack(anchor="w")
        self.horizon_scale = ttk.Scale(self.left, from_=10, to=300, orient="horizontal", command=self._on_horizon)
        self.horizon_scale.set(self.horizon_var.get())
        self.horizon_scale.pack(fill="x", pady=(2, 0))
        self.horizon_lbl = ttk.Label(self.left, text=f"{self.horizon_var.get()} points")
        self.horizon_lbl.pack(anchor="w", pady=(0, 8))

        row = ttk.Frame(self.left, style="Panel.TFrame")
        row.pack(fill="x", pady=(4, 8))
        ttk.Button(row, text="Refresh data", command=self.load_data).pack(side=tk.LEFT, expand=True, fill="x", padx=(0, 6))
        ttk.Button(row, text="Predict", command=self.predict).pack(side=tk.LEFT, expand=True, fill="x")

        ttk.Button(self.left, text="Export chart (PNG)", command=self.export_png).pack(fill="x", pady=(0, 8))

        ttk.Separator(self.left).pack(fill="x", pady=8)

        ttk.Label(self.left, text="Patches", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        for k, p in PATCHES.items():
            ttk.Checkbutton(self.left, text=p.name, variable=self.patch_vars[k], command=self._redraw).pack(anchor="w")
            ttk.Label(self.left, text=p.description, wraplength=360).pack(anchor="w", padx=(18, 0), pady=(0, 6))

        ttk.Separator(self.left).pack(fill="x", pady=8)

        ttk.Label(self.left, text="Settings", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self._int_slider("EMA fast", self.ma_fast_var, 5, 60)
        self._int_slider("EMA slow", self.ma_slow_var, 10, 200)
        self._int_slider("Boll period", self.bb_period_var, 10, 60)
        self._float_slider("Boll k", self.bb_k_var, 1.0, 4.0)
        self._int_slider("RSI period", self.rsi_period_var, 7, 30)
        self._float_slider("Band k", self.band_k_var, 0.5, 4.0)

        ttk.Separator(self.left).pack(fill="x", pady=8)

        ttk.Label(self.left, text="Backtest", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self._int_slider("Window", self.backtest_window_var, 30, 300)
        self._int_slider("Span", self.backtest_span_var, 60, 600)

        ttk.Separator(self.left).pack(fill="x", pady=8)

        ttk.Label(self.left, text="Confidence", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.conf_bar = ttk.Progressbar(self.left, orient="horizontal", mode="determinate", maximum=100)
        self.conf_bar.pack(fill="x", pady=(4, 4))
        self.conf_lbl = ttk.Label(self.left, text="—")
        self.conf_lbl.pack(anchor="w")

        ttk.Separator(self.left).pack(fill="x", pady=8)

        ttk.Label(self.left, text="Notes", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.notes_text = tk.Text(self.left, height=12, width=48, wrap="word")
        self.notes_text.pack(fill="both", expand=False, pady=(4, 0))
        self.notes_text.configure(state="disabled")

    def _int_slider(self, label, var, a, b):
        ttk.Label(self.left, text=label).pack(anchor="w", pady=(4, 0))
        s = ttk.Scale(self.left, from_=a, to=b, orient="horizontal",
                      command=lambda v: self._set_int(var, v))
        s.set(var.get())
        s.pack(fill="x")
        lab = ttk.Label(self.left, text=str(var.get()))
        lab.pack(anchor="w")
        var._lab = lab  # type: ignore

    def _float_slider(self, label, var, a, b):
        ttk.Label(self.left, text=label).pack(anchor="w", pady=(4, 0))
        s = ttk.Scale(self.left, from_=a, to=b, orient="horizontal",
                      command=lambda v: self._set_float(var, v))
        s.set(var.get())
        s.pack(fill="x")
        lab = ttk.Label(self.left, text=f"{var.get():.2f}")
        lab.pack(anchor="w")
        var._lab = lab  # type: ignore

    def _set_int(self, var, v):
        var.set(int(float(v)))
        var._lab.config(text=str(var.get()))  # type: ignore
        self._redraw()

    def _set_float(self, var, v):
        var.set(float(v))
        var._lab.config(text=f"{var.get():.2f}")  # type: ignore
        self._redraw()

    def _on_horizon(self, v):
        self.horizon_var.set(int(float(v)))
        self.horizon_lbl.config(text=f"{self.horizon_var.get()} points")

    # ---------------- chart ----------------
    def _build_chart(self):
        self.fig = Figure(figsize=(9.5, 6.2), dpi=100)
        gs = self.fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.15)
        self.ax_price = self.fig.add_subplot(gs[0])
        self.ax_rsi = self.fig.add_subplot(gs[1], sharex=self.ax_price)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ---------------- actions ----------------
    def enabled_patches(self):
        return {k: v.get() for k, v in self.patch_vars.items()}

    def load_data(self):
        try:
            days = TIMEFRAME_TO_DAYS.get(self.timeframe_var.get(), 30)
            self.df = fetch_xrp_market_chart(days=days)
            self.pred_df = pd.DataFrame()
            self._redraw()
        except Exception as e:
            messagebox.showerror("Load error", str(e))

    def predict(self):
        try:
            if self.df.empty:
                return
            self.pred_df = predict_future(self.df, self.horizon_var.get(), self.method_var.get())
            self._redraw()
        except Exception as e:
            messagebox.showerror("Predict error", str(e))

    def export_png(self):
        if self.df.empty:
            return
        default_name = f"xrp_chart_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[("PNG Image", "*.png")],
            title="Save chart as PNG"
        )
        if not file_path:
            return
        try:
            self.fig.savefig(file_path, dpi=150, bbox_inches="tight")
            messagebox.showinfo("Saved", f"Saved:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))

    # ---------------- redraw pipeline ----------------
    def _redraw(self):
        if self.df.empty:
            return

        # run patches
        ctx = AppContext(
            df=self.df,
            pred_df=self.pred_df,
            notes=[],
            artifacts={},
            pred_method=self.method_var.get(),
            band_k=float(self.band_k_var.get()),
            ma_fast=int(self.ma_fast_var.get()),
            ma_slow=int(self.ma_slow_var.get()),
            bb_period=int(self.bb_period_var.get()),
            bb_k=float(self.bb_k_var.get()),
            rsi_period=int(self.rsi_period_var.get()),
            backtest_window=int(self.backtest_window_var.get()),
            backtest_span=int(self.backtest_span_var.get()),
        )
        apply_enabled_patches(ctx, self.enabled_patches())
        self.notes = ctx.notes
        self.artifacts = ctx.artifacts

        # update confidence widget
        conf = self.artifacts.get("confidence")
        if isinstance(conf, dict):
            score = float(conf.get("score", 0.0))
            self.conf_bar["value"] = score
            self.conf_lbl.config(text=f"{score:.0f}/100 | acc={conf.get('acc', 0)*100:.1f}% | err={conf.get('mae', 0)*100:.2f}% | n={conf.get('n', 0)}")
        else:
            self.conf_bar["value"] = 0
            self.conf_lbl.config(text="—")

        # update notes box
        self.notes_text.configure(state="normal")
        self.notes_text.delete("1.0", tk.END)
        self.notes_text.insert("1.0", "\n".join(self.notes) if self.notes else "(no notes)")
        self.notes_text.configure(state="disabled")

        # draw chart
        self.ax_price.clear()
        self.ax_rsi.clear()

        self.ax_price.plot(self.df["time"], self.df["price"], label="XRP Price")

        # overlays
        ema_df = self.artifacts.get("ema_series")
        if isinstance(ema_df, pd.DataFrame) and not ema_df.empty:
            f = int(self.ma_fast_var.get())
            s = int(self.ma_slow_var.get())
            if f"ema_{f}" in ema_df.columns:
                self.ax_price.plot(ema_df["time"], ema_df[f"ema_{f}"], label=f"EMA{f}")
            if f"ema_{s}" in ema_df.columns:
                self.ax_price.plot(ema_df["time"], ema_df[f"ema_{s}"], label=f"EMA{s}")

        bb_df = self.artifacts.get("bb_series")
        if isinstance(bb_df, pd.DataFrame) and not bb_df.empty:
            self.ax_price.plot(bb_df["time"], bb_df["bb_mid"], linestyle=":", label="BB Mid")
            self.ax_price.fill_between(bb_df["time"], bb_df["bb_lower"], bb_df["bb_upper"], alpha=0.12, label="Bollinger")

        # prediction
        if not self.pred_df.empty:
            self.ax_price.plot(self.pred_df["time"], self.pred_df["pred_price"], linestyle="--", label="Predicted")
            self.ax_price.plot(
                [self.df["time"].iloc[-1], self.pred_df["time"].iloc[0]],
                [self.df["price"].iloc[-1], self.pred_df["pred_price"].iloc[0]],
                linestyle="--",
            )

        bands = self.artifacts.get("pred_bands")
        if isinstance(bands, pd.DataFrame) and not bands.empty:
            self.ax_price.fill_between(bands["time"], bands["lower"], bands["upper"], alpha=0.18, label="Pred Band")

        self.ax_price.set_title("XRP — Price / Overlays / Prediction")
        self.ax_price.set_ylabel("USD")
        self.ax_price.legend(loc="upper left")

        # RSI panel (only if overlays patch enabled)
        rsi_df = self.artifacts.get("rsi_series")
        if isinstance(rsi_df, pd.DataFrame) and not rsi_df.empty:
            self.ax_rsi.plot(rsi_df["time"], rsi_df["rsi"], label="RSI")
            self.ax_rsi.axhline(70, linestyle="--", alpha=0.5)
            self.ax_rsi.axhline(30, linestyle="--", alpha=0.5)
            self.ax_rsi.set_ylim(0, 100)
            self.ax_rsi.set_ylabel("RSI")
            self.ax_rsi.legend(loc="upper left")
        else:
            self.ax_rsi.set_visible(False)

        # if RSI exists, ensure visible
        if isinstance(rsi_df, pd.DataFrame) and not rsi_df.empty:
            self.ax_rsi.set_visible(True)
            self.ax_rsi.set_xlabel("Time (UTC)")

        self.fig.autofmt_xdate()
        self.canvas.draw()