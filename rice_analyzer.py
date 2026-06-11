"""
Smart Rice Quality Analyzer
Deteksi Kualitas Beras: BERSIH vs KOTOR
Berbasis Pengolahan Citra Digital (OpenCV)
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import os
import time


# ─────────────────────────────────────────────
# KONSTANTA & KONFIGURASI
# ─────────────────────────────────────────────
COLOR = {
    "bg_dark":      "#1B4332",
    "bg_main":      "#F8F9FA",
    "bg_panel":     "#FFFFFF",
    "green_primary":"#2D6A4F",
    "green_light":  "#52B788",
    "green_accent": "#95D5B2",
    "red_alert":    "#E63946",
    "yellow_warn":  "#F4A261",
    "text_dark":    "#1A1A2E",
    "text_gray":    "#6C757D",
    "border":       "#DEE2E6",
    "clean":        "#2D6A4F",
    "dirty":        "#E63946",
    "medium":       "#F4A261",
}

FONT = {
    "title":    ("Segoe UI", 20, "bold"),
    "subtitle": ("Segoe UI", 12),
    "label":    ("Segoe UI", 10, "bold"),
    "body":     ("Segoe UI", 10),
    "small":    ("Segoe UI", 8),
    "result":   ("Segoe UI", 28, "bold"),
    "stat":     ("Segoe UI", 16, "bold"),
}


# ─────────────────────────────────────────────
# CORE: ANALISIS CITRA BERAS
# ─────────────────────────────────────────────
class RiceAnalyzer:
    """
    Pipeline analisis kualitas beras:
    1. Preprocessing (grayscale, blur, threshold)
    2. Deteksi kontur butir
    3. Analisis warna tiap butir (bersih vs kotor)
    4. Klasifikasi keseluruhan sampel
    """

    # Threshold klasifikasi akhir
    CLEAN_THRESHOLD  = 85.0   # >= 85% butir bersih → BERSIH
    DIRTY_THRESHOLD  = 60.0   # < 60% butir bersih  → KOTOR
    # antara 60–85% → SEDANG

    # Parameter warna untuk "kotor" (di ruang HSV)
    # Kotoran beras biasanya berwarna kecoklatan, kehitaman, atau kuning gelap
    DIRTY_COLOR_RANGES = [
        # Coklat / kuning / jingga (termasuk yang terang)
        (np.array([10, 40, 30]),   np.array([30, 255, 255])),
        # Kehitaman / Sangat Gelap (batu, benda asing)
        (np.array([0, 0, 0]),      np.array([180, 255, 80])),
        # Coklat gelap / kemerahan
        (np.array([0, 40, 30]),    np.array([10, 255, 180])),
    ]

    def analyze(self, image_path: str, use_blur: bool = True, use_clahe: bool = True, use_morph: bool = True, use_watershed: bool = True) -> dict:
        """Jalankan analisis lengkap. Return dict hasil."""
        original = cv2.imread(image_path)
        if original is None:
            raise ValueError("Tidak dapat membaca file gambar.")

        # Resize agar konsisten
        h, w = original.shape[:2]
        max_dim = 800
        scale = min(max_dim / w, max_dim / h, 1.0)
        if scale < 1.0:
            original = cv2.resize(original, (int(w * scale), int(h * scale)))

        # ── 1. Preprocessing ──
        gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        if use_blur:
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        else:
            blurred = gray

        # Gunakan CLAHE untuk penyesuaian kontras lokal yang lebih merata
        if use_clahe:
            clahe   = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
            enhanced = clahe.apply(blurred)
        else:
            enhanced = blurred

        # Tentukan batasan area butir valid untuk heuristik
        img_area = original.shape[0] * original.shape[1]
        min_area = img_area * 0.0003
        max_area = img_area * 0.15

        # Jalankan segmentasi Otsu Standard dan Inverted secara paralel
        _, bin_std = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, bin_inv = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

        # Evaluasi Otsu Standard
        if use_morph:
            cleaned_std = cv2.morphologyEx(bin_std, cv2.MORPH_OPEN, kernel, iterations=2)
            cleaned_std = cv2.morphologyEx(cleaned_std, cv2.MORPH_CLOSE, kernel, iterations=2)
        else:
            cleaned_std = bin_std
        contours_std, _ = cv2.findContours(cleaned_std, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_std_count = sum(1 for c in contours_std if min_area < cv2.contourArea(c) < max_area)

        # Evaluasi Otsu Inverted
        if use_morph:
            cleaned_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, kernel, iterations=2)
            cleaned_inv = cv2.morphologyEx(cleaned_inv, cv2.MORPH_CLOSE, kernel, iterations=2)
        else:
            cleaned_inv = bin_inv
        contours_inv, _ = cv2.findContours(cleaned_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_inv_count = sum(1 for c in contours_inv if min_area < cv2.contourArea(c) < max_area)

        # Pilih metode yang mendeteksi butir valid paling banyak
        if valid_std_count >= valid_inv_count:
            morphed = cleaned_std
            selected_method = "Standard Otsu"
        else:
            morphed = cleaned_inv
            selected_method = "Inverted Otsu"

        if use_watershed:
            # ── 2. Pemisahan Butir Menempel (Local Maxima Watershed) ──
            sure_bg = cv2.dilate(morphed, kernel, iterations=3)
            dist = cv2.distanceTransform(morphed, cv2.DIST_L2, 5)
            dist_s = cv2.GaussianBlur(dist, (5, 5), 0)

            # Kernel dilasi 13x13 untuk mencari lokal maksima (cocok untuk dimensi max 800)
            dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            lmax = cv2.dilate(dist_s, dk)

            min_dist = 2.0
            sure_fg = np.uint8((dist_s == lmax) & (dist > min_dist)) * 255

            unknown = cv2.subtract(sure_bg, sure_fg)

            num_labels, markers = cv2.connectedComponents(sure_fg)
            markers = markers + 1
            markers[unknown == 255] = 0

            # Jalankan watershed pada citra asli (original)
            markers = cv2.watershed(original, markers)

            # Ekstrak mask butir yang terpisah (labels >= 2)
            separated = np.uint8(markers >= 2) * 255

            # Eroduksi ringan untuk memutuskan koneksi diagonal sisa
            cleaned = cv2.erode(separated, kernel, iterations=1)
        else:
            cleaned = morphed

        # ── 3. Temukan kontur butir ──
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Filter kontur berdasarkan area (gunakan min_area * 0.2 if watershed is used, otherwise min_area)
        area_thresh = min_area * 0.2 if use_watershed else min_area
        valid_cnts = [c for c in contours if area_thresh < cv2.contourArea(c) < max_area]

        # ── 3. Klasifikasi tiap butir ──
        clean_count = 0
        dirty_count = 0
        result_img  = original.copy()
        hsv         = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)

        grain_details = []

        for cnt in valid_cnts:
            # Buat mask untuk butir ini
            mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(mask, [cnt], -1, 255, -1)

            # Cek warna dalam area butir (HSV)
            is_dirty = self._is_grain_dirty(hsv, mask)

            # Hitung fitur geometri
            area      = cv2.contourArea(cnt)
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect_ratio = max(bw, bh) / (min(bw, bh) + 1e-5)

            label  = "KOTOR" if is_dirty else "BERSIH"
            color  = (60, 60, 220) if is_dirty else (50, 180, 50)   # BGR

            # Gambar kontur + label
            cv2.drawContours(result_img, [cnt], -1, color, 2)
            cx = x + bw // 2
            cy = y + bh // 2
            cv2.circle(result_img, (cx, cy), 3, color, -1)

            if is_dirty:
                dirty_count += 1
            else:
                clean_count += 1

            grain_details.append({
                "label":        label,
                "area":         area,
                "aspect_ratio": round(aspect_ratio, 2),
            })

        total = clean_count + dirty_count
        clean_pct = (clean_count / total * 100) if total > 0 else 0
        dirty_pct = 100 - clean_pct

        # ── 4. Kategori keseluruhan ──
        if clean_pct >= self.CLEAN_THRESHOLD:
            category = "BERSIH"
            cat_color = COLOR["clean"]
        elif clean_pct < self.DIRTY_THRESHOLD:
            category = "KOTOR"
            cat_color = COLOR["dirty"]
        else:
            category = "SEDANG"
            cat_color = COLOR["medium"]

        mode = "Latar Terang (Otsu Inverted)" if selected_method == "Inverted Otsu" else "Latar Gelap (Otsu Standard)"
        otsu_raw = bin_std if selected_method == "Standard Otsu" else bin_inv

        return {
            "category":    category,
            "cat_color":   cat_color,
            "total":       total,
            "clean":       clean_count,
            "dirty":       dirty_count,
            "clean_pct":   round(clean_pct, 1),
            "dirty_pct":   round(dirty_pct, 1),
            "result_img":  result_img,
            "binary_img":  cleaned,
            "details":     grain_details,
            "mode":        mode,
            "gray_img":    gray,
            "blur_img":    blurred if use_blur else None,
            "enhanced_img": enhanced if use_clahe else None,
            "otsu_img":    otsu_raw,
            "morphed_img": morphed if use_morph else None,
            "watershed_img": cleaned if use_watershed else None,
        }

    def _is_grain_dirty(self, hsv: np.ndarray, mask: np.ndarray) -> bool:
        """
        Cek apakah area dalam mask mengandung warna kotor.
        Menghitung proporsi piksel kotor terhadap total piksel butir.
        """
        total_px = cv2.countNonZero(mask)
        if total_px == 0:
            return False

        dirty_px = 0
        for lo, hi in self.DIRTY_COLOR_RANGES:
            range_mask = cv2.inRange(hsv, lo, hi)
            combined   = cv2.bitwise_and(range_mask, mask)
            dirty_px  += cv2.countNonZero(combined)

        # Jika > 20% piksel dalam butir termasuk range "kotor"
        return (dirty_px / total_px) > 0.20


# ─────────────────────────────────────────────
# GUI UTAMA
# ─────────────────────────────────────────────
class RiceAnalyzerApp:
    def __init__(self, root: tk.Tk):
        self.root     = root
        self.analyzer = RiceAnalyzer()
        self.img_path = None
        self.result   = None
        self._anim_jobs = []
        self.var_blur = tk.BooleanVar(value=True)
        self.var_clahe = tk.BooleanVar(value=True)
        self.var_morph = tk.BooleanVar(value=True)
        self.var_watershed = tk.BooleanVar(value=True)

        self._setup_window()
        self._build_ui()

    # ── Setup window ──────────────────────────
    def _setup_window(self):
        self.root.title("Smart Rice Quality Analyzer")
        self.root.geometry("1100x700")
        self.root.minsize(900, 600)
        self.root.configure(bg=COLOR["bg_main"])
        try:
            self.root.state("zoomed")
        except Exception:
            pass

    # ── Build UI ──────────────────────────────
    def _build_ui(self):
        # ── Header ──
        header = tk.Frame(self.root, bg=COLOR["green_primary"], height=70)
        header.pack(fill="x")
        header.pack_propagate(False)

        tk.Label(
            header,
            text="🌾  Smart Rice Quality Analyzer",
            font=FONT["title"],
            bg=COLOR["green_primary"],
            fg="white"
        ).pack(side="left", padx=24, pady=15)

        tk.Label(
            header,
            text="Deteksi Kualitas Beras | Bersih vs Kotor",
            font=FONT["subtitle"],
            bg=COLOR["green_primary"],
            fg=COLOR["green_accent"]
        ).pack(side="left", padx=0, pady=15)

        # ── Body: 3 kolom ──
        body = tk.Frame(self.root, bg=COLOR["bg_main"])
        body.pack(fill="both", expand=True, padx=16, pady=12)

        body.columnconfigure(0, weight=1, minsize=220)
        body.columnconfigure(1, weight=3)
        body.columnconfigure(2, weight=2, minsize=260)
        body.rowconfigure(0, weight=1)

        self._build_left_panel(body)
        self._build_center_panel(body)
        self._build_right_panel(body)

        # ── Status bar ──
        self.status_var = tk.StringVar(value="Selamat datang! Upload gambar beras untuk memulai analisis.")
        status = tk.Frame(self.root, bg=COLOR["bg_dark"], height=30)
        status.pack(fill="x", side="bottom")
        status.pack_propagate(False)
        tk.Label(
            status,
            textvariable=self.status_var,
            font=FONT["small"],
            bg=COLOR["bg_dark"],
            fg=COLOR["green_accent"],
            anchor="w"
        ).pack(fill="x", padx=12, pady=6)

    # ── Left Panel: Kontrol ──
    def _build_left_panel(self, parent):
        frame = tk.Frame(parent, bg=COLOR["bg_panel"], relief="flat",
                         bd=0, highlightbackground=COLOR["border"], highlightthickness=1)
        frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        # Judul panel
        tk.Label(frame, text="KONTROL", font=FONT["label"],
                 bg=COLOR["green_primary"], fg="white").pack(fill="x", pady=0)

        inner = tk.Frame(frame, bg=COLOR["bg_panel"])
        inner.pack(fill="both", expand=True, padx=16, pady=16)

        # Upload section
        tk.Label(inner, text="📁  Input Gambar", font=FONT["label"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_dark"]).pack(anchor="w", pady=(0, 6))

        self.btn_upload = tk.Button(
            inner, text="Upload Gambar Beras",
            command=self._upload_image,
            bg=COLOR["green_primary"], fg="white",
            font=FONT["body"], relief="flat", cursor="hand2",
            activebackground=COLOR["green_light"], activeforeground="white",
            padx=8, pady=8
        )
        self.btn_upload.pack(fill="x")

        # Preview nama file
        self.lbl_filename = tk.Label(
            inner, text="Belum ada gambar dipilih",
            font=FONT["small"], bg=COLOR["bg_panel"],
            fg=COLOR["text_gray"], wraplength=180, justify="left"
        )
        self.lbl_filename.pack(anchor="w", pady=(6, 12))

        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=8)

        # Analisis button
        tk.Label(inner, text="⚙️  Analisis", font=FONT["label"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_dark"]).pack(anchor="w", pady=(0, 6))

        self.btn_analyze = tk.Button(
            inner, text="▶  Mulai Analisis",
            command=self._start_analysis,
            bg=COLOR["green_light"], fg="white",
            font=("Segoe UI", 11, "bold"), relief="flat", cursor="hand2",
            activebackground=COLOR["green_primary"], activeforeground="white",
            padx=8, pady=10, state="disabled"
        )
        self.btn_analyze.pack(fill="x")

        # Progress bar
        self.progress = ttk.Progressbar(inner, mode="indeterminate", length=200)
        self.progress.pack(fill="x", pady=(8, 0))

        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=12)

        # Reset button
        self.btn_reset = tk.Button(
            inner, text="🔄  Reset",
            command=self._reset,
            bg=COLOR["border"], fg=COLOR["text_dark"],
            font=FONT["body"], relief="flat", cursor="hand2",
            padx=8, pady=6, state="disabled"
        )
        self.btn_reset.pack(fill="x")

        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=12)

        # Pengaturan Pipeline
        tk.Label(inner, text="🔧  Pengaturan Pipeline", font=FONT["label"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_dark"]).pack(anchor="w", pady=(0, 6))

        self.chk_blur = tk.Checkbutton(
            inner, text="Gaussian Blur (Reduksi Noise)", variable=self.var_blur,
            font=FONT["small"], bg=COLOR["bg_panel"], activebackground=COLOR["bg_panel"],
            anchor="w"
        )
        self.chk_blur.pack(fill="x", anchor="w")

        self.chk_clahe = tk.Checkbutton(
            inner, text="CLAHE (Penyetaraan Kontras)", variable=self.var_clahe,
            font=FONT["small"], bg=COLOR["bg_panel"], activebackground=COLOR["bg_panel"],
            anchor="w"
        )
        self.chk_clahe.pack(fill="x", anchor="w")

        self.chk_morph = tk.Checkbutton(
            inner, text="Morfologi (Open & Close)", variable=self.var_morph,
            font=FONT["small"], bg=COLOR["bg_panel"], activebackground=COLOR["bg_panel"],
            anchor="w"
        )
        self.chk_morph.pack(fill="x", anchor="w")

        self.chk_watershed = tk.Checkbutton(
            inner, text="Watershed (Pemisahan Butir)", variable=self.var_watershed,
            font=FONT["small"], bg=COLOR["bg_panel"], activebackground=COLOR["bg_panel"],
            anchor="w"
        )
        self.chk_watershed.pack(fill="x", anchor="w")

        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=12)

        # Panduan
        tk.Label(inner, text="📌  Tips Foto Terbaik", font=FONT["label"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_dark"]).pack(anchor="w", pady=(0, 4))
        tips = [
            "• Letakkan beras di alas putih/terang",
            "• Gunakan cahaya yang merata",
            "• Hindari bayangan di atas beras",
            "• Foto dari atas (top-down)",
            "• Resolusi minimal 640×480",
        ]
        for tip in tips:
            tk.Label(inner, text=tip, font=FONT["small"], bg=COLOR["bg_panel"],
                     fg=COLOR["text_gray"], anchor="w", justify="left").pack(anchor="w")

    # ── Center Panel: Tampilan Gambar ──
    def _build_center_panel(self, parent):
        frame = tk.Frame(parent, bg=COLOR["bg_panel"], relief="flat",
                         bd=0, highlightbackground=COLOR["border"], highlightthickness=1)
        frame.grid(row=0, column=1, sticky="nsew", padx=4)

        # Tab: Original / Hasil Analisis / Pipeline Steps
        self.tab_var = tk.StringVar(value="original")
        tab_bar = tk.Frame(frame, bg=COLOR["bg_dark"])
        tab_bar.pack(fill="x")

        self.tab_buttons = {}
        tabs_config = [
            ("original", "Gambar Asli"),
            ("gray", "Grayscale"),
            ("blur", "Blur"),
            ("enhanced", "CLAHE"),
            ("otsu", "Otsu"),
            ("morphed", "Morfologi"),
            ("watershed", "Watershed"),
            ("result", "Hasil Deteksi"),
        ]
        for val, label in tabs_config:
            state = "normal" if val == "original" else "disabled"
            btn = tk.Radiobutton(
                tab_bar, text=label, variable=self.tab_var, value=val,
                command=self._switch_tab,
                font=FONT["small"], bg=COLOR["bg_dark"], fg=COLOR["green_accent"],
                selectcolor=COLOR["green_primary"], activebackground=COLOR["green_primary"],
                activeforeground="white", indicatoron=False, padx=8, pady=6,
                relief="flat", cursor="hand2", state=state
            )
            btn.pack(side="left")
            self.tab_buttons[val] = btn

        # Canvas gambar
        self.canvas_frame = tk.Frame(frame, bg="#2A2A2A")
        self.canvas_frame.pack(fill="both", expand=True)

        self.canvas = tk.Canvas(self.canvas_frame, bg="#2A2A2A",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        # Placeholder text
        self.placeholder_id = self.canvas.create_text(
            400, 300,
            text="Upload gambar beras untuk memulai\n\n🌾",
            font=("Segoe UI", 14), fill="#555555", justify="center"
        )

        # Store refs
        self._img_original = None
        self._img_result   = None
        self._img_binary   = None
        self._img_gray     = None
        self._img_blur     = None
        self._img_enhanced = None
        self._img_otsu     = None
        self._img_morphed  = None
        self._img_watershed_step = None
        self._current_photo= None

    # ── Right Panel: Hasil & Statistik ──
    def _build_right_panel(self, parent):
        frame = tk.Frame(parent, bg=COLOR["bg_panel"], relief="flat",
                         bd=0, highlightbackground=COLOR["border"], highlightthickness=1)
        frame.grid(row=0, column=2, sticky="nsew", padx=(8, 0))

        tk.Label(frame, text="HASIL ANALISIS", font=FONT["label"],
                 bg=COLOR["green_primary"], fg="white").pack(fill="x")

        inner = tk.Frame(frame, bg=COLOR["bg_panel"])
        inner.pack(fill="both", expand=True, padx=16, pady=16)

        # ── Verdict Badge ──
        verdict_frame = tk.Frame(inner, bg=COLOR["bg_panel"])
        verdict_frame.pack(fill="x", pady=(0, 12))

        tk.Label(verdict_frame, text="Kategori Kualitas", font=FONT["small"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_gray"]).pack()

        self.lbl_verdict = tk.Label(
            verdict_frame, text="—",
            font=FONT["result"],
            bg=COLOR["bg_panel"], fg=COLOR["text_gray"]
        )
        self.lbl_verdict.pack()

        self.lbl_verdict_desc = tk.Label(
            verdict_frame, text="Belum dianalisis",
            font=FONT["small"], bg=COLOR["bg_panel"], fg=COLOR["text_gray"]
        )
        self.lbl_verdict_desc.pack()

        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=8)

        # ── Statistik Butir ──
        tk.Label(inner, text="📊  Statistik Butir", font=FONT["label"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_dark"]).pack(anchor="w", pady=(0, 8))

        stats_grid = tk.Frame(inner, bg=COLOR["bg_panel"])
        stats_grid.pack(fill="x")
        stats_grid.columnconfigure(0, weight=1)
        stats_grid.columnconfigure(1, weight=1)

        # Total
        self._stat_box(stats_grid, "Total Butir",  0, 0, "total_lbl",  "#4A90D9")
        # Bersih
        self._stat_box(stats_grid, "Butir Bersih", 0, 1, "clean_lbl",  COLOR["clean"])
        # Kotor
        self._stat_box(stats_grid, "Butir Kotor",  1, 0, "dirty_lbl",  COLOR["dirty"])
        # Persentase bersih
        self._stat_box(stats_grid, "% Bersih",     1, 1, "pct_lbl",    COLOR["green_light"])

        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=10)

        # ── Progress bar visual ──
        tk.Label(inner, text="Proporsi Kualitas", font=FONT["label"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_dark"]).pack(anchor="w", pady=(0, 4))

        bar_frame = tk.Frame(inner, bg=COLOR["bg_panel"])
        bar_frame.pack(fill="x")

        tk.Label(bar_frame, text="Bersih", font=FONT["small"],
                 bg=COLOR["bg_panel"], fg=COLOR["clean"], width=7, anchor="w").grid(row=0, column=0)
        self.bar_clean = tk.Canvas(bar_frame, height=18, bg=COLOR["border"],
                                   highlightthickness=0)
        self.bar_clean.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        bar_frame.columnconfigure(1, weight=1)

        tk.Label(bar_frame, text="Kotor", font=FONT["small"],
                 bg=COLOR["bg_panel"], fg=COLOR["dirty"], width=7, anchor="w").grid(row=1, column=0, pady=(4, 0))
        self.bar_dirty = tk.Canvas(bar_frame, height=18, bg=COLOR["border"],
                                   highlightthickness=0)
        self.bar_dirty.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(4, 0))

        ttk.Separator(inner, orient="horizontal").pack(fill="x", pady=10)

        # ── Interpretasi ──
        tk.Label(inner, text="📋  Interpretasi", font=FONT["label"],
                 bg=COLOR["bg_panel"], fg=COLOR["text_dark"]).pack(anchor="w", pady=(0, 4))

        self.txt_interp = tk.Text(
            inner, height=6, font=FONT["small"],
            bg="#F0F4F0", fg=COLOR["text_dark"],
            relief="flat", wrap="word", state="disabled",
            highlightthickness=1, highlightbackground=COLOR["border"]
        )
        self.txt_interp.pack(fill="both", expand=True)

        # ── Simpan hasil & Ekspor CSV ──
        btn_frame = tk.Frame(inner, bg=COLOR["bg_panel"])
        btn_frame.pack(fill="x", pady=(8, 0))
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)

        self.btn_save = tk.Button(
            btn_frame, text="💾  Simpan Gambar",
            command=self._save_result,
            bg=COLOR["green_primary"], fg="white",
            font=FONT["body"], relief="flat", cursor="hand2",
            padx=8, pady=6, state="disabled"
        )
        self.btn_save.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        self.btn_export = tk.Button(
            btn_frame, text="📊  Ekspor CSV",
            command=self._export_csv,
            bg=COLOR["green_light"], fg="white",
            font=FONT["body"], relief="flat", cursor="hand2",
            padx=8, pady=6, state="disabled"
        )
        self.btn_export.grid(row=0, column=1, sticky="ew", padx=(4, 0))

    def _stat_box(self, parent, label, row, col, attr, color):
        box = tk.Frame(parent, bg=color, padx=10, pady=10)
        box.grid(row=row, column=col, padx=4, pady=4, sticky="ew")
        tk.Label(box, text=label, font=FONT["small"], bg=color, fg="white").pack()
        lbl = tk.Label(box, text="—", font=FONT["stat"], bg=color, fg="white")
        lbl.pack()
        setattr(self, attr, lbl)

    # ── Event Handlers ─────────────────────────
    def _upload_image(self):
        path = filedialog.askopenfilename(
            title="Pilih Gambar Beras",
            filetypes=[
                ("Gambar", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
                ("Semua File", "*.*")
            ]
        )
        if not path:
            return
        self.img_path = path
        self.lbl_filename.config(text=os.path.basename(path), fg=COLOR["green_primary"])
        self.btn_analyze.config(state="normal")
        self.btn_reset.config(state="normal")
        self.status_var.set(f"Gambar dipilih: {os.path.basename(path)}")

        # Tampilkan gambar original
        img_cv = cv2.imread(path)
        if img_cv is not None:
            self._img_original = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            self._img_result   = None
            self._img_binary   = None
            self._img_gray     = None
            self._img_blur     = None
            self._img_enhanced = None
            self._img_otsu     = None
            self._img_morphed  = None
            self._img_watershed_step = None

            # Disable other tabs until analysis is run
            for key in ["gray", "blur", "enhanced", "otsu", "morphed", "watershed", "result"]:
                if key in self.tab_buttons:
                    self.tab_buttons[key].config(state="disabled")

            self.tab_var.set("original")
            self._display_image(self._img_original)
            if hasattr(self, "placeholder_id") and self.placeholder_id is not None:
                self.canvas.delete(self.placeholder_id)
                self.placeholder_id = None

    def _start_analysis(self):
        if not self.img_path:
            messagebox.showwarning("Peringatan", "Upload gambar terlebih dahulu!")
            return

        self.btn_analyze.config(state="disabled")
        self.btn_upload.config(state="disabled")
        self.btn_save.config(state="disabled")
        self.btn_export.config(state="disabled")
        self.progress.start(10)
        self.status_var.set("⏳ Menganalisis gambar... Mohon tunggu.")

        thread = threading.Thread(target=self._run_analysis, daemon=True)
        thread.start()

    def _run_analysis(self):
        try:
            time.sleep(0.3)  # UX: beri waktu progress bar terlihat
            result = self.analyzer.analyze(
                self.img_path,
                use_blur=self.var_blur.get(),
                use_clahe=self.var_clahe.get(),
                use_morph=self.var_morph.get(),
                use_watershed=self.var_watershed.get()
            )
            self.root.after(0, self._on_analysis_done, result, None)
        except Exception as e:
            self.root.after(0, self._on_analysis_done, None, str(e))

    def _on_analysis_done(self, result, error):
        self.progress.stop()
        self.btn_upload.config(state="normal")

        if error:
            messagebox.showerror("Error Analisis", f"Terjadi kesalahan:\n{error}")
            self.btn_analyze.config(state="normal")
            self.status_var.set("❌ Analisis gagal. Coba gambar lain.")
            return

        self.result = result
        self._update_result_panel(result)

        # Simpan gambar hasil
        self._img_result = cv2.cvtColor(result["result_img"], cv2.COLOR_BGR2RGB)
        self._img_binary = result["binary_img"]
        self._img_gray = result.get("gray_img")
        self._img_blur = result.get("blur_img")
        self._img_enhanced = result.get("enhanced_img")
        self._img_otsu = result.get("otsu_img")
        self._img_morphed = result.get("morphed_img")
        self._img_watershed_step = result.get("watershed_img")

        # Enable/disable tab buttons based on active pipeline steps
        for key, img in [
            ("gray", self._img_gray),
            ("blur", self._img_blur),
            ("enhanced", self._img_enhanced),
            ("otsu", self._img_otsu),
            ("morphed", self._img_morphed),
            ("watershed", self._img_watershed_step),
        ]:
            if img is not None:
                self.tab_buttons[key].config(state="normal")
            else:
                self.tab_buttons[key].config(state="disabled")

        # Always enable original and result tabs on success
        self.tab_buttons["original"].config(state="normal")
        self.tab_buttons["result"].config(state="normal")

        # Auto-switch ke tab hasil
        self.tab_var.set("result")
        self._display_image(self._img_result)

        self.btn_analyze.config(state="normal")
        self.btn_save.config(state="normal")
        self.btn_export.config(state="normal")
        self.status_var.set(
            f"✅ Analisis selesai! [{result['mode']}]  {result['total']} butir terdeteksi — "
            f"Bersih: {result['clean_pct']}% | Kotor: {result['dirty_pct']}%"
        )

    def _update_result_panel(self, r: dict):
        # Verdict
        self.lbl_verdict.config(text=r["category"], fg=r["cat_color"])

        desc_map = {
            "BERSIH": "Beras layak jual & konsumsi",
            "SEDANG": "Kualitas menengah, perlu sortasi",
            "KOTOR":  "Beras perlu dibersihkan",
        }
        self.lbl_verdict_desc.config(text=desc_map[r["category"]], fg=r["cat_color"])

        # Statistik
        self.total_lbl.config(text=str(r["total"]))
        self.clean_lbl.config(text=str(r["clean"]))
        self.dirty_lbl.config(text=str(r["dirty"]))
        self.pct_lbl.config(text=f"{r['clean_pct']}%")

        # Bar proporsi (animasi sederhana)
        self._animate_bars(r["clean_pct"], r["dirty_pct"])

        # Interpretasi
        interp = self._generate_interpretation(r)
        self.txt_interp.config(state="normal")
        self.txt_interp.delete("1.0", "end")
        self.txt_interp.insert("1.0", interp)
        self.txt_interp.config(state="disabled")

    def _cancel_animations(self):
        """Batalkan semua job animasi bar yang sedang berjalan."""
        if hasattr(self, "_anim_jobs"):
            for job in self._anim_jobs:
                try:
                    self.root.after_cancel(job)
                except Exception:
                    pass
            self._anim_jobs.clear()

    def _animate_bars(self, clean_pct, dirty_pct):
        """Animasi bar progres secara bertahap."""
        self._cancel_animations()
        steps = 30
        for i in range(steps + 1):
            fraction = i / steps
            job = self.root.after(
                int(i * 20),
                self._draw_bar,
                clean_pct * fraction, dirty_pct * fraction
            )
            self._anim_jobs.append(job)

    def _draw_bar(self, clean_pct, dirty_pct):
        for bar, pct, color in [
            (self.bar_clean, clean_pct, COLOR["clean"]),
            (self.bar_dirty, dirty_pct, COLOR["dirty"]),
        ]:
            bar.delete("all")
            w = bar.winfo_width()
            h = bar.winfo_height()
            if w <= 0:
                w = 180
            fill_w = max(int(w * pct / 100), 0)
            if fill_w > 0:
                bar.create_rectangle(0, 0, fill_w, h, fill=color, outline="")
            bar.create_text(w - 4, h // 2, text=f"{pct:.1f}%",
                            anchor="e", font=FONT["small"], fill=COLOR["text_dark"])

    def _generate_interpretation(self, r: dict) -> str:
        cat = r["category"]
        if cat == "BERSIH":
            return (
                f"✅  HASIL: BERAS BERSIH\n\n"
                f"Dari {r['total']} butir yang terdeteksi, {r['clean_pct']}% "
                f"tergolong bersih ({r['clean']} butir). Hanya {r['dirty']} butir "
                f"({r['dirty_pct']}%) mengandung kotoran.\n\n"
                f"Beras ini memenuhi standar kualitas baik dan layak untuk "
                f"dikemas serta dipasarkan."
            )
        elif cat == "KOTOR":
            return (
                f"❌  HASIL: BERAS KOTOR\n\n"
                f"Dari {r['total']} butir yang terdeteksi, hanya {r['clean_pct']}% "
                f"yang bersih. Sebanyak {r['dirty']} butir ({r['dirty_pct']}%) "
                f"terdeteksi mengandung kotoran atau warna abnormal.\n\n"
                f"Beras perlu melalui proses sortasi/pembersihan sebelum "
                f"dapat dipasarkan."
            )
        else:
            return (
                f"⚠️  HASIL: KUALITAS SEDANG\n\n"
                f"Dari {r['total']} butir, {r['clean_pct']}% bersih dan "
                f"{r['dirty_pct']}% kotor. Kualitas berada di ambang batas.\n\n"
                f"Disarankan untuk melakukan sortasi tambahan agar memenuhi "
                f"standar kualitas premium."
            )

    def _switch_tab(self):
        tab = self.tab_var.get()
        if tab == "original" and self._img_original is not None:
            self._display_image(self._img_original)
        elif tab == "result" and self._img_result is not None:
            self._display_image(self._img_result)
        elif tab == "gray" and self._img_gray is not None:
            rgb = cv2.cvtColor(self._img_gray, cv2.COLOR_GRAY2RGB)
            self._display_image(rgb)
        elif tab == "blur" and self._img_blur is not None:
            rgb = cv2.cvtColor(self._img_blur, cv2.COLOR_GRAY2RGB)
            self._display_image(rgb)
        elif tab == "enhanced" and self._img_enhanced is not None:
            rgb = cv2.cvtColor(self._img_enhanced, cv2.COLOR_GRAY2RGB)
            self._display_image(rgb)
        elif tab == "otsu" and self._img_otsu is not None:
            rgb = cv2.cvtColor(self._img_otsu, cv2.COLOR_GRAY2RGB)
            self._display_image(rgb)
        elif tab == "morphed" and self._img_morphed is not None:
            rgb = cv2.cvtColor(self._img_morphed, cv2.COLOR_GRAY2RGB)
            self._display_image(rgb)
        elif tab == "watershed" and self._img_watershed_step is not None:
            rgb = cv2.cvtColor(self._img_watershed_step, cv2.COLOR_GRAY2RGB)
            self._display_image(rgb)
        else:
            self.status_var.set("Jalankan analisis terlebih dahulu untuk melihat tab ini.")

    def _display_image(self, img_rgb: np.ndarray):
        """Tampilkan gambar numpy (RGB) di canvas, fit to canvas size."""
        self._current_np = img_rgb
        self._render_to_canvas(img_rgb)

    def _render_to_canvas(self, img_rgb: np.ndarray):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            cw, ch = 600, 400

        h, w = img_rgb.shape[:2]
        scale = min(cw / w, ch / h, 1.0)
        nw, nh = int(w * scale), int(h * scale)
        if nw < 1 or nh < 1:
            return

        resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(resized)
        photo   = ImageTk.PhotoImage(pil_img)

        self.canvas.delete("all")
        x = cw // 2
        y = ch // 2
        self.canvas.create_image(x, y, anchor="center", image=photo)
        self._current_photo = photo  # prevent GC

    def _on_canvas_resize(self, event):
        if hasattr(self, "_current_np") and self._current_np is not None:
            self._render_to_canvas(self._current_np)

    def _save_result(self):
        if self.result is None:
            return
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")],
            initialfile=f"hasil_analisis_{self.result['category'].lower()}.png"
        )
        if save_path:
            cv2.imwrite(save_path, self.result["result_img"])
            self.status_var.set(f"✅ Gambar hasil disimpan: {os.path.basename(save_path)}")
            messagebox.showinfo("Berhasil", f"Gambar hasil disimpan!\n{save_path}")

    def _export_csv(self):
        if self.result is None or "details" not in self.result:
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV File", "*.csv")],
            initialfile=f"laporan_analisis_{self.result['category'].lower()}.csv"
        )
        if not save_path:
            return

        import csv
        try:
            with open(save_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                # Tulis ringkasan data
                writer.writerow(["=== LAPORAN ANALISIS KUALITAS BERAS ==="])
                writer.writerow(["Tanggal Analisis", time.strftime("%Y-%m-%d %H:%M:%S")])
                writer.writerow(["Nama File Gambar", os.path.basename(self.img_path)])
                writer.writerow(["Mode Pengolahan Citra", self.result["mode"]])
                writer.writerow(["Total Butir Terdeteksi", self.result["total"]])
                writer.writerow(["Butir Bersih", self.result["clean"]])
                writer.writerow(["Butir Kotor", self.result["dirty"]])
                writer.writerow(["Persentase Butir Bersih", f"{self.result['clean_pct']}%"])
                writer.writerow(["Kategori Kualitas Akhir", self.result["category"]])
                writer.writerow([])

                # Tulis data detail per butir
                writer.writerow(["Butir ID", "Status Kualitas", "Luas Area (px)", "Aspect Ratio (Morfologi)"])
                for idx, detail in enumerate(self.result["details"], 1):
                    writer.writerow([
                        idx,
                        detail["label"],
                        detail["area"],
                        detail["aspect_ratio"]
                    ])
            self.status_var.set(f"✅ Data statistik berhasil diekspor: {os.path.basename(save_path)}")
            messagebox.showinfo("Berhasil", f"Data statistik berhasil diekspor ke CSV!\n{save_path}")
        except Exception as e:
            messagebox.showerror("Error Ekspor", f"Gagal mengekspor data:\n{str(e)}")

    def _reset(self):
        self._cancel_animations()
        self.img_path = None
        self.result   = None
        self._img_original = None
        self._img_result   = None
        self._img_binary   = None
        self._img_gray     = None
        self._img_blur     = None
        self._img_enhanced = None
        self._img_otsu     = None
        self._img_morphed  = None
        self._img_watershed_step = None
        self._current_np   = None

        for key in ["gray", "blur", "enhanced", "otsu", "morphed", "watershed", "result"]:
            if key in self.tab_buttons:
                self.tab_buttons[key].config(state="disabled")

        self.lbl_filename.config(text="Belum ada gambar dipilih", fg=COLOR["text_gray"])
        self.btn_analyze.config(state="disabled")
        self.btn_reset.config(state="disabled")
        self.btn_save.config(state="disabled")
        self.btn_export.config(state="disabled")

        self.lbl_verdict.config(text="—", fg=COLOR["text_gray"])
        self.lbl_verdict_desc.config(text="Belum dianalisis", fg=COLOR["text_gray"])
        self.total_lbl.config(text="—")
        self.clean_lbl.config(text="—")
        self.dirty_lbl.config(text="—")
        self.pct_lbl.config(text="—")

        self.bar_clean.delete("all")
        self.bar_dirty.delete("all")

        self.txt_interp.config(state="normal")
        self.txt_interp.delete("1.0", "end")
        self.txt_interp.config(state="disabled")

        self.canvas.delete("all")
        if hasattr(self, "placeholder_id") and self.placeholder_id is not None:
            try:
                self.canvas.delete(self.placeholder_id)
            except Exception:
                pass
        self.placeholder_id = self.canvas.create_text(
            400, 300,
            text="Upload gambar beras untuk memulai\n\n🌾",
            font=("Segoe UI", 14), fill="#555555", justify="center"
        )
        self.tab_var.set("original")
        self.status_var.set("Reset berhasil. Upload gambar baru untuk memulai.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app  = RiceAnalyzerApp(root)
    root.mainloop()