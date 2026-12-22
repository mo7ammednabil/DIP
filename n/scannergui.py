# gui.py  ->  run with: python gui.py   (keep this file next to scanner.py)
import base64
import ctypes
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

from n.scanner import (load_and_resize, detect_paper, rotate_paper, crop_paper,
                     magic_colors, FILTERS, OUT_DIR, COMPARE_DIR)

# Colors
BG = "#1e1e2e"
PANEL = "#2a2a3d"
ACCENT = "#7aa2f7"
ACCENT_HOVER = "#9ec0ff"
TEXT = "#e6e6f0"
MUTED = "#9a9ab0"


def run_pipeline(path):
    # Same 5 stages as main() in scanner.py
    image = load_and_resize(path)
    if image is None:
        raise ValueError("Could not open the image. Check the file.")

    corners = detect_paper(image)
    rotated, rotated_corners = rotate_paper(image, corners)

    overlay = rotated.copy()
    cv2.polylines(overlay, [rotated_corners.astype(np.int32)], True, (0, 255, 0), 5)

    cropped = crop_paper(rotated, rotated_corners)
    scan = magic_colors(cropped)

    return [(1, "input", image), (2, "rotated", rotated), (3, "detected", overlay),
            (4, "cropped", cropped), (5, "scan", scan)]


def to_tk_photo(image, max_w, max_h):
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h)
    small = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))),
                       interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".png", small)
    data = base64.b64encode(buffer.tobytes()).decode("ascii")
    return tk.PhotoImage(data=data)


class ScannerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Document Scanner")
        self.root.configure(bg=BG)

        # Use the whole screen; leave room for the filter panel
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        self.view_w = screen_w - 120
        self.view_h = screen_h - 460
        try:
            root.state("zoomed")
        except tk.TclError:
            root.geometry(f"{screen_w}x{screen_h}+0+0")

        self.path = None
        self.scan = None
        self.base_stages = []     # the 5 team stages
        self.filter_stages = []   # the selected filters, applied to the scan
        self.stages = []          # base + filters, shown one by one
        self.index = 0
        self.photo = None         # keep a reference, or Tk will delete the image
        self.filter_vars = {}

        # Header
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=20, pady=(14, 6))
        tk.Label(header, text="Smart Document Scanner", bg=BG, fg=TEXT,
                 font=("Segoe UI", 18, "bold")).pack(side="left")

        # Toolbar
        toolbar = tk.Frame(root, bg=BG)
        toolbar.pack(fill="x", padx=20)
        self.make_button(toolbar, "Choose image", self.choose).pack(side="left")
        self.run_button = self.make_button(toolbar, "Run", self.run, state="disabled")
        self.run_button.pack(side="left", padx=8)
        self.file_label = tk.Label(toolbar, text="No image selected", bg=BG, fg=MUTED,
                                   font=("Segoe UI", 10))
        self.file_label.pack(side="left", padx=10)

        # Image area
        viewer = tk.Frame(root, bg=PANEL, width=self.view_w, height=self.view_h)
        viewer.pack(padx=20, pady=10)
        viewer.pack_propagate(False)
        self.image_label = tk.Label(viewer, text="Choose an image, then press Run",
                                    bg=PANEL, fg=MUTED, font=("Segoe UI", 12))
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")

        # Navigation
        nav = tk.Frame(root, bg=BG)
        nav.pack(fill="x", padx=20)
        self.prev_button = self.make_button(nav, "◀  Prev", self.prev, state="disabled")
        self.prev_button.pack(side="left")
        self.next_button = self.make_button(nav, "Next  ▶", self.next, state="disabled")
        self.next_button.pack(side="right")
        self.caption = tk.Label(nav, text="", bg=BG, fg=TEXT, font=("Segoe UI", 12, "bold"))
        self.caption.pack(side="left", expand=True)

        # Filter panel
        panel = tk.LabelFrame(root, text="Filters (applied to the scan)", bg=BG, fg=TEXT,
                              font=("Segoe UI", 10, "bold"), padx=10, pady=6)
        panel.pack(fill="x", padx=20, pady=(8, 4))
        for i, name in enumerate(FILTERS):
            var = tk.BooleanVar(value=False)
            self.filter_vars[name] = var
            tk.Checkbutton(panel, text=name, variable=var, bg=BG, fg=TEXT,
                           selectcolor=PANEL, activebackground=BG, activeforeground=TEXT,
                           font=("Segoe UI", 9)).grid(row=i // 6, column=i % 6,
                                                      sticky="w", padx=8, pady=2)
        buttons = tk.Frame(panel, bg=BG)
        buttons.grid(row=(len(FILTERS) // 6) + 1, column=0, columnspan=6,
                     sticky="w", pady=(6, 0))
        self.apply_button = self.make_button(buttons, "Apply filters", self.apply_filters,
                                             state="disabled")
        self.apply_button.pack(side="left")
        self.make_button(buttons, "Clear filters", self.clear_filters).pack(side="left", padx=8)

        # Status bar
        self.status = tk.Label(root, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9),
                               anchor="w")
        self.status.pack(fill="x", padx=20, pady=(6, 10))

        # Keyboard shortcuts
        root.bind("<Right>", lambda event: self.next())
        root.bind("<Left>", lambda event: self.prev())

    def make_button(self, parent, text, command, state="normal"):
        return tk.Button(parent, text=text, command=command, state=state,
                         bg=ACCENT, fg="#101018", activebackground=ACCENT_HOVER,
                         activeforeground="#101018", disabledforeground="#55556a",
                         relief="flat", padx=14, pady=6, cursor="hand2",
                         font=("Segoe UI", 10, "bold"))

    def choose(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if path:
            self.path = path
            self.file_label.config(text=os.path.basename(path))
            self.run_button.config(state="normal")

    def run(self):
        try:
            stages = run_pipeline(self.path)
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return

        os.makedirs(OUT_DIR, exist_ok=True)
        self.base_stages = []
        for number, name, image in stages:
            cv2.imwrite(os.path.join(OUT_DIR, f"{number:02d}_{name}.jpg"), image)
            self.base_stages.append((f"Stage {number} of 5:  {name.capitalize()}", image))

        self.scan = stages[-1][2]
        self.filter_stages = []
        self.stages = list(self.base_stages)
        self.index = 0
        self.apply_button.config(state="normal")
        self.show_stage()
        self.status.config(text=f"Saved to {os.path.abspath(OUT_DIR)}")

    def apply_filters(self):
        if self.scan is None:
            return
        chosen = [name for name, var in self.filter_vars.items() if var.get()]
        os.makedirs(COMPARE_DIR, exist_ok=True)

        self.filter_stages = []
        for name in chosen:
            try:
                result = FILTERS[name](self.scan)
            except Exception as error:
                messagebox.showerror("Error", f"{name}: {error}")
                continue
            if result is None or result.size == 0:
                continue
            cv2.imwrite(os.path.join(COMPARE_DIR, f"{name}.jpg"), result)
            self.filter_stages.append((f"Filter:  {name}", result))

        self.stages = self.base_stages + self.filter_stages
        self.index = len(self.base_stages) if self.filter_stages else len(self.base_stages) - 1
        self.show_stage()
        self.status.config(
            text=f"{len(self.filter_stages)} filter(s) applied. Saved to {os.path.abspath(COMPARE_DIR)}")

    def clear_filters(self):
        for var in self.filter_vars.values():
            var.set(False)
        self.apply_filters()

    def show_stage(self):
        if not self.stages:
            return
        label, image = self.stages[self.index]
        self.photo = to_tk_photo(image, self.view_w, self.view_h)
        self.image_label.config(image=self.photo, text="")
        self.caption.config(text=label)

        self.prev_button.config(state="normal" if self.index > 0 else "disabled")
        self.next_button.config(
            state="normal" if self.index < len(self.stages) - 1 else "disabled")

    def next(self):
        if self.stages and self.index < len(self.stages) - 1:
            self.index += 1
            self.show_stage()

    def prev(self):
        if self.stages and self.index > 0:
            self.index -= 1
            self.show_stage()


if __name__ == "__main__":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)   # sharp text on scaled Windows screens
    except Exception:
        pass

    root = tk.Tk()
    ScannerApp(root)
    root.mainloop()