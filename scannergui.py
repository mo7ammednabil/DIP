import base64
import ctypes
import os
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

from scanner import (load_and_resize, detect_paper, rotate_paper,
                     crop_paper, magic_colors, OUT_DIR)

# Colors
BG = "#1e1e2e"
PANEL = "#2a2a3d"
ACCENT = "#7aa2f7"
ACCENT_HOVER = "#9ec0ff"
TEXT = "#e6e6f0"
MUTED = "#9a9ab0"


def run_pipeline(path):
    # Same 5 steps as main() in scanner.py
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

        # Use the whole screen: image area size depends on the screen size
        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()
        self.view_w = screen_w - 120
        self.view_h = screen_h - 330
        try:
            root.state("zoomed")                    # maximize on Windows
        except tk.TclError:
            root.geometry(f"{screen_w}x{screen_h}+0+0")

        self.path = None
        self.stages = []
        self.index = 0
        self.photo = None       # keep a reference, or Tk will delete the image

        # Header
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=20, pady=(16, 8))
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

        # Image area (fills the window)
        viewer = tk.Frame(root, bg=PANEL, width=self.view_w, height=self.view_h)
        viewer.pack(padx=20, pady=14)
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

        # Status bar
        self.status = tk.Label(root, text="", bg=BG, fg=MUTED, font=("Segoe UI", 9),
                               anchor="w")
        self.status.pack(fill="x", padx=20, pady=(10, 12))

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
            self.stages = run_pipeline(self.path)
        except Exception as error:
            messagebox.showerror("Error", str(error))
            return

        os.makedirs(OUT_DIR, exist_ok=True)
        for number, name, image in self.stages:
            cv2.imwrite(os.path.join(OUT_DIR, f"{number:02d}_{name}.jpg"), image)

        self.index = 0
        self.show_stage()
        self.status.config(text=f"Saved to {os.path.abspath(OUT_DIR)}")

    def show_stage(self):
        if not self.stages:
            return
        number, name, image = self.stages[self.index]
        self.photo = to_tk_photo(image, self.view_w, self.view_h)
        self.image_label.config(image=self.photo, text="")
        self.caption.config(text=f"Stage {number} of 5:  {name.capitalize()}")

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
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    root = tk.Tk()
    ScannerApp(root)
    root.mainloop()