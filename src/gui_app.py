"""
gui_app.py

GUI for the calibrated Color Vision Deficiency simulator and ANN confusion heatmap tool.

Features:
1. Load an image
2. Select CVD mode: original, protan, deutan, tritan, custom
3. Adjust severity for standard modes
4. Adjust custom R/G/B response percentages
5. Display original, simulated, and ANN heatmap overlay
6. Save simulated output
7. Save side-by-side comparison
8. Save ANN heatmap overlay and raw heatmap
9. Add the current loaded image to the training dataset folder
10. Adjust heatmap display intensity for stronger visual communication

Important:
- The raw ANN prediction is conservative.
- The displayed heatmap is intentionally boosted so normal-vision users can more easily see likely struggle regions.
- The heatmap does not update in real time. Click "Analyze Heatmap" when ready.
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

from cvd_engine import simulate_cvd, simulate_custom_cvd
from ann_predict_heatmap import load_model, predict_heatmap


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_INPUT_DIR = PROJECT_ROOT / "data" / "input"


# ============================================================
# Default settings
# ============================================================

DEFAULT_SEVERITY = {
    "protan": 1.0,
    "deutan": 0.90,
    "tritan": 0.45,
}

DEFAULT_CUSTOM_RESPONSE = {
    "red": 12.0,
    "green": 87.0,
    "blue": 100.0,
}

# Heatmap display controls.
# These affect visualization only, not the ANN model prediction itself.
DEFAULT_HEATMAP_INTENSITY = 2.5
DEFAULT_HEATMAP_GAMMA = 0.75
DEFAULT_HEATMAP_ALPHA = 0.45

MODE_EXPLANATIONS = {
    "original": (
        "Original image with no color vision deficiency simulation applied."
    ),

    "protan": (
        "Protan simulation: models reduced red-cone response. "
        "This commonly reduces red-green contrast, causing reds to shift toward "
        "brown, olive, or darker green tones depending on lighting and context."
    ),

    "deutan": (
        "Deutan simulation: models reduced green-cone response. "
        "This also affects red-green discrimination, but usually differs slightly "
        "from protan by preserving red brightness differently while compressing "
        "green/yellow distinctions."
    ),

    "tritan": (
        "Tritan simulation: models reduced blue-cone response. "
        "This mainly affects blue-yellow discrimination, shifting blues, yellows, "
        "and related colors while leaving many red-green relationships less affected."
    ),

    "custom": (
        "Custom calibration mode: uses red, green, and blue response percentages "
        "to blend protan, deutan, and tritan simulations. Lower red response adds "
        "more protan influence, lower green response adds more deutan influence, "
        "and lower blue response adds more tritan influence."
    ),
}


# ============================================================
# GUI application
# ============================================================

class CVDSimulatorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Color Vision Deficiency Simulator + ANN Heatmap")
        self.root.geometry("1550x875")

        # Image state
        self.original_bgr = None
        self.simulated_bgr = None
        self.current_image_path = None

        # ANN heatmap state
        self.predicted_heatmap = None
        self.display_heatmap_map = None
        self.heatmap_overlay_bgr = None

        # ANN model state
        self.ann_model = None
        self.ann_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Tk image references
        self.original_tk = None
        self.simulated_tk = None
        self.heatmap_tk = None

        # GUI variables
        self.mode_var = tk.StringVar(value="protan")
        self.severity_var = tk.DoubleVar(value=DEFAULT_SEVERITY["protan"])

        self.red_response_var = tk.DoubleVar(value=DEFAULT_CUSTOM_RESPONSE["red"])
        self.green_response_var = tk.DoubleVar(value=DEFAULT_CUSTOM_RESPONSE["green"])
        self.blue_response_var = tk.DoubleVar(value=DEFAULT_CUSTOM_RESPONSE["blue"])

        self.heatmap_intensity_var = tk.DoubleVar(value=DEFAULT_HEATMAP_INTENSITY)

        self.build_layout()

    # --------------------------------------------------------
    # Layout
    # --------------------------------------------------------

    def build_layout(self):
        """
        Build the main GUI layout.
        """

        # ====================================================
        # Top control frame
        # ====================================================

        control_frame = tk.Frame(self.root, padx=10, pady=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        load_button = tk.Button(
            control_frame,
            text="Load Image",
            command=self.load_image,
            width=15
        )
        load_button.pack(side=tk.LEFT, padx=5)

        save_button = tk.Button(
            control_frame,
            text="Save Output",
            command=self.save_output,
            width=15
        )
        save_button.pack(side=tk.LEFT, padx=5)

        save_side_by_side_button = tk.Button(
            control_frame,
            text="Save Side-by-Side",
            command=self.save_side_by_side,
            width=18
        )
        save_side_by_side_button.pack(side=tk.LEFT, padx=5)

        analyze_heatmap_button = tk.Button(
            control_frame,
            text="Analyze Heatmap",
            command=self.analyze_heatmap,
            width=18
        )
        analyze_heatmap_button.pack(side=tk.LEFT, padx=5)

        save_heatmap_button = tk.Button(
            control_frame,
            text="Save Heatmap",
            command=self.save_heatmap_outputs,
            width=15
        )
        save_heatmap_button.pack(side=tk.LEFT, padx=5)

        add_dataset_button = tk.Button(
            control_frame,
            text="Add Image to Dataset",
            command=self.add_current_image_to_dataset,
            width=20
        )
        add_dataset_button.pack(side=tk.LEFT, padx=5)

        # ====================================================
        # Mode selector
        # ====================================================

        mode_label = tk.Label(control_frame, text="Mode:")
        mode_label.pack(side=tk.LEFT, padx=(20, 5))

        mode_menu = tk.OptionMenu(
            control_frame,
            self.mode_var,
            "original",
            "protan",
            "deutan",
            "tritan",
            "custom",
            command=self.on_mode_change
        )
        mode_menu.config(width=10)
        mode_menu.pack(side=tk.LEFT, padx=5)

        # ====================================================
        # Severity slider
        # ====================================================

        severity_label = tk.Label(control_frame, text="Severity:")
        severity_label.pack(side=tk.LEFT, padx=(15, 5))

        severity_slider = tk.Scale(
            control_frame,
            from_=0.0,
            to=1.0,
            resolution=0.01,
            orient=tk.HORIZONTAL,
            variable=self.severity_var,
            command=self.on_slider_change,
            length=160
        )
        severity_slider.pack(side=tk.LEFT, padx=5)

        self.severity_value_label = tk.Label(
            control_frame,
            text=f"{self.severity_var.get():.2f}",
            width=6
        )
        self.severity_value_label.pack(side=tk.LEFT, padx=5)

        reset_button = tk.Button(
            control_frame,
            text="Use Default Severity",
            command=self.use_default_severity,
            width=20
        )
        reset_button.pack(side=tk.LEFT, padx=5)

        # ====================================================
        # Heatmap display intensity slider
        # ====================================================

        heatmap_intensity_label = tk.Label(control_frame, text="Heatmap Intensity:")
        heatmap_intensity_label.pack(side=tk.LEFT, padx=(15, 5))

        heatmap_intensity_slider = tk.Scale(
            control_frame,
            from_=0.5,
            to=5.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
            variable=self.heatmap_intensity_var,
            command=self.on_heatmap_intensity_change,
            length=150
        )
        heatmap_intensity_slider.pack(side=tk.LEFT, padx=5)

        self.heatmap_intensity_value_label = tk.Label(
            control_frame,
            text=f"{self.heatmap_intensity_var.get():.1f}",
            width=5
        )
        self.heatmap_intensity_value_label.pack(side=tk.LEFT, padx=5)

        # ====================================================
        # Status label
        # ====================================================

        self.status_label = tk.Label(
            self.root,
            text="Load an image to begin.",
            anchor="w",
            padx=10
        )
        self.status_label.pack(side=tk.TOP, fill=tk.X)

        # ====================================================
        # Mode explanation label
        # ====================================================

        self.explanation_label = tk.Label(
            self.root,
            text=MODE_EXPLANATIONS[self.mode_var.get()],
            anchor="w",
            justify=tk.LEFT,
            wraplength=1500,
            padx=10,
            pady=6,
            bg="#f0f0f0"
        )
        self.explanation_label.pack(side=tk.TOP, fill=tk.X)

        # ====================================================
        # Image display frame
        # ====================================================

        image_frame = tk.Frame(self.root, padx=10, pady=10)
        image_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Original image panel
        original_panel = tk.Frame(image_frame)
        original_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        original_title = tk.Label(
            original_panel,
            text="Original",
            font=("Arial", 14, "bold")
        )
        original_title.pack(side=tk.TOP)

        self.original_label = tk.Label(
            original_panel,
            text="No image loaded",
            bg="gray20",
            fg="white"
        )
        self.original_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Simulated image panel
        simulated_panel = tk.Frame(image_frame)
        simulated_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.simulated_title = tk.Label(
            simulated_panel,
            text="Simulated",
            font=("Arial", 14, "bold")
        )
        self.simulated_title.pack(side=tk.TOP)

        self.simulated_label = tk.Label(
            simulated_panel,
            text="No image loaded",
            bg="gray20",
            fg="white"
        )
        self.simulated_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # ANN heatmap panel
        heatmap_panel = tk.Frame(image_frame)
        heatmap_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)

        self.heatmap_title = tk.Label(
            heatmap_panel,
            text="ANN Heatmap",
            font=("Arial", 14, "bold")
        )
        self.heatmap_title.pack(side=tk.TOP)

        self.heatmap_label = tk.Label(
            heatmap_panel,
            text="Click Analyze Heatmap",
            bg="gray20",
            fg="white"
        )
        self.heatmap_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # ====================================================
        # Custom calibration controls
        # ====================================================

        self.custom_frame = tk.LabelFrame(
            self.root,
            text="Custom Calibration",
            padx=10,
            pady=8
        )
        self.custom_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        tk.Label(
            self.custom_frame,
            text="Red response %"
        ).pack(side=tk.LEFT, padx=(0, 5))

        self.red_slider = tk.Scale(
            self.custom_frame,
            from_=0,
            to=100,
            resolution=1,
            orient=tk.HORIZONTAL,
            variable=self.red_response_var,
            command=self.on_custom_slider_change,
            length=180
        )
        self.red_slider.pack(side=tk.LEFT, padx=5)

        tk.Label(
            self.custom_frame,
            text="Green response %"
        ).pack(side=tk.LEFT, padx=(15, 5))

        self.green_slider = tk.Scale(
            self.custom_frame,
            from_=0,
            to=100,
            resolution=1,
            orient=tk.HORIZONTAL,
            variable=self.green_response_var,
            command=self.on_custom_slider_change,
            length=180
        )
        self.green_slider.pack(side=tk.LEFT, padx=5)

        tk.Label(
            self.custom_frame,
            text="Blue response %"
        ).pack(side=tk.LEFT, padx=(15, 5))

        self.blue_slider = tk.Scale(
            self.custom_frame,
            from_=0,
            to=100,
            resolution=1,
            orient=tk.HORIZONTAL,
            variable=self.blue_response_var,
            command=self.on_custom_slider_change,
            length=180
        )
        self.blue_slider.pack(side=tk.LEFT, padx=5)

        use_my_results_button = tk.Button(
            self.custom_frame,
            text="Use My Results",
            command=self.use_my_results,
            width=15
        )
        use_my_results_button.pack(side=tk.LEFT, padx=15)

        self.custom_note_label = tk.Label(
            self.custom_frame,
            text="Custom mode uses response percentages. Lower value = stronger simulated deficiency.",
            anchor="w"
        )
        self.custom_note_label.pack(side=tk.LEFT, padx=10)

        # Hide custom controls unless custom mode is selected
        self.custom_frame.pack_forget()

    # --------------------------------------------------------
    # Event handlers
    # --------------------------------------------------------

    def load_image(self):
        """
        Load an image from disk.
        """
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All files", "*.*")
            ]
        )

        if not file_path:
            return

        image = cv2.imread(file_path)

        if image is None:
            messagebox.showerror("Error", "Could not load image.")
            return

        self.original_bgr = image
        self.current_image_path = Path(file_path)

        self.status_label.config(
            text=f"Loaded: {self.current_image_path.name}"
        )

        self.clear_heatmap_display()
        self.process_and_display()

    def save_output(self):
        """
        Save the simulated output image.
        """
        if self.simulated_bgr is None:
            messagebox.showwarning(
                "No output",
                "There is no simulated image to save."
            )
            return

        default_name = "cvd_output.png"

        if self.current_image_path is not None:
            mode = self.mode_var.get()

            if mode == "custom":
                default_name = (
                    f"{self.current_image_path.stem}_custom_"
                    f"R{self.red_response_var.get():.0f}_"
                    f"G{self.green_response_var.get():.0f}_"
                    f"B{self.blue_response_var.get():.0f}.png"
                )
            else:
                default_name = f"{self.current_image_path.stem}_{mode}.png"

        save_path = filedialog.asksaveasfilename(
            title="Save simulated image",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg"),
                ("All files", "*.*")
            ]
        )

        if not save_path:
            return

        success = cv2.imwrite(save_path, self.simulated_bgr)

        if success:
            self.status_label.config(text=f"Saved: {save_path}")
        else:
            messagebox.showerror("Error", "Could not save image.")

    def on_mode_change(self, selected_mode):
        """
        Update severity default, explanation, and custom controls when mode changes.
        """
        if selected_mode in DEFAULT_SEVERITY:
            self.severity_var.set(DEFAULT_SEVERITY[selected_mode])
        elif selected_mode == "original":
            self.severity_var.set(0.0)
        elif selected_mode == "custom":
            self.severity_var.set(1.0)

        self.severity_value_label.config(
            text=f"{self.severity_var.get():.2f}"
        )

        self.explanation_label.config(
            text=MODE_EXPLANATIONS.get(selected_mode, "")
        )

        if selected_mode == "custom":
            self.custom_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)
        else:
            self.custom_frame.pack_forget()

        self.clear_heatmap_display()
        self.process_and_display()

    def on_slider_change(self, value):
        """
        Process image when severity slider changes.
        """
        self.severity_value_label.config(text=f"{float(value):.2f}")
        self.clear_heatmap_display()
        self.process_and_display()

    def on_heatmap_intensity_change(self, value):
        """
        Update the displayed heatmap overlay when the heatmap intensity slider changes.

        This does not rerun the ANN.
        It only changes the visualization strength of the existing heatmap.
        """
        self.heatmap_intensity_value_label.config(text=f"{float(value):.1f}")

        if self.predicted_heatmap is not None and self.original_bgr is not None:
            self.update_heatmap_visualization()
            self.display_heatmap()

    def use_default_severity(self):
        """
        Reset slider to the selected mode's default severity.
        """
        mode = self.mode_var.get()

        if mode in DEFAULT_SEVERITY:
            self.severity_var.set(DEFAULT_SEVERITY[mode])
        elif mode == "custom":
            self.severity_var.set(1.0)
        else:
            self.severity_var.set(0.0)

        self.severity_value_label.config(
            text=f"{self.severity_var.get():.2f}"
        )

        self.clear_heatmap_display()
        self.process_and_display()

    def on_custom_slider_change(self, value):
        """
        Reprocess image when custom calibration sliders change.
        """
        if self.mode_var.get() == "custom":
            self.clear_heatmap_display()
            self.process_and_display()

    def use_my_results(self):
        """
        Set custom calibration sliders to the user's known test results.
        """
        self.red_response_var.set(DEFAULT_CUSTOM_RESPONSE["red"])
        self.green_response_var.set(DEFAULT_CUSTOM_RESPONSE["green"])
        self.blue_response_var.set(DEFAULT_CUSTOM_RESPONSE["blue"])

        if self.mode_var.get() != "custom":
            self.mode_var.set("custom")
            self.on_mode_change("custom")
        else:
            self.clear_heatmap_display()
            self.process_and_display()

    # --------------------------------------------------------
    # ANN helper methods
    # --------------------------------------------------------

    def get_current_ann_profile(self):
        """
        Build an ANN profile dictionary from the current GUI settings.

        This matches the profile format expected by ann_predict_heatmap.py.
        """
        mode = self.mode_var.get()

        if mode == "original":
            return None

        if mode == "custom":
            return {
                "name": (
                    f"custom_R{self.red_response_var.get():.0f}_"
                    f"G{self.green_response_var.get():.0f}_"
                    f"B{self.blue_response_var.get():.0f}"
                ),
                "cvd_type": "custom",
                "severity": 1.0,
                "red_response": self.red_response_var.get() / 100.0,
                "green_response": self.green_response_var.get() / 100.0,
                "blue_response": self.blue_response_var.get() / 100.0,
            }

        return {
            "name": f"{mode}_severity_{self.severity_var.get():.2f}",
            "cvd_type": mode,
            "severity": self.severity_var.get(),
            "red_response": 1.0,
            "green_response": 1.0,
            "blue_response": 1.0,
        }

    def ensure_ann_model_loaded(self):
        """
        Load the trained ANN model once and reuse it.
        """
        if self.ann_model is None:
            self.status_label.config(
                text=f"Loading ANN model on {self.ann_device}..."
            )
            self.root.update_idletasks()

            self.ann_model = load_model(self.ann_device)

        return self.ann_model

    def enhance_heatmap_for_display(self, heatmap):
        """
        Convert the raw ANN heatmap into a stronger display heatmap.

        This changes visualization only:
        - intensity multiplies the ANN values
        - gamma < 1 brightens weaker regions
        - clipping keeps values in [0, 1]

        The raw predicted heatmap is still preserved separately.
        """
        intensity = float(self.heatmap_intensity_var.get())

        display_heatmap = np.clip(
            heatmap * intensity,
            0.0,
            1.0
        )

        display_heatmap = np.power(
            display_heatmap,
            DEFAULT_HEATMAP_GAMMA
        )

        display_heatmap = np.clip(display_heatmap, 0.0, 1.0)

        return display_heatmap.astype(np.float32)

    def create_heatmap_overlay(self, image_bgr, display_heatmap, alpha=DEFAULT_HEATMAP_ALPHA):
        """
        Create a visible heatmap overlay using an already-enhanced display heatmap.
        """
        heatmap_uint8 = (
            np.clip(display_heatmap, 0.0, 1.0) * 255.0
        ).astype(np.uint8)

        heatmap_color = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        overlay = cv2.addWeighted(
            image_bgr,
            1.0 - alpha,
            heatmap_color,
            alpha,
            0
        )

        return overlay

    def update_heatmap_visualization(self):
        """
        Rebuild the displayed heatmap and overlay from the raw ANN prediction.
        """
        if self.predicted_heatmap is None or self.original_bgr is None:
            return

        self.display_heatmap_map = self.enhance_heatmap_for_display(
            self.predicted_heatmap
        )

        self.heatmap_overlay_bgr = self.create_heatmap_overlay(
            image_bgr=self.original_bgr,
            display_heatmap=self.display_heatmap_map,
            alpha=DEFAULT_HEATMAP_ALPHA,
        )

    def clear_heatmap_display(self):
        """
        Clear heatmap results when the image or simulation settings change.
        """
        self.predicted_heatmap = None
        self.display_heatmap_map = None
        self.heatmap_overlay_bgr = None
        self.heatmap_tk = None

        if hasattr(self, "heatmap_label"):
            self.heatmap_label.config(
                image="",
                text="Click Analyze Heatmap",
                bg="gray20",
                fg="white"
            )

        if hasattr(self, "heatmap_title"):
            self.heatmap_title.config(text="ANN Heatmap")

    def analyze_heatmap(self):
        """
        Run ANN heatmap prediction for the currently loaded image and selected mode.

        This is intentionally button-triggered, not real-time.
        """
        if self.original_bgr is None:
            messagebox.showwarning(
                "No image",
                "Load an image before running ANN heatmap analysis."
            )
            return

        mode = self.mode_var.get()

        if mode == "original":
            messagebox.showwarning(
                "Original mode selected",
                "Select protan, deutan, tritan, or custom before running heatmap analysis."
            )
            return

        # Make sure simulated image is current.
        self.process_and_display()

        profile = self.get_current_ann_profile()

        if profile is None:
            return

        try:
            model = self.ensure_ann_model_loaded()

            self.status_label.config(
                text=f"Running ANN heatmap analysis using {profile['cvd_type']} profile..."
            )
            self.root.update_idletasks()

            self.predicted_heatmap = predict_heatmap(
                model=model,
                original_bgr=self.original_bgr,
                simulated_bgr=self.simulated_bgr,
                profile=profile,
                patch_size=32,
                stride=8,
                device=self.ann_device,
            )

            self.update_heatmap_visualization()
            self.display_heatmap()

            self.status_label.config(
                text=(
                    f"ANN heatmap complete. Device: {self.ann_device} | "
                    f"Display intensity: {self.heatmap_intensity_var.get():.1f}"
                )
            )

        except Exception as error:
            messagebox.showerror(
                "ANN Heatmap Error",
                f"Could not generate ANN heatmap:\n\n{error}"
            )
            self.status_label.config(text="ANN heatmap failed.")

    def display_heatmap(self):
        """
        Display the ANN heatmap overlay in the third panel.
        """
        if self.heatmap_overlay_bgr is None:
            return

        heatmap_display = self.prepare_image_for_tk(
            self.heatmap_overlay_bgr,
            max_width=430,
            max_height=550
        )

        self.heatmap_tk = ImageTk.PhotoImage(heatmap_display)

        self.heatmap_label.config(image=self.heatmap_tk, text="")

        mode = self.mode_var.get()

        if mode == "custom":
            self.heatmap_title.config(
                text=(
                    f"ANN Heatmap: Custom | "
                    f"R {self.red_response_var.get():.0f}% "
                    f"G {self.green_response_var.get():.0f}% "
                    f"B {self.blue_response_var.get():.0f}% | "
                    f"Intensity {self.heatmap_intensity_var.get():.1f}"
                )
            )
        else:
            self.heatmap_title.config(
                text=(
                    f"ANN Heatmap: {mode.capitalize()} | "
                    f"Severity {self.severity_var.get():.2f} | "
                    f"Intensity {self.heatmap_intensity_var.get():.1f}"
                )
            )

    def save_heatmap_outputs(self):
        """
        Save the enhanced heatmap overlay, enhanced grayscale heatmap,
        and raw ANN heatmap.
        """
        if self.predicted_heatmap is None or self.heatmap_overlay_bgr is None:
            messagebox.showwarning(
                "No heatmap",
                "Run Analyze Heatmap before saving heatmap outputs."
            )
            return

        if self.current_image_path is None:
            default_name = "ann_heatmap_overlay.png"
        else:
            mode = self.mode_var.get()

            if mode == "custom":
                default_name = (
                    f"{self.current_image_path.stem}_ann_heatmap_custom_"
                    f"R{self.red_response_var.get():.0f}_"
                    f"G{self.green_response_var.get():.0f}_"
                    f"B{self.blue_response_var.get():.0f}_overlay.png"
                )
            else:
                default_name = (
                    f"{self.current_image_path.stem}_ann_heatmap_{mode}_overlay.png"
                )

        overlay_save_path = filedialog.asksaveasfilename(
            title="Save ANN heatmap overlay",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg"),
                ("All files", "*.*")
            ]
        )

        if not overlay_save_path:
            return

        overlay_success = cv2.imwrite(
            overlay_save_path,
            self.heatmap_overlay_bgr
        )

        overlay_path = Path(overlay_save_path)

        if "_overlay" in overlay_path.stem:
            base_stem = overlay_path.stem.replace("_overlay", "")
        else:
            base_stem = overlay_path.stem

        enhanced_heatmap_path = overlay_path.with_name(
            f"{base_stem}_enhanced_heatmap.png"
        )

        raw_heatmap_path = overlay_path.with_name(
            f"{base_stem}_raw_heatmap.png"
        )

        if self.display_heatmap_map is None:
            self.display_heatmap_map = self.enhance_heatmap_for_display(
                self.predicted_heatmap
            )

        enhanced_heatmap_uint8 = (
            np.clip(self.display_heatmap_map, 0.0, 1.0) * 255.0
        ).astype(np.uint8)

        raw_heatmap_uint8 = (
            np.clip(self.predicted_heatmap, 0.0, 1.0) * 255.0
        ).astype(np.uint8)

        enhanced_success = cv2.imwrite(
            str(enhanced_heatmap_path),
            enhanced_heatmap_uint8
        )

        raw_success = cv2.imwrite(
            str(raw_heatmap_path),
            raw_heatmap_uint8
        )

        if overlay_success and enhanced_success and raw_success:
            self.status_label.config(
                text=(
                    "Saved heatmap overlay, enhanced heatmap, and raw heatmap: "
                    f"{overlay_save_path}"
                )
            )
        else:
            messagebox.showerror(
                "Error",
                "Could not save one or more heatmap outputs."
            )

    def add_current_image_to_dataset(self):
        """
        Copy the currently loaded image into data/input.

        This does not retrain the ANN.
        It simply adds the image to the source dataset folder so it can be used
        later when regenerating ANN targets and retraining.
        """
        if self.current_image_path is None:
            messagebox.showwarning(
                "No image",
                "Load an image before adding it to the dataset."
            )
            return

        DATA_INPUT_DIR.mkdir(parents=True, exist_ok=True)

        source_path = self.current_image_path

        # Save as JPG by default for consistency with current workflow.
        destination_path = DATA_INPUT_DIR / f"{source_path.stem}.jpg"

        try:
            if source_path.resolve() == destination_path.resolve():
                messagebox.showinfo(
                    "Already in dataset",
                    f"This image is already in the dataset:\n\n{destination_path}"
                )
                return
        except FileNotFoundError:
            pass

        # Avoid overwriting an existing dataset image.
        counter = 1
        final_destination = destination_path

        while final_destination.exists():
            final_destination = DATA_INPUT_DIR / f"{source_path.stem}_{counter}.jpg"
            counter += 1

        image = cv2.imread(str(source_path))

        if image is None:
            messagebox.showerror(
                "Error",
                "Could not read the current image for dataset export."
            )
            return

        success = cv2.imwrite(str(final_destination), image)

        if success:
            messagebox.showinfo(
                "Added to dataset",
                (
                    f"Image added to dataset:\n\n{final_destination}\n\n"
                    "This does not retrain the ANN automatically.\n"
                    "To train on this new image, rerun:\n\n"
                    "python src\\ann_dataset_generator.py\n"
                    "python src\\ann_train.py"
                )
            )
            self.status_label.config(
                text=f"Added image to dataset: {final_destination.name}"
            )
        else:
            messagebox.showerror(
                "Error",
                "Could not save image into data/input."
            )

    # --------------------------------------------------------
    # Image processing/display
    # --------------------------------------------------------

    def process_and_display(self):
        """
        Simulate selected mode and update image panels.
        """
        if self.original_bgr is None:
            return

        mode = self.mode_var.get()
        severity = self.severity_var.get()

        if mode == "original":
            self.simulated_bgr = self.original_bgr.copy()

        elif mode == "custom":
            red_response = self.red_response_var.get()
            green_response = self.green_response_var.get()
            blue_response = self.blue_response_var.get()

            self.simulated_bgr = simulate_custom_cvd(
                self.original_bgr,
                red_response=red_response,
                green_response=green_response,
                blue_response=blue_response,
                keep_luminance=True
            )

        else:
            self.simulated_bgr = simulate_cvd(
                self.original_bgr,
                mode=mode,
                severity=severity,
                keep_luminance=True
            )

        if mode == "custom":
            self.simulated_title.config(
                text=(
                    f"Simulated: Custom | "
                    f"R {self.red_response_var.get():.0f}% "
                    f"G {self.green_response_var.get():.0f}% "
                    f"B {self.blue_response_var.get():.0f}%"
                )
            )
        else:
            self.simulated_title.config(
                text=f"Simulated: {mode.capitalize()} | Severity {severity:.2f}"
            )

        self.display_images()

    def display_images(self):
        """
        Display original and simulated images in the GUI.
        """
        if self.original_bgr is None or self.simulated_bgr is None:
            return

        original_display = self.prepare_image_for_tk(self.original_bgr)
        simulated_display = self.prepare_image_for_tk(self.simulated_bgr)

        self.original_tk = ImageTk.PhotoImage(original_display)
        self.simulated_tk = ImageTk.PhotoImage(simulated_display)

        self.original_label.config(image=self.original_tk, text="")
        self.simulated_label.config(image=self.simulated_tk, text="")

    def prepare_image_for_tk(self, image_bgr, max_width=430, max_height=550):
        """
        Convert OpenCV BGR image to a resized Pillow image for Tkinter.
        """
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        height, width = image_rgb.shape[:2]

        scale_w = max_width / width
        scale_h = max_height / height
        scale = min(scale_w, scale_h, 1.0)

        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        resized = cv2.resize(
            image_rgb,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

        pil_image = Image.fromarray(resized)

        return pil_image

    # --------------------------------------------------------
    # Side-by-side saving
    # --------------------------------------------------------

    def make_side_by_side_image(self):
        """
        Create a side-by-side comparison image:
        Original | Simulated
        """
        if self.original_bgr is None or self.simulated_bgr is None:
            return None

        original = self.original_bgr.copy()
        simulated = self.simulated_bgr.copy()

        if original.shape != simulated.shape:
            simulated = cv2.resize(
                simulated,
                (original.shape[1], original.shape[0]),
                interpolation=cv2.INTER_AREA
            )

        original = self.add_image_label(original, "Original")

        mode = self.mode_var.get()
        severity = self.severity_var.get()

        if mode == "custom":
            label = (
                f"Custom | "
                f"R{self.red_response_var.get():.0f} "
                f"G{self.green_response_var.get():.0f} "
                f"B{self.blue_response_var.get():.0f}"
            )
        else:
            label = f"{mode.capitalize()} | Severity {severity:.2f}"

        simulated = self.add_image_label(simulated, label)

        combined = cv2.hconcat([original, simulated])

        return combined

    def save_side_by_side(self):
        """
        Save a side-by-side comparison image.
        """
        combined = self.make_side_by_side_image()

        if combined is None:
            messagebox.showwarning(
                "No image",
                "Load and process an image before saving a side-by-side comparison."
            )
            return

        default_name = "cvd_side_by_side.png"

        if self.current_image_path is not None:
            mode = self.mode_var.get()

            if mode == "custom":
                default_name = (
                    f"{self.current_image_path.stem}_custom_"
                    f"R{self.red_response_var.get():.0f}_"
                    f"G{self.green_response_var.get():.0f}_"
                    f"B{self.blue_response_var.get():.0f}_comparison.png"
                )
            else:
                default_name = (
                    f"{self.current_image_path.stem}_{mode}_comparison.png"
                )

        save_path = filedialog.asksaveasfilename(
            title="Save side-by-side comparison",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg"),
                ("All files", "*.*")
            ]
        )

        if not save_path:
            return

        success = cv2.imwrite(save_path, combined)

        if success:
            self.status_label.config(text=f"Saved side-by-side: {save_path}")
        else:
            messagebox.showerror("Error", "Could not save side-by-side image.")

    def add_image_label(self, image_bgr, label):
        """
        Add a black label bar to the top-left of an image.
        """
        labeled = image_bgr.copy()

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.0
        thickness = 2
        padding = 12

        text_size, _ = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        text_w, text_h = text_size

        bar_w = text_w + 2 * padding
        bar_h = text_h + 2 * padding

        cv2.rectangle(
            labeled,
            (0, 0),
            (bar_w, bar_h),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            labeled,
            label,
            (padding, padding + text_h),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

        return labeled


# ============================================================
# Main
# ============================================================

def main():
    print("Starting GUI...")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Dataset input folder: {DATA_INPUT_DIR}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    root = tk.Tk()
    app = CVDSimulatorApp(root)

    print("GUI ready.")
    root.mainloop()
    print("GUI closed.")


if __name__ == "__main__":
    main()