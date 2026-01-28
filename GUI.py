import random
import tkinter as tk
from tkinter import messagebox, ttk
from pathlib import Path

import pandas as pd
from PIL import Image, ImageTk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from analyze import analyze_dataset
from augmentation import augment
from data_load import load_json_yolo
from data_load import show_yolo_bbox
from prepare_dataset import prepare_dataset
from prepare_dataset import kfold
from yolo import yolo_training
from yolo import yolo_testing

root_dir = Path("raw_dataset")
images_dir = root_dir / "img"
jsons_dir = root_dir / "ann"
augmented_dir = root_dir / "augmented"

is_analysis_done = False

class_counts = {}
class_counts_aug = {}

class_names = {
    20403: "trafficlight",
    20404: "stop",
    20405: "speedlimit",
    20406: "crosswalk",
}

folds = []

def run_analysis():
    global class_counts
    try:
        df_counts, img_map, json_map, class_counts, invalid_records = analyze_dataset(root_dir, Path("output"))

        result_text.config(state="normal")
        result_text.delete("1.0", tk.END)

        result_text.insert(tk.END, f"Images found: {len(img_map)}, JSONs found: {len(json_map)}\n")
        result_text.insert(tk.END, f"Number of classes: {len(class_counts)}\n")
        result_text.insert(tk.END, f"Invalid records: {len(invalid_records)}\n")
        result_text.insert(tk.END, "Class counts:\n")

        for cls, count in class_counts.items():
            result_text.insert(tk.END, f"{cls}: {count}\n")

        result_text.insert(tk.END, "\nMore info in csv files\n")

        global is_analysis_done
        is_analysis_done = True

        result_text.config(state="disabled")
    except Exception as e:
        messagebox.showerror("Błąd", str(e))

def run_augmentation():
    global class_counts_aug
    if is_analysis_done:
        try:
            class_counts_aug = augment(class_counts, images_dir, jsons_dir, augmented_dir, Path("output"))

            result_text.config(state="normal")
            result_text.delete("1.0", tk.END)
            result_text.insert(tk.END, "Augmentation success\n")

            result_text.config(state="disabled")
        except Exception as e:
            messagebox.showerror("Błąd", str(e))
    else:
        messagebox.showwarning("Błąd",
                               "Najpierw wykonaj analizę!")

def run_visualisation():
    global class_counts, class_counts_aug

    class_counts_file = Path("output") / "class_counts.csv"
    if class_counts_file.exists():
        df = pd.read_csv(class_counts_file)
        file_results = dict(zip(df['classTitle'], df['count']))
    else:
        messagebox.showwarning("Brak danych", "Nie wykonano analizy ani nie znaleziono pliku class_counts.csv!")
        return

    augment_file = Path("output") / "class_counts_aug.csv"
    if augment_file.exists():
        df_aug = pd.read_csv(augment_file)
        df_combined = pd.concat([df, df_aug])
        df_sum = df_combined.groupby("classTitle", as_index=False)["count"].sum()
        file_results_aug = dict(zip(df_sum["classTitle"], df_sum["count"]))
    else:
        messagebox.showwarning("Brak danych",
                                   "Nie wykonano augmentacji ani nie znaleziono pliku class_counts_aug.csv!")
        return

    results = file_results

    results_aug = file_results_aug

    try:
        for frame in [charts_analysis_frame, charts_augment_frame]:
            for widget in frame.winfo_children():
                widget.destroy()

        labels = list(results.keys())
        counts = list(results.values())
        fig1 = Figure(figsize=(4, 4), dpi=100)
        ax1 = fig1.add_subplot(111)
        ax1.pie(counts, labels=labels, autopct="%1.1f%%", startangle=90)
        ax1.set_title("Przed augmentacją")
        canvas1 = FigureCanvasTkAgg(fig1, master=charts_analysis_frame)
        canvas1.draw()
        canvas1.get_tk_widget().pack(side="left", fill="both", expand=True, padx=5, pady=5)

        fig2 = Figure(figsize=(4, 3), dpi=100)
        ax2 = fig2.add_subplot(111)
        ax2.bar(labels, counts, color="skyblue")
        ax2.set_title("Przed augmentacją")
        canvas2 = FigureCanvasTkAgg(fig2, master=charts_analysis_frame)
        canvas2.draw()
        canvas2.get_tk_widget().pack(side="left", fill="both", expand=True, padx=5, pady=5)

        labels_aug = list(results_aug.keys())
        counts_aug = list(results_aug.values())
        fig3 = Figure(figsize=(4, 4), dpi=100)
        ax3 = fig3.add_subplot(111)
        ax3.pie(counts_aug, labels=labels_aug, autopct="%1.1f%%", startangle=90)
        ax3.set_title("Po augmentacji")
        canvas3 = FigureCanvasTkAgg(fig3, master=charts_augment_frame)
        canvas3.draw()
        canvas3.get_tk_widget().pack(side="left", fill="both", expand=True, padx=5, pady=5)

        fig4 = Figure(figsize=(4, 3), dpi=100)
        ax4 = fig4.add_subplot(111)
        ax4.bar(labels_aug, counts_aug, color="lightgreen")
        ax4.set_title("Po augmentacji")
        canvas4 = FigureCanvasTkAgg(fig4, master=charts_augment_frame)
        canvas4.draw()
        canvas4.get_tk_widget().pack(side="left", fill="both", expand=True, padx=5, pady=5)

    except Exception as e:
        messagebox.showerror("Błąd", str(e))


def show_sample_images():
    for widget in images_frame.winfo_children():
        widget.destroy()

    original_file = random.choice(list(images_dir.glob("*.png")))
    base_name = original_file.stem

    max_size = (250, 250)

    pil_img = Image.open(original_file)
    pil_img.thumbnail(max_size)
    tk_img = ImageTk.PhotoImage(pil_img)
    label = tk.Label(images_frame, image=tk_img)
    label.image = tk_img
    label.pack(side="left", padx=5, pady=5)

    aug_files = list(augmented_dir.glob(f"{base_name}_*.png"))
    aug_files = random.sample(aug_files, min(3, len(aug_files)))

    for aug_file in aug_files:
        pil_aug = Image.open(aug_file)
        pil_aug.thumbnail(max_size)
        tk_aug = ImageTk.PhotoImage(pil_aug)
        label_aug = tk.Label(images_frame, image=tk_aug)
        label_aug.image = tk_aug
        label_aug.pack(side="left", padx=5, pady=5)

def yolo():
    df = load_json_yolo(augmented_dir)
    #selected_rows = df[df["image"] == "raw_dataset\\augmented\\road4_brightness_1.png"]
    #print(selected_rows.to_string())
    prepare_dataset(df,"dataset", class_names)
    global folds
    folds = kfold("dataset\\images\\train", "dataset\\labels\\train", "kfold", 5)

def train():
    yolo_training()

def test():
    yolo_testing()

root = tk.Tk()
root.title("Static")
root.geometry("950x550")
root.resizable(False, False)
root.configure(bg="#303030")

theme_path = Path(__file__).parent / "theme" / "forest-dark.tcl"
root.tk.call('source', str(theme_path))
ttk.Style().theme_use('forest-dark')

main_frame = tk.Frame(root, bg="#303030")
main_frame.pack(fill="both", expand=True)

exploratory_frame = tk.Frame(root, bg="#404040")

def show_main():
    exploratory_frame.pack_forget()
    main_frame.pack(fill="both", expand=True)

def show_exploratory():
    main_frame.pack_forget()
    exploratory_frame.pack(fill="both", expand=True)

menu_bar = tk.Menu(root)

file_menu = tk.Menu(menu_bar, tearoff=0)
file_menu.add_command(label="Statyczna", command=show_main)
file_menu.add_command(label="Eksploracyjna", command=show_exploratory)
file_menu.add_separator()
file_menu.add_command(label="Wyjście", command=root.quit)

menu_bar.add_cascade(label="Menu", menu=file_menu)

root.config(menu=menu_bar)

button_frame = tk.Frame(main_frame, bg="#303030", padx=20, pady=20)
button_frame.pack(side="left", fill="y")

btn_analysis = ttk.Button(button_frame, text="Analiza", command=run_analysis, style="TButton")
btn_analysis.pack(pady=10)
btn_augment = ttk.Button(button_frame, text="Augmentacja", command=run_augmentation, style="TButton")
btn_augment.pack(pady=10)
btn_visualise = ttk.Button(button_frame, text="Wizualizacja", command=run_visualisation, style="TButton")
btn_visualise.pack(pady=10)

result_notebook = ttk.Notebook(main_frame)
result_notebook.pack(side="left", fill="both", expand=True)

text_frame = tk.Frame(result_notebook, bg="#1E1E1E")
result_text = tk.Text(text_frame, bg="#1E1E1E", fg="white", font=("Arial", 12))
result_text.pack(fill="both", expand=True)
result_notebook.add(text_frame, text="Wyniki analizy")

charts_tab_frame = tk.Frame(result_notebook, bg="#1E1E1E")
result_notebook.add(charts_tab_frame, text="Wykresy")

images_frame = tk.Frame(result_notebook, bg="#1E1E1E")
result_notebook.add(images_frame, text="Obrazy")

def on_tab_changed(event):
    selected_tab = event.widget.tab(event.widget.select(), "text")
    if selected_tab == "Obrazy":
        show_sample_images()

result_notebook.bind("<<NotebookTabChanged>>", on_tab_changed)

charts_notebook = ttk.Notebook(charts_tab_frame)
charts_notebook.pack(fill="both", expand=True)

charts_analysis_frame = tk.Frame(charts_notebook, bg="#1E1E1E")
charts_notebook.add(charts_analysis_frame, text="Przed")

charts_augment_frame = tk.Frame(charts_notebook, bg="#1E1E1E")
charts_notebook.add(charts_augment_frame, text="Po")

result_text.config(state="disabled")

start_yolo_button = ttk.Button(exploratory_frame, text="YOLO", command=yolo, style="TButton")
start_yolo_button.pack(pady=20)

start_learning_button = ttk.Button(exploratory_frame, text="Ucz", command=train, style="TButton")
start_learning_button.pack(pady=20)

start_testing_button = ttk.Button(exploratory_frame, text="Testuj", command=test, style="TButton")
start_testing_button.pack(pady=20)

root.mainloop()