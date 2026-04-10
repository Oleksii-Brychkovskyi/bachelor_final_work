import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import torch
import torch.nn as nn
import pickle
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.metrics import precision_score, recall_score

# ----------------- Precision/Recall -----------------
def precision_recall_at_k(y_true, scores, threshold=0.95):
    y_pred = (scores >= threshold).astype(int)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    return precision, recall, y_pred

# ----------------- Autoencoder class -----------------
class AutoEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim,32), nn.ReLU(), nn.Linear(32,8))
        self.decoder = nn.Sequential(nn.Linear(8,32), nn.ReLU(), nn.Linear(32,input_dim))
    def forward(self, x):
        return self.decoder(self.encoder(x))

# ----------------- GUI -----------------
class App:
    def __init__(self, root):
        self.root = root
        root.title("Fraud Detection System")
        root.geometry("900x800")

        tk.Button(root, text="📂 Завантажити saved_models.pkl", command=self.load_models).pack(pady=5)
        self.method = ttk.Combobox(root, values=["Isolation Forest","Autoencoder","One-Class SVM","LOF"], state="readonly")
        self.method.set("Isolation Forest")
        self.method.pack(pady=5)
        tk.Button(root, text="▶ Запустити аналіз", command=self.start_analysis).pack(pady=5)

        self.threshold_var = tk.DoubleVar(value=0.95)
        tk.Label(root, text="Threshold (0-1)").pack()
        tk.Entry(root, textvariable=self.threshold_var).pack()

        self.output = tk.Text(root, height=15)
        self.output.pack()
        self.figure_frame = tk.Frame(root)
        self.figure_frame.pack(fill='both', expand=True)
        self.progress = ttk.Progressbar(self.figure_frame, orient='horizontal', length=800, mode='determinate')
        self.progress.pack(pady=5)

        # internal variables
        self.models_loaded = False
        self.models = {}
        self.scaler = None
        self.autoencoder_model = None

    def load_models(self):
        path = filedialog.askopenfilename(filetypes=[("Pickle files","*.pkl")])
        if not path:
            return
        try:
            data = pickle.load(open(path,"rb"))
            self.scaler = data["scaler"]
            self.models = {
                "Isolation Forest": data["Isolation Forest"],
                "One-Class SVM": data["One-Class SVM"],
                "LOF": data["LOF"]
            }
            # Autoencoder
            self.autoencoder_model = AutoEncoder(input_dim=list(data["Autoencoder"].values())[0].shape[0])
            self.autoencoder_model.load_state_dict(data["Autoencoder"])
            self.autoencoder_model.eval()

            self.models_loaded = True
            messagebox.showinfo("OK","Моделі успішно завантажено")
        except Exception as e:
            messagebox.showerror("Error", f"Не вдалося завантажити: {str(e)}")

    def start_analysis(self):
        threading.Thread(target=self.run_analysis, daemon=True).start()

    def update_progress(self, value, text=""):
        self.progress['value'] = value
        self.root.update_idletasks()
        if text:
            self.output.insert(tk.END, f"{text}\n")
            self.output.see(tk.END)

    def run_analysis(self):
        if not self.models_loaded:
            messagebox.showerror("Error","Спочатку завантажте saved_models.pkl")
            return

        # ----------------- Вибір даних для аналізу -----------------
        path = filedialog.askopenfilename(filetypes=[("Parquet or CSV","*.parquet;*.csv")])
        if not path:
            return

        if path.endswith(".parquet"):
            import pandas as pd
            df = pd.read_parquet(path)
        else:
            import pandas as pd
            df = pd.read_csv(path)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        target = "is_fraud"
        if target in numeric_cols: numeric_cols.remove(target)
        X = np.nan_to_num(df[numeric_cols].values)
        y = df[target].values if target in df.columns else np.zeros(len(X))

        # ----------------- Масштабування -----------------
        X_scaled = self.scaler.transform(X)

        model_name = self.method.get()
        scores = []

        # ----------------- Обчислення аномалій -----------------
        if model_name in ["Isolation Forest","One-Class SVM","LOF"]:
            model = self.models[model_name]
            if model_name=="Isolation Forest":
                scores = -model.score_samples(X_scaled)
            else:
                scores = -model.decision_function(X_scaled)
        elif model_name=="Autoencoder":
            X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
            with torch.no_grad():
                recon = self.autoencoder_model(X_tensor)
                scores = torch.mean((X_tensor - recon)**2, dim=1).numpy()

        scores = (scores - scores.min())/(scores.max()-scores.min()+1e-8)

        p,r,y_pred = precision_recall_at_k(y, scores, self.threshold_var.get())
        self.output.delete("1.0", tk.END)
        self.output.insert(tk.END, f"Precision: {p:.4f}\nRecall: {r:.4f}\nTop anomalies: {np.sum(y_pred)}\n")

        # ----------------- Графік -----------------
        for w in self.figure_frame.winfo_children():
            if isinstance(w, FigureCanvasTkAgg): w.get_tk_widget().destroy()
        fig, ax = plt.subplots(figsize=(8,5))
        ax.hist(scores[y==0], bins=60, alpha=0.6, label="Normal")
        ax.hist(scores[y==1], bins=60, alpha=0.9, label="Fraud")
        top_idx = np.argsort(scores)[::-1][:5]
        ax.hist(scores[top_idx], bins=60, color='red', alpha=0.7, label='Top anomalies')
        ax.axvline(self.threshold_var.get(), color='red', linestyle='--', label=f'Threshold ({self.threshold_var.get():.2f})')
        ax.set_yscale("log")
        ax.set_title(f"{model_name} Scores")
        ax.set_xlabel("Score")
        ax.set_ylabel("Count (log)")
        ax.legend()
        canvas = FigureCanvasTkAgg(fig, master=self.figure_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        self.update_progress(100, "Готово!")

if __name__=="__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()