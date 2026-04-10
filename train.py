import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pickle

#Вибір файлу
root = tk.Tk()
root.withdraw()
file_path = filedialog.askopenfilename(
    title="Оберіть Parquet файл для тренування",
    filetypes=[("Parquet files", "*.parquet")]
)
if not file_path:
    messagebox.showerror("Помилка", "Файл не вибрано")
    exit()

df = pd.read_parquet(file_path)
print(f"Loaded: {df.shape}")

#TARGET
target = "is_fraud"

# Вибір числових фіч
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target in numeric_cols:
    numeric_cols.remove(target)
drop_cols = ["index", "Unnamed: 0"]
numeric_cols = [c for c in numeric_cols if c not in drop_cols]

print("Фічі:", numeric_cols)

X = df[numeric_cols].values
y = df[target].values if target in df.columns else None
if y is not None:
    mask = ~np.isnan(y)
    X = X[mask]
    y = y[mask]

# SPLIT
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y if y is not None else None
)
X_test, X_val, y_test, y_val = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42,
    stratify=y_temp if y_temp is not None else None
)

# GUI
progress_root = tk.Tk()
progress_root.title("Тренування моделей")
progress_root.geometry("700x300")
progress_root.resizable(False, False)

screen_width = progress_root.winfo_screenwidth()
screen_height = progress_root.winfo_screenheight()
x = (screen_width // 2) - (700 // 2)
y = (screen_height // 2) - (300 // 2)
progress_root.geometry(f"700x300+{x}+{y}")

title_label = tk.Label(progress_root, text="Навчання моделей", font=("Arial", 16, "bold"))
title_label.pack(pady=10)
progress_label = tk.Label(progress_root, text="Початок...", font=("Arial", 11))
progress_label.pack(pady=5)
progress = ttk.Progressbar(progress_root, orient='horizontal', length=500, mode='determinate')
progress.pack(pady=10)
percent_label = tk.Label(progress_root, text="0%", font=("Arial", 10))
percent_label.pack()
log_text = tk.Text(progress_root, height=8, width=80)
log_text.pack(pady=10)
log_text.config(state='disabled')

def update_progress(value, text=""):
    progress['value'] = value
    progress_label.config(text=text)
    percent_label.config(text=f"{int(value)}%")
    log_text.config(state='normal')
    log_text.insert(tk.END, f"{int(value)}% - {text}\n")
    log_text.see(tk.END)
    log_text.config(state='disabled')
    progress_root.update()

# SCALER
update_progress(5, "Масштабування даних...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_val_scaled = scaler.transform(X_val)

# Імпутація
update_progress(10, "Імпутація пропущених значень...")
imputer = SimpleImputer(strategy="mean")
X_train_scaled = imputer.fit_transform(X_train_scaled)
X_test_scaled = imputer.transform(X_test_scaled)
X_val_scaled = imputer.transform(X_val_scaled)

# SMOTE
update_progress(15, "Застосування SMOTE...")
if y_train is not None and len(np.unique(y_train)) > 1 and np.mean(y_train) < 0.05:
    sm = SMOTE(sampling_strategy=0.1, random_state=42)
    X_train_scaled, y_train = sm.fit_resample(X_train_scaled, y_train)
else:
    print("SMOTE пропущено")

# Isolation Forest
update_progress(25, "Тренування Isolation Forest...")
iso_model = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
iso_model.fit(X_train_scaled)
pickle.dump(iso_model, open("isolation_forest_model.pkl", "wb"))

# ------------------ Autoencoder
update_progress(40, "Тренування Autoencoder...")
class AutoEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 8))
        self.decoder = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, input_dim))
    def forward(self, x): return self.decoder(self.encoder(x))

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
dataset = TensorDataset(X_train_tensor)
loader = DataLoader(dataset, batch_size=64, shuffle=True)
ae_model = AutoEncoder(X_train_scaled.shape[1])
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(ae_model.parameters(), lr=1e-3)
epochs = 10

for epoch in range(epochs):
    total_loss = 0
    for (batch,) in loader:
        optimizer.zero_grad()
        recon = ae_model(batch)
        loss = criterion(recon, batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    avg_loss = total_loss / len(loader)
    progress_value = 40 + int((epoch + 1)/epochs*20)
    update_progress(progress_value, f"Autoencoder: епоха {epoch+1}/{epochs}, loss={avg_loss:.4f}")

torch.save(ae_model.state_dict(), "autoencoder_model.pth")

#One-Class SVM
update_progress(65, "Тренування One-Class SVM...")
subsample_size = min(20000, len(X_train_scaled))
idx = np.random.choice(len(X_train_scaled), subsample_size, replace=False)
X_sub = X_train_scaled[idx]
svm_model = OneClassSVM(nu=0.01, kernel='rbf', gamma='scale')
svm_model.fit(X_sub)
pickle.dump(svm_model, open("one_class_svm_model.pkl", "wb"))

# LOF
update_progress(85, "Тренування LOF...")
lof_model = LocalOutlierFactor(n_neighbors=20, novelty=True)
lof_model.fit(X_sub)
pickle.dump(lof_model, open("lof_model.pkl", "wb"))

#Збереження scaler
update_progress(95, "Збереження scaler...")
pickle.dump(scaler, open("scaler.pkl", "wb"))

#DONE
update_progress(100, "Тренування завершено")
print("Training complete.")
progress_root.after(1000, progress_root.destroy)
progress_root.mainloop()