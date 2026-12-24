"""SmartLoan desktop application: Tkinter + SQLite + machine learning."""
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd

from database import (
    initialize_database, register_user, authenticate_user,
    save_application, get_user_history
)
from train_model import ensure_model

BG = "#f3f6fb"
NAVY = "#183153"
BLUE = "#2563eb"

class SmartLoanApp:
    def __init__(self, root):
        self.root = root
        self.root.title("SmartLoan | Loan Approval Prediction")
        self.root.geometry("940x680")
        self.root.minsize(850, 620)
        self.root.configure(bg=BG)
        initialize_database()
        try:
            self.model = ensure_model()
        except Exception as exc:
            messagebox.showerror("Model error", f"Could not load/train model:\n{exc}")
            raise
        self.user_id = None
        self.username = None
        self.show_auth()

    def clear(self):
        for widget in self.root.winfo_children():
            widget.destroy()

    def heading(self, parent, title, subtitle=""):
        tk.Label(parent, text=title, bg=BG, fg=NAVY,
                 font=("Segoe UI", 23, "bold")).pack(anchor="w", pady=(0, 5))
        if subtitle:
            tk.Label(parent, text=subtitle, bg=BG, fg="#526174",
                     font=("Segoe UI", 10)).pack(anchor="w", pady=(0, 18))

    def show_auth(self):
        self.clear()
        wrap = tk.Frame(self.root, bg=BG)
        wrap.pack(expand=True, fill="both", padx=80, pady=55)
        self.heading(wrap, "SmartLoan", "Machine Learning Based Loan Approval Prediction System")
        card = tk.Frame(wrap, bg="white", padx=30, pady=25,
                        highlightbackground="#d8e0ea", highlightthickness=1)
        card.pack(fill="x")
        tk.Label(card, text="Login or Create Account", bg="white", fg=NAVY,
                 font=("Segoe UI", 15, "bold")).pack(anchor="w", pady=(0, 15))
        self.auth_user = tk.StringVar()
        self.auth_pass = tk.StringVar()
        for label, var, show in [("Username", self.auth_user, ""),
                                 ("Password", self.auth_pass, "•")]:
            tk.Label(card, text=label, bg="white", fg="#334155").pack(anchor="w")
            tk.Entry(card, textvariable=var, show=show, font=("Segoe UI", 11),
                     relief="solid", bd=1).pack(fill="x", ipady=7, pady=(4, 12))
        buttons = tk.Frame(card, bg="white")
        buttons.pack(fill="x", pady=(5, 0))
        ttk.Button(buttons, text="Login", command=self.login).pack(side="left", padx=(0, 10))
        ttk.Button(buttons, text="Create account", command=self.signup).pack(side="left")
        tk.Label(wrap, text="Academic demonstration only — not an actual bank decision.",
                 bg=BG, fg="#64748b", font=("Segoe UI", 9)).pack(anchor="w", pady=15)

    def login(self):
        username, password = self.auth_user.get().strip(), self.auth_pass.get()
        if not username or not password:
            messagebox.showwarning("Missing details", "Enter username and password.")
            return
        user_id = authenticate_user(username, password)
        if user_id is None:
            messagebox.showerror("Login failed", "Invalid username or password.")
            return
        self.user_id, self.username = user_id, username
        self.show_dashboard()

    def signup(self):
        username, password = self.auth_user.get().strip(), self.auth_pass.get()
        if len(username) < 3 or len(password) < 6:
            messagebox.showwarning("Validation", "Username must be 3+ characters and password 6+ characters.")
            return
        user_id, error = register_user(username, password)
        if error:
            messagebox.showerror("Registration", error)
            return
        self.user_id, self.username = user_id, username
        messagebox.showinfo("Account created", "Your account has been created.")
        self.show_dashboard()

    def show_dashboard(self):
        self.clear()
        outer = tk.Frame(self.root, bg=BG, padx=28, pady=22)
        outer.pack(fill="both", expand=True)
        top = tk.Frame(outer, bg=BG)
        top.pack(fill="x")
        self.heading(top, "Loan Prediction Dashboard", f"Welcome, {self.username}")
        ttk.Button(top, text="Logout", command=self.logout).pack(anchor="e", pady=(0, 12))
        body = tk.Frame(outer, bg="white", padx=22, pady=20,
                        highlightbackground="#d8e0ea", highlightthickness=1)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Applicant Information", bg="white", fg=NAVY,
                 font=("Segoe UI", 15, "bold")).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 15))
        self.vars = {
            "ApplicantIncome": tk.StringVar(value="5000"),
            "CoapplicantIncome": tk.StringVar(value="0"),
            "LoanAmount": tk.StringVar(value="120"),
            "Loan_Amount_Term": tk.StringVar(value="360"),
            "Credit_History": tk.StringVar(value="1"),
            "Education": tk.StringVar(value="Graduate"),
            "Self_Employed": tk.StringVar(value="No"),
            "Dependents": tk.StringVar(value="0"),
            "Property_Area": tk.StringVar(value="Urban")
        }
        fields = [
            ("Applicant monthly income", "ApplicantIncome", "entry"),
            ("Co-applicant monthly income", "CoapplicantIncome", "entry"),
            ("Loan amount (thousands)", "LoanAmount", "entry"),
            ("Loan term (months)", "Loan_Amount_Term", "combo", ["120", "180", "240", "300", "360"]),
            ("Credit history", "Credit_History", "combo", ["1", "0"]),
            ("Education", "Education", "combo", ["Graduate", "Not Graduate"]),
            ("Self employed", "Self_Employed", "combo", ["No", "Yes"]),
            ("Dependents", "Dependents", "combo", ["0", "1", "2", "3+"]),
            ("Property area", "Property_Area", "combo", ["Urban", "Semiurban", "Rural"])
        ]
        for i, item in enumerate(fields):
            label, key, kind = item[:3]
            row, col = 1 + (i // 2) * 2, (i % 2) * 2
            tk.Label(body, text=label, bg="white", fg="#334155").grid(
                row=row, column=col, sticky="w", padx=(0, 18), pady=(7, 2))
            if kind == "entry":
                widget = tk.Entry(body, textvariable=self.vars[key], width=28, relief="solid", bd=1)
            else:
                widget = ttk.Combobox(body, textvariable=self.vars[key], values=item[3],
                                      state="readonly", width=25)
            widget.grid(row=row+1, column=col, sticky="ew", padx=(0, 18), ipady=4)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(2, weight=1)
        actions = tk.Frame(body, bg="white")
        actions.grid(row=11, column=0, columnspan=4, sticky="w", pady=22)
        ttk.Button(actions, text="Predict Loan Status", command=self.predict).pack(side="left", padx=(0, 10))
        ttk.Button(actions, text="View Prediction History", command=self.show_history).pack(side="left")
        self.result = tk.Label(body, text="Complete the form and select Predict.",
                               bg="#eff6ff", fg=NAVY, font=("Segoe UI", 12, "bold"),
                               padx=12, pady=12, anchor="w")
        self.result.grid(row=12, column=0, columnspan=4, sticky="ew")

    def predict(self):
        try:
            values = {
                "ApplicantIncome": float(self.vars["ApplicantIncome"].get()),
                "CoapplicantIncome": float(self.vars["CoapplicantIncome"].get()),
                "LoanAmount": float(self.vars["LoanAmount"].get()),
                "Loan_Amount_Term": int(self.vars["Loan_Amount_Term"].get()),
                "Credit_History": int(self.vars["Credit_History"].get()),
                "Education": self.vars["Education"].get(),
                "Self_Employed": self.vars["Self_Employed"].get(),
                "Dependents": self.vars["Dependents"].get(),
                "Property_Area": self.vars["Property_Area"].get()
            }
            if min(values["ApplicantIncome"], values["CoapplicantIncome"], values["LoanAmount"]) < 0:
                raise ValueError("Income and loan amount cannot be negative.")
            if values["LoanAmount"] <= 0:
                raise ValueError("Loan amount must be greater than zero.")
            frame = pd.DataFrame([values])
            prediction = int(self.model.predict(frame)[0])
            probability = float(self.model.predict_proba(frame)[0][1])
            label = "Likely Approved" if prediction == 1 else "Likely Not Approved"
            save_application(self.user_id, values, label, probability)
            self.result.config(
                text=f"Model estimate: {label}   |   Estimated approval probability: {probability:.1%}\n"
                     "This is a prediction from a fictional training dataset, not a bank decision.",
                fg="#166534" if prediction == 1 else "#9a3412"
            )
        except ValueError as exc:
            messagebox.showwarning("Invalid input", str(exc))
        except Exception as exc:
            messagebox.showerror("Prediction error", str(exc))

    def show_history(self):
        rows = get_user_history(self.user_id)
        win = tk.Toplevel(self.root)
        win.title("My Prediction History")
        win.geometry("700x400")
        cols = ("ID", "Prediction", "Probability", "Loan amount", "Date")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for col in cols:
            tree.heading(col, text=col)
            tree.column(col, width=125, anchor="center")
        for row in rows:
            tree.insert("", "end", values=(
                row["id"], row["prediction"], f'{row["approval_probability"]:.1%}',
                row["loan_amount"], row["created_at"]
            ))
        tree.pack(fill="both", expand=True, padx=12, pady=12)
        if not rows:
            messagebox.showinfo("History", "No saved predictions yet.", parent=win)

    def logout(self):
        self.user_id = self.username = None
        self.show_auth()

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartLoanApp(root)
    root.mainloop()
