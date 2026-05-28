import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application

# Import the correct Tkinter backend for Matplotlib integration
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)


def safe_eval(f_sym, x_symbol, val):
    try:
        res = f_sym.subs(x_symbol, val).evalf()
        if res.is_complex and not res.is_real:
            return float(sp.re(res))
        return float(res)
    except Exception:
        try:
            return float(f_sym.subs(x_symbol, float(val)))
        except Exception:
            # Return NaN to signal an evaluation problem (returning 0.0 masks errors
            # and can make algorithms think a root was found).
            return float('nan')


def parse_equation(expr_str):
    expr_str = expr_str.strip()
    if not expr_str:
        raise ValueError("Empty equation")
    if "=" in expr_str:
        sides = expr_str.split("=")
        if len(sides) != 2:
            raise ValueError("Equation must contain exactly one '=' sign.")
        lhs = parse_expr(sides[0], transformations=TRANSFORMATIONS)
        rhs = parse_expr(sides[1], transformations=TRANSFORMATIONS)
        return lhs - rhs
    return parse_expr(expr_str, transformations=TRANSFORMATIONS)
 

class NumericalSoftwareApp:
    def __init__(self, root): 
        self.root = root
        self.root.title("Numerical Methods")
        self.root.geometry("1200x750") 
        
        self.root.configure(bg="pink")
        
        self.style = ttk.Style()
        self.style.theme_use('clam')  
        
        # Configure backgrounds for standard Ttk Frames, LabelFrames, Notebooks, and Labels
        self.style.configure(".", background="pink")
        self.style.configure("TFrame", background="pink")
        self.style.configure("TLabelframe", background="pink")
        self.style.configure("TLabelframe.Label", background="pink")
        self.style.configure("TNotebook", background="pink")
        self.style.configure("TNotebook.Tab", background="lightpink", padding=[10, 5])
        self.style.map("TNotebook.Tab", background=[("selected", "pink")]) # Make selected tab match main body
        
        # Padding applied correctly to the widget constructor
        self.notebook = ttk.Notebook(root, padding=10)
        self.notebook.pack(fill='both', expand=True)
        
        self.root_frame = ttk.Frame(self.notebook)
        self.matrix_frame = ttk.Frame(self.notebook)
        
        self.notebook.add(self.root_frame, text=" Root Finding Methods ")
        self.notebook.add(self.matrix_frame, text=" Matrix Operations ")
        
        self.setup_root_finding_ui()
        self.setup_matrix_ui()
        

    def setup_root_finding_ui(self):
        config_frame = ttk.LabelFrame(self.root_frame, text=" Equation & Method Configuration ", padding=10)
        config_frame.pack(fill='x', padx=10, pady=5)
        
        ttk.Label(config_frame, text="Equation / f(x) = ").grid(row=0, column=0, sticky='w')
        self.eq_entry = ttk.Entry(config_frame, width=30)
        self.eq_entry.insert(0, "x**3 - x - 2")
        self.eq_entry.grid(row=0, column=1, padx=5, pady=5)
        
        ttk.Label(config_frame, text="Method:").grid(row=0, column=2, padx=10, sticky='w')
        self.method_combo = ttk.Combobox(config_frame, values=[
            "Incremental Method", "Bisection Method", 
            "Regula-Falsi / False Position", "Newton Raphson Method", "Secant Method"
        ], state="readonly", width=25)
        self.method_combo.set("Incremental Method")
        self.method_combo.grid(row=0, column=3, padx=5, pady=5)
        self.method_combo.bind("<<ComboboxSelected>>", self.on_method_change)
        
        self.param_frame = ttk.LabelFrame(self.root_frame, text=" Method Parameters ", padding=10)
        self.param_frame.pack(fill='x', padx=10, pady=5)
        
        self.lbl_p1 = ttk.Label(self.param_frame, text="Lower Bound (xl):")
        self.lbl_p1.grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.ent_p1 = ttk.Entry(self.param_frame, width=12)
        self.ent_p1.grid(row=0, column=1, padx=5, pady=5)
        
        self.lbl_p2 = ttk.Label(self.param_frame, text="Step Size (delta x):")
        self.lbl_p2.grid(row=0, column=2, padx=10, pady=5, sticky='w')
        self.ent_p2 = ttk.Entry(self.param_frame, width=12)
        self.ent_p2.grid(row=0, column=3, padx=5, pady=5)
        
        self.ent_p1.insert(0, "1.0")
        self.ent_p2.insert(0, "0.5")
        
        btn_run = ttk.Button(self.root_frame, text="COMPUTE ROOTS & DISPLAY GRAPH", command=self.run_root_computation)
        btn_run.pack(fill='x', padx=10, pady=10)
        
        # Layout Split Panel container to separate Table (Left) and Graph (Right) side by side
        split_display_panel = ttk.Frame(self.root_frame)
        split_display_panel.pack(fill='both', expand=True, padx=10, pady=5)
        
        # Left Side Layout Panel: Data Output Table Ledger Box
        output_frame = ttk.LabelFrame(split_display_panel, text=" Data Output Table ", padding=10)
        output_frame.pack(fill='both', expand=True, side='left')
        
        self.txt_output = tk.Text(output_frame, font=("Courier New", 10), wrap="none", bg="#1e1e1e", fg="#ffffff")
        ysb = ttk.Scrollbar(output_frame, orient="vertical", command=self.txt_output.yview)
        xsb = ttk.Scrollbar(output_frame, orient="horizontal", command=self.txt_output.xview)
        self.txt_output.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)
        
        ysb.pack(side="right", fill="y")
        xsb.pack(side="bottom", fill="x")
        self.txt_output.pack(side="left", fill="both", expand=True)
        
        # Right Side Layout Panel: Embedded Visual Plot Frame
        graph_frame = ttk.LabelFrame(split_display_panel, text=" Graph ", padding=10)
        graph_frame.pack(fill='both', expand=True, side='right')
        
        self.fig, self.ax = plt.subplots(figsize=(5, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)

    def on_method_change(self, event=None):
        method = self.method_combo.get()
        self.ent_p1.delete(0, tk.END)
        self.ent_p2.delete(0, tk.END)
        
        if method == "Incremental Method":
            self.lbl_p1.config(text="Lower Bound (xl):")
            self.lbl_p2.config(text="Step Size (delta x):")
            self.lbl_p2.grid()
            self.ent_p2.grid()
            self.ent_p1.insert(0, "1.0")
            self.ent_p2.insert(0, "0.5")
        elif method in ["Bisection Method", "Regula-Falsi / False Position"]:
            self.lbl_p1.config(text="Lower Bound (xl):")
            self.lbl_p2.config(text="Upper Bound (xu):")
            self.lbl_p2.grid()
            self.ent_p2.grid()
            self.ent_p1.insert(0, "1.0")
            self.ent_p2.insert(0, "2.0")
        elif method == "Newton Raphson Method":
            self.lbl_p1.config(text="Initial Guess (xi):")
            self.lbl_p2.grid_remove()
            self.ent_p2.grid_remove()
            self.ent_p1.insert(0, "1.5")
        elif method == "Secant Method":
            self.lbl_p1.config(text="Initial Value x(i-1):")
            self.lbl_p2.config(text="Initial Value x(i):")
            self.lbl_p2.grid()
            self.ent_p2.grid()
            self.ent_p1.insert(0, "1.0")
            self.ent_p2.insert(0, "2.0")

    def inline_plot_graph(self, f_sym, roots, title, x_range=(-10, 10)):
        self.ax.clear()
        x = sp.symbols('x')
        x_vals = np.linspace(x_range[0], x_range[1], 500)
        y_vals = []
        for val in x_vals:
            y_vals.append(safe_eval(f_sym, x, val))
            
        self.ax.plot(x_vals, y_vals, label=f"f(x) = {f_sym}", color='maroon', linewidth=1.5)
        self.ax.axhline(0, color='red', linewidth=1.0, linestyle='--')
        self.ax.axvline(0, color='red', linewidth=1.0, linestyle='--')
        
        for r in roots:
            if r is not None:
                try:
                    y_root = safe_eval(f_sym, x, r)
                    self.ax.scatter(r, y_root, color='pink', s=50, zorder=5, label=f"Root: {r:.4f}")
                except Exception:
                    pass
                
        self.ax.set_title(title)
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("f(x)")
        self.ax.grid(True, which='both', linestyle=':', alpha=0.6)
        self.ax.legend()
        self.fig.tight_layout()
        self.canvas.draw()

    def run_root_computation(self):
        expr_str = self.eq_entry.get()
        method = self.method_combo.get()
        
        try:
            f_sym = parse_equation(expr_str)
            symbols = sorted(f_sym.free_symbols, key=lambda s: s.name)
            x = symbols[0] if symbols else sp.symbols('x')
        except Exception:
            messagebox.showerror("Parsing Error", "Invalid equation syntax. Use formats like x**3 or 2x+3=0.")
            return
        self.txt_output.delete("1.0", tk.END)
        max_iter = 20
        tol = 1e-5
        root_found = None
        
        try:
            val1 = float(self.ent_p1.get()) if self.ent_p1.get() else 0.0
            val2 = float(self.ent_p2.get()) if self.ent_p2.get() else 0.0
        except ValueError:
            messagebox.showerror("Value Error", "Please provide valid numeric numbers in fields.")
            return

        # 1. INCREMENTAL METHOD (FIXED SPACING AND ALIGNMENTS)
        if method == "Incremental Method":
            headers = f"{'Iter':<6} | {'xl':<10} | {'delta x':<10} | {'xu':<10} | {'f(xl)':<12} | {'f(xu)':<12} | {'f(xl)*f(xu)':<14} | {'Remark':<45}\n"
            divider = "-" * 135 + "\n"
            self.txt_output.insert(tk.END, f"\t\t\tINCREMENTAL METHOD MATRIX SYSTEM LOG\n{divider}{headers}{divider}")
            
            curr_xl = val1
            delta_x = val2
            for i in range(1, max_iter + 1):
                xu = curr_xl + delta_x
                f_xl = safe_eval(f_sym, x, curr_xl)
                f_xu = safe_eval(f_sym, x, xu)
                prod = f_xl * f_xu 
                
                s_xl = f"{curr_xl:.4f}"
                s_dx = f"{delta_x:.4f}"
                s_xu = f"{xu:.4f}"
                s_fxl = f"{f_xl:.4f}"
                s_fxu = f"{f_xu:.4f}"
                s_prod = f"{prod:.4f}"
                
                if prod > 0:
                    remark = "Go to the next interval"
                    self.txt_output.insert(tk.END, f"{i:<6} | {s_xl:<10} | {s_dx:<10} | {s_xu:<10} | {s_fxl:<12} | {s_fxu:<12} | {s_prod:<14} | {remark:<45}\n")
                    curr_xl = xu
                else:
                    remark = "Revert back to xl & consider smaller interval"
                    self.txt_output.insert(tk.END, f"{i:<6} | {s_xl:<10} | {s_dx:<10} | {s_xu:<10} | {s_fxl:<12} | {s_fxu:<12} | {s_prod:<14} | {remark:<45}\n")
                    root_found = (curr_xl + xu) / 2
                    break

        # 2. BISECTION METHOD
        elif method == "Bisection Method":
            headers = f"{'Iter':<6} | {'xl':<10} | {'xr':<10} | {'xu':<10} | {'f(xl)':<12} | {'f(xr)':<12} | {'Ea':<10} | {'f(xl).f(xr)':<12} | {'Remark':<20}\n"
            divider = "-" * 125 + "\n"
            self.txt_output.insert(tk.END, f"\t\t\tBISECTION METHOD CALCULATION LEDGER\n{divider}{headers}{divider}")
            
            xl, xu = val1, val2
            xr_old = None
            for i in range(1, max_iter + 1):
                xr = (xl + xu) / 2
                f_xl = safe_eval(f_sym, x, xl)
                f_xr = safe_eval(f_sym, x, xr)
                prod = f_xl * f_xr
                ea = "None" if i == 1 else f"{abs((xr - xr_old) / xr) * 100:.4f}%"
                remark = "2nd subinterval" if prod > 0 else "1st subinterval"
                
                self.txt_output.insert(tk.END, f"{i:<6} | {xl:<10.4f} | {xr:<10.4f} | {xu:<10.4f} | {f_xl:<12.4f} | {f_xr:<12.4f} | {ea:<10} | {prod:<12.4f} | {remark:<20}\n")
                if prod == 0 or abs(f_xr) < tol or (xr_old is not None and abs((xr - xr_old) / xr) < tol):
                    root_found = xr 
                    break
                if prod > 0: xl = xr 
                xr_old = xr
            else: xu = xr

        # 3. REGULA FALSI
        elif method == "Regula-Falsi / False Position":
            headers = f"{'Iter':<6} | {'xl':<10} | {'xu':<10} | {'xr':<10} | {'Ea':<10} | {'f(xl)':<12} | {'f(xu)':<12} | {'f(xr)':<12} | {'f(xl).f(xr)':<12}\n"
            divider = "-" * 115 + "\n"
            self.txt_output.insert(tk.END, f"\t\t\tREGULA FALSI APPLICATION LEDGER\n{divider}{headers}{divider}")
            
            xl, xu = val1, val2
            xr_old = None
            for i in range(1, max_iter + 1):
                f_xl = safe_eval(f_sym, x, xl)
                f_xu = safe_eval(f_sym, x, xu)
                if f_xl - f_xu == 0:
                    self.txt_output.insert(tk.END, "Division by zero crash hit inside Regula-Falsi processing loop.\n")
                    return
                xr = xu - (f_xu * (xl - xu)) / (f_xl - f_xu)
                f_xr = safe_eval(f_sym, x, xr)
                prod = f_xl * f_xr
                ea = "None" if i == 1 else f"{abs((xr - xr_old) / xr) * 100:.4f}%"
                
                self.txt_output.insert(tk.END, f"{i:<6} | {xl:<10.4f} | {xu:<10.4f} | {xr:<10.4f} | {ea:<10} | {f_xl:<12.4f} | {f_xu:<12.4f} | {f_xr:<12.4f} | {prod:<12.4f}\n")
                if prod == 0 or abs(f_xr) < tol or (xr_old is not None and abs((xr - xr_old) / xr) < tol):
                    root_found = xr
                    break
                xr_old = xr
                if prod > 0: xl = xr
                else: xu = xr

        # 4. NEWTON RAPHSON
        elif method == "Newton Raphson Method":
            headers = f"{'Iter':<6} | {'xi':<12} | {'Ea':<10} | {'f(x)':<12} | {'f\'(x)':<12}\n"
            divider = "-" * 65 + "\n"
            self.txt_output.insert(tk.END, f"\tNEWTON RAPHSON DERIVATIVE CALCULATIONS\n{divider}{headers}{divider}")
            
            curr_xi = val1
            df_sym = sp.diff(f_sym, x)
            
            iter_count = 0
            prev_xi = None
            
            while iter_count < max_iter:
                f_val = safe_eval(f_sym, x, curr_xi)
                df_val = safe_eval(df_sym, x, curr_xi)
                
                if df_val == 0:
                    self.txt_output.insert(tk.END, "Derivative hit absolute Zero. Newton execution halted.\n")
                    return
                
                if prev_xi is None:
                    ea_str = "-"  
                else:
                    if curr_xi == 0:
                        ea_str = "0.000%"
                    else:
                        ea_val = abs((curr_xi - prev_xi) / curr_xi) * 100
                        ea_str = f"{ea_val:.4f}%"
                
                self.txt_output.insert(tk.END, f"{iter_count:<6} | {curr_xi:<12.4f} | {ea_str:<10} | {f_val:<12.4f} | {df_val:<12.4f}\n")
                
                xi_next = curr_xi - f_val / df_val
                
                if abs(f_val) < tol or abs(xi_next - curr_xi) < tol:
                    iter_count += 1
                    root_found = xi_next
                    f_val_next = safe_eval(f_sym, x, xi_next)
                    df_val_next = safe_eval(df_sym, x, xi_next)
                    
                    if xi_next == 0:
                        ea_final = "0.000%"
                    else:
                        ea_final = f"{abs((xi_next - curr_xi) / xi_next) * 100:.4f}%"
                        
                    self.txt_output.insert(tk.END, f"{iter_count:<6} | {xi_next:<12.4f} | {ea_final:<10} | {f_val_next:<12.4f} | {df_val_next:<12.4f}\n")
                    break
                
                prev_xi = curr_xi
                curr_xi = xi_next
                iter_count += 1
                
        # 5. SECANT METHOD
        elif method == "Secant Method":
            headers = f"{'Iter':<6} | {'xi - 1':<10} | {'xi':<10} | {'xi + 1':<10} | {'Ea':<10} | {'f(xi - 1)':<12} | {'f(xi)':<12} | {'f(xi + 1)':<12}\n"
            divider = "-" * 95 + "\n"
            self.txt_output.insert(tk.END, f"\t\t\tSECANT SECONDE VARIANCE APPROXIMATIONS\n{divider}{headers}{divider}")
            
        xi_minus_1, xi = val1, val2
        for i in range(1, max_iter + 1):
                f_minus = safe_eval(f_sym, x, xi_minus_1)
                f_curr = safe_eval(f_sym, x, xi)
                if f_curr - f_minus == 0:
                    self.txt_output.insert(tk.END, "Division by Zero across flat slope encountered.\n")
                    return
                xi_plus_1 = xi - (f_curr * (xi_minus_1 - xi)) / (f_minus - f_curr)
                f_plus = safe_eval(f_sym, x, xi_plus_1)
                
                ea = "None" if i == 1 else f"{abs((xi_plus_1 - xi) / xi_plus_1) * 100:.4f}%"
                
                self.txt_output.insert(tk.END, f"{i:<6} | {xi_minus_1:<10.4f} | {xi:<10.4f} | {xi_plus_1:<10.4f} | {ea:<10} | {f_minus:<12.4f} | {f_curr:<12.4f} | {f_plus:<12.4f}\n")
                if abs(f_plus) < tol or abs(xi_plus_1 - xi) < tol:
                    root_found = xi_plus_1
                    break
                xi_minus_1 = xi
                xi = xi_plus_1


        self.inline_plot_graph(f_sym, [root_found or val1], f"{method} Solution Representation")

   
    def setup_matrix_ui(self):
        main_layout = ttk.PanedWindow(self.matrix_frame, orient="horizontal")
        main_layout.pack(fill="both", expand=True, padx=5, pady=5)
        
        control_pane = ttk.Frame(main_layout, padding=10)
        display_pane = ttk.LabelFrame(main_layout, text=" Matrix Ledger Outputs ", padding=10)
        
        main_layout.add(control_pane, weight=1)
        main_layout.add(display_pane, weight=2)
        
        ttk.Label(control_pane, text="Matrix Task Execution Actions:", font=("Arial", 10, "bold")).pack(anchor='w', pady=5)
        ops = [
            ("Matrix Addition (Any Size)", self.matrix_addition_action),
            ("Matrix Multiplication", self.matrix_multiplication_action),
            ("Adjoint Matrix", self.matrix_adjoint_action),
            ("Inverse Matrix", self.matrix_inverse_action),
            ("Determinant", self.matrix_det_action),
            ("Power of Matrix", self.matrix_power_action),
            ("Matrix Equations ", self.matrix_solve_action),
            ("Transpose of Matrix", self.matrix_transpose_action)
        ]
        for name, cmd in ops:
            ttk.Button(control_pane, text=name, command=cmd).pack(fill='x', pady=4)
            
        self.txt_matrix_output = tk.Text(display_pane, font=("Courier New", 12), bg="#1e1e1e", fg="#00ff00")
        self.txt_matrix_output.pack(fill="both", expand=True)

    def format_matrix_string(self, matrix):
        """Helper to format multi-dimensional numpy arrays cleanly like a textbook matrix."""
        if matrix.ndim == 1:
            matrix = matrix.reshape(-1, 1)

        # Use numpy's array2string with a float formatter so values don't get rounded to integers.
        try:
            formatter = {'float_kind': lambda x: f"{x:0.6f}"}
            s = np.array2string(np.array(matrix, dtype=float), separator='  ', formatter=formatter)
            return s
        except Exception:
            # Fallback: simple row-by-row formatting with 6 decimal places
            lines = []
            for row in np.array(matrix, dtype=float):
                formatted_row = "  ".join(f"{num:0.6f}" for num in row)
                lines.append(f"[  {formatted_row}  ]")
            return "\n".join(lines)

    def pop_matrix_dialog(self, title_text):    
        dialog = tk.Toplevel(self.root)
        dialog.title(title_text)
        dialog.geometry("350x250")
        dialog.grab_set()
        
        # Match dialog window backdrop to pink theme
        dialog.configure(bg="pink")
        
        ttk.Label(dialog, text="Rows:").grid(row=0, column=0, padx=10, pady=10)
        ent_r = ttk.Entry(dialog, width=8)
        ent_r.insert(0, "2")
        ent_r.grid(row=0, column=1, padx=10, pady=10)
        
        ttk.Label(dialog, text="Columns:").grid(row=1, column=0, padx=10, pady=10)
        ent_c = ttk.Entry(dialog, width=8)
        ent_c.insert(0, "2")
        ent_c.grid(row=1, column=1, padx=10, pady=10)
        
        ttk.Label(dialog, text="Elements (Space rows, Enter down lines):").grid(row=2, column=0, columnspan=2, padx=10, pady=5)
        txt_area = tk.Text(dialog, width=35, height=5)
        txt_area.insert("1.0", "1 2\n3 4")
        txt_area.grid(row=3, column=0, columnspan=2, padx=10, pady=5)
        
        res = {"matrix": None}
        def on_submit():
            try:
                lines = txt_area.get("1.0", tk.END).strip().split('\n')
                mat = []
                for line in lines:
                    if line.strip():
                        mat.append(list(map(float, line.split())))
                res["matrix"] = np.array(mat)
                dialog.destroy()
            except Exception as e:
                messagebox.showerror("Matrix Formatting Fail", f"Check arrangement constraints: {e}")
                
        ttk.Button(dialog, text="SUBMIT MATRIX VALUE", command=on_submit).grid(row=4, column=0, columnspan=2, pady=10)
        self.root.wait_window(dialog)
        return res["matrix"]

    def matrix_addition_action(self):
        A = self.pop_matrix_dialog("Input Matrix A Elements")
        if A is None: return
        B = self.pop_matrix_dialog("Input Matrix B Elements")
        if B is None: return
         
        self.txt_matrix_output.delete("1.0", tk.END)
        if A.shape == B.shape:
            result = A + B
            self.txt_matrix_output.insert(tk.END, f"Matrix Addition Output Array (A + B):\n\n{self.format_matrix_string(result)}")
        else:
            self.txt_matrix_output.insert(tk.END, "Error: Shapes must perfectly map identically to initialize addition.")

    def matrix_multiplication_action(self):
        A = self.pop_matrix_dialog("Input Matrix A")
        if A is None: return
        B = self.pop_matrix_dialog("Input Matrix B")
        if B is None: return
        
        self.txt_matrix_output.delete("1.0", tk.END)
        if A.shape[1] == B.shape[0]:
            result = np.dot(A, B)
            self.txt_matrix_output.insert(tk.END, f"Matrix Product Array (A * B):\n\n{self.format_matrix_string(result)}")
        else:
            self.txt_matrix_output.insert(tk.END, "Error: Column dimension space of Matrix A must mirror the Row space of Matrix B.")

    def matrix_adjoint_action(self):
        A = self.pop_matrix_dialog("Input Square Target Matrix")
        if A is None: return
        self.txt_matrix_output.delete("1.0", tk.END)
        if A.shape[0] == A.shape[1]:
            try:
                M = sp.Matrix(A)
                # Use the classical adjugate (matrix of cofactors transposed).
                # `Matrix.adjoint()` in SymPy returns the conjugate-transpose (Hermitian adjoint),
                # which is not the same as the classical adjugate/adjoint used in linear algebra textbooks.
                adj_M = M.adjugate()    
                result = np.array(adj_M.tolist(), dtype=float)
                self.txt_matrix_output.insert(tk.END, f"Adjoint Structural Output:\n\n{self.format_matrix_string(result)}")
            except Exception as e:
                self.txt_matrix_output.insert(tk.END, f"Computation crash failed inside Adjoint Engine: {e}")
        else:
            self.txt_matrix_output.insert(tk.END, "Error: Finding adjoint configurations requires square boundaries.")

    def matrix_inverse_action(self):
        A = self.pop_matrix_dialog("Input Matrix")
        if A is None: return
        self.txt_matrix_output.delete("1.0", tk.END)
        try:
            result = np.linalg.inv(A)
            self.txt_matrix_output.insert(tk.END, f"Matrix Inverse Solution Matrix:\n\n{self.format_matrix_string(result)}")
        except Exception as e:
            self.txt_matrix_output.insert(tk.END, f"Computation crash failed: {e}")

    def matrix_det_action(self):
        A = self.pop_matrix_dialog("Input Matrix")
        if A is None: return
        self.txt_matrix_output.delete("1.0", tk.END)
        try:
            self.txt_matrix_output.insert(tk.END, f"Scalar Matrix Determinant Metrical Value:\n\n{np.linalg.det(A):.6f}")
        except Exception as e:
            self.txt_matrix_output.insert(tk.END, f"Computation error: {e}")

    def matrix_power_action(self):
        A = self.pop_matrix_dialog("Input Square Matrix")
        if A is None: return
        
        dialog = tk.Toplevel(self.root)
        dialog.title("Exponent")
        dialog.configure(bg="pink") 
        ttk.Label(dialog, text="Enter Integer Exponent Power:").pack(pady=5)
        ent = ttk.Entry(dialog, width=10)
        ent.pack(pady=5)
        p_val = {"p": 1}
        def ok():
            try:
                p_val["p"] = int(ent.get())
            except ValueError:
                p_val["p"] = 1
            dialog.destroy()
        ttk.Button(dialog, text="Apply", command=ok).pack(pady=5)
        self.root.wait_window(dialog)
        
        self.txt_matrix_output.delete("1.0", tk.END)
        try:
            result = np.linalg.matrix_power(A, p_val['p'])
            self.txt_matrix_output.insert(tk.END, f"Matrix scaled to Exponential Power transformation Matrix ({p_val['p']}):\n\n{self.format_matrix_string(result)}")
        except Exception as e:
            self.txt_matrix_output.insert(tk.END, f"Computation error: {e}")

    # ------------------------------------------
    # FIXED: SOLVE EQUATIONS (Ax = B)
    # ------------------------------------------
    def matrix_solve_action(self):
        self.txt_matrix_output.delete("1.0", tk.END)
        self.txt_matrix_output.insert(tk.END, "Setup contextual layout: Solving systems structured as Ax = B\n\n")
        A = self.pop_matrix_dialog("Input Coefficient Matrix A")
        if A is None: return
        B = self.pop_matrix_dialog("Input Constant Array Column Vector B")
        if B is None: return
        try:
            if B.ndim == 1:
                B = B.reshape(-1, 1)
            elif B.shape[0] == 1 and B.shape[1] > 1:
                B = B.T
                
            sol = np.linalg.solve(A, B)
            self.txt_matrix_output.insert(tk.END, f"Evaluated Vector Identity Solution X:\n\n{self.format_matrix_string(sol)}")
        except Exception as e:
            self.txt_matrix_output.insert(tk.END, f"System setup mismatch: {e}")

    def matrix_transpose_action(self):
        A = self.pop_matrix_dialog("Input Matrix")
        if A is None: return
        self.txt_matrix_output.delete("1.0", tk.END)
        result = A.T
        self.txt_matrix_output.insert(tk.END, f"Transposed Layout Axis Result Matrix:\n\n{self.format_matrix_string(result)}")


if __name__ == "__main__":
    app_window = tk.Tk()
    software_engine = NumericalSoftwareApp(app_window)
    app_window.mainloop()