"""Interfaz gráfica del simulador de vibraciones mecánicas."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import numpy as np

from modelo import SistemaVibratorio
from solucionador import Solucionador


class VentanaPrincipal(tk.Tk):
    """Interfaz gráfica principal del simulador de vibraciones mecánicas."""

    # tipo de excitación: (etiqueta con unidad, amplitud por defecto, λ o L)
    AMPLITUDES = {
        "Fuerza armónica": ("Amplitud F0 (N):", "50.0", ""),
        "Desbalance rotatorio": ("Desbalance m0·e (kg·m):", "0.05", ""),
        "Movimiento de la base": ("Amplitud de la base Y (m):", "0.02", ""),
        "Carretera ondulada": ("Altura de la ondulación Y (m):", "0.02", "3.0"),
        "Reductor de velocidad": ("Altura del reductor H (m):", "0.08", "0.5"),
    }

    def __init__(self) -> None:
        """Crea la ventana y ejecuta la primera simulación."""
        super().__init__()
        self.title("Simulador de Vibraciones Mecánicas (1 y 2 GDL) - IMEC")
        ancho = min(1280, self.winfo_screenwidth() - 20)
        alto = min(780, self.winfo_screenheight() - 90)
        self.geometry(f"{ancho}x{alto}+0+0")
        self.minsize(min(1000, ancho), min(600, alto))

        # Curvas para comparar, separadas por pestaña
        self.curvas_guardadas: dict[int, list[dict]] = {0: [], 1: [], 2: []}
        self.ultima_curva: dict[int, dict] = {}
        self.etiquetas: dict[str, ttk.Label] = {}
        self._construir_menu()
        self._construir_layout()
        self.simular()

    def _construir_menu(self) -> None:
        """Construye el menú Archivo y Ayuda."""
        barra = tk.Menu(self)
        menu_archivo = tk.Menu(barra, tearoff=0)
        menu_archivo.add_command(label="Guardar resultados (CSV)", command=self.exportar_csv)
        menu_archivo.add_command(label="Guardar gráfica (PNG)", command=self.exportar_png)
        menu_archivo.add_separator()
        menu_archivo.add_command(label="Salir", command=self.destroy)
        barra.add_cascade(label="Archivo", menu=menu_archivo)

        menu_ayuda = tk.Menu(barra, tearoff=0)
        menu_ayuda.add_command(label="Instrucciones de uso", command=self._mostrar_instrucciones)
        menu_ayuda.add_command(label="Acerca de", command=self._mostrar_acerca_de)
        barra.add_cascade(label="Ayuda", menu=menu_ayuda)
        self.config(menu=barra)

    def _mostrar_instrucciones(self) -> None:
        """Muestra las instrucciones de uso."""
        msg = (
            "1. Seleccione la pestaña del módulo (Vibración Libre, Forzada o 2 GDL).\n"
            "2. Ajuste los parámetros físicos en el panel izquierdo (campos o deslizador).\n"
            "3. Marque 'Superponer con simulación anterior', cambie un parámetro y simule.\n"
            "4. Presione 'Simular' para actualizar, 'Limpiar' para borrar y restablecer los valores o "
            "'Exportar' para guardar los datos (CSV) y las gráficas (PNG)."
        )
        messagebox.showinfo("Instrucciones de uso", msg)

    def _mostrar_acerca_de(self) -> None:
        """Muestra la información de la aplicación."""
        msg = (
            "Simulador de Vibraciones Mecánicas con GUI\n"
            "Departamento de Ingeniería Mecánica - Universidad de Córdoba\n"
            "Programación para Ingenieros"
        )
        messagebox.showinfo("Acerca de", msg)

    def _construir_layout(self) -> None:
        """Construye el panel de parámetros y las gráficas."""
        panel_izq = ttk.Frame(self, padding=10, width=375)
        panel_izq.pack(side=tk.LEFT, fill=tk.Y)
        panel_izq.pack_propagate(False)

        panel_der = ttk.Frame(self, padding=10)
        panel_der.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        comunes = ttk.Frame(panel_izq)
        comunes.pack(side=tk.BOTTOM, fill=tk.X)
        self.notebook = ttk.Notebook(panel_izq)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self.simular())

        # --- Pestaña 1: Vibración Libre ---
        self.tab_libre = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_libre, text="1. Libre")
        self.vars_libre, self.entradas_libre = self._crear_campos(
            self.tab_libre,
            [
                ("m", "Masa m (kg):", "10.0"),
                ("k", "Rigidez k (N/m):", "4000.0"),
                ("c", "Amortiguamiento c (N·s/m):", "20.0"),
                ("zeta", "Razón ζ (-):", "0.05"),
                ("x0", "Desplazamiento inicial x0 (m):", "0.05"),
                ("v0", "Velocidad inicial v0 (m/s):", "0.0"),
                ("t_max", "Tiempo de simulación (s):", "5.0"),
            ],
        )
        self.modo_c_libre = self._crear_selector_amortiguamiento(
            self.tab_libre, self.entradas_libre
        )
        self.usar_rk4_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            self.tab_libre,
            text="Usar solucionador RK4 propio (vs solve_ivp)",
            variable=self.usar_rk4_var,
        ).pack(anchor=tk.W, pady=(4, 0))

        # --- Pestaña 2: Vibración Forzada ---
        self.tab_forzada = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_forzada, text="2. Forzada")
        ttk.Label(self.tab_forzada, text="Tipo de excitación:").pack(anchor=tk.W)
        self.tipo_exc_var = tk.StringVar(value="Fuerza armónica")
        combo_exc = ttk.Combobox(
            self.tab_forzada,
            textvariable=self.tipo_exc_var,
            values=list(self.AMPLITUDES),
            state="readonly",
        )
        combo_exc.pack(fill=tk.X, pady=2)
        combo_exc.bind("<<ComboboxSelected>>", lambda _e: self._cambiar_excitacion())
        self.vars_forzada, self.entradas_forzada = self._crear_campos(
            self.tab_forzada,
            [
                ("m", "Masa m (kg):", "10.0"),
                ("k", "Rigidez k (N/m):", "4000.0"),
                ("c", "Amortiguamiento c (N·s/m):", "25.0"),
                ("zeta", "Razón ζ (-):", "0.06"),
                ("x0", "Desplazamiento inicial x0 (m):", "0.0"),
                ("v0", "Velocidad inicial v0 (m/s):", "0.0"),
                ("w", "Frecuencia ω (rad/s):", "18.0"),
                ("amp", "Amplitud F0 (N):", "50.0"),
                ("V", "Velocidad del vehículo V (km/h):", "20.0"),
                ("L", "Longitud λ o L (m):", "3.0"),
                ("t_max", "Tiempo de simulación (s):", "8.0"),
            ],
        )
        self.modo_c_forzada = self._crear_selector_amortiguamiento(
            self.tab_forzada, self.entradas_forzada
        )
        self._cambiar_excitacion()

        # --- Pestaña 3: 2 GDL ---
        self.tab_2gdl = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(self.tab_2gdl, text="3. 2 GDL")
        self.vars_2gdl, _ = self._crear_campos(
            self.tab_2gdl,
            [
                ("m1", "Masa rueda m1 (kg):", "45.0"),
                ("m2", "Masa carrocería m2 (kg):", "350.0"),
                ("k1", "Rigidez llanta k1 (N/m):", "180000.0"),
                ("k2", "Rigidez suspensión k2 (N/m):", "22000.0"),
                ("c1", "Amort. llanta c1 (N·s/m):", "100.0"),
                ("c2", "Amort. suspensión c2 (N·s/m):", "1800.0"),
                ("x1_0", "x1(0) rueda (m):", "0.0"),
                ("x2_0", "x2(0) carrocería (m):", "0.02"),
                ("v1_0", "v1(0) rueda (m/s):", "0.0"),
                ("v2_0", "v2(0) carrocería (m/s):", "0.0"),
                ("t_max", "Tiempo de simulación (s):", "3.0"),
            ],
        )
        ttk.Label(self.tab_2gdl, text="Excitar modo propio:").pack(anchor=tk.W, pady=(4, 0))
        self.modo_var = tk.StringVar(value="Condiciones directas")
        for texto, valor in [
            ("Condiciones directas", "Condiciones directas"),
            ("Modo 1 (en fase)", "Modo 1"),
            ("Modo 2 (contrafase)", "Modo 2"),
        ]:
            ttk.Radiobutton(
                self.tab_2gdl, text=texto, variable=self.modo_var, value=valor
            ).pack(anchor=tk.W)

        # Controles comunes
        self.escala_c_var = tk.DoubleVar(value=1.0)
        self.lbl_escala = ttk.Label(
            comunes, text="Factor multiplicador de amortiguamiento: 1.00"
        )
        self.lbl_escala.pack(anchor=tk.W, pady=(4, 0))
        ttk.Scale(
            comunes,
            from_=0.0,
            to=3.0,
            variable=self.escala_c_var,
            orient=tk.HORIZONTAL,
            command=lambda valor: self.lbl_escala.config(
                text=f"Factor multiplicador de amortiguamiento: {float(valor):.2f}"
            ),
        ).pack(fill=tk.X)

        self.superponer_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            comunes,
            text="Superponer con simulación anterior",
            variable=self.superponer_var,
        ).pack(anchor=tk.W, pady=2)

        frame_btn = ttk.Frame(comunes)
        frame_btn.pack(fill=tk.X, pady=2)
        ttk.Button(frame_btn, text="Simular", command=self.simular).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=2
        )
        ttk.Button(frame_btn, text="Limpiar", command=self.limpiar).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=2
        )
        ttk.Button(frame_btn, text="Exportar", command=self.exportar).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=2
        )

        self.lbl_resumen = ttk.Label(
            comunes, text="", justify=tk.LEFT, wraplength=350, font=("Consolas", 9)
        )
        self.lbl_resumen.pack(fill=tk.X, pady=(4, 0))

        self.fig, self.axes = plt.subplots(2, 2, figsize=(8.5, 6.2), dpi=100)
        self.fig.tight_layout(pad=2.5)
        self.canvas = FigureCanvasTkAgg(self.fig, master=panel_der)
        # La barra se ubica primero para que nunca quede cortada
        toolbar = NavigationToolbar2Tk(self.canvas, panel_der, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.ultimo_csv_data: dict[str, np.ndarray] = {}

        # Valores con los que abre la aplicación, usados por 'Limpiar'
        variables = [
            *self.vars_libre.values(),
            *self.vars_forzada.values(),
            *self.vars_2gdl.values(),
            self.modo_c_libre,
            self.modo_c_forzada,
            self.usar_rk4_var,
            self.tipo_exc_var,
            self.modo_var,
            self.escala_c_var,
            self.superponer_var,
        ]
        self.valores_iniciales = [(v, v.get()) for v in variables]

    def _crear_selector_amortiguamiento(
        self, parent: ttk.Frame, entradas: dict[str, ttk.Entry]
    ) -> tk.StringVar:
        """Botones de opción para definir el amortiguamiento con c o con ζ."""
        var = tk.StringVar(value="c")

        def actualizar() -> None:
            entradas["c"].config(state="normal" if var.get() == "c" else "disabled")
            entradas["zeta"].config(state="normal" if var.get() == "zeta" else "disabled")

        fila = ttk.Frame(parent)
        fila.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(fila, text="Definir con:").pack(side=tk.LEFT)
        for texto, valor in [("c", "c"), ("ζ", "zeta")]:
            ttk.Radiobutton(
                fila, text=texto, variable=var, value=valor, command=actualizar
            ).pack(side=tk.LEFT, padx=6)
        actualizar()
        return var

    def _cambiar_excitacion(self) -> None:
        """Ajusta unidad, valor por defecto y campos activos según la excitación."""
        tipo = self.tipo_exc_var.get()
        etiqueta, defecto, longitud = self.AMPLITUDES[tipo]
        self.etiquetas["amp"].config(text=etiqueta)
        self.vars_forzada["amp"].set(defecto)
        if longitud:
            self.vars_forzada["L"].set(longitud)
        carretera = tipo in ("Carretera ondulada", "Reductor de velocidad")
        self.entradas_forzada["w"].config(state="disabled" if carretera else "normal")
        for clave in ("V", "L"):
            self.entradas_forzada[clave].config(state="normal" if carretera else "disabled")

    def _crear_campos(
        self, parent: ttk.Frame, campos: list[tuple[str, str, str]]
    ) -> tuple[dict[str, tk.StringVar], dict[str, ttk.Entry]]:
        """Crea filas etiqueta-campo y retorna sus variables y cajas de texto."""
        variables: dict[str, tk.StringVar] = {}
        entradas: dict[str, ttk.Entry] = {}
        for clave, etiqueta, defecto in campos:
            fila = ttk.Frame(parent)
            fila.pack(fill=tk.X, pady=1)
            rotulo = ttk.Label(fila, text=etiqueta, width=32, anchor=tk.W)
            rotulo.pack(side=tk.LEFT)
            self.etiquetas[clave] = rotulo
            var = tk.StringVar(value=defecto)
            entrada = ttk.Entry(fila, textvariable=var, width=10)
            entrada.pack(side=tk.RIGHT)
            variables[clave] = var
            entradas[clave] = entrada
        return variables, entradas

    @staticmethod
    def _leer_floats(vars_dict: dict[str, tk.StringVar]) -> dict[str, float]:
        """Convierte los campos de texto a números."""
        valores: dict[str, float] = {}
        for k, var in vars_dict.items():
            try:
                val = float(var.get().strip().replace(",", "."))
            except ValueError as exc:
                raise ValueError(f"El campo '{k}' debe ser un número válido.") from exc
            if not np.isfinite(val):
                raise ValueError(f"El campo '{k}' debe ser finito.")
            valores[k] = val
        return valores

    def limpiar(self) -> None:
        """Borra gráficas y resultados y restablece los valores iniciales."""
        for variable, valor in self.valores_iniciales:
            variable.set(valor)
        self._cambiar_excitacion()
        for entradas in (self.entradas_libre, self.entradas_forzada):
            entradas["c"].config(state="normal")
            entradas["zeta"].config(state="disabled")
        self.lbl_escala.config(text="Factor multiplicador de amortiguamiento: 1.00")

        for curvas in self.curvas_guardadas.values():
            curvas.clear()
        self.ultima_curva.clear()
        self.ultimo_csv_data = {}
        self._preparar_ejes()
        self.canvas.draw()
        self.lbl_resumen.config(text="Campos restablecidos. Presione 'Simular'.")

    def simular(self) -> None:
        """Ejecuta la simulación según la pestaña activa."""
        try:
            pestana = self.notebook.index(self.notebook.select())
            escala = float(self.escala_c_var.get())

            if pestana == 0:
                self._simular_libre(escala)
            elif pestana == 1:
                self._simular_forzada(escala)
            else:
                self._simular_2gdl(escala)
        except ValueError as err:
            messagebox.showerror("Error de entrada", str(err))

    def _comparar(
        self, pestana: int, t: np.ndarray, x: np.ndarray, etiqueta: str
    ) -> list[dict]:
        """Retorna hasta tres curvas anteriores de la pestaña para superponer."""
        actual = {"t": t, "x": x, "label": etiqueta}
        historial = self.curvas_guardadas[pestana]

        def igual(a: dict, b: dict) -> bool:
            return np.array_equal(a["t"], b["t"]) and np.array_equal(a["x"], b["x"])

        anterior = self.ultima_curva.get(pestana)
        if not self.superponer_var.get():
            historial.clear()
        elif anterior and not any(igual(anterior, p) for p in historial):
            historial.append(anterior)
        self.ultima_curva[pestana] = actual
        return [p for p in historial if not igual(p, actual)][-3:]

    @staticmethod
    def _numero_puntos(t_max: float, omega_max: float) -> int:
        """Puntos de tiempo suficientes para la oscilación más rápida."""
        if t_max > 120:
            raise ValueError("El tiempo de simulación no puede superar 120 s.")
        return int(min(20000, max(800, t_max * omega_max / (2 * np.pi) * 30)))

    def _leer_sistema(
        self, variables: dict[str, tk.StringVar], modo: str, escala_c: float
    ) -> tuple[dict[str, float], SistemaVibratorio]:
        """Lee los campos activos y construye el sistema de 1 GDL."""
        omitir = "zeta" if modo == "c" else "c"
        d = self._leer_floats({n: v for n, v in variables.items() if n != omitir})
        if d["m"] <= 0 or d["k"] <= 0:
            raise ValueError("La masa 'm' y la rigidez 'k' deben ser mayores que cero.")
        if d[modo] < 0:
            raise ValueError("El amortiguamiento no puede ser negativo.")
        c = d["c"] if modo == "c" else d["zeta"] * 2.0 * np.sqrt(d["k"] * d["m"])
        return d, SistemaVibratorio(m=d["m"], k=d["k"], c=float(c) * escala_c)

    def _preparar_ejes(self) -> None:
        """Limpia los cuatro ejes y activa la cuadrícula."""
        for ax in self.axes.flat:
            ax.clear()
            ax.grid(True, linestyle="--", alpha=0.4)

    def _simular_libre(self, escala_c: float) -> None:
        """Simula y grafica la vibración libre."""
        d, sis = self._leer_sistema(self.vars_libre, self.modo_c_libre.get(), escala_c)
        if d["t_max"] <= 0:
            raise ValueError("El tiempo de simulación debe ser mayor que cero.")

        sol = Solucionador(sis)
        puntos = self._numero_puntos(
            d["t_max"], sis.omega_n * max(1.0, 2.0 * sis.zeta)
        )
        t = np.linspace(0.0, d["t_max"], puntos)

        x_ana, _ = sol.vibracion_libre_analitica(t, d["x0"], d["v0"])
        usar_rk4 = bool(self.usar_rk4_var.get())
        x_num, v_num, energia = sol.vibracion_libre_numerica(t, d["x0"], d["v0"], usar_rk4=usar_rk4)
        x_ivp, _, _ = sol.vibracion_libre_numerica(t, d["x0"], d["v0"], usar_rk4=False)
        rmse = sol.calcular_rmse(x_num, x_ana)
        rmse_metodos = sol.calcular_rmse(x_num, x_ivp)

        metodo_tag = "RK4" if usar_rk4 else "ivp"
        previas = self._comparar(
            0, t, x_num, f"{metodo_tag} m={sis.m:g} k={sis.k:g} c={sis.c:g}"
        )

        self._preparar_ejes()
        ax00, ax01, ax10, ax11 = self.axes.flat

        nombre_num = "RK4 propio" if usar_rk4 else "Numérica solve_ivp"
        ax00.plot(t, x_ana, label="Analítica x(t)", linewidth=1.8)
        ax00.plot(t, x_num, "--", label=nombre_num, linewidth=1.3)
        for prev in previas:
            ax00.plot(prev["t"], prev["x"], ":", label=prev["label"])
        ax00.set_title("Desplazamiento x(t)")
        ax00.set_xlabel("Tiempo (s)")
        ax00.set_ylabel("x (m)")
        ax00.legend(fontsize=8)

        ax01.plot(x_num, v_num)
        ax01.set_title("Diagrama de fase (x vs dx/dt)")
        ax01.set_xlabel("x (m)")
        ax01.set_ylabel("v (m/s)")

        ax10.plot(t, energia)
        ax10.set_title("Energía mecánica total E(t)")
        ax10.set_xlabel("Tiempo (s)")
        ax10.set_ylabel("E (J)")

        ax11.plot(t, np.abs(x_num - x_ana))
        ax11.set_title("Error absoluto |x_num - x_ana|")
        ax11.set_xlabel("Tiempo (s)")
        ax11.set_ylabel("|Error| (m)")

        self.fig.tight_layout(pad=2.2)
        self.canvas.draw()

        texto_wd = (
            f"wd = {sis.omega_d:.2f} rad/s" if sis.omega_d > 0 else "wd: no oscila"
        )
        self.lbl_resumen.config(
            text=(
                f"Tipo: {sis.tipo_amortiguamiento()}\n"
                f"wn = {sis.omega_n:.2f} rad/s | fn = {sis.fn:.2f} Hz\n"
                f"Tn = {sis.tn:.3f} s | ζ = {sis.zeta:.4f}\n"
                f"{texto_wd}\n"
                f"RMSE(num-ana) = {rmse:.2e} m"
                + (f"\nRMSE(RK4-ivp) = {rmse_metodos:.2e} m" if usar_rk4 else "")
            )
        )
        self.ultimo_csv_data = {
            "tiempo_s": t,
            "desplazamiento_m": x_num,
            "velocidad_ms": v_num,
            "energia_J": energia,
        }

    def _simular_forzada(self, escala_c: float) -> None:
        """Simula y grafica el módulo de vibración forzada."""
        tipo = self.tipo_exc_var.get()
        reductor = tipo == "Reductor de velocidad"
        carretera = reductor or tipo == "Carretera ondulada"
        ocultos = {"w"} if carretera else {"V", "L"}
        d, sis = self._leer_sistema(
            {n: v for n, v in self.vars_forzada.items() if n not in ocultos},
            self.modo_c_forzada.get(),
            escala_c,
        )
        if d["t_max"] <= 0:
            raise ValueError("El tiempo de simulación debe ser mayor que cero.")
        if d["amp"] < 0:
            raise ValueError("La amplitud no puede ser negativa.")
        if carretera:
            if d["V"] <= 0 or d["L"] <= 0:
                raise ValueError("La velocidad V y la longitud deben ser mayores que cero.")
            velocidad = d["V"] / 3.6
            longitud = d["L"]
            # Ondulada: w = 2πV/λ. Reductor (media onda): w = πV/L
            omega = (1.0 if reductor else 2.0) * np.pi * velocidad / longitud
        else:
            if d["w"] < 0:
                raise ValueError("La frecuencia ω no puede ser negativa.")
            velocidad, longitud, omega = 5.0, 0.5, d["w"]

        sol = Solucionador(sis)
        puntos = self._numero_puntos(
            d["t_max"], max(omega, sis.omega_n * max(1.0, 2.0 * sis.zeta))
        )
        t = np.linspace(0.0, d["t_max"], puntos)
        if reductor:
            # Puntos adicionales para dibujar bien el paso por el reductor
            paso = min(longitud / velocidad, d["t_max"])
            t = np.unique(np.concatenate([t, np.linspace(0.0, paso, 200)]))

        x_num, v_num, energia = sol.vibracion_forzada_numerica(
            t, d["x0"], d["v0"], tipo, omega, d["amp"], longitud, velocidad
        )
        etiqueta = (f"V={d['V']:g} km/h" if carretera else f"ω={omega:g}")
        previas = self._comparar(
            1, t, x_num, f"{etiqueta} k={sis.k:g} c={sis.c:g}"
        )

        self._preparar_ejes()
        ax00, ax01, ax10, ax11 = self.axes.flat

        ax00.plot(t, x_num, label="Numérica")
        rmse = None
        if not reductor:
            x_ana, _ = sol.vibracion_forzada_analitica(
                t, d["x0"], d["v0"], tipo, omega, d["amp"]
            )
            rmse = sol.calcular_rmse(x_num, x_ana)
            ax00.plot(t, x_ana, "--", linewidth=1.0, label="Analítica")
        for prev in previas:
            ax00.plot(prev["t"], prev["x"], ":", label=prev["label"])
        ax00.set_title("Respuesta temporal x(t)")
        ax00.set_xlabel("Tiempo (s)")
        ax00.set_ylabel("x(t) (m)")
        ax00.legend(fontsize=7)

        if reductor:
            y, _ = sol.perfil_reductor(t, d["amp"], longitud, velocidad)
            ac = (
                sis.c * (sol.perfil_reductor(t, d["amp"], longitud, velocidad)[1] - v_num)
                + sis.k * (y - x_num)
            ) / sis.m
            ax01.plot(t, y, label="Base y(t)")
            ax01.plot(t, x_num, label="Masa x(t)")
            ax01.set_title("Paso por el reductor")
            ax01.set_xlabel("Tiempo (s)")
            ax01.set_ylabel("Desplazamiento (m)")
            ax01.legend(fontsize=7)
            ax10.plot(t, ac)
            ax10.set_title("Aceleración de la masa (confort)")
            ax10.set_xlabel("Tiempo (s)")
            ax10.set_ylabel("a (m/s²)")
            resumen = (
                f"x máx = {np.max(np.abs(x_num)):.4f} m\n"
                f"a máx = {np.max(np.abs(ac)):.2f} m/s²\n"
                f"fn = {sis.fn:.2f} Hz | ζ = {sis.zeta:.3f}"
            )
        else:
            params = sol.parametros_forzada(tipo, omega, d["amp"])
            r = params["r"]
            r_vec = np.linspace(0.01, max(2.5, 1.2 * r), 600)
            es_base = carretera or tipo == "Movimiento de la base"
            for z in sorted({0.1, 0.25, 0.5, round(sis.zeta, 6)}):
                magnitud, _ = sol.amplificacion(tipo, r_vec, z)
                ax01.plot(r_vec, magnitud, label=f"ζ={z:.3g}")
                _, tr = sol.amplificacion(tipo, r_vec, z)
                ax10.plot(r_vec, tr, label=f"ζ={z:.3g}")
            if np.isfinite(params["M"]):
                ax01.plot(r, params["M"], "ko", label="Punto actual")
                ax10.plot(r, params["TR"], "ko", label="Operación")
            nombre = {"Fuerza armónica": "M", "Desbalance rotatorio": "mX/(m0·e)"}.get(tipo, "X/Y")
            ax01.set_title(f"Curva de amplificación {nombre} vs r")
            ax01.set_xlabel("r = ω / ωn")
            ax01.set_ylabel(nombre)
            if sis.zeta < 0.02:
                ax01.set_ylim(0, 15)
                ax10.set_ylim(0, 15)
            ax01.legend(fontsize=7)
            ax10.axhline(1.0, color="gray", linestyle=":", label="TR = 1")
            ax10.axvline(np.sqrt(2.0), color="gray", linestyle="--", label="r = √2")
            ax10.set_title("Transmisibilidad TR vs r")
            ax10.set_xlabel("r = ω / ωn")
            ax10.set_ylabel("TR")
            ax10.legend(fontsize=7)
            if np.isfinite(params["X"]):
                amplitud = f"X estacionaria = {params['X']:.4f} m"
            else:
                amplitud = "Resonancia sin amortiguamiento: X crece sin límite"
            resumen = (
                f"r = {r:.3f} | ω = {omega:.2f} rad/s\n{amplitud}\n"
                f"ϕ = {np.degrees(params['phi']):.1f}° | TR = {params['TR']:.3f}\n"
                f"fn = {sis.fn:.2f} Hz | ζ = {sis.zeta:.3f}\nRMSE = {rmse:.2e} m"
            )
            if es_base and carretera:
                v_crit = sis.omega_n * longitud / (2.0 * np.pi) * 3.6
                resumen += f"\nVelocidad crítica (r=1) = {v_crit:.1f} km/h"
            if 0.8 < r < 1.2:
                resumen += "\n¡ADVERTENCIA: cerca de resonancia!"

        ax11.plot(t, energia)
        ax11.set_title("Energía del sistema E(t)")
        ax11.set_xlabel("Tiempo (s)")
        ax11.set_ylabel("E (J)")

        self.fig.tight_layout(pad=2.2)
        self.canvas.draw()

        self.lbl_resumen.config(text=resumen)
        self.ultimo_csv_data = {
            "tiempo_s": t,
            "desplazamiento_m": x_num,
            "velocidad_ms": v_num,
            "energia_J": energia,
        }

    def _simular_2gdl(self, escala_c: float) -> None:
        """Simula y grafica el sistema de 2 GDL."""
        d = self._leer_floats(self.vars_2gdl)
        if d["t_max"] <= 0:
            raise ValueError("El tiempo de simulación debe ser mayor que cero.")

        sis = SistemaVibratorio(
            m1=d["m1"],
            m2=d["m2"],
            k1=d["k1"],
            k2=d["k2"],
            c1=d["c1"] * escala_c,
            c2=d["c2"] * escala_c,
        )
        sol = Solucionador(sis)
        freqs, modos = sis.modos_2gdl()

        modo_sel = self.modo_var.get()
        if modo_sel == "Modo 1":
            y0 = np.array([0.05 * modos[0, 0], 0.05 * modos[1, 0], 0.0, 0.0])
        elif modo_sel == "Modo 2":
            y0 = np.array([0.05 * modos[0, 1], 0.05 * modos[1, 1], 0.0, 0.0])
        else:
            y0 = np.array([d["x1_0"], d["x2_0"], d["v1_0"], d["v2_0"]])

        t = np.linspace(0.0, d["t_max"], self._numero_puntos(d["t_max"], freqs[1]))
        x1, v1, x2, v2 = sol.simular_2gdl(t, y0)
        e_tot = sis.energia_2gdl(x1, v1, x2, v2)
        previas = self._comparar(
            2, t, x2, f"x2 anterior k2={sis.k2:g} c2={sis.c2:g}"
        )

        self._preparar_ejes()
        ax00, ax01, ax10, ax11 = self.axes.flat

        ax00.plot(t, x1, label="Rueda x1(t)")
        ax00.plot(t, x2, label="Carrocería x2(t)")
        for prev in previas:
            ax00.plot(prev["t"], prev["x"], ":", label=prev["label"])
        ax00.set_title("Respuesta temporal (2 GDL)")
        ax00.set_xlabel("Tiempo (s)")
        ax00.set_ylabel("Desplazamiento (m)")
        ax00.legend(fontsize=8)

        nodos = [1, 2]
        ax01.plot(nodos, modos[:, 0], "o-", label=f"Modo 1 (w1={freqs[0]:.2f} rad/s)")
        ax01.plot(nodos, modos[:, 1], "s--", label=f"Modo 2 (w2={freqs[1]:.2f} rad/s)")
        ax01.set_xticks([1, 2])
        ax01.set_xticklabels(["m1 (rueda)", "m2 (carrocería)"])
        ax01.set_title("Modos de vibración")
        ax01.set_ylabel("Amplitud normalizada")
        ax01.legend(fontsize=8)

        ax10.plot(x1, x2)
        ax10.set_title("Acoplamiento x1 vs x2")
        ax10.set_xlabel("x1 (m)")
        ax10.set_ylabel("x2 (m)")

        ax11.plot(t, e_tot)
        ax11.set_title("Energía mecánica total (2 GDL)")
        ax11.set_xlabel("Tiempo (s)")
        ax11.set_ylabel("E (J)")

        self.fig.tight_layout(pad=2.2)
        self.canvas.draw()

        f1_hz = freqs[0] / (2.0 * np.pi)
        f2_hz = freqs[1] / (2.0 * np.pi)
        self.lbl_resumen.config(
            text=(
                f"f1 = {f1_hz:.2f} Hz ({freqs[0]:.2f} rad/s)\n"
                f"f2 = {f2_hz:.2f} Hz ({freqs[1]:.2f} rad/s)\n"
                f"Modo 1: [{modos[0,0]:.2f}, {modos[1,0]:.2f}]\n"
                f"Modo 2: [{modos[0,1]:.2f}, {modos[1,1]:.2f}]"
            )
        )
        self.ultimo_csv_data = {
            "tiempo_s": t,
            "x1_m": x1,
            "v1_ms": v1,
            "x2_m": x2,
            "v2_ms": v2,
            "energia_J": e_tot,
        }

    def exportar(self) -> None:
        """Exporta los datos a CSV y las gráficas a un PNG con el mismo nombre."""
        ruta = self.exportar_csv()
        if ruta:
            self._guardar_png(ruta.with_suffix(".png"))

    def exportar_csv(self) -> Path | None:
        """Exporta los resultados numéricos actuales a un archivo CSV."""
        if not self.ultimo_csv_data:
            messagebox.showwarning("Sin datos", "Primero ejecute una simulación.")
            return None
        ruta = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("Archivos CSV", "*.csv")],
            title="Guardar resultados en CSV",
        )
        if not ruta:
            return None
        encabezados = list(self.ultimo_csv_data.keys())
        matriz = np.column_stack([self.ultimo_csv_data[k] for k in encabezados])
        try:
            np.savetxt(
                Path(ruta),
                matriz,
                delimiter=",",
                header=",".join(encabezados),
                comments="",
            )
        except OSError as err:
            messagebox.showerror("Error al guardar", f"Cierre el archivo si está abierto.\n{err}")
            return None
        messagebox.showinfo("Exportado", f"Datos guardados en:\n{ruta}")
        return Path(ruta)

    def exportar_png(self) -> None:
        """Pide un nombre y exporta la figura actual a PNG."""
        ruta = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("Imagen PNG", "*.png")],
            title="Guardar gráfica en PNG",
        )
        if ruta:
            self._guardar_png(Path(ruta))

    def _guardar_png(self, ruta: Path) -> None:
        """Guarda la figura en la ruta indicada."""
        try:
            self.fig.savefig(ruta, dpi=300)
        except OSError as err:
            messagebox.showerror("Error al guardar", str(err))
            return
        messagebox.showinfo("Exportado", f"Gráfica guardada en:\n{ruta}")
