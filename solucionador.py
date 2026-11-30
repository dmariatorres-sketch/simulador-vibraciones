"""Soluciones analíticas y numéricas de las ecuaciones de movimiento."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from modelo import SistemaVibratorio


class Solucionador:
    """Solucionador analítico y numérico (solve_ivp y RK4) para vibraciones."""

    def __init__(self, sistema: SistemaVibratorio) -> None:
        """Recibe el sistema físico que se va a resolver."""
        self.sistema = sistema

    @staticmethod
    def rk4(
        fun: Callable[[float, np.ndarray], np.ndarray],
        t_eval: np.ndarray,
        y0: np.ndarray,
    ) -> np.ndarray:
        """Implementación explícita de Runge-Kutta de 4.º orden."""
        y_sol = np.zeros((len(y0), len(t_eval)), dtype=float)
        y_sol[:, 0] = y0
        for i in range(len(t_eval) - 1):
            t_i = float(t_eval[i])
            h = float(t_eval[i + 1] - t_eval[i])
            y_i = y_sol[:, i]
            k1 = fun(t_i, y_i)
            k2 = fun(t_i + 0.5 * h, y_i + 0.5 * h * k1)
            k3 = fun(t_i + 0.5 * h, y_i + 0.5 * h * k2)
            k4 = fun(t_i + h, y_i + h * k3)
            y_sol[:, i + 1] = y_i + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y_sol

    def vibracion_libre_analitica(
        self, t: np.ndarray, x0: float, v0: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solución analítica x(t) y velocidad v(t) en vibración libre."""
        s = self.sistema
        wn = s.omega_n
        z = s.zeta

        if np.isclose(z, 0.0, atol=1e-9):
            x = x0 * np.cos(wn * t) + (v0 / wn) * np.sin(wn * t)
            v = -x0 * wn * np.sin(wn * t) + v0 * np.cos(wn * t)
        elif z < 1.0 and not np.isclose(z, 1.0, atol=1e-7):
            wd = s.omega_d
            exp_term = np.exp(-z * wn * t)
            c_cos = x0
            c_sin = (v0 + z * wn * x0) / wd
            x = exp_term * (c_cos * np.cos(wd * t) + c_sin * np.sin(wd * t))
            dx_cos_sin = -c_cos * wd * np.sin(wd * t) + c_sin * wd * np.cos(wd * t)
            v = -z * wn * x + exp_term * dx_cos_sin
        elif np.isclose(z, 1.0, atol=1e-7):
            c2 = v0 + wn * x0
            x = (x0 + c2 * t) * np.exp(-wn * t)
            v = (c2 - wn * (x0 + c2 * t)) * np.exp(-wn * t)
        else:
            rad = np.sqrt(z**2 - 1.0)
            r1 = -wn * (z - rad)
            r2 = -wn * (z + rad)
            c1 = (v0 - r2 * x0) / (r1 - r2)
            c2 = (r1 * x0 - v0) / (r1 - r2)
            x = c1 * np.exp(r1 * t) + c2 * np.exp(r2 * t)
            v = c1 * r1 * np.exp(r1 * t) + c2 * r2 * np.exp(r2 * t)

        return x, v

    def vibracion_libre_numerica(
        self, t_eval: np.ndarray, x0: float, v0: float, usar_rk4: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resuelve vibración libre con solve_ivp o RK4 propio y calcula energía."""
        s = self.sistema
        m, c, k = s.m, s.c, s.k

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], (-c * y[1] - k * y[0]) / m], dtype=float)

        y0_vec = np.array([x0, v0], dtype=float)
        if usar_rk4:
            y_arr = self.rk4(rhs, t_eval, y0_vec)
        else:
            sol = solve_ivp(
                rhs,
                (float(t_eval[0]), float(t_eval[-1])),
                y0_vec,
                t_eval=t_eval,
                method="RK45",
                rtol=1e-8,
                atol=1e-10,
            )
            y_arr = sol.y

        x_num = y_arr[0]
        v_num = y_arr[1]
        energia = 0.5 * m * v_num**2 + 0.5 * k * x_num**2
        return x_num, v_num, energia

    @staticmethod
    def amplificacion(
        tipo_excitacion: str, r: np.ndarray, zeta: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retorna la magnitud adimensional y la transmisibilidad TR para r y ζ."""
        r = np.asarray(r, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.sqrt((1.0 - r**2) ** 2 + (2.0 * zeta * r) ** 2)
            tr = np.sqrt(1.0 + (2.0 * zeta * r) ** 2) / denom
            if tipo_excitacion == "Fuerza armónica":
                magnitud = 1.0 / denom
            elif tipo_excitacion == "Desbalance rotatorio":
                magnitud = r**2 / denom
            else:
                magnitud = tr
        return magnitud, tr

    def parametros_forzada(
        self, tipo_excitacion: str, omega: float, amp_param: float
    ) -> dict[str, float]:
        """Calcula razón de frecuencias r, amplitud estacionaria X y fase phi."""
        s = self.sistema
        r = omega / s.omega_n
        z = s.zeta
        magnitud, tr = self.amplificacion(tipo_excitacion, r, z)
        if tipo_excitacion == "Fuerza armónica":
            x_est = amp_param / s.k
        elif tipo_excitacion == "Desbalance rotatorio":
            x_est = amp_param / s.m
        else:
            x_est = amp_param
        x_amp = 0.0 if amp_param == 0 else x_est * float(magnitud)
        return {
            "r": float(r),
            "X": float(x_amp),
            "X_est": float(x_est),
            "M": float(magnitud),
            "TR": float(tr),
            "phi": float(np.arctan2(2.0 * z * r, 1.0 - r**2)),
        }

    def _coeficientes_fuerza(
        self, tipo_excitacion: str, omega: float, amp: float
    ) -> tuple[float, float]:
        """Coeficientes A y B de la fuerza F(t) = A cos(wt) + B sin(wt)."""
        if tipo_excitacion == "Fuerza armónica":
            return amp, 0.0
        if tipo_excitacion == "Desbalance rotatorio":
            return 0.0, amp * omega**2
        # Base senoidal (incluye carretera ondulada): F = c*dy/dt + k*y
        return self.sistema.c * amp * omega, self.sistema.k * amp

    def vibracion_forzada_analitica(
        self,
        t: np.ndarray,
        x0: float,
        v0: float,
        tipo_excitacion: str,
        omega: float,
        amp: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Solución completa (transitoria + particular) para excitación senoidal."""
        s = self.sistema
        a, b = self._coeficientes_fuerza(tipo_excitacion, omega, amp)
        cos_t, sin_t = np.cos(omega * t), np.sin(omega * t)

        if s.c == 0 and np.isclose(omega, s.omega_n, rtol=1e-9, atol=0.0):
            # Resonancia sin amortiguamiento: la amplitud crece con el tiempo
            factor = 1.0 / (2.0 * s.m * omega)
            xp = factor * t * (a * sin_t - b * cos_t)
            vp = factor * (
                a * sin_t - b * cos_t + omega * t * (a * cos_t + b * sin_t)
            )
            xp0, vp0 = 0.0, -factor * b
        else:
            d = s.k - s.m * omega**2
            e = s.c * omega
            p = (a * d - b * e) / (d**2 + e**2)
            q = (a * e + b * d) / (d**2 + e**2)
            xp = p * cos_t + q * sin_t
            vp = omega * (-p * sin_t + q * cos_t)
            xp0, vp0 = p, q * omega

        xh, vh = self.vibracion_libre_analitica(t, x0 - xp0, v0 - vp0)
        return xh + xp, vh + vp

    @staticmethod
    def perfil_reductor(
        t: np.ndarray, altura: float, longitud: float, velocidad: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Perfil y(t) y dy/dt de un reductor de velocidad con forma de media onda."""
        t = np.asarray(t, dtype=float)
        w = np.pi * velocidad / longitud
        sobre = (t >= 0.0) & (t <= longitud / velocidad)
        y = np.where(sobre, altura * np.sin(w * t), 0.0)
        vy = np.where(sobre, altura * w * np.cos(w * t), 0.0)
        return y, vy

    def vibracion_forzada_numerica(
        self,
        t_eval: np.ndarray,
        x0: float,
        v0: float,
        tipo_excitacion: str,
        omega: float,
        amp_param: float,
        longitud: float = 0.5,
        velocidad: float = 5.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Resuelve vibración forzada en el tiempo usando solve_ivp.

        longitud (m) y velocidad (m/s) solo se usan con el reductor de velocidad.
        """
        s = self.sistema
        m, c, k = s.m, s.c, s.k
        reductor = tipo_excitacion == "Reductor de velocidad"
        if not reductor:
            a, b = self._coeficientes_fuerza(tipo_excitacion, omega, amp_param)

        def fuerza_ext(t: float) -> float:
            if reductor:
                y, vy = self.perfil_reductor(t, amp_param, longitud, velocidad)
                return float(c * vy + k * y)
            return a * np.cos(omega * t) + b * np.sin(omega * t)

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], (fuerza_ext(t) - c * y[1] - k * y[0]) / m], dtype=float)

        estado = np.array([x0, v0], dtype=float)
        inicio, fin = float(t_eval[0]), float(t_eval[-1])
        # En el reductor se integra por tramos para no saltarse el pulso
        cortes = [inicio, fin]
        if reductor and inicio < longitud / velocidad < fin:
            cortes = [inicio, longitud / velocidad, fin]

        resultado = np.zeros((2, len(t_eval)))
        for a_t, b_t in zip(cortes[:-1], cortes[1:]):
            dentro = (t_eval >= a_t) & (t_eval <= b_t)
            puntos = np.unique(np.concatenate([t_eval[dentro], [b_t]]))
            opciones = {}
            if reductor and b_t <= longitud / velocidad:
                opciones["max_step"] = (b_t - a_t) / 50.0
            sol = solve_ivp(
                rhs, (a_t, b_t), estado, t_eval=puntos,
                method="RK45", rtol=1e-8, atol=1e-10, **opciones,
            )
            resultado[:, dentro] = sol.y[:, np.isin(puntos, t_eval[dentro])]
            estado = sol.y[:, -1]

        x_num, v_num = resultado
        energia = 0.5 * m * v_num**2 + 0.5 * k * x_num**2
        return x_num, v_num, energia

    def simular_2gdl(
        self, t_eval: np.ndarray, y0: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Simula sistema de 2 GDL con solve_ivp. Retorna x1, v1, x2, v2."""
        s = self.sistema
        M, C, K = s.matrices_2gdl()
        M_inv = np.linalg.inv(M)

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            x = y[:2]
            v = y[2:]
            a = -M_inv @ (C @ v + K @ x)
            return np.concatenate([v, a])

        sol = solve_ivp(
            rhs,
            (float(t_eval[0]), float(t_eval[-1])),
            y0.astype(float),
            t_eval=t_eval,
            method="RK45",
            rtol=1e-8,
            atol=1e-10,
        )
        return sol.y[0], sol.y[2], sol.y[1], sol.y[3]

    @staticmethod
    def calcular_rmse(x_num: np.ndarray, x_ana: np.ndarray) -> float:
        """Calcula la raíz del error cuadrático medio (RMSE)."""
        return float(np.sqrt(np.mean((x_num - x_ana) ** 2)))