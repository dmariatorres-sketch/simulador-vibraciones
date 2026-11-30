"""Modelo físico de sistemas vibratorios de 1 y 2 GDL."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh


@dataclass
class SistemaVibratorio:
    """Modelo físico de un sistema vibratorio de 1 GDL o 2 GDL."""
    # 1 GDL
    m: float = 10.0
    k: float = 4000.0
    c: float = 20.0
    # 2 GDL (cuarto de vehículo): 
    m1: float = 45.0   #rueda
    m2: float = 350.0   #carrocería
    k1: float = 180000.0   #llanta
    k2: float = 22000.0   #suspension
    c1: float = 100.0   #llanta
    c2: float = 1800.0   #suspension

    def __post_init__(self) -> None:
        self.validar()

    def validar(self) -> None:
        """Valida que los parámetros físicos sean coherentes."""
        if self.m <= 0 or self.k <= 0:
            raise ValueError("La masa 'm' y la rigidez 'k' deben ser mayores que cero.")
        if self.c < 0:
            raise ValueError("El coeficiente de amortiguamiento 'c' no puede ser negativo.")
        if min(self.m1, self.m2, self.k1, self.k2) <= 0:
            raise ValueError("En 2 GDL, m1, m2, k1 y k2 deben ser mayores que cero.")
        if self.c1 < 0 or self.c2 < 0:
            raise ValueError("En 2 GDL, c1 y c2 no pueden ser negativos.")

    @property
    def omega_n(self) -> float:
        """Frecuencia natural no amortiguada wn (rad/s)."""
        return float(np.sqrt(self.k / self.m))

    @property
    def fn(self) -> float:
        """Frecuencia natural fn (Hz)."""
        return float(self.omega_n / (2.0 * np.pi))

    @property
    def tn(self) -> float:
        """Periodo natural Tn (s)."""
        return float(1.0 / self.fn)

    @property
    def c_critico(self) -> float:
        """Amortiguamiento crítico cc (N·s/m)."""
        return float(2.0 * np.sqrt(self.k * self.m))

    @property
    def zeta(self) -> float:
        """Razón de amortiguamiento adimensional ζ."""
        return float(self.c / self.c_critico)

    @property
    def omega_d(self) -> float:
        """Frecuencia natural amortiguada wd (rad/s), válida para 0 <= ζ < 1."""
        if self.zeta < 1.0 and not np.isclose(self.zeta, 1.0, atol=1e-7):
            return float(self.omega_n * np.sqrt(max(0.0, 1.0 - self.zeta**2)))
        return 0.0

    def tipo_amortiguamiento(self) -> str:
        """Clasifica el tipo de amortiguamiento según ζ."""
        z = self.zeta
        if np.isclose(z, 0.0, atol=1e-9):
            return "Sin amortiguamiento (ζ = 0)"
        if np.isclose(z, 1.0, atol=1e-7):
            return "Críticamente amortiguado (ζ = 1)"
        if z < 1.0:
            return "Subamortiguado (0 < ζ < 1)"
        return "Sobreamortiguado (ζ > 1)"

    def energia_2gdl(
        self, x1: np.ndarray, v1: np.ndarray, x2: np.ndarray, v2: np.ndarray
    ) -> np.ndarray:
        """Energía mecánica total (cinética + potencial) del sistema de 2 GDL (J)."""
        cinetica = 0.5 * self.m1 * v1**2 + 0.5 * self.m2 * v2**2
        potencial = 0.5 * self.k1 * x1**2 + 0.5 * self.k2 * (x2 - x1) ** 2
        return cinetica + potencial

    def matrices_2gdl(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna matrices M, C y K del sistema de 2 GDL."""
        M = np.array([[self.m1, 0.0], [0.0, self.m2]], dtype=float)
        C = np.array(
            [[self.c1 + self.c2, -self.c2], [-self.c2, self.c2]], dtype=float
        )
        K = np.array(
            [[self.k1 + self.k2, -self.k2], [-self.k2, self.k2]], dtype=float
        )
        return M, C, K

    def modos_2gdl(self) -> tuple[np.ndarray, np.ndarray]:
        """Calcula frecuencias naturales (rad/s) y modos propios de 2 GDL."""
        M, _, K = self.matrices_2gdl()
        autovalores, autovectores = eigh(K, M)
        autovalores = np.maximum(autovalores, 0.0)
        freqs = np.sqrt(autovalores)
        for j in range(autovectores.shape[1]):
            idx_max = int(np.argmax(np.abs(autovectores[:, j])))
            if abs(autovectores[idx_max, j]) > 0:
                autovectores[:, j] /= autovectores[idx_max, j]
        return freqs, autovectores