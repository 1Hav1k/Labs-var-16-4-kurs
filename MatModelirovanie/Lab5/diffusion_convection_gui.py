"""Графическая программа для решения двумерного уравнения диффузии-конвекции.

Рассматриваются три эксперимента:
1) Непрерывное поступление вещества из точечного источника с одновременными
   конвективным переносом и диффузионным растеканием.
2) Перенос и диффузионное растекание одного начального гауссова пятна
   в прямоугольной области.
3) Перенос и диффузионное растекание пятна в области с двумя твёрдыми стенками.

Численный метод: консервативный баланс метода конечных объёмов на равномерной
декартовой сетке, направленная аппроксимация конвекции первого порядка,
центральная аппроксимация диффузионных потоков и явная схема Эйлера по времени.
Расчётная область задаётся маской ячеек. Грани между жидкой ячейкой и твёрдой
или внешней областью непроницаемы: нормальный поток через них равен нулю.

На всех графиках используется синий фон; концентрация отображается цветным полем.
В третьем эксперименте предусмотрены две непроницаемые прямоугольные стенки.
Единицы измерения: x и y — метры, t — секунды, u и v — м/с,
D — м²/с, c — безразмерная концентрация, интенсивность источника — c·м²/с.
"""

from __future__ import annotations

import math
import queue
import threading
import traceback
import tkinter as tk
from tkinter import ttk, messagebox
from typing import Callable, Dict, List, Tuple

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, PowerNorm


BACKGROUND_BLUE = "#145A86"
WALL_COLOR = "#263746"
OVERLAY_EDGE = "#EAF6FF"


# -----------------------------------------------------------------------------
# Геометрия, начальные условия и точечный источник
# -----------------------------------------------------------------------------


def make_grid(nx: int, ny: int, lx: float = 1.0, ly: float = 1.0):
    """Возвращает координаты центров ячеек, двумерные массивы координат и размеры ячеек."""
    dx, dy = lx / nx, ly / ny
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y)
    return x, y, X, Y, dx, dy



# Прямоугольные непроницаемые стенки для третьего эксперимента в нормированных координатах.
# Каждый набор значений задаёт (минимум x, максимум x, минимум y, максимум y).
COMPLEX_WALLS = (
    (0.445, 0.575, 0.715, 0.895),  # верхняя стенка
    (0.565, 0.755, 0.455, 0.655),  # правая стенка
)


def complex_domain(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Полная прямоугольная область с двумя непроницаемыми прямоугольными стенками."""
    fluid = np.ones_like(X, dtype=bool)
    for x0, x1, y0, y1 in COMPLEX_WALLS:
        wall = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        fluid &= ~wall
    return fluid


def make_point_source(
    X: np.ndarray,
    Y: np.ndarray,
    mask: np.ndarray,
    dx: float,
    dy: float,
    source_rate: float,
) -> np.ndarray:
    """Создаёт численное представление точечного источника с заданной интенсивностью Q.

    Источник неподвижен в пространстве и непрерывно добавляет вещество.
    Для сеточного расчёта дельта-источник аппроксимируется компактным
    гауссовым ядром на нескольких соседних ячейках. Интеграл поля источника
    по расчётной области равен source_rate.
    """
    F = np.zeros_like(X, dtype=float)
    cx, cy = 0.405, 0.345
    dist2 = (X - cx) ** 2 + (Y - cy) ** 2
    sigma = 1.6 * max(dx, dy)
    support = (dist2 <= (2.6 * sigma) ** 2) & mask
    weights = np.exp(-0.5 * dist2 / (sigma * sigma)) * support
    weight_sum = float(np.sum(weights))
    if weight_sum > 0:
        F = source_rate * weights / (weight_sum * dx * dy)
    else:
        dist2 = np.where(mask, dist2, np.inf)
        j, i = np.unravel_index(np.argmin(dist2), dist2.shape)
        F[j, i] = source_rate / (dx * dy)
    return F


def make_initial_profile(
    X: np.ndarray,
    Y: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Одно компактное гауссово пятно в свободной прямоугольной области."""
    x0, y0 = 0.245, 0.235
    sigma = 0.043
    c0 = np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sigma**2))
    return np.where(mask, c0, 0.0).astype(float)


def make_complex_initial(X: np.ndarray, Y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Начальное гауссово пятно, направленное к двум прямоугольным стенкам."""
    c0 = np.exp(-((X - 0.225) ** 2 + (Y - 0.485) ** 2) / (2 * 0.047**2))
    return np.where(mask, c0, 0.0)


# -----------------------------------------------------------------------------
# Численный решатель
# -----------------------------------------------------------------------------


def stable_time_step(D: float, u: float, v: float, dx: float, dy: float, T: float) -> Tuple[float, int]:
    """Консервативная оценка устойчивости явной схемы для конвекции и диффузии."""
    rate = abs(u) / dx + abs(v) / dy + 2.0 * D * (1.0 / dx**2 + 1.0 / dy**2)
    dt_limit = 0.42 / rate if rate > 0 else T
    steps = max(1, int(math.ceil(T / dt_limit)))
    if steps > 200_000:
        raise ValueError(
            f"Для выбранной сетки и коэффициентов требуется {steps:,} шагов. "
            "Уменьшите D, |u|, |v| или T либо уменьшите число узлов."
        )
    return T / steps, steps


def solve_advection_diffusion(
    mask: np.ndarray,
    dx: float,
    dy: float,
    D: float,
    u: float,
    v: float,
    T: float,
    initial: np.ndarray,
    source: np.ndarray,
    progress: Callable[[float], None] | None = None,
    max_snapshots: int = 75,
) -> Dict[str, object]:
    """Решает уравнение dC/dt + div(U*C) = div(D grad(C)) + F.

    Потоки метода конечных объёмов вычисляются только через грани, общие для двух активных ячеек.
    Поэтому на внешних и внутренних твёрдых границах нормальный поток равен нулю.
    """
    ny, nx = mask.shape
    dt, n_steps = stable_time_step(D, u, v, dx, dy, T)
    c = np.where(mask, initial, 0.0).astype(float, copy=True)
    F = np.where(mask, source, 0.0)

    times: List[float] = [0.0]
    frames: List[np.ndarray] = [c.astype(np.float32)]
    save_every = max(1, n_steps // max_snapshots)

    # Заранее определяем соседство ячеек: поток возможен только между двумя заполненными ячейками.
    active_x = mask[:, :-1] & mask[:, 1:]
    active_y = mask[:-1, :] & mask[1:, :]

    for n in range(1, n_steps + 1):
        qx = np.zeros((ny, nx + 1), dtype=float)
        qy = np.zeros((ny + 1, nx), dtype=float)

        # Полный поток вдоль оси x: u*c с направленным выбором значения минус D*dc/dx.
        c_left, c_right = c[:, :-1], c[:, 1:]
        c_up_x = c_left if u >= 0 else c_right
        fx = u * c_up_x - D * (c_right - c_left) / dx
        qx[:, 1:nx] = np.where(active_x, fx, 0.0)

        # Полный поток вдоль оси y; положительная скорость v направлена к увеличению y.
        c_bottom, c_top = c[:-1, :], c[1:, :]
        c_up_y = c_bottom if v >= 0 else c_top
        fy = v * c_up_y - D * (c_top - c_bottom) / dy
        qy[1:ny, :] = np.where(active_y, fy, 0.0)

        divergence = (qx[:, 1:] - qx[:, :-1]) / dx + (qy[1:, :] - qy[:-1, :]) / dy
        c_new = c - dt * divergence + dt * F
        c_new[~mask] = 0.0
        # Убираем незначительные отрицательные значения, возникающие из-за ошибок округления явного шага.
        c = np.maximum(c_new, 0.0)

        if n % save_every == 0 or n == n_steps:
            times.append(n * dt)
            frames.append(c.astype(np.float32))

        if progress is not None and (n % max(1, n_steps // 35) == 0 or n == n_steps):
            progress(n / n_steps)

    return {
        "times": np.asarray(times, dtype=float),
        "frames": frames,
        "mask": mask,
        "dt": dt,
        "steps": n_steps,
        "mass_initial": float(np.sum(initial[mask]) * dx * dy),
        "mass_final": float(np.sum(c[mask]) * dx * dy),
    }


# -----------------------------------------------------------------------------
# Графическое приложение на Tkinter
# -----------------------------------------------------------------------------


class DiffusionConvectionApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Двумерная задача диффузии-конвекции")
        # Увеличенное окно даёт больше места картам концентрации.
        self.root.geometry("1500x1000")
        self.root.minsize(1180, 820)

        self.result_queue: queue.Queue = queue.Queue()
        self.results: Dict[str, Dict[str, object]] | None = None
        self.busy = False
        self._boundary_artists = []
        self._wall_artists = []
        self._view_limits = {}
        self._color_max = {}

        self._build_ui()
        self._poll_queue()

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"))
        style.configure("Small.TLabel", font=("Segoe UI", 9))

        header = ttk.Frame(self.root, padding=(12, 10, 12, 4))
        header.pack(fill="x")
        ttk.Label(header, text="Математическое моделирование: диффузия-конвекция", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Явная конечно-объёмная схема · направленная аппроксимация конвекции · двумерные карты концентрации",
            style="Small.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        params = ttk.LabelFrame(self.root, text="Общие параметры модели", padding=8)
        params.pack(fill="x", padx=12, pady=6)

        self.vars = {
            "nx": tk.StringVar(value="90"),
            "ny": tk.StringVar(value="75"),
            "D": tk.StringVar(value="0.003"),
            "u": tk.StringVar(value="0.10"),
            "v": tk.StringVar(value="0.07"),
            "T": tk.StringVar(value="2.0"),
            "Q": tk.StringVar(value="0.0003"),
        }
        fields = [
            ("Nx, ячеек", "nx", 8),
            ("Ny, ячеек", "ny", 8),
            ("D, м²/с", "D", 10),
            ("u, м/с", "u", 10),
            ("v, м/с", "v", 10),
            ("T, с", "T", 10),
            ("Q источника", "Q", 12),
        ]
        for col, (label, key, width) in enumerate(fields):
            block = ttk.Frame(params)
            block.grid(row=0, column=col, padx=5, sticky="w")
            ttk.Label(block, text=label).pack(anchor="w")
            ttk.Entry(block, textvariable=self.vars[key], width=width).pack(anchor="w", pady=(2, 0))

        actions = ttk.Frame(self.root, padding=(12, 0, 12, 6))
        actions.pack(fill="x")
        self.run_button = ttk.Button(actions, text="Рассчитать все 3 эксперимента", command=self.run_all)
        self.run_button.pack(side="left")
        self.progress = ttk.Progressbar(actions, orient="horizontal", mode="determinate", maximum=100, length=250)
        self.progress.pack(side="left", padx=12)
        self.status_var = tk.StringVar(value="Задайте параметры и запустите расчёт.")
        ttk.Label(actions, textvariable=self.status_var).pack(side="left", fill="x", expand=True)

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=12, pady=(0, 8))

        # Вкладка 1: непрерывный точечный источник, конвективный перенос и диффузия.
        tab1 = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab1, text="1. Точечный источник и конвекция")
        ttk.Label(
            tab1,
            text=("Вещество непрерывно поступает в одну неподвижную точку с интенсивностью Q. "
                  "Поток переносит поступившее вещество со скоростями u и v, а диффузия "
                  "одновременно растекает концентрационное пятно. Внутренних стенок и препятствий нет."),
            wraplength=1100,
        ).pack(anchor="w", pady=(0, 4))
        self.time1_var = tk.StringVar(value="Время: расчёт ещё не выполнен")
        self.slider1 = ttk.Scale(tab1, from_=0, to=0, orient="horizontal", command=lambda _v: self._update_tab1())
        self.slider1.pack(fill="x", pady=(0, 3))
        ttk.Label(tab1, textvariable=self.time1_var).pack(anchor="e")
        # Более крупное полотно и повышенное разрешение делают карту чётче.
        self.fig1 = Figure(figsize=(10.5, 7.2), dpi=130, constrained_layout=True, facecolor=BACKGROUND_BLUE)
        self.ax1 = self.fig1.add_subplot(111)
        self.im1 = self.ax1.imshow(
            np.ma.masked_all((10, 10)), origin="lower", extent=(0, 1, 0, 1),
            cmap=self._concentration_cmap(),
            norm=PowerNorm(gamma=0.42, vmin=0, vmax=1), interpolation="bilinear"
        )
        cax1 = self.ax1.inset_axes([1.035, 0.04, 0.035, 0.92])
        self.cbar1 = self.fig1.colorbar(self.im1, cax=cax1, label="Концентрация c")
        self._style_colorbar(self.cbar1)
        self.canvas1 = FigureCanvasTkAgg(self.fig1, master=tab1)
        self.canvas1.get_tk_widget().pack(fill="both", expand=True)
        self._style_axes(self.ax1, "Точечный источник: конвективный перенос и диффузия")

        # Вкладка 2: движение и растекание начального пятна в свободной прямоугольной области.
        tab2 = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab2, text="2. Начальное распределение")
        ttk.Label(
            tab2,
            text=("Одно гауссово пятно находится в прямоугольной области без внутренних стенок. "
                  "Оно перемещается со скоростями u и v и одновременно растекается за счёт диффузии. "
                  "Источник отключён (F = 0)."),
            wraplength=1100,
        ).pack(anchor="w", pady=(0, 4))
        self.time2_var = tk.StringVar(value="Время: расчёт ещё не выполнен")
        self.slider2 = ttk.Scale(tab2, from_=0, to=0, orient="horizontal", command=lambda _v: self._update_tab2())
        self.slider2.pack(fill="x", pady=(0, 3))
        ttk.Label(tab2, textvariable=self.time2_var).pack(anchor="e")
        self.fig2 = Figure(figsize=(10.5, 7.2), dpi=130, constrained_layout=True, facecolor=BACKGROUND_BLUE)
        self.ax2 = self.fig2.add_subplot(111)
        self.im2 = self.ax2.imshow(
            np.ma.masked_all((10, 10)), origin="lower", extent=(0, 1, 0, 1),
            cmap=self._concentration_cmap(),
            norm=PowerNorm(gamma=0.42, vmin=0, vmax=1), interpolation="bilinear"
        )
        cax2 = self.ax2.inset_axes([1.035, 0.04, 0.035, 0.92])
        self.cbar2 = self.fig2.colorbar(self.im2, cax=cax2, label="Концентрация c")
        self._style_colorbar(self.cbar2)
        self.canvas2 = FigureCanvasTkAgg(self.fig2, master=tab2)
        self.canvas2.get_tk_widget().pack(fill="both", expand=True)
        self._style_axes(self.ax2, "Перемещение и растекание начального пятна")

        # Вкладка 3: расчётная область со стенками.
        tab3 = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(tab3, text="3. Сложная геометрия области")
        ttk.Label(
            tab3,
            text="Полная прямоугольная область с двумя непроницаемыми прямоугольными стенками. Пятно переносится к стенкам, не проходит сквозь них и растекается вокруг доступных краёв.",
            wraplength=1100,
        ).pack(anchor="w", pady=(0, 4))
        self.time3_var = tk.StringVar(value="Время: расчёт ещё не выполнен")
        self.slider3 = ttk.Scale(tab3, from_=0, to=0, orient="horizontal", command=lambda _v: self._update_tab3())
        self.slider3.pack(fill="x", pady=(0, 3))
        ttk.Label(tab3, textvariable=self.time3_var).pack(anchor="e")
        self.fig3 = Figure(figsize=(10.5, 7.2), dpi=130, constrained_layout=True, facecolor=BACKGROUND_BLUE)
        self.ax3 = self.fig3.add_subplot(111)
        self.im3 = self.ax3.imshow(
            np.ma.masked_all((10, 10)), origin="lower", extent=(0, 1, 0, 1),
            cmap=self._concentration_cmap(),
            norm=PowerNorm(gamma=0.42, vmin=0, vmax=1), interpolation="bilinear"
        )
        cax3 = self.ax3.inset_axes([1.035, 0.04, 0.035, 0.92])
        self.cbar3 = self.fig3.colorbar(self.im3, cax=cax3, label="Концентрация c")
        self._style_colorbar(self.cbar3)
        self.canvas3 = FigureCanvasTkAgg(self.fig3, master=tab3)
        self.canvas3.get_tk_widget().pack(fill="both", expand=True)
        self._style_axes(self.ax3, "Перенос в сложной расчётной области")

        footer = ttk.Label(
            self.root,
            text=("Метод: консервативные потоки конечных объёмов; конвекция — upwind первого порядка; "
                  "диффузия — центральная разность; время — явный Эйлер. Границы считаются непроницаемыми. "
                  "Масштаб карт автоматически увеличивается по области с веществом; нелинейная цветовая "
                  "шкала подчёркивает слабые концентрации и диффузионные хвосты."),
            wraplength=1220,
            justify="left",
            padding=(12, 0, 12, 10),
        )
        footer.pack(fill="x")

    @staticmethod
    def _concentration_cmap():
        """Задаёт синий цвет нулевой концентрации и тёплые цвета для больших значений."""
        cmap = LinearSegmentedColormap.from_list(
            "blue_to_hot_concentration",
            [BACKGROUND_BLUE, "#1688BA", "#42C978", "#FFE34A", "#D92D20"],
            N=256,
        )
        cmap.set_bad(color=BACKGROUND_BLUE, alpha=1.0)
        return cmap

    @staticmethod
    def _style_axes(ax, title: str):
        ax.set_facecolor(BACKGROUND_BLUE)
        ax.set_title(title, color="white", pad=12, fontsize=14, fontweight="bold")
        ax.set_xlabel("x, м", color="white", fontsize=12, labelpad=8)
        ax.set_ylabel("y, м", color="white", fontsize=12, labelpad=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        # Центрируем квадратную карту внутри широкого окна, не искажая масштаб x и y.
        ax.set_anchor("C")
        ax.tick_params(colors="white", labelsize=10)
        ax.grid(color="white", alpha=0.10, linewidth=0.6)
        for spine in ax.spines.values():
            spine.set_color("#DCEEFF")

    @staticmethod
    def _style_colorbar(colorbar):
        colorbar.ax.set_facecolor(BACKGROUND_BLUE)
        colorbar.ax.tick_params(colors="white", labelsize=10)
        colorbar.ax.yaxis.label.set_color("white")
        colorbar.outline.set_edgecolor("white")

    def _draw_geometry_overlays(self):
        """Отображает прямоугольные стенки поверх синего фона."""
        for artist in self._boundary_artists + self._wall_artists:
            try:
                artist.remove()
            except (ValueError, AttributeError):
                pass
        self._boundary_artists.clear()
        self._wall_artists.clear()
        if not self.results:
            return

        x, y = self.results["x"], self.results["y"]
        # В первых двух экспериментах внутренние границы и контуры отсутствуют.

        for ax in (self.ax3,):
            for x0, x1, y0, y1 in COMPLEX_WALLS:
                patch = Rectangle((x0, y0), x1 - x0, y1 - y0,
                                  facecolor=WALL_COLOR, edgecolor=OVERLAY_EDGE,
                                  linewidth=1.5, zorder=5)
                ax.add_patch(patch)
                self._wall_artists.append(patch)

    def _collect_parameters(self) -> Dict[str, float | int | str]:
        try:
            nx = int(self.vars["nx"].get())
            ny = int(self.vars["ny"].get())
            D = float(self.vars["D"].get())
            u = float(self.vars["u"].get())
            v = float(self.vars["v"].get())
            T = float(self.vars["T"].get())
            Q = float(self.vars["Q"].get())
        except ValueError as exc:
            raise ValueError("Проверьте числовые параметры: в полях должны быть числа.") from exc

        if not (20 <= nx <= 250 and 20 <= ny <= 250):
            raise ValueError("Nx и Ny должны находиться в диапазоне от 20 до 250.")
        if D < 0 or T <= 0 or Q < 0:
            raise ValueError("Требуется D ≥ 0, T > 0 и Q ≥ 0.")
        values = [D, u, v, T, Q]
        if not all(math.isfinite(z) for z in values):
            raise ValueError("Все параметры должны быть конечными числами.")
        return {
            "nx": nx, "ny": ny, "D": D, "u": u, "v": v,
            "T": T, "Q": Q,
        }

    def run_all(self):
        if self.busy:
            return
        try:
            params = self._collect_parameters()
        except ValueError as exc:
            messagebox.showerror("Некорректные параметры", str(exc))
            return

        self.busy = True
        self.run_button.configure(state="disabled")
        self.progress.configure(value=0)
        self.status_var.set("Подготовка расчётной сетки…")
        self.results = None
        worker = threading.Thread(target=self._worker, args=(params,), daemon=True)
        worker.start()
        self.root.after(100, self._poll_queue)

    def _worker(self, p: Dict[str, float | int | str]):
        try:
            nx, ny = int(p["nx"]), int(p["ny"])
            D, u, v, T = float(p["D"]), float(p["u"]), float(p["v"]), float(p["T"])
            Q = float(p["Q"])
            x, y, X, Y, dx, dy = make_grid(nx, ny)

            def callback(case_index: int):
                return lambda fraction: self.result_queue.put(("progress", (case_index + fraction) / 3.0 * 100.0))

            # Эксперимент 1: неподвижный точечный источник непрерывно подаёт вещество.
            # Вещество одновременно переносится скоростями u и v и растекается за счёт диффузии.
            mask1 = np.ones_like(X, dtype=bool)
            zero = np.zeros_like(X)
            F_point = make_point_source(X, Y, mask1, dx, dy, Q)
            point = solve_advection_diffusion(mask1, dx, dy, D, u, v, T, zero, F_point, callback(0))
            exp1 = {"point": point}

            # Эксперимент 2: движение и диффузионное растекание пятна во всей прямоугольной области без канала и стенок.
            mask2 = np.ones_like(X, dtype=bool)
            c02 = make_initial_profile(X, Y, mask2)
            exp2 = solve_advection_diffusion(mask2, dx, dy, D, u, v, T, c02, zero, callback(1))

            # Эксперимент 3: прямоугольная область с двумя твёрдыми стенками; источники отсутствуют.
            mask3 = complex_domain(X, Y)
            c03 = make_complex_initial(X, Y, mask3)
            exp3 = solve_advection_diffusion(mask3, dx, dy, D, u, v, T, c03, zero, callback(2))

            output = {
                "exp1": exp1, "exp2": exp2, "exp3": exp3,
                "x": x, "y": y, "dx": dx, "dy": dy,
                "parameters": p,
            }
            self.result_queue.put(("done", output))
        except Exception:
            self.result_queue.put(("error", traceback.format_exc()))

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.result_queue.get_nowait()
                if kind == "progress":
                    self.progress.configure(value=float(payload))
                    self.status_var.set(f"Выполняется расчёт: {float(payload):.0f}%")
                elif kind == "done":
                    self.results = payload
                    self.busy = False
                    self.run_button.configure(state="normal")
                    self.progress.configure(value=100)
                    self._prepare_sliders()
                    self._update_all_plots()
                    self.status_var.set(self._summary_text())
                elif kind == "error":
                    self.busy = False
                    self.run_button.configure(state="normal")
                    self.status_var.set("Ошибка при расчёте.")
                    messagebox.showerror("Ошибка расчёта", str(payload)[-5000:])
        except queue.Empty:
            pass
        if self.busy:
            self.root.after(100, self._poll_queue)

    def _summary_text(self) -> str:
        if not self.results:
            return "Расчёт не выполнен."
        e1 = self.results["exp1"]
        e2 = self.results["exp2"]
        e3 = self.results["exp3"]
        dt = float(e1["point"]["dt"])
        steps = int(e1["point"]["steps"])
        return f"Готово: Δt={dt:.3e} с, шагов={steps}; сохранены временные слои для всех экспериментов."

    def _prepare_sliders(self):
        assert self.results is not None
        n1 = len(self.results["exp1"]["point"]["times"]) - 1
        n2 = len(self.results["exp2"]["times"]) - 1
        n3 = len(self.results["exp3"]["times"]) - 1
        for slider, maximum in ((self.slider1, n1), (self.slider2, n2), (self.slider3, n3)):
            slider.configure(from_=0, to=max(0, maximum))
            slider.set(max(0, maximum))

    @staticmethod
    def _frame_at(result: Dict[str, object], index: int) -> Tuple[np.ndarray, float]:
        frames = result["frames"]
        times = result["times"]
        index = max(0, min(index, len(frames) - 1))
        return frames[index], float(times[index])

    @staticmethod
    def _masked(frame: np.ndarray, mask: np.ndarray) -> np.ma.MaskedArray:
        """Скрывает только твёрдые ячейки и точки вне области; нулевая концентрация отображается синим."""
        return np.ma.array(frame, mask=~mask)

    def _calculate_view(self, result: Dict[str, object], include_walls: bool = False):
        """Подбирает масштаб карты по области, в которой заметна концентрация."""
        frames = result["frames"]
        mask = result["mask"]
        peak = max(float(np.max(frame)) for frame in frames)
        threshold = max(peak * 0.03, 1e-10)
        active = np.zeros_like(mask, dtype=bool)
        for frame in frames:
            active |= (frame >= threshold) & mask

        # На третьей карте в область обзора включаются также обе стенки.
        xs = []
        ys = []
        if np.any(active):
            jj, ii = np.where(active)
            xs.extend([int(ii.min()), int(ii.max())])
            ys.extend([int(jj.min()), int(jj.max())])
        if include_walls:
            x, y = self.results["x"], self.results["y"]
            dx, dy = float(self.results["dx"]), float(self.results["dy"])
            for x0, x1, y0, y1 in COMPLEX_WALLS:
                xs.extend([
                    max(0, min(len(x) - 1, int(math.floor(x0 / dx)))),
                    max(0, min(len(x) - 1, int(math.ceil(x1 / dx)))),
                ])
                ys.extend([
                    max(0, min(len(y) - 1, int(math.floor(y0 / dy)))),
                    max(0, min(len(y) - 1, int(math.ceil(y1 / dy)))),
                ])

        if not xs or not ys:
            return (0.0, 1.0, 0.0, 1.0)

        x, y = self.results["x"], self.results["y"]
        dx, dy = float(self.results["dx"]), float(self.results["dy"])
        x0 = max(0.0, (min(xs) + 0.5) * dx)
        x1 = min(1.0, (max(xs) + 0.5) * dx)
        y0 = max(0.0, (min(ys) + 0.5) * dy)
        y1 = min(1.0, (max(ys) + 0.5) * dy)

        # Добавляем свободное поле вокруг пятна, чтобы не обрезать его хвосты.
        pad_x = max(0.055, 0.12 * max(x1 - x0, dx))
        pad_y = max(0.055, 0.12 * max(y1 - y0, dy))
        return (
            max(0.0, x0 - pad_x), min(1.0, x1 + pad_x),
            max(0.0, y0 - pad_y), min(1.0, y1 + pad_y),
        )

    def _update_all_plots(self):
        self._draw_geometry_overlays()
        # Для каждого эксперимента масштаб выбирается автоматически по всему временному ряду,
        # поэтому пятно остаётся в кадре при перемещении ползунка времени.
        r1 = self.results["exp1"]["point"]
        r2 = self.results["exp2"]
        r3 = self.results["exp3"]
        self._view_limits = {
            "exp1": self._calculate_view(r1),
            "exp2": self._calculate_view(r2),
            "exp3": self._calculate_view(r3, include_walls=True),
        }
        self._color_max = {
            "exp1": max(max(float(np.max(f)) for f in r1["frames"]), 1e-12),
            "exp2": max(max(float(np.max(f)) for f in r2["frames"]), 1e-12),
            "exp3": max(max(float(np.max(f)) for f in r3["frames"]), 1e-12),
        }
        for ax, key in ((self.ax1, "exp1"), (self.ax2, "exp2"), (self.ax3, "exp3")):
            xmin, xmax, ymin, ymax = self._view_limits[key]
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
        self._update_tab1()
        self._update_tab2()
        self._update_tab3()

    def _update_tab1(self):
        if not self.results:
            return
        result = self.results["exp1"]["point"]
        idx = int(round(float(self.slider1.get())))
        frame, time_value = self._frame_at(result, idx)
        self.im1.set_data(self._masked(frame, result["mask"]))
        self.im1.set_clim(0, self._color_max.get("exp1", max(float(np.max(frame)), 1e-12)))
        self.cbar1.update_normal(self.im1)
        self.time1_var.set(f"Время моделирования: t = {time_value:.4f} с")
        self.canvas1.draw_idle()

    def _update_tab2(self):
        if not self.results:
            return
        result = self.results["exp2"]
        idx = int(round(float(self.slider2.get())))
        frame, time_value = self._frame_at(result, idx)
        self.im2.set_data(self._masked(frame, result["mask"]))
        self.im2.set_clim(0, self._color_max.get("exp2", max(float(np.max(frame)), 1e-12)))
        self.cbar2.update_normal(self.im2)
        self.time2_var.set(f"Время моделирования: t = {time_value:.4f} с")
        self.canvas2.draw_idle()

    def _update_tab3(self):
        if not self.results:
            return
        result = self.results["exp3"]
        idx = int(round(float(self.slider3.get())))
        frame, time_value = self._frame_at(result, idx)
        self.im3.set_data(self._masked(frame, result["mask"]))
        self.im3.set_clim(0, self._color_max.get("exp3", max(float(np.max(frame)), 1e-12)))
        self.cbar3.update_normal(self.im3)
        self.time3_var.set(f"Время моделирования: t = {time_value:.4f} с")
        self.canvas3.draw_idle()


def main():
    root = tk.Tk()
    DiffusionConvectionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
