"""Терминальный интерфейс лабораторной работы № 3."""

import math
from collections.abc import Iterator
from dataclasses import replace
from itertools import islice
from sys import maxsize

from rich.style import Style
from textual import events, on
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical, VerticalScroll
from textual.errors import NoWidget
from textual.screen import Screen
from textual.theme import Theme
from textual.timer import Timer
from textual.widgets import (
    Button, Footer, Header, Input, Label, RichLog, Static, TabbedContent, TabPane,
)
from textual_plotext import PlotextPlot

import genetic_algorithm as ga


GENERATIONS_PER_FRAME = 16

SETTINGS_FIELDS = {
    "population_size": ("Популяция", int),
    "gene_count": ("Число генов", int),
    "domain_end": ("Правая граница", float),
    "mutation_stddev": ("Мутация σ", float),
    "target_distance": ("Порог d", float),
    "max_generations": ("Лимит покол.", int),
    "seed": ("Seed", int),
}


def decimal(value: float, format_spec: str = ".6f") -> str:
    return format(value, format_spec).replace(".", ",")


class PlotScreen(Screen):
    def get_style_at(self, x: int, y: int) -> Style:
        # У графиков нет действий по ячейкам; чтение стиля может перестроить весь PlotextPlot
        try:
            widget, _ = self.get_widget_at(x, y)
        except NoWidget:
            return Style.null()
        if isinstance(widget, PlotextPlot):
            return Style.null()
        return super().get_style_at(x, y)


class GeneticTUI(App[None]):
    TITLE = "Лабораторная № 3"
    SUB_TITLE = "Генетический алгоритм · Вариант 2"
    CSS_PATH = "app.tcss"
    BINDINGS = [
        Binding("space", "start", "Пуск", priority=True),
        Binding("escape", "stop", "Стоп", priority=True),
        Binding("ctrl+g", "save_graph", "Сохранить PNG", priority=True),
        Binding("ctrl+q", "quit", "Выход"),
    ]

    def get_default_screen(self) -> Screen:
        return PlotScreen(id="_default")

    def __init__(self) -> None:
        if type(GENERATIONS_PER_FRAME) is not int or not 1 <= GENERATIONS_PER_FRAME <= maxsize:
            raise ValueError(f"GENERATIONS_PER_FRAME: нужно целое число от 1 до {maxsize}.")
        parameters = ga.Parameters.defaults()
        x, target = ga.sample_target(parameters)

        super().__init__()
        self.register_theme(Theme(
            name="lab-three",
            primary="#4ecca3",
            secondary="#526370",
            background="#232931",
            surface="#1e242b",
            foreground="#eef2f4",
            warning="#fdbc72",
            error="#ff8378",
            success="#4ecca3",
            accent="#87bfff",
            dark=True,
        ))
        self.theme = "lab-three"
        self.parameters = parameters
        self._default_values = {
            field: str(ga.DEFAULT_SEED if field == "seed" else getattr(parameters, field))
            for field in SETTINGS_FIELDS
        }
        self.x, self.target = x, target
        self.history: list[float] = []
        self.best: list[float] = []
        self._generations: Iterator[tuple[list[float], float]] | None = None
        self._timer: Timer | None = None
        self._export_ready = False

    def compose(self) -> ComposeResult:
        yield Header()
        with ScrollableContainer(id="workspace"):
            with VerticalScroll(id="left-pane", can_focus=False):
                yield Label("НАСТРОЙКИ АЛГОРИТМА", classes="section-title")
                yield Label("y = cos(x)", id="function")
                with Vertical(id="settings"):
                    for field, (label, convert) in SETTINGS_FIELDS.items():
                        with Horizontal(classes="setting-row"):
                            yield Label(label)
                            yield Input(
                                self._default_values[field],
                                type="integer" if convert is int else "text",
                                id=field,
                                classes="setting-input",
                            )
                    yield Static(id="parameters")
                    error = Static(id="settings-error", markup=False)
                    error.display = False
                    yield error
                    yield Button("Сбросить к заданию", id="reset-settings", compact=True)
                with Horizontal(id="actions-row"):
                    yield Button("Пуск", variant="primary", id="start")
                    yield Button("Стоп", id="stop", disabled=True)
                yield Label("ХОД ПОИСКА", classes="section-title")
                yield Static(id="metrics")
                yield Static("Ожидание запуска", id="status", markup=False)

            with Vertical(id="right-pane"):
                with TabbedContent(id="charts"):
                    with TabPane("Сравнение", id="comparison"):
                        with Horizontal(id="comparison-plots"):
                            yield PlotextPlot(id="reference")
                            yield PlotextPlot(id="best")
                    with TabPane("Сходимость", id="convergence"):
                        yield PlotextPlot(id="history")
                with Vertical(id="log-box"):
                    yield Label("ЖУРНАЛ ПОКОЛЕНИЙ", classes="section-title")
                    yield RichLog(id="log", wrap=True)
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self._update_grid_step()
        self._update_metrics()
        self._draw_plots()
        self.query_one("#start", Button).focus()

    def on_resize(self, event: events.Resize) -> None:
        self.screen.set_class(event.size.width < 76, "compact")

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "start" and self._timer is not None:
            return None
        if action == "stop" and self._timer is None:
            return None
        if action == "save_graph" and not self._export_ready:
            return None
        return super().check_action(action, parameters)

    def _read_field(self, field: str) -> int | float:
        widget = self.query_one(f"#{field}", Input)
        _, convert = SETTINGS_FIELDS[field]
        try:
            return convert(widget.value.replace(",", "."))
        except ValueError:
            message = "Введите целое число." if convert is int else "Введите число."
            raise ga.ParameterError(field, message) from None

    def _update_grid_step(self) -> None:
        try:
            preview = replace(
                self.parameters,
                gene_count=self._read_field("gene_count"),
                domain_end=self._read_field("domain_end"),
            )
            step = decimal(preview.step, ".6g")
        except (ga.ParameterError, OverflowError):
            step = "—"
        self.query_one("#parameters", Static).update(f"Шаг сетки: {step}")

    @on(Input.Changed, ".setting-input")
    def _setting_changed(self, event: Input.Changed) -> None:
        if event.input.has_class("invalid"):
            event.input.remove_class("invalid")
            self.query_one("#settings-error", Static).display = False
        if event.input.id in ("gene_count", "domain_end"):
            self._update_grid_step()

    def _clear_settings_error(self) -> None:
        self.query(".setting-input").remove_class("invalid")
        self.query_one("#settings-error", Static).display = False

    @on(Button.Pressed, "#reset-settings")
    def reset_settings(self) -> None:
        if self._timer is not None:
            return
        for field, value in self._default_values.items():
            self.query_one(f"#{field}", Input).value = value
        self._clear_settings_error()
        self._update_grid_step()

    @on(Button.Pressed, "#start")
    @on(Input.Submitted, ".setting-input")
    def action_start(self) -> None:
        if self._timer is not None:
            return

        self._clear_settings_error()
        try:
            values = {field: self._read_field(field) for field in SETTINGS_FIELDS}
            seed = values.pop("seed")
            parameters = ga.Parameters(**values)
        except ga.ParameterError as error:
            widget = self.query_one(f"#{error.field}", Input)
            widget.add_class("invalid")
            widget.focus()
            label, _ = SETTINGS_FIELDS[error.field]
            message = self.query_one("#settings-error", Static)
            message.update(f"{label}: {error.message}")
            message.display = True
            return

        self.x, self.target = ga.sample_target(parameters)
        self.parameters = parameters
        self.query_one("#settings", Vertical).disabled = True
        self.query_one("#start", Button).disabled = True
        self.query_one("#stop", Button).disabled = False
        self._export_ready = False
        self.history.clear()
        self.best = []
        log = self.query_one(RichLog)
        log.clear()
        log.write(f"Запуск: seed = {seed}")
        self._set_status("Эволюция выполняется", "running")
        self._generations = ga.evolve_generations(self.target, seed, parameters)
        # Небольшие серии поколений дают интерфейсу время на отрисовку и ввод
        self._timer = self.set_interval(0.05, self._advance)
        self.refresh_bindings()
        self._advance()

    def _advance(self) -> None:
        if self._generations is None:
            return

        log = self.query_one(RichLog)
        batch = list(islice(self._generations, GENERATIONS_PER_FRAME))
        for best, distance in batch:
            self.best = best
            generation = len(self.history)
            self.history.append(distance)
            if generation % 50 == 0:
                log.write(f"Поколение {generation:>4}   d = {decimal(distance)}")
        self._update_metrics()
        self._draw_plots()

        if len(batch) < GENERATIONS_PER_FRAME:
            distance = self.history[-1]
            self._export_ready = True
            if distance <= self.parameters.target_distance:
                self._finish("Порог достигнут", "success")
            else:
                self._finish("Достигнут предел поколений", "error")

    @on(Button.Pressed, "#stop")
    def action_stop(self) -> None:
        if self._timer is not None:
            self._finish("Остановлено пользователем", "idle")

    def _finish(self, message: str, state: str) -> None:
        if self._timer is not None:
            self._timer.stop()
        self._timer = None
        self._generations = None
        self._set_status(message, state)
        self.query_one(RichLog).write(
            f"{message} · поколение {len(self.history) - 1} · d = {decimal(self.history[-1])}"
        )
        self.query_one("#settings", Vertical).disabled = False
        start = self.query_one("#start", Button)
        start.disabled = False
        start.focus()
        self.query_one("#stop", Button).disabled = True
        self.refresh_bindings()

    def _set_status(self, message: str, state: str) -> None:
        status = self.query_one("#status", Static)
        status.set_classes(state)
        status.update(message)

    def _update_metrics(self) -> None:
        generation = len(self.history) - 1 if self.history else "-"
        initial = decimal(self.history[0]) if self.history else "-"
        best = decimal(self.history[-1]) if self.history else "-"
        self.query_one("#metrics", Static).update(
            f"Поколение   {generation:>8}\n"
            f"Начальное d {initial:>8}\n"
            f"Лучшее d    [bold]{best:>8}[/bold]"
        )

    def _draw_plots(self) -> None:
        domain_end = self.parameters.domain_end
        # Plotext переводит числа в позиции символов; единичная шкала избегает переполнения
        ticks = [0, 0.5, 1]
        x_tick_labels = [decimal(value * domain_end, ".6g") for value in ticks]
        node_positions = [value / domain_end for value in self.x]
        y_limit = max(1.25, 1.05 * max(map(abs, self.best), default=0))
        for widget_id, title, x, y, color in (
            ("reference", "Эталон: cos(x)", [*node_positions, 1],
             [*self.target, math.cos(domain_end)], (135, 191, 255)),
            ("best", "Лучшая особь", node_positions, self.best, (78, 204, 163)),
        ):
            widget = self.query_one(f"#{widget_id}", PlotextPlot)
            plot = widget.plt
            plot.clear_data()
            plot.title(title)
            plot.xlabel("x, рад")
            plot.xlim(0, 1)
            plot.xticks(ticks, x_tick_labels)
            plot.ylim(-y_limit, y_limit)
            plot.yticks([-1, 0, 1])
            if y:
                plot.plot(x, y, marker="braille", color=color)
            widget.refresh()

        history = self.query_one("#history", PlotextPlot)
        plot = history.plt
        plot.clear_data()
        threshold = self.parameters.target_distance
        plot.title(f"Лучшее расстояние · порог {decimal(threshold, '')}")
        plot.xlabel("Поколение")
        plot.ylabel("d")
        last_generation = max(1, len(self.history) - 1)
        plot.xlim(0, last_generation)
        plot.xticks(sorted({last_generation * i // 4 for i in range(5)}))
        initial_distance = self.history[0] if self.history else 0
        distance_scale = max(1, initial_distance * 1.05, threshold)
        plot.ylim(0, 1)
        plot.yticks(ticks, [decimal(value * distance_scale, ".6g") for value in ticks])
        plot.horizontal_line(threshold / distance_scale, color=(253, 188, 114))
        if self.history:
            plot.plot(
                [distance / distance_scale for distance in self.history],
                marker="braille", color=(78, 204, 163),
            )
        history.refresh()

    def action_save_graph(self) -> None:
        if not self._export_ready:
            return
        try:
            output_path = ga.save_comparison(
                self.x, self.best, self.history[-1], ga.COMPARISON_FILE,
                domain_end=self.parameters.domain_end,
            )
        except (OSError, ValueError) as error:
            self.notify(str(error), title="Не удалось сохранить PNG", severity="error")
        else:
            self.notify(str(output_path), title="Графики сохранены")


if __name__ == "__main__":
    try:
        app = GeneticTUI()
    except ValueError as error:
        raise SystemExit(f"Ошибка настройки: {error}") from None
    app.run()
