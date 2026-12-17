"""Лабораторная работа № 3, вариант 2: приближение y = cos(x)."""

import argparse
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from sys import float_info


POPULATION_SIZE = 20    # Число особей в начале и после каждого отбора
GENE_COUNT = 100        # Число признаков (генов) у одной особи
DOMAIN_END = 10         # Правая граница отрезка по оси x
MUTATION_STDDEV = 0.25  # Стандартное отклонение случайной добавки при мутации
TARGET_DISTANCE = 0.5   # Допустимое евклидово расстояние до эталона
MAX_GENERATIONS = 2000  # Максимальное число шагов эволюции
DEFAULT_SEED = 42       # Начальное значение генератора
COMPARISON_FILE = Path("comparison.png")  # Файл с двумя графиками


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


class ParameterError(ValueError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field.upper()}: {message}")
        self.field = field
        self.message = message


@dataclass(frozen=True)
class Parameters:
    population_size: int
    gene_count: int
    domain_end: float
    mutation_stddev: float
    target_distance: float
    max_generations: int

    @classmethod
    def defaults(cls) -> "Parameters":
        return cls(POPULATION_SIZE, GENE_COUNT, DOMAIN_END, MUTATION_STDDEV, TARGET_DISTANCE, MAX_GENERATIONS)

    def __post_init__(self) -> None:
        size = self.population_size
        if type(size) is not int or size < 2 or size % 2:
            raise ParameterError("population_size", "Нужно чётное целое число от 2 для скрещивания парами.")
        if type(self.gene_count) is not int or self.gene_count < 2:
            raise ParameterError("gene_count", "Нужно целое число от 2 для одноточечного скрещивания.")
        if not _is_finite_number(self.domain_end) or self.domain_end <= 0:
            raise ParameterError("domain_end", "Нужна конечная положительная граница отрезка.")
        if self.gene_count > self.domain_end / math.ulp(0.0):
            raise ParameterError("domain_end", "Отрезок слишком мал для такого числа различных узлов.")
        if type(self.max_generations) is not int or self.max_generations < 0:
            raise ParameterError("max_generations", "Нужно целое число от 0.")
        for field in ("mutation_stddev", "target_distance"):
            value = getattr(self, field)
            if not _is_finite_number(value) or value < 0:
                raise ParameterError(field, "Нужно конечное неотрицательное число.")

    @property
    def step(self) -> float:
        return self.domain_end / self.gene_count


def make_children(
    population: list[list[float]],  # Особи текущего поколения
    rng: random.Random,  # Генератор для скрещивания и мутации
    mutation_stddev: float | None = None,
) -> list[list[float]]:
    """Скрестить и добавить мутацию"""
    if mutation_stddev is None:
        mutation_stddev = MUTATION_STDDEV
    parents = population.copy()  # Копия списка для случайного разбиения на пары
    rng.shuffle(parents)
    children = []  # Потомки текущего поколения

    # 3: Одноточечное скрещивание: каждая пара даёт двух потомков
    for first, second in zip(parents[::2], parents[1::2], strict=True):  # Родительская пара
        cut = rng.randrange(1, len(first))  # Начало обмениваемой части хромосомы
        children.append(first[:cut] + second[cut:])
        children.append(second[:cut] + first[cut:])

    # Мутация: к одному случайному гену каждого потомка прибавляем
    # нормально распределённое отклонение со средним 0 и заданным σ
    for child in children:
        gene = rng.randrange(len(child))  # Индекс гена, выбранного для мутации
        child[gene] += rng.gauss(0, mutation_stddev)

    return children


def evolve_generations(
    target: list[float],  # Значения cos(x) в узлах
    seed: int,  # Начальное значение генератора случайных чисел
    parameters: Parameters | None = None,
) -> Iterator[tuple[list[float], float]]:
    """Выдать лучшую особь и её расстояние для каждой популяции, начиная с нулевой."""
    if parameters is None:
        parameters = Parameters.defaults()
    if len(target) < 2:
        raise ValueError("Для одноточечного скрещивания нужно хотя бы два значения эталона.")
    if type(seed) is not int:
        raise ValueError("Seed: нужно целое число.")

    rng = random.Random(seed)  # Генератор данного запуска
    # 2: Создаём случайных особей с одним геном на каждый узел
    population = [  # Каждая строка списка — вектор генов одной особи
        [rng.uniform(-1, 1) for _ in target] for _ in range(parameters.population_size)
    ]

    def distance(genes: list[float]) -> float:
        # Евклидово расстояние - длина вектора отклонений от эталона в тех же узлах
        return math.dist(genes, target)

    population.sort(key=distance)
    for generation in range(parameters.max_generations + 1):  # Номер поколения, начиная с 0
        best = population[0]  # Вектор генов ближайшей к эталону особи
        best_distance = distance(best)  # Минимальное расстояние в поколении
        yield best, best_distance
        # 5: Останавливаемся при достижении порога или лимита поколений
        if best_distance <= parameters.target_distance or generation == parameters.max_generations:
            return

        # 3: Добавляем к родителям столько же мутировавших потомков
        candidates = population + make_children(population, rng, parameters.mutation_stddev)
        # 4: Оставляем ближайшую к эталону половину кандидатов
        candidates.sort(key=distance)
        population = candidates[:parameters.population_size]


def evolve(
    target: list[float],
    seed: int,
    parameters: Parameters | None = None,
) -> tuple[list[float], list[float]]:
    """Вернуть гены лучшей особи и историю минимальных расстояний в популяции."""
    history = []  # По одному минимальному расстоянию на поколение
    for best, distance in evolve_generations(target, seed, parameters):
        history.append(distance)
    return best, history


def sample_target(parameters: Parameters | None = None) -> tuple[list[float], list[float]]:
    if parameters is None:
        parameters = Parameters.defaults()

    # 1–2: Узлы лежат левее правой границы, включая 0; правая граница есть на эталонном графике
    # Целое отношение не переполняется при умножении на индекс узла
    numerator, denominator = parameters.domain_end.as_integer_ratio()
    grid_denominator = denominator * parameters.gene_count
    x = [i * numerator / grid_denominator for i in range(parameters.gene_count)]
    return x, [math.cos(value) for value in x]


def save_comparison(
    x: list[float],  # Координаты узлов по оси x
    genes: list[float],  # Значения лучшей особи в этих узлах
    distance: float,  # Расстояние лучшей особи до эталона
    output: str | Path,  # Путь для сохранения PNG
    *,
    domain_end: float | None = None,
) -> Path:
    from matplotlib.figure import Figure

    try:
        output_path = Path(output)
    except TypeError as error:
        raise ValueError("COMPARISON_FILE: нужен путь к файлу графиков.") from error
    if output_path.suffix in ("", "."):
        output_path = output_path.with_suffix(".png")

    if domain_end is None:
        domain_end = DOMAIN_END
    # 6: Рисуем эталон на всём отрезке и гены лучшей особи рядом,
    # используя одинаковые шкалы для сравнения
    # Нормированная ось позволяет рисовать и очень большие или малые отрезки.
    reference_x = [i / 500 for i in range(501)]
    figure = Figure(figsize=(10, 4), layout="constrained")  # Рисунок с двумя графиками
    reference, result = figure.subplots(  # Эталон слева, лучшая особь справа
        1, 2, sharex=True, sharey=True,
    )

    reference.plot(
        reference_x, [math.cos(value * domain_end) for value in reference_x],
        color="tab:blue", linewidth=1.6,
    )
    reference.set(title="Искомая функция $y = \\cos(x)$", ylabel="y")
    result.plot(
        [value / domain_end for value in x], genes,
        color="tab:orange", linewidth=1.2, marker=".", markersize=4,
    )
    distance_label = f"{distance:.6f}".replace(".", ",")  # Расстояние для заголовка
    result.set_title(f"Лучшая особь (d = {distance_label})")

    for axis in (reference, result):
        axis.set(xlabel="x, рад", xlim=(0, 1))
        axis.xaxis.set_major_formatter(lambda value, _: f"{value * domain_end:.6g}")
        axis.grid(alpha=0.25)

    figure.savefig(output_path, dpi=180)
    return output_path.resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)  # Парсер параметров CLI
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"начальное значение генератора случайных чисел (по умолчанию: {DEFAULT_SEED})",
    )
    args = parser.parse_args()  # Прочитанные параметры запуска

    try:
        parameters = Parameters.defaults()
        x, target = sample_target(parameters)  # Узлы и эталонные значения в них
        best, distances = evolve(target, args.seed, parameters)  # Лучший генотип и история расстояний
    except ValueError as error:
        parser.error(str(error))
    best_distance = distances[-1]  # Итоговое расстояние до эталона

    print(f"Начальное значение генератора (seed): {args.seed}")
    print(f"Число поколений: {len(distances) - 1}")
    print(f"Минимальное расстояние в начальной популяции: {distances[0]:.6f}")
    print(f"Минимальное расстояние в итоговой популяции: {best_distance:.6f}")
    try:
        output_path = save_comparison(x, best, best_distance, COMPARISON_FILE, domain_end=parameters.domain_end)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Не удалось сохранить графики: {error}") from None
    print(f"Графики: {output_path}")

    if best_distance > parameters.target_distance:
        threshold = str(parameters.target_distance).replace(".", ",")
        raise SystemExit(f"Лимит поколений исчерпан: расстояние ≤ {threshold} не достигнуто.")


if __name__ == "__main__":
    main()
