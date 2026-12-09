
import argparse
import itertools
import random
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ga

N = ga.N
DIST = [[ga.distance(a, b) for b in range(N)] for a in range(N)]

# Gotowe konfiguracje do testów (można dopisywać własne)
CONFIGS = {
    "klasyczny":      dict(wariant="AS",       alpha=1, beta=2, rho=0.5, n_ants=20),
    "elitarny":       dict(wariant="elitarny", alpha=1, beta=3, rho=0.5, n_ants=20),
    "maxmin":         dict(wariant="maxmin",   alpha=1, beta=3, rho=0.1, n_ants=20),
    "zachlanny":      dict(wariant="AS",       alpha=1, beta=8, rho=0.5, n_ants=20),
    "bez_heurystyki": dict(wariant="elitarny", alpha=1, beta=0, rho=0.1, n_ants=20),
    "bez_feromonu":   dict(wariant="AS",       alpha=0, beta=3, rho=0.5, n_ants=20),
    "szybkie_parow":  dict(wariant="AS",       alpha=2, beta=2, rho=0.9, n_ants=20),
}

BUDGET = 1000                     # liczba zbudowanych tras (GA: 20 osobników x 50 pokoleń)
TUNE_SEEDS = range(20)            # ziarna do strojenia parametrów
TEST_SEEDS = range(1000, 1100)    # osobne ziarna do końcowego porównania


def optimum():
    """Dokładne optimum przez przegląd wszystkich tras (możliwe tylko dla małego N)."""
    return min(ga.route_length([0, *p]) for p in itertools.permutations(range(1, N)))


def nearest_neighbour_length():
    route = [0]
    while len(route) < N:
        route.append(min((c for c in range(N) if c not in route),
                         key=lambda c: DIST[route[-1]][c]))
    return ga.route_length(route)


def build_route(weights):
    """Jedna mrówka buduje trasę; kolejne miasto losowane metodą ruletki."""
    start = random.randrange(N)
    route = [start]
    left = [c for c in range(N) if c != start]
    while left:
        row = weights[route[-1]]
        city = random.choices(left, weights=[row[c] for c in left])[0]
        route.append(city)
        left.remove(city)
    return route


def deposit(tau, route, amount):
    for a, b in zip(route, route[1:] + route[:1]):
        tau[a][b] += amount
        tau[b][a] += amount


def run_aco(wariant="AS", alpha=1, beta=2, rho=0.5, n_ants=20, budget=BUDGET):
    """Zwraca (najlepsza długość, najlepsza trasa, historia po każdej mrówce)."""
    l_nn = nearest_neighbour_length()
    tau0 = 1 / (rho * l_nn) if wariant == "maxmin" else n_ants / l_nn
    tau = [[tau0] * N for _ in range(N)]
    eta = [[0 if a == b else 1 / DIST[a][b] for b in range(N)] for a in range(N)]

    best_route, best_len = None, float("inf")
    history = []

    for _ in range(budget // n_ants):
        weights = [[tau[a][b] ** alpha * eta[a][b] ** beta for b in range(N)]
                   for a in range(N)]
        ants = []
        for _ in range(n_ants):
            route = build_route(weights)
            length = ga.route_length(route)
            ants.append((length, route))
            if length < best_len:
                best_len, best_route = length, route
            history.append(best_len)

        # parowanie
        for a in range(N):
            for b in range(N):
                tau[a][b] *= 1 - rho

        # odkładanie feromonu
        if wariant == "maxmin":
            it_len, it_route = min(ants)
            deposit(tau, it_route, 1 / it_len)          # tylko najlepsza mrówka iteracji
            t_max = 1 / (rho * best_len)
            t_min = t_max / (2 * N)
            tau = [[min(t_max, max(t_min, t)) for t in row] for row in tau]
        else:
            for length, route in ants:                  # wszystkie mrówki
                deposit(tau, route, 1 / length)
            if wariant == "elitarny":                   # premia dla najlepszej trasy
                deposit(tau, best_route, n_ants / 4 / best_len)

    return best_len, best_route, history


def evaluate(algorithm, seeds, opt, step=1):
    """Uruchamia algorytm dla wielu ziaren i liczy statystyki.

    step - ile tras przypada na jeden wpis historii (ACO: 1, GA: 20).
    """
    lengths, hists, first_hit = [], [], []
    start = time.perf_counter()
    for seed in seeds:
        random.seed(seed)
        length, _, hist = algorithm()
        lengths.append(length)
        hists.append(hist)
        hit = next((i + 1 for i, v in enumerate(hist) if v <= opt + 1e-9), None)
        if hit is not None:
            first_hit.append(hit * step)
    stats = {"średnia": np.mean(lengths), "odch. std": np.std(lengths),
             "najlepszy": min(lengths), "najgorszy": max(lengths),
             "% optimum": 100 * len(first_hit) / len(lengths),
             "trasy do opt.": np.mean(first_hit) if first_hit else np.nan,
             "czas [ms]": 1000 * (time.perf_counter() - start) / len(lengths)}
    return stats, np.mean(hists, axis=0)


def ranking(rows):
    return (pd.DataFrame(rows)
            .sort_values(["średnia", "% optimum", "trasy do opt."],
                         ascending=[True, False, True])
            .reset_index(drop=True))


def test_configs(names, opt):
    rows = []
    for name in names:
        stats, _ = evaluate(lambda: run_aco(**CONFIGS[name]), TUNE_SEEDS, opt)
        rows.append({"konfiguracja": name, **CONFIGS[name], **stats})
    print(ranking(rows).round(3).to_string(index=False))


def tune(opt):
    # etap 1: pełna siatka wariant x alpha x beta x rho
    rows = []
    for wariant, alpha, beta, rho in itertools.product(
            ["AS", "elitarny", "maxmin"], [0.5, 1, 2], [1, 2, 3, 5], [0.1, 0.5, 0.9]):
        params = dict(wariant=wariant, alpha=alpha, beta=beta, rho=rho, n_ants=20)
        stats, _ = evaluate(lambda: run_aco(**params), TUNE_SEEDS, opt)
        rows.append({**params, **stats})
    grid = ranking(rows)
    best = grid[["wariant", "alpha", "beta", "rho"]].to_dict("records")[0]

    print("\nEtap 1 - 10 najlepszych z", len(grid), "konfiguracji")
    print(grid.head(10).round(3).to_string(index=False))
    print("\nWpływ pojedynczych parametrów (średnia po wszystkich konfiguracjach)")
    for p in ["wariant", "alpha", "beta", "rho"]:
        print(grid.groupby(p)[["średnia", "% optimum"]].mean().round(3).to_string(), "\n")

    # etap 2: liczba mrówek przy stałym budżecie tras
    rows = []
    for n_ants in [5, 10, 20, 50]:
        stats, _ = evaluate(lambda: run_aco(**best, n_ants=n_ants), TUNE_SEEDS, opt)
        rows.append({"n_ants": n_ants, **stats})
    ants = ranking(rows)
    print("Etap 2 - liczba mrówek")
    print(ants.round(3).to_string(index=False))
    best["n_ants"] = int(ants.iloc[0]["n_ants"])
    grid.to_csv("badania_aco.csv", index=False)
    return best


def compare(best, opt):
    best_ga = dict(selection="elitarna", mutation="wstawienie", p_inv=0.1)  # zwycięzca z ga.py
    algorithms = {
        "ACO (najlepsza)": lambda: run_aco(**best),
        "GA (najlepsza)": lambda: ga.run_ga(**best_ga),
        "ACO bez heurystyki (beta=0)": lambda: run_aco(**{**best, "beta": 0}),
        "ACO bez feromonu (alpha=0)": lambda: run_aco(**{**best, "alpha": 0}),
    }
    rows, hists = [], {}
    for name, alg in algorithms.items():
        step = 20 if name.startswith("GA") else 1
        stats, hist = evaluate(alg, TEST_SEEDS, opt, step)
        rows.append({"algorytm": name, **stats})
        # GA zapisuje historię co pokolenie (20 tras), ACO co mrówkę
        hists[name] = (step * np.arange(1, len(hist) + 1), hist)
    print(f"\nPorównanie ({len(TEST_SEEDS)} niezależnych uruchomień)")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    plt.figure(figsize=(8, 5))
    for name, (xs, ys) in hists.items():
        plt.plot(xs, ys, label=name)
    plt.axhline(opt, color="black", linestyle=":", label=f"optimum = {opt:.3f}")
    plt.xlabel("Liczba ocenionych tras")
    plt.ylabel("Najlepsza dotychczasowa długość (średnia)")
    plt.title("Zbieżność: ACO i GA")
    plt.legend()
    plt.savefig("porownanie_zbieznosci.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=[*CONFIGS, "wszystkie"])
    args = parser.parse_args()
    opt = optimum()
    print(f"Optimum (przegląd zupełny): {opt:.3f}, "
          f"najbliższy sąsiad z Wrocławia: {nearest_neighbour_length():.3f}")

    if args.config:
        test_configs(CONFIGS if args.config == "wszystkie" else [args.config], opt)
    else:
        best = tune(opt)
        print("\nNajlepsze parametry ACO:", best)
        compare(best, opt)
        random.seed(0)
        _, route, _ = run_aco(**best)
        print("Najlepsza trasa:", " -> ".join(ga.CITIES[i] for i in route + route[:1]))
        ga.show_route(route)
