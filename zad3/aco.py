import itertools
import random
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ga

mode = "badania"
conf = {
    "klasyczny":      ("AS",       1, 2, 0.5, 20),
    "elitarny":       ("elitarny", 1, 3, 0.5, 20),
    "maxmin":         ("maxmin",   1, 3, 0.1, 20),
    "zachlanny":      ("AS",       1, 8, 0.5, 20),
    "bez_heurystyki": ("elitarny", 1, 0, 0.1, 20),
    "bez_feromonu":   ("AS",       0, 3, 0.5, 20),
    "szybkie_parow":  ("AS",       2, 2, 0.9, 20),
}

N_ROUT = 1000

N = ga.N
DIST = [[ga.distance(a, b) for b in range(N)] for a in range(N)]


def near_neighbour():
    route = [0]
    while len(route) < N:
        current = route[-1]
        nearest = None
        for city in range(N):
            if city not in route:
                if nearest is None or DIST[current][city] < DIST[current][nearest]:
                    nearest = city
        route.append(nearest)
    return ga.route_length(route)

# builds one route for one ant
def b_route(attractiveness):
    start = random.randrange(N)
    route = [start]
    unvisited = [c for c in range(N) if c != start]

    while unvisited:
        current = route[-1]
        weights = [attractiveness[current][c] for c in unvisited]
        next_city = random.choices(unvisited, weights=weights)[0]
        route.append(next_city)
        unvisited.remove(next_city)
    return route

# put pherom on route after ant pass
def deposit_pheromone(pheromone, route, amount):
    for i in range(N):
        a = route[i]
        b = route[(i + 1) % N]
        pheromone[a][b] += amount
        pheromone[b][a] += amount

# optimzation
def ant_colony(variant, alpha, beta, rho, n_ants, n_routes=N_ROUT):
    if variant == "maxmin":
        init_pherom = 1 / (rho * near_neighbour())
    else:
        init_pherom = n_ants / near_neighbour()

    pheromone = [[init_pherom] * N for _ in range(N)]

    best_route = None
    best_length = float("inf")
    # result hist
    history = []

    for iteration in range(n_routes // n_ants):
        # attr matrix
        attractiveness = [[0] * N for _ in range(N)]
        for a in range(N):
            for b in range(N):
                if a != b:
                    attractiveness[a][b] = pheromone[a][b] ** alpha * (1 / DIST[a][b]) ** beta


        routes = []
        for ant in range(n_ants):
            # ant builds route
            route = b_route(attractiveness)
            length = ga.route_length(route)
            routes.append(route)
            if length < best_length:
                best_length = length
                best_route = route
            #     after each ant
            history.append(best_length)

        # pheromone vapor
        for a in range(N):
            for b in range(N):
                pheromone[a][b] *= 1 - rho


        if variant == "maxmin":

            iteration_best = min(routes, key=ga.route_length)
            deposit_pheromone(pheromone, iteration_best, 1 / ga.route_length(iteration_best))
            # max pher amout
            tau_max = 1 / (rho * best_length)
            tau_min = tau_max / (2 * N)
            for a in range(N):
                for b in range(N):
                    if pheromone[a][b] > tau_max:
                        pheromone[a][b] = tau_max
                    if pheromone[a][b] < tau_min:
                        pheromone[a][b] = tau_min
        else:
            for route in routes:
                deposit_pheromone(pheromone, route, 1 / ga.route_length(route))
            if variant == "elitarny":
                deposit_pheromone(pheromone, best_route, n_ants / 4 / best_length)

    return best_length, best_route, history


#  b force
def find_optimum():
    shortest = float("inf")
    for rest in itertools.permutations(range(1, N)):
        length = ga.route_length([0] + list(rest))
        if length < shortest:
            shortest = length
    return shortest


def statistics(results, histories, optimum, routes_per_entry):
    hit_times = []
    for history in histories:
        for index, length in enumerate(history):
            if length <= optimum + 0.000001:
                hit_times.append((index + 1) * routes_per_entry)
                break

    if hit_times:
        mean_routes = np.mean(hit_times)
    else:
        mean_routes = np.nan

    return {"średnia": np.mean(results),
            "odch. std": np.std(results),
            "najlepszy": min(results),
            "najgorszy": max(results),
            "% optim": 100 * len(hit_times) / len(results),
            "trasy do opt.": mean_routes}


def test_aco(variant, alpha, beta, rho, n_ants, seeds, optimum):
    results = []
    histories = []
    for seed in seeds:
        random.seed(seed)
        length, route, history = ant_colony(variant, alpha, beta, rho, n_ants)
        results.append(length)
        histories.append(history)
    #     each el 1 route - 1 ant
    return statistics(results, histories, optimum, 1), np.mean(histories, axis=0)


def test_ga(seeds, optimum):
    results = []
    histories = []
    for seed in seeds:
        random.seed(seed)
        length, route, history = ga.run_ga("elitarna", "wstawienie", 0.1)
        results.append(length)
        histories.append(history)
    return statistics(results, histories, optimum, 20), np.mean(histories, axis=0)


def sort_results(rows):
    table = pd.DataFrame(rows)
    return table.sort_values(["średnia", "% optim", "trasy do opt."],
                              ascending=[True, False, True])


def test_configs(optimum):
    rows = []
    for name in conf:
        variant, alpha, beta, rho, ants = conf[name]
        result, history = test_aco(variant, alpha, beta, rho, ants, range(20), optimum)
        result["konfiguracja"] = name
        rows.append(result)
    print(sort_results(rows).round(3).to_string(index=False))


def tune_parameters(optimum):
    rows = []
    for variant in ["AS", "elitarny", "maxmin"]:
        for alpha in [0.5, 1, 2]:
            for beta in [1, 2, 3, 5]:
                for rho in [0.1, 0.5, 0.9]:
                    result, history = test_aco(variant, alpha, beta, rho, 20, range(20), optimum)
                    result["wariant"] = variant
                    result["alfa"] = alpha
                    result["beta"] = beta
                    result["rho"] = rho
                    rows.append(result)

    table = sort_results(rows)
    table.to_csv("badania_aco.csv", index=False)
    print("\nEtap 1 - 10 najlepszych konfiguracji")
    print(table.head(10).round(3).to_string(index=False))

    print("\nWpływ pojedynczych parametrów")
    for parameter in ["wariant", "alfa", "beta", "rho"]:
        print(table.groupby(parameter)[["średnia", "% optim"]].mean().round(3), "\n")

    best = table.iloc[0]
    variant = best["wariant"]
    alpha = float(best["alfa"])
    beta = int(best["beta"])
    rho = float(best["rho"])

    rows = []
    for ants in [5, 10, 20, 50]:
        result, history = test_aco(variant, alpha, beta, rho, ants, range(20), optimum)
        result["mrówki"] = ants
        rows.append(result)
    table = sort_results(rows)
    print("Etap 2 - liczba mrówek")
    print(table.round(3).to_string(index=False))
    ants = int(table.iloc[0]["mrówki"])

    return variant, alpha, beta, rho, ants


def compare(variant, alpha, beta, rho, ants, optimum):
    seeds = range(1000, 1100)

    aco, history_aco = test_aco(variant, alpha, beta, rho, ants, seeds, optimum)
    genetic, history_ga = test_ga(seeds, optimum)
    no_heuristic, history_no_heuristic = test_aco(variant, alpha, 0, rho, ants, seeds, optimum)
    no_pheromone, history_no_pheromone = test_aco(variant, 0, beta, rho, ants, seeds, optimum)

    names = ["ACO (najlepsza)", "GA (najlepsza)", "ACO beta=0", "ACO alfa=0"]
    table = pd.DataFrame([aco, genetic, no_heuristic, no_pheromone], index=names)
    print("\nPorównanie (100 uruchomień)")
    print(table.round(3).to_string())

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(history_aco) + 1), history_aco, label="ACO (najlepsza)")
    plt.plot(range(20, 20 * len(history_ga) + 1, 20), history_ga, label="GA (najlepsza)")
    plt.plot(range(1, len(history_no_heuristic) + 1), history_no_heuristic, label="ACO beta=0")
    plt.plot(range(1, len(history_no_pheromone) + 1), history_no_pheromone, label="ACO alfa=0")
    plt.axhline(optimum, color="black", linestyle=":", label="optim")
    plt.xlabel("Liczba ocenionych tras")
    plt.ylabel("Najlepsza długość (średnia)")
    plt.title("Zbieżność: ACO i GA")
    plt.legend()
    plt.savefig("porownanie_zbieznosci.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    optim = find_optimum()
    print("Optimum:", round(optim, 3))

    if mode == "test":
        test_configs(optim)
    else:
        variant, alpha, beta, rho, ants = tune_parameters(optim)
        print("\nNajlepsze parametry:", variant, "alfa =", alpha, "beta =", beta,
              "rho =", rho, "mrówki =", ants)
        compare(variant, alpha, beta, rho, ants, optim)

        random.seed(0)
        length, route, history = ant_colony(variant, alpha, beta, rho, ants)
        ga.show_route(route)