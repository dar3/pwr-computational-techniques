import math
import random
import numpy as np
import pandas as pd
import aco
import ga

# benchmarki dla tsp
instances = {"eil51": 426, "berlin52": 7542}
n_runs = 10

def load_instance(name):
    xs = []
    ys = []
    with open(name + ".tsp") as file:
        for line in file:
            parts = line.split()
            if parts and parts[0].isdigit():
                xs.append(float(parts[1]))
                ys.append(float(parts[2]))
    return xs, ys


def tsplib_distance(a, b):
    d = math.sqrt((ga.x[a] - ga.x[b]) ** 2 + (ga.y[a] - ga.y[b]) ** 2)
    return int(d + 0.5)


def set_instance(name):
    ga.x, ga.y = load_instance(name)
    ga.N = len(ga.x)
    ga.distance = tsplib_distance
    aco.N = ga.N
    aco.DIST = [[ga.distance(a, b) for b in range(ga.N)] for a in range(ga.N)]


def summarize(instance, algorithm, n_routes, results, optimum):
    return {"instancja": instance,
            "tras": n_routes,
            "algorytm": algorithm,
            "optim": optimum,
            "najlepszy": min(results),
            "średnia": np.mean(results),
            "błąd średni [%]": 100 * (np.mean(results) - optimum) / optimum}


if __name__ == "__main__":
    rows = []
    for name in instances:
        optimum = instances[name]
        set_instance(name)

        for n_routes, pop_size, n_generations in [(1000, 20, 50), (20000, 50, 400)]:
            results_ga = []
            results_aco_beta1 = []
            results_aco_beta5 = []

            for seed in range(n_runs):
                random.seed(seed)
                length, route, history = ga.run_ga("elitarna", "wstawienie", 0.1, pop_size, n_generations)
                results_ga.append(length)

                random.seed(seed)
                length, route, history = aco.ant_colony("elitarny", 1, 1, 0.1, 20, n_routes)
                results_aco_beta1.append(length)

                random.seed(seed)
                length, route, history = aco.ant_colony("elitarny", 1, 5, 0.1, 20, n_routes)
                results_aco_beta5.append(length)

            rows.append(summarize(name, "GA", n_routes, results_ga, optimum))
            rows.append(summarize(name, "ACO beta=1", n_routes, results_aco_beta1, optimum))
            rows.append(summarize(name, "ACO beta=5", n_routes, results_aco_beta5, optimum))
            print("gotowe:", name, n_routes, flush=True)

    table = pd.DataFrame(rows)
    print(table.round(1).to_string(index=False))
    table.to_csv("wyniki_benchmark.csv", index=False)