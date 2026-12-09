import random
import time
import aco
import benchmark
import ga

N_RUNS = 3


def measure(n_routes, pop_size, n_generations, beta):
    time_ga = 0
    time_aco = 0
    for seed in range(N_RUNS):
        random.seed(seed)
        start = time.perf_counter()
        ga.run_ga("elitarna", "wstawienie", 0.1, pop_size, n_generations)
        time_ga += time.perf_counter() - start

        random.seed(seed)
        start = time.perf_counter()
        aco.ant_colony("elitarny", 1, beta, 0.1, 20, n_routes)
        time_aco += time.perf_counter() - start
    return time_ga / N_RUNS, time_aco / N_RUNS


def show(name, n_routes, pop_size, n_generations, beta):
    time_ga, time_aco = measure(n_routes, pop_size, n_generations, beta)
    print(f"{name:10} tras={n_routes:6}  GA: {time_ga:8.3f} s   ACO: {time_aco:8.3f} s",
          flush=True)


if __name__ == "__main__":
    show("10 miast", 1000, 20, 50, 1)
    for name in benchmark.instances:
        benchmark.set_instance(name)
        show(name, 1000, 20, 50, 5)
        show(name, 20000, 50, 400, 5)
