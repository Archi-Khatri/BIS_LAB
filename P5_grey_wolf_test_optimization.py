import numpy as np

# ---------- Problem: smallest/fastest test suite covering all requirements ----------
TEST_CASES = ["TC0", "TC1", "TC2", "TC3", "TC4", "TC5", "TC6", "TC7", "TC8", "TC9"]
EXEC_TIME = [5, 4, 8, 3, 6, 7, 5, 2, 6, 4]           # execution time (minutes) per test case

# COVERAGE[t][r] = 1 if test case t covers requirement r  (requirements R0 .. R7)
COVERAGE = np.array([
    [1, 1, 0, 0, 0, 0, 0, 0],   # TC0
    [0, 1, 1, 0, 0, 0, 0, 0],   # TC1
    [1, 0, 1, 1, 0, 0, 0, 0],   # TC2
    [0, 0, 0, 1, 1, 0, 0, 0],   # TC3
    [0, 0, 0, 0, 1, 1, 0, 0],   # TC4
    [1, 1, 1, 0, 0, 0, 0, 0],   # TC5
    [0, 0, 1, 1, 1, 0, 0, 0],   # TC6
    [0, 0, 0, 0, 0, 1, 1, 0],   # TC7
    [0, 0, 0, 0, 0, 0, 1, 1],   # TC8
    [1, 0, 0, 0, 0, 0, 0, 1],   # TC9
])


class BinaryGreyWolfOptimizer:
    def __init__(self, coverage, exec_time, n_wolves=10, max_iter=60, w_cov=0.8, w_time=0.2):
        self.coverage = coverage
        self.exec_time = np.array(exec_time, dtype=float)
        self.n_tests, self.n_reqs = coverage.shape
        self.total_time = self.exec_time.sum()
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.w_cov = w_cov
        self.w_time = w_time

    def to_binary(self, position):
        """Wolf position in [0, 1]^n -> binary test suite (1 = test case selected)."""
        return (position >= 0.5).astype(int)

    def fitness(self, bits):
        """Fitness = weighted requirement coverage + weighted execution-time saving."""
        selected = np.where(bits == 1)[0]
        if len(selected) == 0:
            return 0.0
        covered = np.any(self.coverage[selected] == 1, axis=0)
        coverage_ratio = covered.sum() / self.n_reqs
        time_saved = 1.0 - self.exec_time[selected].sum() / self.total_time
        return self.w_cov * coverage_ratio + self.w_time * time_saved

    def optimize(self):
        # Step 1-2: initialise the wolf pack randomly
        X = np.random.rand(self.n_wolves, self.n_tests)
        fit = np.array([self.fitness(self.to_binary(x)) for x in X])

        # Step 3-4: alpha, beta and delta = the three best wolves
        leaders = sorted(((fit[i], X[i].copy()) for i in range(self.n_wolves)),
                         key=lambda item: item[0], reverse=True)[:3]

        # Step 5-9: repeat until the stopping condition
        for t in range(self.max_iter):
            a = 2 - 2 * t / self.max_iter          # decreases linearly from 2 to 0
            for i in range(self.n_wolves):
                # the remaining (omega) wolves move towards alpha, beta and delta
                new_pos = np.zeros(self.n_tests)
                for _, leader in leaders:
                    A = 2 * a * np.random.rand(self.n_tests) - a
                    C = 2 * np.random.rand(self.n_tests)
                    D = np.abs(C * leader - X[i])
                    new_pos += leader - A * D
                X[i] = np.clip(new_pos / 3.0, 0.0, 1.0)

            # Step 7-8: evaluate new positions and update alpha, beta, delta
            fit = np.array([self.fitness(self.to_binary(x)) for x in X])
            pool = leaders + [(fit[i], X[i].copy()) for i in range(self.n_wolves)]
            leaders = sorted(pool, key=lambda item: item[0], reverse=True)[:3]

            if (t + 1) % 10 == 0 or t == 0:
                print(f"Iteration {t + 1:02d}: alpha fitness = {leaders[0][0]:.4f}")

        # Step 10: best solution = alpha wolf
        best_fit, best_pos = leaders[0]
        return self.to_binary(best_pos), best_fit


if __name__ == "__main__":
    np.random.seed(42)

    print("GREY WOLF OPTIMIZER - SOFTWARE TEST CASE OPTIMIZATION\n")
    print(f"Test cases: {len(TEST_CASES)} | Requirements: {COVERAGE.shape[1]} | "
          f"Total execution time: {sum(EXEC_TIME)} min\n")
    print("Running Binary Grey Wolf Optimizer...\n")

    optimizer = BinaryGreyWolfOptimizer(COVERAGE, EXEC_TIME, n_wolves=20, max_iter=60,
                                        w_cov=0.8, w_time=0.2)
    best_suite, best_fitness = optimizer.optimize()

    selected = np.where(best_suite == 1)[0]
    covered = np.any(COVERAGE[selected] == 1, axis=0)
    coverage_pct = covered.sum() / COVERAGE.shape[1] * 100
    run_time = int(np.sum(np.array(EXEC_TIME)[selected]))

    print("\n--- Optimal Test Suite ---")
    print(f"Optimal binary vector : {best_suite.tolist()}")
    print(f"Selected test cases   : {[TEST_CASES[i] for i in selected]}")
    print(f"Requirement coverage  : {coverage_pct:.1f}%")
    print(f"Execution time        : {run_time} min (down from {sum(EXEC_TIME)} min)")
    print(f"Best fitness score    : {best_fitness:.4f}")
