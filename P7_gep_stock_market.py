import random

import numpy as np

# ---------- Problem: evolve BUY / SELL trading rules for a stock ----------
HEAD_LEN = 4                              # head length of each gene
TAIL_LEN = HEAD_LEN + 1                   # tail length (max arity 2)
GENE_LEN = HEAD_LEN + TAIL_LEN
FUNCTIONS = {"+": 2, "-": 2, "*": 2, "/": 2}
CONSTANTS = ["0.2", "0.5", "1.0", "2.0"]
INDICATORS = ["PR", "MA5", "MA10", "MOM5"]   # normalised technical indicators
TERMINALS = CONSTANTS + INDICATORS

POP_SIZE = 60
GENERATIONS = 30
P_CROSSOVER = 0.6
P_MUTATION = 0.1
FEE = 0.001                               # 0.1% brokerage per trade
INITIAL_CAPITAL = 100.0
TRAIN_FRACTION = 0.7


def simulate_prices(n_days=150, seed=42):
    """Simulated daily closing prices (random walk with drift and a slow market cycle)."""
    rng = np.random.default_rng(seed)
    drift = 0.0004 + 0.006 * np.sin(np.arange(n_days) / 9.0)
    returns = drift + 0.012 * rng.standard_normal(n_days)
    return np.round(100 * np.cumprod(1 + returns), 2)


def moving_average(x, k):
    return np.array([x[max(0, t - k + 1):t + 1].mean() for t in range(len(x))])


def build_indicators(prices, train_end):
    """Technical indicators, standardised with the mean and std of the training data only."""
    pr = np.concatenate([[0.0], prices[1:] / prices[:-1] - 1])
    raw = {
        "PR": pr,
        "MA5": moving_average(prices, 5),
        "MA10": moving_average(prices, 10),
        "MOM5": np.array([prices[t] - prices[max(0, t - 5)] for t in range(len(prices))]),
    }
    features = {}
    for name, values in raw.items():
        mu, sd = values[:train_end].mean(), values[:train_end].std()
        features[name] = (values - mu) / (sd if sd > 1e-12 else 1.0)
    return features


# ---------- gene: Karva-style head + tail, decoded as a tree ----------
def random_gene():
    head = [random.choice(list(FUNCTIONS) + TERMINALS) for _ in range(HEAD_LEN)]
    tail = [random.choice(TERMINALS) for _ in range(TAIL_LEN)]
    return head + tail


def decode(gene):
    """Breadth-first decoding of the gene into an expression tree [symbol, children]."""
    root = [gene[0], []]
    queue, pos, i = [root], 1, 0
    while i < len(queue):
        node = queue[i]
        i += 1
        for _ in range(FUNCTIONS.get(node[0], 0)):
            child = [gene[pos], []]
            node[1].append(child)
            queue.append(child)
            pos += 1
    return root


def evaluate(node, features, n):
    """Evaluate an expression tree on every day at once (vectorised)."""
    symbol, children = node
    if symbol in FUNCTIONS:
        a = evaluate(children[0], features, n)
        b = evaluate(children[1], features, n)
        if symbol == "+":
            out = a + b
        elif symbol == "-":
            out = a - b
        elif symbol == "*":
            out = a * b
        else:                                   # protected division
            safe = np.abs(b) > 1e-6
            out = np.where(safe, a / np.where(safe, b, 1.0), 1.0)
        return np.clip(out, -1e6, 1e6)
    if symbol in features:
        return features[symbol]
    return np.full(n, float(symbol))


def infix(node):
    symbol, children = node
    if symbol in FUNCTIONS:
        return f"({infix(children[0])} {symbol} {infix(children[1])})"
    return symbol


def trade(buy_rule, sell_rule, prices, start, end):
    """Trade from day `start` to `end`. A signal on day t is executed at day t+1 price."""
    cash, shares, trades = INITIAL_CAPITAL, 0.0, 0
    for t in range(start, end - 1):
        if buy_rule[t] > 0 and sell_rule[t] <= 0 and shares == 0.0:
            shares = cash * (1 - FEE) / prices[t + 1]
            cash = 0.0
            trades += 1
        elif sell_rule[t] > 0 and buy_rule[t] <= 0 and shares > 0.0:
            cash = shares * prices[t + 1] * (1 - FEE)
            shares = 0.0
            trades += 1
    if shares > 0.0:                            # close the position at the end
        cash = shares * prices[end - 1] * (1 - FEE)
        trades += 1
    return cash, trades


def signals(buy_rule, sell_rule):
    """BUY, SELL or WAIT for every day from the two evolved rules."""
    out = np.full(len(buy_rule), "WAIT", dtype=object)
    out[(buy_rule > 0) & (sell_rule <= 0)] = "BUY"
    out[(sell_rule > 0) & (buy_rule <= 0)] = "SELL"
    return out


def rules_from_chromosome(chromosome, features, n):
    buy_gene, sell_gene = chromosome
    buy_rule = np.nan_to_num(evaluate(decode(buy_gene), features, n))
    sell_rule = np.nan_to_num(evaluate(decode(sell_gene), features, n))
    return buy_rule, sell_rule


def fitness(chromosome, features, prices, train_end):
    buy_rule, sell_rule = rules_from_chromosome(chromosome, features, len(prices))
    value, _ = trade(buy_rule, sell_rule, prices, 1, train_end)
    return value


def mutate(gene):
    new = gene[:]
    for i in range(GENE_LEN):
        if random.random() < P_MUTATION:
            new[i] = random.choice(list(FUNCTIONS) + TERMINALS) if i < HEAD_LEN \
                else random.choice(TERMINALS)
    return new


def crossover(c1, c2):
    flat1 = c1[0] + c1[1]
    flat2 = c2[0] + c2[1]
    point = random.randint(1, len(flat1) - 1)
    child = flat1[:point] + flat2[point:]
    return (child[:GENE_LEN], child[GENE_LEN:])


def tournament(population, scores, k=3):
    idx = random.sample(range(len(population)), k)
    return population[max(idx, key=lambda i: scores[i])]


def train_gep(prices, features, train_end):
    population = [(random_gene(), random_gene()) for _ in range(POP_SIZE)]
    best, best_value = None, -1.0

    for gen in range(1, GENERATIONS + 1):
        scores = [fitness(ind, features, prices, train_end) for ind in population]

        top = int(np.argmax(scores))
        if scores[top] > best_value:
            best_value = scores[top]
            best = (population[top][0][:], population[top][1][:])

        # new population: elitism + tournament selection, crossover and mutation
        next_pop = [best]
        while len(next_pop) < POP_SIZE:
            p1 = tournament(population, scores)
            p2 = tournament(population, scores)
            if random.random() < P_CROSSOVER:
                c1, c2 = crossover(p1, p2), crossover(p2, p1)
            else:
                c1, c2 = p1, p2
            next_pop.append((mutate(c1[0]), mutate(c1[1])))
            next_pop.append((mutate(c2[0]), mutate(c2[1])))
        population = next_pop[:POP_SIZE]

        if gen % 5 == 0 or gen == 1:
            print(f"Generation {gen:02d}: best training value = {best_value:.2f}")

    return best, best_value


if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)

    prices = simulate_prices(n_days=150, seed=42)
    train_end = int(len(prices) * TRAIN_FRACTION)
    features = build_indicators(prices, train_end)

    print("GENE EXPRESSION PROGRAMMING - STOCK MARKET ANALYSIS\n")
    print(f"Price series: {len(prices)} simulated trading days "
          f"(training {train_end}, testing {len(prices) - train_end})")
    print(f"Initial capital: {INITIAL_CAPITAL:.2f} | Brokerage: {FEE * 100:.1f}% per trade")
    print(f"Population: {POP_SIZE} | Generations: {GENERATIONS} | Gene length: {GENE_LEN}\n")
    print("Evolving trading rules on training data...")

    best_chrom, best_train = train_gep(prices, features, train_end)
    buy_rule, sell_rule = rules_from_chromosome(best_chrom, features, len(prices))

    # out-of-sample test: new capital from the first test day
    gep_final, gep_trades = trade(buy_rule, sell_rule, prices, train_end, len(prices))
    bh_shares = INITIAL_CAPITAL * (1 - FEE) / prices[train_end]
    bh_final = bh_shares * prices[-1] * (1 - FEE)
    sig = signals(buy_rule, sell_rule)[train_end:len(prices) - 1]

    print("\n--- Evolved Trading Rules ---")
    print(f"BUY  rule: {infix(decode(best_chrom[0]))}")
    print(f"SELL rule: {infix(decode(best_chrom[1]))}")
    print("\n--- Out-of-sample Test Results ---")
    print(f"Buy & Hold final value : {bh_final:.2f} ({bh_final - INITIAL_CAPITAL:.2f}%)")
    print(f"GEP strategy final value: {gep_final:.2f} ({gep_final - INITIAL_CAPITAL:.2f}%)")
    print(f"Trades executed (GEP)  : {gep_trades}")
    print(f"Test-day signals       : BUY={int(np.sum(sig == 'BUY'))} "
          f"SELL={int(np.sum(sig == 'SELL'))} WAIT={int(np.sum(sig == 'WAIT'))}")
    print(f"Signal for next session: {signals(buy_rule, sell_rule)[-1]} "
          f"(from day {len(prices) - 1} indicators)")
