import numpy as np

#Фирмы и периоды
n = 4
T = 3

p = 500.0
ro = 0.95
delta = 1.7
eta = 1000
eps = 1000
alpha = 1.8
beta = 1
gamma = 0.5

eta_v = [100000.0, 100000, 100000, 100000]
c_0 = [100, 100, 100, 100]
pi = [
    [0.0, 800, 800, 800],
    [800, 0.0, 800, 800],
    [900, 900, 0.0, 900],
    [1100, 1100, 1100, 0]
]


def binPow(base, exp):
    if exp == 0:
        return 1.0
    if exp < 0:
        return 1.0 / binPow(base, -exp)
    result = 1.0
    while exp > 0:
        if exp & 1:
            result *= base
        base *= base
        exp >>= 1
    return result


def main():
    J = [0.0] * n
    u = [[0.0] * (T + 1) for _ in range(n)]
    y = [[0.0] * (T + 1) for _ in range(n)]
    phi = [[0.0] * (T + 1) for _ in range(n)]
    c = [[0.0] * (T + 1) for _ in range(n)]

    g = [[[0] * (T + 1) for _ in range(n)] for _ in range(n)]

    for i in range(n):
        c[i][0] = c_0[i]

    maxIters = 1000
    tol = 1e-10
    lambdaY = 0.3

    converged = False

    for iter_num in range(maxIters):
        for i in range(n):
            c[i][0] = c_0[i]

        for t in range(T):
            for i in range(n):
                c_temp = 0.0
                for j in range(n):
                    if j != i:
                        c_temp += (beta * g[i][j][t] * g[j][i][t] + gamma * (1 - g[i][j][t] * g[j][i][t])) * y[j][t]
                c[i][t + 1] = delta * c[i][t] - alpha * y[i][t] - c_temp

        for t in range(T):
            for i in range(n):
                c_sum_other = 0.0
                for j in range(n):
                    if j != i:
                        c_sum_other += c[j][t]
                u[i][t] = max(0.0, (p - (n + 1) * c[i][t] + c_sum_other) / (n + 1))

        for i in range(n):
            phi[i][T] = -binPow(ro, T) * eta
            for t in range(T - 1, -1, -1):
                phi[i][t] = -binPow(ro, t) * u[i][t] + delta * phi[i][t + 1]

        maxDeltaY = 0.0
        for i in range(n):
            for t in range(T):
                old = y[i][t]
                target = 0.0
                if eps != 0.0:
                    denom = binPow(ro, t) * eps
                    if denom != 0.0:
                        target = (-alpha / denom) * phi[i][t + 1]
                y[i][t] = (1.0 - lambdaY) * old + lambdaY * target
                diff = abs(y[i][t] - old)
                if diff > maxDeltaY:
                    maxDeltaY = diff
            y[i][T] = 0.0

        g_changed = False
        for t in range(T):
            roPowT = binPow(ro, t)
            for i in range(n):
                for j in range(n):
                    if i == j:
                        if g[i][j][t] != 0:
                            g[i][j][t] = 0
                            g_changed = True
                        continue
                    rhs = (-1.0 / roPowT) * (beta - gamma) * y[j][t] * phi[i][t + 1]
                    old_g = g[i][j][t]
                    g[i][j][t] = 1 if pi[i][j] < rhs else 0
                    if g[i][j][t] != old_g:
                        g_changed = True

        if maxDeltaY < tol and not g_changed:
            converged = True
            break

    for i in range(n):
        J_temp = 0.0
        for t in range(T):
            sum_u = 0.0
            for j in range(n):
                sum_u += u[j][t]
            sum_pi = 0.0
            for j in range(n):
                if i != j:
                    sum_pi += pi[i][j] * g[i][j][t] * g[j][i][t]
            yt = y[i][t]
            term = (p - c[i][t] - sum_u) * u[i][t] - eps * yt * yt / 2.0 - sum_pi
            J_temp += binPow(ro, t) * term
        J[i] = J_temp + binPow(ro, T) * (eta_v[i] - eta * c[i][T])

    for i in range(n):
        print(f"Фирма {i + 1}")

        for t in range(T + 1):
            print(f"u{i + 1}({t}) = {u[i][t]:.5f}")
        print()

        for t in range(T + 1):
            print(f"y{i + 1}({t}) = {y[i][t]:.5f}")

        print(f"J_{i + 1} = {J[i]:.5f}\n\n")




    for t in range(T + 1):
        print(f"\nПЕРИОД t = {t}:")
        print("-" * 50)
# Заголовок таблицы
        print("     ", end="")
        for j in range(n):
            print(f" Ф{j + 1} ", end="")
        print()

        # Матрица связей
        for i in range(n):
            print(f"Ф{i + 1} |", end="")
            for j in range(n):
                # Фактическая связь (двусторонняя)
                actual_link = 1 if (g[i][j][t] == 1 and g[j][i][t] == 1) else 0
                if i == j:
                    print(f"  0 ", end="")
                else:
                    # Разные символы для разных типов связей
                    if actual_link == 1:
                        print(f"  1 ", end="")  # Есть связь
                    elif g[i][j][t] == 1:
                        print(f"  1 ", end="")  # Предложение от i к j
                    elif g[j][i][t] == 1:
                        print(f"  1 ", end="")  # Предложение от j к i
                    else:
                        print(f"  0 ", end="")  # Нет связи
            print()

        # Статистика по связям
        total_proposals = sum(g[i][j][t] for i in range(n) for j in range(n) if i != j)
        total_actual = sum(1 for i in range(n) for j in range(i + 1, n)
                           if g[i][j][t] == 1 and g[j][i][t] == 1)
        print(f"\nСтатистика: {total_proposals} предложений, {total_actual} взаимных связей")


if __name__ == "__main__":
    main()