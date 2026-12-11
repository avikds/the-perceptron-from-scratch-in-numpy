"""
The Perceptron from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""The Perceptron from Scratch in NumPy (Rosenblatt, 1958).

Story: build the photoperceptron (a 20 x 20 retina, A-units wired to it at random, two
response units), check the paper's P_a and P_c on it, compare the alpha and gamma
reinforcement systems, and then run the learning experiment: marks on the left of the
retina against marks on the right, with accuracy traced against the number of stimuli
shown and the number of A-units. The last section compares the result with the
error-correction rule from Rosenblatt's later work. Takes well under a minute on a CPU.
"""
import math
import numpy as np


def make_marks(n, side, rng, size=20, height=8, width=4):
    """n stimuli for a size x size retina, each a height x width block of lit S-points in the left (side=0)
    or right (side=1) half, at a random position. Returns an int array (n, size * size) of 0s and 1s."""
    half = size // 2
    tops = rng.integers(0, size - height + 1, n)
    lefts = rng.integers(0, half - width + 1, n) + side * half
    out = np.zeros((n, size, size), dtype=np.int64)
    for k in range(n):
        out[k, tops[k]:tops[k] + height, lefts[k]:lefts[k] + width] = 1
    return out.reshape(n, size * size)


def random_points(n, n_lit, rng, n_s=400):
    """n stimuli of the paper's "ideal environment": n_lit lit S-points at random places."""
    out = np.zeros((n, n_s), dtype=np.int64)
    for k in range(n):
        out[k, rng.permutation(n_s)[:n_lit]] = 1
    return out


def show_mark(stimulus, size=20):
    for row in stimulus.reshape(size, size):
        print("      " + "".join("#" if v else "." for v in row))


def main():
    X, Y, THETA = 10, 5, 3

    # ---- 1. The machine: P_a and P_c ----
    rng = np.random.default_rng(0)
    print("[1] a left mark on the 20 x 20 retina (32 of 400 S-points lit)")
    show_mark(make_marks(1, 0, rng)[0])
    C = wire_a_units(4000, 400, X, Y, rng)
    print(f"\n    4000 A-units, each with {X} excitatory and {Y} inhibitory origin points, threshold {THETA}")
    print("    P_a, the share of A-units switched on by random points lighting a proportion R of the retina:")
    for R in (0.05, 0.1, 0.2, 0.3, 0.5):
        measured = a_activity(C, random_points(50, int(R * 400), rng), THETA).mean()
        print(f"      R = {R:<4}  measured {measured:.4f}   formula {p_a_theory(R, X, Y, THETA):.4f}")
    left, right = a_activity(C, make_marks(200, 0, rng), THETA), a_activity(C, make_marks(200, 1, rng), THETA)
    p_a = float(left.mean())
    p_c11, p_c12 = overlap_p_c(left, left), overlap_p_c(left, right)
    print(f"    marks: P_a = {p_a:.3f} (formula at R = 0.08: {p_a_theory(0.08, X, Y, THETA):.3f})")
    print(f"    P_c between two left marks = {p_c11:.3f}, between a left and a right mark = {p_c12:.3f}")
    print(f"    the paper's condition P_c12 < P_a < P_c11 holds: {p_c12 < p_a < p_c11}")

    # ---- 2. Alpha against gamma when one response is trained more often ----
    print("\n[2] 300 A-units, 100 left marks but only 20 right marks in the learning series (10 machines)")
    print("    share of new marks answered correctly:   left    right")
    scores = {}
    for m in range(10):
        rng = np.random.default_rng(100 + m)
        C = wire_a_units(300, 400, X, Y, rng)
        source = np.arange(300) % 2
        A_train = a_activity(C, np.concatenate([make_marks(100, 0, rng), make_marks(20, 1, rng)]), THETA)
        labels = np.repeat([0, 1], [100, 20])
        A_left, A_right = a_activity(C, make_marks(200, 0, rng), THETA), a_activity(C, make_marks(200, 1, rng), THETA)
        for rule in ("alpha", "gamma"):
            V = train_forced(A_train, labels, source, rule)
            for system in ("sum", "mean"):
                got = scores.setdefault((rule, system), [[], [], []])
                got[0].append(p_correct(V, A_left, np.zeros(200, dtype=int), source, system))
                got[1].append(p_correct(V, A_right, np.ones(200, dtype=int), source, system))
                got[2].append([V[source == 0].sum(), V[source == 1].sum()])
    for (rule, system), got in scores.items():
        print(f"      {rule:<5} system, {system:<4} discrimination     {np.mean(got[0]):.3f}   {np.mean(got[1]):.3f}")
    for rule in ("alpha", "gamma"):
        totals = np.mean(scores[(rule, "sum")][2], axis=0)
        print(f"    total value of the two source-sets after training, {rule}: {totals[0]:.0f} and {totals[1]:.0f}")

    # ---- 3. Learning curves ----
    n_list = [1, 3, 10, 30, 100, 300]
    print("\n[3] learning curves, alpha system, sum discrimination (mean of 10 machines)")
    print("    reach = 1 - (1 - P_a)^(N_A / 2): the chance that a mark switches on at least one A-unit of the correct source-set")
    print("    P_g, new marks       n = " + "".join(f"{n:>7}" for n in n_list) + "    reach")
    curves = {}
    for n_a in (10, 30, 100, 300, 1000):
        curves[n_a] = learning_curve(n_a, n_list, "alpha", "sum", n_nets=10, seed=0)
        reach = 1 - (1 - p_a) ** (n_a // 2)
        print(f"      N_A = {n_a:<5}            " + "".join(f"{p:>7.3f}" for p in curves[n_a]["p_g"]) + f"    {reach:.3f}")
    print("    P_r, the marks of the learning series")
    for n_a in (100, 1000):
        print(f"      N_A = {n_a:<5}            " + "".join(f"{p:>7.3f}" for p in curves[n_a]["p_r"]))
    gamma = learning_curve(100, n_list, "gamma", "sum", n_nets=10, seed=0)
    print("    P_g, gamma system\n      N_A = 100              " + "".join(f"{p:>7.3f}" for p in gamma["p_g"]))

    # ---- 4. The ideal environment: random stimuli, arbitrary responses ----
    print("\n[4] ideal environment: random points (R = 0.08), responses assigned arbitrarily, 1000 A-units (5 machines)")
    print("                         n = " + "".join(f"{n:>7}" for n in n_list))
    p_r, p_g = np.zeros(len(n_list)), np.zeros(len(n_list))
    for m in range(5):
        rng = np.random.default_rng(200 + m)
        C = wire_a_units(1000, 400, X, Y, rng)
        source = np.arange(1000) % 2
        A_test = a_activity(C, random_points(400, 32, rng), THETA)
        for k, n in enumerate(n_list):
            A_train = a_activity(C, random_points(2 * n, 32, rng), THETA)
            labels = np.repeat([0, 1], n)
            V = train_forced(A_train, labels, source, "alpha")
            p_r[k] += p_correct(V, A_train, labels, source) / 5
            p_g[k] += p_correct(V, A_test, np.repeat([0, 1], 200), source) / 5
    print("      P_r (same stimuli)     " + "".join(f"{p:>7.3f}" for p in p_r))
    print("      P_g (new stimuli)      " + "".join(f"{p:>7.3f}" for p in p_g))

    # ---- 5. Later work: error correction ----
    print("\n[5] later work (not in the 1958 paper): error correction, 100 left + 100 right marks (10 machines)")
    print("                                   forced alpha   forced gamma   error correction, 10 passes")
    for n_a in (30, 100, 300):
        got = {"alpha": [], "gamma": [], "ec": [], "ec_r": [], "alpha_r": []}
        for m in range(10):
            rng = np.random.default_rng(300 + m)
            C = wire_a_units(n_a, 400, X, Y, rng)
            source = np.arange(n_a) % 2
            train = np.concatenate([make_marks(100, 0, rng), make_marks(100, 1, rng)])
            labels = np.repeat([0, 1], 100)
            order = rng.permutation(200)
            A_train, labels = a_activity(C, train[order], THETA), labels[order]
            A_test = a_activity(C, np.concatenate([make_marks(200, 0, rng), make_marks(200, 1, rng)]), THETA)
            test_labels = np.repeat([0, 1], 200)
            for rule in ("alpha", "gamma"):
                got[rule].append(p_correct(train_forced(A_train, labels, source, rule), A_test, test_labels, source))
            V, mistakes = train_error_correction(A_train, labels, source, epochs=10)
            got["ec"].append(p_correct(V, A_test, test_labels, source))
            got["ec_r"].append(p_correct(V, A_train, labels, source))
            got["alpha_r"].append(p_correct(train_forced(A_train, labels, source, "alpha"), A_train, labels, source))
        print(f"      N_A = {n_a:<4} P_g (new marks)      {np.mean(got['alpha']):.3f}          {np.mean(got['gamma']):.3f}          {np.mean(got['ec']):.3f}")
        print(f"                 P_r (same marks)     {np.mean(got['alpha_r']):.3f}                         {np.mean(got['ec_r']):.3f}")


if __name__ == "__main__":
    main()

