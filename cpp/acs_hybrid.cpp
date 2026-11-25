// Compiled solvers for the pre-registered study (bench/prereg/PROTOCOL.md).
//
// Our own code. It includes the headers of, and links against, the
// unmodified sources of Lloyd & Amos's ACS (github.com/huwlloyd-mmu/sudoku_acs,
// commit 5181658), which are fetched and compiled outside this repository by
// cpp/build.sh; none of their code is copied here.
//
// Usage: acs_hybrid MODE CAP_SECONDS SEED [LUBY_UNIT] < puzzle
//   puzzle on stdin: n, then n*n integers (0 = blank), whitespace separated.
//   MODE:
//     acs          their SudokuAntSystem::Solve, unmodified (seeds itself
//                  from std::random_device, so SEED is ignored)
//     guided       pheromone-guided Luby restarts of a propagating DFS with
//                  equal-time colony slices (the hybrid)
//     interleaved  the control: same, but uniformly random value order
//     colony       our re-implemented colony alone (validation only)
//     dfs          DFS, ascending value order, no cutoff (validation only)
//     count        number of solutions, up to LUBY_UNIT (validation only)
// Prints one JSON object on stdout.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "board.h"
#include "sudokuantsystem.h"

namespace {

using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

// i-th (1-based) term of the Luby sequence 1,1,2,1,1,2,4,...
long long luby(long long i) {
    int k = 1;
    while ((1LL << k) - 1 < i) ++k;
    while ((1LL << k) - 1 != i) {
        i -= (1LL << (k - 1)) - 1;
        k = 1;
        while ((1LL << k) - 1 < i) ++k;
    }
    return 1LL << (k - 1);
}

// Candidate digits (0-based) of a cell, ascending.
void candidates(const Board& b, int cell, int n, std::vector<int>& out) {
    out.clear();
    const ValueSet& v = b.GetCell(cell);
    for (int k = 0; k < n; ++k)
        if (v.Contains(uint64_t(1) << k)) out.push_back(k);
}

bool is_valid_full(const Board& b, int n) {
    int box = int(std::lround(std::sqrt(double(n))));
    std::vector<uint64_t> rows(n, 0), cols(n, 0), boxes(n, 0);
    for (int i = 0; i < n * n; ++i) {
        const ValueSet& v = b.GetCell(i);
        if (v.Empty() || !v.Fixed()) return false;
        uint64_t bit = uint64_t(1) << v.Index();
        int r = i / n, c = i % n, x = (r / box) * box + c / box;
        if ((rows[r] | cols[c] | boxes[x]) & bit) return false;
        rows[r] |= bit;
        cols[c] |= bit;
        boxes[x] |= bit;
    }
    return true;
}

// Their Board for any supported size: an all-blank board, then SetCell for
// every given, which is what their string constructor does.
Board* make_board(const std::vector<int>& cells, int n) {
    Board* b = new Board(std::string(size_t(n) * n, '.'));
    for (int i = 0; i < n * n; ++i)
        if (cells[i] > 0) b->SetCell(i, ValueSet(n, uint64_t(1) << (cells[i] - 1)));
    return b;
}

// ------------------------------------------------------------------ colony
// Re-implementation of the cycle of their SudokuAntSystem::Solve, sliceable
// and with readable pheromone. Uses their Board for state and propagation.
struct Colony {
    int n, c, ants = 10;
    float q0 = 0.9f, rho = 0.9f, evap = 0.005f, tau0;
    std::vector<float> tau;
    std::mt19937& rng;
    std::uniform_real_distribution<float> unif{0.0f, 1.0f};
    Board best;
    float best_pher = 0.0f;
    long long cycles = 0;
    std::vector<int> cand;
    std::vector<float> cum;

    Colony(int n_, std::mt19937& r) : n(n_), c(n_ * n_), rng(r) {
        tau0 = 1.0f / float(c);
        tau.assign(size_t(c) * n, tau0);
    }

    // One cycle. Returns 1 if the cycle's best ant completed a valid grid
    // (copied to *out), 0 otherwise, -1 if the deadline passed mid-cycle.
    int cycle(const Board& base, Clock::time_point deadline, Board* out) {
        std::vector<Board> sol(ants);
        std::vector<int> pos(ants), fail(ants, 0);
        std::uniform_int_distribution<int> start(0, c - 1);
        for (int a = 0; a < ants; ++a) {
            sol[a].Copy(base);
            pos[a] = start(rng);
        }
        for (int step = 0; step < c; ++step) {
            if ((step & 63) == 0 && Clock::now() > deadline) return -1;
            for (int a = 0; a < ants; ++a) {
                int cell = pos[a];
                const ValueSet& v = sol[a].GetCell(cell);
                if (v.Empty()) {
                    ++fail[a];
                } else if (!v.Fixed()) {
                    candidates(sol[a], cell, n, cand);
                    const float* t = &tau[size_t(cell) * n];
                    int pick = -1;
                    if (unif(rng) > q0) {  // greedy, as in their code
                        float bt = -1.0f;
                        for (int k : cand)
                            if (t[k] > bt) bt = t[k], pick = k;
                    } else {  // pheromone roulette
                        float tot = 0.0f;
                        cum.clear();
                        for (int k : cand) cum.push_back(tot += t[k]);
                        float x = tot * unif(rng);
                        for (size_t j = 0; j < cand.size(); ++j)
                            if (cum[j] > x) {
                                pick = cand[j];
                                break;
                            }
                    }
                    if (pick >= 0) {
                        sol[a].SetCell(cell, ValueSet(n, uint64_t(1) << pick));
                        float& tp = tau[size_t(cell) * n + pick];
                        tp = tp * 0.9f + tau0 * 0.1f;
                    }
                }
                pos[a] = cell + 1 == c ? 0 : cell + 1;
            }
        }
        ++cycles;
        int ib = 0, bv = 0;
        for (int a = 0; a < ants; ++a)
            if (c - fail[a] > bv) bv = c - fail[a], ib = a;
        float add = float(c) / float(c - bv);  // +inf when bv == c
        int solved = 0;
        if (add > best_pher) {
            best.Copy(sol[ib]);
            best_pher = add;
            if (bv == c && is_valid_full(sol[ib], n)) {
                out->Copy(sol[ib]);
                solved = 1;
            }
        }
        for (int i = 0; i < c; ++i) {
            const ValueSet& v = best.GetCell(i);
            if (!v.Empty() && v.Fixed()) {
                float& tp = tau[size_t(i) * n + v.Index()];
                tp = tp * (1.0f - rho) + rho * best_pher;
            }
        }
        best_pher *= 1.0f - evap;
        return solved;
    }
};

// --------------------------------------------------------------------- DFS
enum Status { SOLVED, EXHAUSTED, CUTOFF, TIMEOUT };

struct Dfs {
    int n, c;
    long long nodes = 0, limit = -1, count = 0, count_limit = 1;
    Clock::time_point deadline;
    std::mt19937* rng = nullptr;
    const std::vector<float>* tau = nullptr;  // guided order if set
    bool random_order = false;
    Board found;
    std::uniform_real_distribution<double> unif{0.0, 1.0};

    // 1 = done (solution found / count reached), 0 = subtree finished,
    // -1 = cutoff, -2 = timeout.
    int search(const Board& bd) {
        if (bd.InfeasibleCellCount() > 0) return 0;
        int best = -1, bc = n + 1;
        for (int i = 0; i < c; ++i) {
            const ValueSet& v = bd.GetCell(i);
            if (v.Empty()) return 0;
            if (!v.Fixed()) {
                int k = v.Count();
                if (k < bc) bc = k, best = i;
            }
        }
        if (best < 0) {
            if (!is_valid_full(bd, n)) return 0;
            if (++count >= count_limit) {
                found.Copy(bd);
                return 1;
            }
            return 0;
        }
        std::vector<int> vals;
        candidates(bd, best, n, vals);
        if (tau != nullptr) {  // Efraimidis-Spirakis: keys -log(1-u)/tau
            std::vector<std::pair<double, int>> keyed;
            for (int k : vals)
                keyed.push_back({-std::log(1.0 - unif(*rng)) / (*tau)[size_t(best) * n + k], k});
            std::sort(keyed.begin(), keyed.end());
            for (size_t j = 0; j < vals.size(); ++j) vals[j] = keyed[j].second;
        } else if (random_order) {
            std::shuffle(vals.begin(), vals.end(), *rng);
        }
        for (int k : vals) {
            ++nodes;
            if (nodes % 64 == 0) {
                if (Clock::now() > deadline) return -2;
                if (limit >= 0 && nodes > limit) return -1;
            }
            Board child(bd);
            child.SetCell(best, ValueSet(n, uint64_t(1) << k));
            int r = search(child);
            if (r != 0) return r;
        }
        return 0;
    }
};

void print_grid(const Board* b, int n) {
    if (b == nullptr) {
        std::printf("null");
        return;
    }
    std::printf("[");
    for (int i = 0; i < n * n; ++i) std::printf(i ? ",%d" : "%d", b->GetCell(i).Index() + 1);
    std::printf("]");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODE CAP SEED [LUBY_UNIT] < puzzle\n", argv[0]);
        return 2;
    }
    std::string mode = argv[1];
    double cap = std::atof(argv[2]);
    unsigned seed = unsigned(std::strtoul(argv[3], nullptr, 10));
    long long unit = argc > 4 ? std::atoll(argv[4]) : 200;
    int n;
    if (!(std::cin >> n) || n < 4 || n > 49) return 2;
    std::vector<int> cells(size_t(n) * n);
    for (auto& v : cells)
        if (!(std::cin >> v)) return 2;

    auto t0 = Clock::now();
    auto deadline = t0 + std::chrono::duration_cast<Clock::duration>(
                             std::chrono::duration<double>(cap));
    Board* base = make_board(cells, n);
    const int c = n * n;
    Board* solution = nullptr;
    std::string finisher;
    long long nodes = 0, restarts = 0, cycles = 0, count = 0;
    double aco_time = 0, dfs_time = 0;
    bool invalid_claim = false;
    std::mt19937 rng(seed);

    if (mode == "acs") {
        SudokuAntSystem acs(10, 0.9f, 0.9f, 1.0f / float(c), 0.005f);
        bool ok = acs.Solve(*base, float(cap));
        if (ok) {
            if (base->CheckSolution(acs.GetSolution()) && is_valid_full(acs.GetSolution(), n)) {
                solution = new Board(acs.GetSolution());
                finisher = "aco";
            } else {
                invalid_claim = true;
            }
        }
    } else if (mode == "colony") {
        Colony col(n, rng);
        Board out;
        while (true) {
            int r = col.cycle(*base, deadline, &out);
            if (r < 0) break;
            if (r == 1) {
                solution = new Board(out);
                finisher = "aco";
                break;
            }
        }
        cycles = col.cycles;
    } else if (mode == "dfs" || mode == "count") {
        Dfs d{n, c};
        d.deadline = deadline;
        if (mode == "count") d.count_limit = unit;
        int r = d.search(*base);
        nodes = d.nodes;
        count = d.count;
        if (r == 1 && mode == "dfs") solution = new Board(d.found), finisher = "dfs";
        if (r == -2) finisher = "timeout";
    } else if (mode == "guided" || mode == "interleaved") {
        Colony col(n, rng);
        Board out;
        bool done = false;
        for (long long i = 1; !done; ++i) {
            while (col.cycles == 0 || aco_time < dfs_time) {
                auto ts = Clock::now();
                int r = col.cycle(*base, deadline, &out);
                aco_time += since(ts);
                if (r < 0) {
                    done = true;
                    break;
                }
                if (r == 1) {
                    solution = new Board(out);
                    finisher = "aco";
                    done = true;
                    break;
                }
            }
            if (done) break;
            Dfs d{n, c};
            d.deadline = deadline;
            d.limit = luby(i) * unit;
            d.rng = &rng;
            if (mode == "guided") d.tau = &col.tau;
            else d.random_order = true;
            auto ts = Clock::now();
            int r = d.search(*base);
            dfs_time += since(ts);
            nodes += d.nodes;
            if (r == 1) {
                solution = new Board(d.found);
                finisher = "dfs";
                break;
            }
            if (r == 0 || r == -2) break;  // exhausted (no solution) or timeout
            ++restarts;
        }
        cycles = col.cycles;
    } else {
        std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
        return 2;
    }
    double seconds = since(t0);
    std::printf("{\"mode\":\"%s\",\"n\":%d,\"seconds\":%.6f,\"solved\":%d,\"finisher\":\"%s\","
                "\"nodes\":%lld,\"restarts\":%lld,\"cycles\":%lld,\"count\":%lld,"
                "\"aco_time\":%.6f,\"dfs_time\":%.6f,\"invalid_claim\":%d,\"grid\":",
                mode.c_str(), n, seconds, solution != nullptr, finisher.c_str(), nodes, restarts,
                cycles, count, aco_time, dfs_time, int(invalid_claim));
    print_grid(solution, n);
    std::printf("}\n");
    return 0;
}
