# Stochastic Programming — Course Materials

This repository contains the lecture slides, background materials, reference notes, and code scripts for a university-level course on **Stochastic Programming**.

---

## 📁 Repository Structure

The project is structured into dedicated, organized subdirectories:

```
SP_Introduction/
├── README.md                      # Course overview & directory guide
├── Makefile                       # Automated build script for all lectures & background notes
├── .gitignore                     # Git rules ignoring LaTeX build artifacts
├── slides/                        # Beamer presentation source files (.tex)
│   ├── 01. Introduction.tex
│   ├── 02. Random Numbers.tex
│   ├── 03. Two-stage stochastic programming.tex
│   ├── 04. L-Shaped method.tex
│   ├── 05. Chance-constrained programming.tex
│   ├── 06. Multistage.tex
│   ├── 07. SDDP.tex
│   ├── 08. Lagrangian.tex
│   ├── 09. SAA.tex
│   ├── 10. Adaptive Monte Carlo.tex
│   ├── 11. Stochastic gradient descent.tex
│   └── 12. Discrete event simulation.tex
├── pdf/                           # Compiled PDF slides and background notes
│   ├── 01. Introduction.pdf
│   └── ...
├── background/                    # Background notes, built by `make background`
│   ├── probability_background.tex # Probability & statistics prerequisites
│   ├── lp_background.tex          # Linear programming fundamentals
│   └── kkt_background.tex         # KKT optimality conditions
├── exercises/                     # Exercise collection; the source builds two PDFs
│   ├── exercises.tex              # 26 exercises, statements + solutions
│   └── Exercices/                 # Superseded French originals (PSTricks, not built)
├── sty/                           # Custom LaTeX macro definitions and style packages
│   ├── macros.tex                 # Common mathematical vector & matrix shortcuts
│   ├── crayola.sty                # Crayola color palette definitions
│   ├── eclbkbox.sty               # Breakable box environment style
│   └── mathlist.sty               # Custom list environment for math slides
├── imgs/                          # Figure, diagram, and plot assets (EPS, PNG, PDF, JPG)
└── code/                          # Associated notebooks and scripts
    ├── Project.toml                          # Julia environment of the notebooks and scripts
    ├── random.ipynb                          # Generators, LFSR, ziggurat (deck 02)
    ├── lfsr.jl, lfsr_test.jl                 # LFSR in Julia, with its tests (deck 02)
    ├── Farmer.ipynb                          # The farmer problem (decks 01, 03)
    ├── newsvendor.ipynb                      # The newsvendor problem (decks 01, 03)
    ├── two_stages.ipynb                      # Two-stage models (deck 03)
    ├── on dual function.ipynb                # JuMP `dual` vs `shadow_price`, HiGHS (deck 04, LP notes)
    ├── lshaped_general.ipynb                 # The L-shaped method (deck 04)
    ├── LShaped.jl, LShaped_test.jl           # L-shaped module, single/multi-cut, with its tests (deck 04)
    ├── LShaped_usage.ipynb                   # How to use the L-shaped module (deck 04)
    ├── LShaped_benchmark.jl                  # LShaped.jl vs StochasticPrograms.jl, with results (deck 04)
    ├── chance constrained toy example.ipynb  # Toy chance-constrained LP: feasible set (figure of deck 05), MILP
    ├── portfolio-chanceconstrainedprogramming.ipynb  # Chance-constrained portfolio (deck 05)
    ├── portfolio_stochastic_programming.ipynb # SAA on historical returns: bias, out-of-sample validation (deck 09)
    ├── portfolio_prices.csv                  # Daily ETF prices 2015-2024 (Yahoo Finance), data of the SAA notebook
    ├── nested_benders.jl, nested_benders.ipynb  # Nested Benders decomposition step by step, nodes written in JuMP, animated passes, then SDDP on the same example (decks 06, 07)
    ├── SDDP_from_scratch.ipynb               # SDDP step by step (deck 07)
    ├── progressive_hedging.ipynb             # Progressive hedging step by step: farmer (two stages), financial planning tree (multistage) (deck 08)
    ├── SDDP_hydro.ipynb                      # SDDP.jl: FAST, the instance of SDDP_from_scratch, an infinite horizon (deck 07)
    ├── SDDP_theory_intro.ipynb               # SDDP from scratch, the SDDP.jl tutorial of O. Dowson (MPL 2.0): Kelley, policy graphs, infinite horizon (deck 07)
    ├── stochastic_gradient.ipynb             # Robbins-Monro, Polyak-Ruppert averaging, the theorems of Bottou-Curtis-Nocedal measured, noise reduction, second-order methods (deck 11)
    ├── simulation_callcenter.ipynb           # Call-centre simulation (deck 12)
    ├── simulation_portfolio.ipynb            # Portfolio simulation (decks 10, 12)
    ├── StochasticPrograms/                   # Julia project (fork of StochasticPrograms.jl): Farmer and L-shaped examples, and newsvendor.ipynb
    └── cp.plot                               # Gnuplot script
```

---

## 📚 Course Topics & Outline

| Topic # | Title | TeX Source | Compiled PDF | Key Concepts |
| :--- | :--- | :--- | :--- | :--- |
| **01** | **Introduction** | [`slides/01. Introduction.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/01.%20Introduction.tex) | [`pdf/01. Introduction.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/01.%20Introduction.pdf) | Motivation, stochasticity in optimization, recourse vs wait-and-see |
| **02** | **Random Numbers** | [`slides/02. Random Numbers.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/02.%20Random%20Numbers.tex) | [`pdf/02. Random Numbers.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/02.%20Random%20Numbers.pdf) | Pseudo-random number generation, LCGs, inversion & rejection sampling |
| **03** | **Two-Stage Stochastic Programming** | [`slides/03. Two-stage stochastic programming.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/03.%20Two-stage%20stochastic%20programming.tex) | [`pdf/03. Two-stage stochastic programming.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/03.%20Two-stage%20stochastic%20programming.pdf) | First vs second stage decisions, recourse functions, EVPI & VSS |
| **04** | **L-Shaped Method** | [`slides/04. L-Shaped method.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/04.%20L-Shaped%20method.tex) | [`pdf/04. L-Shaped method.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/04.%20L-Shaped%20method.pdf) | Benders decomposition for SP, optimality and feasibility cuts |
| **05** | **Chance-Constrained Programming** | [`slides/05. Chance-constrained programming.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/05.%20Chance-constrained%20programming.tex) | [`pdf/05. Chance-constrained programming.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/05.%20Chance-constrained%20programming.pdf) | Probabilistic constraints, quantile optimization, convex approximations |
| **06** | **Multistage Stochastic Programming** | [`slides/06. Multistage.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/06.%20Multistage.tex) | [`pdf/06. Multistage.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/06.%20Multistage.pdf) | Scenario trees, nonanticipativity constraints, dynamic formulations, nested decomposition |
| **07** | **SDDP** | [`slides/07. SDDP.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/07.%20SDDP.tex) | [`pdf/07. SDDP.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/07.%20SDDP.pdf) | Stochastic Dual Dynamic Programming, forward/backward passes, cuts |
| **08** | **Lagrangian Relaxation** | [`slides/08. Lagrangian.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/08.%20Lagrangian.tex) | [`pdf/08. Lagrangian.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/08.%20Lagrangian.pdf) | Dual decomposition, non-anticipativity multiplier updates |
| **09** | **Sample Average Approximation (SAA)** | [`slides/09. SAA.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/09.%20SAA.tex) | [`pdf/09. SAA.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/09.%20SAA.pdf) | Monte Carlo sampling, statistical convergence, candidate selection |
| **10** | **Adaptive Monte Carlo** | [`slides/10. Adaptive Monte Carlo.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/10.%20Adaptive%20Monte%20Carlo.tex) | [`pdf/10. Adaptive Monte Carlo.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/10.%20Adaptive%20Monte%20Carlo.pdf) | Variance reduction techniques, importance sampling, CRN |
| **11** | **Stochastic Gradient Descent** | [`slides/11. Stochastic gradient descent.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/11.%20Stochastic%20gradient%20descent.tex) | [`pdf/11. Stochastic gradient descent.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/11.%20Stochastic%20gradient%20descent.pdf) | Stochastic approximation, Robbins-Monro, SA vs SAA rates, analysis of SG (Bottou-Curtis-Nocedal), noise reduction, second-order methods |
| **12** | **Discrete Event Simulation** | [`slides/12. Discrete event simulation.tex`](file:///home/bastin/slash/Git/SP_Introduction/slides/12.%20Discrete%20event%20simulation.tex) | [`pdf/12. Discrete event simulation.pdf`](file:///home/bastin/slash/Git/SP_Introduction/pdf/12.%20Discrete%20event%20simulation.pdf) | Event-driven simulation, queueing models, gradient estimation |

### Background & Prerequisites

Three self-contained decks, built by `make background`. Students missing the
prerequisites should read `probability_background` first, then `lp_background`;
`kkt_background` is only needed from deck 05 onwards.

| Deck | Source | Covers | Needed from |
| :--- | :--- | :--- | :--- |
| Probability | [`background/probability_background.tex`](file:///home/bastin/slash/Git/SP_Introduction/background/probability_background.tex) | Probability space, support, quantiles, moments, Jensen, conditional expectation, LLN/CLT, confidence intervals | deck 01 |
| Linear programming | [`background/lp_background.tex`](file:///home/bastin/slash/Git/SP_Introduction/background/lp_background.tex) | Standard form, bases and vertices, convexity and epigraphs, duality, Farkas, the value function and its subdifferential | deck 03 |
| KKT | [`background/kkt_background.tex`](file:///home/bastin/slash/Git/SP_Introduction/background/kkt_background.tex) | Lagrangian, duality gap, KKT conditions, constraint qualifications | deck 05 |

### Exercise collection

`exercises/exercises.tex` holds the whole collection, organized by topic:

| Section | Exercises | Depends on |
| :--- | :---: | :--- |
| Generalities | 1 | deck 03 |
| Two-stage problems with recourse | 9 | decks 01, 03 |
| Decomposition methods | 5 | deck 04 |
| Chance constraints | 1 | deck 05 |
| Multistage problems | 3 | decks 06, 08 |
| Lagrangian methods | 1 | deck 08 |
| Random number generation | 5 | deck 02 |
| Monte Carlo approximation | 1 | decks 03, 09 |

It is a **single source producing two PDFs**, so statements never have to be
kept in sync with their solutions:

| PDF | Contents | Built with |
| :--- | :--- | :--- |
| `pdf/exercises.pdf` | statements only — the version to hand out | `\def\nosolutions{}` on the command line |
| `pdf/exercises_solutions.pdf` | statements **and** solutions | the default |

Solutions live in a `solution` environment, which the `comment` package removes
wholesale in the student version. Every figure is TikZ: the collection builds
with a plain `pdflatex`, with no `-shell-escape`.

To add a section or an exercise, edit that file; to start a second collection,
drop another `.tex` in `exercises/` following the same pattern and
`make exercises` picks it up automatically.

### Julia environment

The notebooks and scripts of `code/` share one environment, `code/Project.toml`,
which lists their packages: JuMP and the solvers HiGHS, GLPK, Ipopt and Clarabel,
Distributions, RandomDataStreams, Plots, SDDP, among others. Install them once:

```bash
cd code
julia --project=. -e 'import Pkg; Pkg.instantiate()'
```

A Jupyter kernel installed by IJulia starts Julia with `--project=@.`, so the
notebooks of `code/` find this environment by themselves. The notebooks that use
StochasticPrograms.jl, those of `code/StochasticPrograms/` and `newsvendor.ipynb`,
activate the environment of that folder instead, which pins the fixed fork
(https://github.com/fbastin/StochasticPrograms.jl).

### The L-shaped module

`code/LShaped.jl` is a stand-alone Julia module implementing the L-shaped method
of deck 04, in its single-cut, multicut and hybrid versions, with feasibility cuts:

- a problem is given either as **data** (`TwoStageProblem`: `c`, `A`, `b`, `q(ξ)`,
  `W(ξ)`, `T(ξ)`, `h(ξ)`, dense or sparse, each row with its own sense `≤`, `=` or
  `≥`, bounds on both stages, optionally integer variables in either), read from
  **SMPS files** (`read_smps`, whose law of `ξ` is a sampler: `enumerate_scenarios`
  or `sample_scenarios`), or as **JuMP models of your own** (`JuMPTwoStageProblem`);
- **integer recourse** is solved by the integer L-shaped method of Laporte and
  Louveaux (Birge and Louveaux, Section 7.2), on binary first-stage variables;
- the master and the recourse problems may use different solvers, and the recourse
  problems of an iteration may be solved in parallel (`threads = true`, with a
  thread-safe solver such as HiGHS);
- scenarios are tabulated, or sampled reproducibly with `sample_scenarios` and
  `substream`;
- the first-stage decision, and the second-stage decision of any given scenario,
  are read with `first_stage_decision` and `second_stage_decision`, and displayed
  with `print_first_stage` and `print_second_stage`;
- the wait-and-see value, the expected value problem and the expected result of
  its solution give the EVPI and the VSS (`wait_and_see`,
  `expected_value_problem`, `expected_result`, `evpi`, `vss`);
- as in deck 04, the scenarios may be grouped into clusters with one `θ` each
  (`cuts = C` or explicit clusters), the iterates stabilized by regularized
  decomposition or a trust region (`regularization = ...`), and the method started
  at the mean-value decision (`x0 = :mean_value`); a `callback` sees every
  iteration and may stop the method, for instance once `evpi_bounds` or
  `vss_bounds` answer the question asked. Regularized decomposition solves
  quadratic masters: HiGHS's QP solver is not reliable on them, use Ipopt
  (`optimizer_with_attributes(Ipopt.Optimizer, "bound_relax_factor" => 0.0)`).

`code/LShaped_usage.ipynb` walks through these features one at a time.
`code/LShaped_test.jl` checks every method against the extensive form, on the
ice-cream, newsvendor and farm instances among others:

```bash
cd code
julia --project=. LShaped_test.jl
```

`code/LShaped_benchmark.jl` compares the module with the L-shaped method of
StochasticPrograms.jl (the fixed fork, https://github.com/fbastin/StochasticPrograms.jl)
on generated instances of growing size, all checked against the extensive form;
`quick` runs the small ones only, `rd` adds regularized decomposition, much slower.
`code/LShaped_benchmark_results.md` records a run.

```bash
cd code
julia [-t 6] --project=@v1.12 LShaped_benchmark.jl [quick] [rd] [reps=3] [csv=results.csv]
```

`code/LShaped_scaling.jl` asks when decomposition pays off: the extensive form
against the multicut method, at 1 and 6 cores (HiGHS's threads fixed on both
sides, each measure in a process of its own), with the peak memory of the process,
as the number of scenarios grows, on generated instances and on samples of the
SMPS instances storm and SSN of Linderoth, Shapiro and Wright (2006), kept in
`code/smps/` with Felt's test set (sources in `code/smps/README.md`). `code/LShaped_scaling_results.md` records a run,
`code/LShaped_scaling_results.csv` its raw measures (as `code/LShaped_benchmark_results.csv` for
the benchmark). `code/LShaped_smps_validation.jl` checks the SMPS reader against published
results, `code/LShaped_smps_validation_results.md` records its output.

```bash
cd code
julia --project=@v1.12 LShaped_scaling.jl [quick] [cores=1,6] [limit=1800] [memory=12000] [families=capacity,storm,ssn] [csv=scaling.csv]
```

---

## 🛠 Compilation Guide

### Prerequisites
Ensure you have a complete TeX Live distribution installed:
```bash
sudo apt-get install texlive-full
```

### Build Instructions using `make`
From the root directory:

- **Build all slides, background notes and exercise sets**:
  ```bash
  make all
  ```

- **Build only the 12 lecture slides**:
  ```bash
  make slides
  ```

- **Build background PDFs**:
  ```bash
  make background
  ```

- **Build the exercise sets** (both the handout and the solutions version of each):
  ```bash
  make exercises
  ```

- **Clean intermediate build files**:
  ```bash
  make clean
  ```

- **Build a specific lecture PDF**:
  ```bash
  make pdf/"01. Introduction.pdf"
  ```
