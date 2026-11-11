---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# 8. Systems of cities, population dynamics and geographic regularities

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 8.
```

```{admonition} Core ideas
:class: tip
1. Cities are open systems linked by flows of people, goods and information. The classic "laws of geography" (central place theory, Tobler's laws, the gravity law, Gibrat's law, Zipf's law and Ravenstein's laws of migration) describe these links empirically but were never derived from a common foundation.
2. The book derives them from demographic accounting: births, deaths and migration among a set of cities, written as a matrix population model.
3. If migration connects every city to every other (a primitive matrix), ergodic theorems guarantee that the system forgets its initial sizes. Cities then converge to a common growth rate (Gibrat's law) and to relative sizes set by the leading eigenvector, a measure of centrality.
4. Only the antisymmetric part of migration flows changes relative city sizes. The symmetric gravity law is therefore the limit of no net preference, and with random multiplicative growth it leads to Zipf's law as the stationary, maximum-entropy distribution.
5. Zipf's law is a neutral reference state rather than a sign of complexity. Deviations from it measure selection and can be quantified in bits as a Kullback–Leibler divergence.
6. Urbanization follows from the balance of rural and urban vital rates and rural-to-urban migration. Falling urban mortality during the demographic transition drives rapid urbanization even with constant migration rates.
```

```{code-cell} python
:tags: [remove-cell]
# Plot style shared by all figures in this chapter.
import numpy as np
import matplotlib.pyplot as plt
from myst_nb import glue
%config InlineBackend.figure_format = "retina"

c1, c2, c3 = "#2a78d6", "#eb6834", "#1baf7a"   # categorical colors
ink, ink2, bg = "#0b0b0b", "#52514e", "#fcfcfb" # text, secondary text, background
plt.rcParams.update({
    "figure.facecolor": bg, "axes.facecolor": bg, "savefig.facecolor": bg,
    "text.color": ink, "axes.labelcolor": ink2, "axes.edgecolor": ink2,
    "xtick.color": ink2, "ytick.color": ink2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "axes.axisbelow": True,
    "font.size": 11, "axes.titlesize": 11, "axes.titlelocation": "left",
    "legend.frameon": False, "figure.constrained_layout.use": True,
})
```

## 8.1 From single cities to urban systems

Earlier chapters treated each city on its own, yet every city exchanges people, goods and information with rural areas, other cities and other countries. Cities have no dynamics of their own: their growth is the aggregate result of decisions by people, firms and governments. Economic geography and demography therefore study **urban systems**, usually the cities of a nation, through the distribution of their properties across the whole set. Such ensembles are small (tens to hundreds of cities), so statistical conclusions need care. The chapter reviews the empirical "laws of geography", derives them from the demography of interacting cities, and ends with the link between urbanization and the demographic transition.

## 8.2 The laws of geography

### Central places and urban hierarchy

During the **quantitative revolution** in geography after the Second World War, researchers used new data to look for general regularities, an effort that later gave way to a "cultural turn" toward context and qualitative methods. The organizing idea was **central place theory**, developed by Walter Christaller from settlement patterns in southern Germany. On an idealized plain with evenly spread population, settlements form nested hexagonal lattices; larger places are rarer and farther apart, serve larger territories and offer more "higher-order" functions. The functional hierarchy is well supported (Chapter 5); the geometric one is only rough, since real systems are distorted by coasts, rivers, transport routes and resource towns, as Harris and Ullman emphasized in 1945. Studies of business frequencies by Berry and Garrison quantified the hierarchy of functions with town size.

### Tobler's laws and the gravity law

Waldo Tobler summarized two general principles: near things are more related than distant things, and what happens outside an area affects what happens inside it. The second is awkward for theories of self-contained cities and is resolved here by letting cities be coupled through migration. The first is a generalization of the **gravity law** for the flow $J_{ij}$ between places $i$ and $j$,

\begin{equation*}
J_{ij} = G_M\,\frac{N_i\,N_j}{d_{ij}^{\alpha_g}}
\tag{8.1}
\end{equation*}

where $N_i$ and $N_j$ are populations, $d_{ij}$ the distance between them (km), $\alpha_g$ a distance exponent and $G_M$ a constant setting the overall rate (people per year per unit of the other factors). Its distance dependence varies with the type of flow, the spatial units and the period, while the product of populations is more robust.

The book discusses three routes to Equation (8.1). Alan Wilson's **maximum-entropy** approach finds the most probable trip matrix given the totals leaving each origin, arriving at each destination and spent on travel. The result is a doubly constrained model,

\begin{equation*}
T_{ij} = A_i B_j\, O_i D_j\, e^{-\lambda_0 c_{ij}}, \qquad A_i = \Big[\sum_j B_j D_j e^{-\lambda_0 c_{ij}}\Big]^{-1}, \quad B_j = \Big[\sum_i A_i O_i e^{-\lambda_0 c_{ij}}\Big]^{-1}
\tag{8.2}
\end{equation*}

where $T_{ij}$ is the number of trips, $O_i$ and $D_j$ the totals leaving $i$ and arriving at $j$, $c_{ij}$ the cost of travel and $\lambda_0$ a Lagrange multiplier fixed by the total cost. A power law in distance follows only if cost grows with the *logarithm* of distance, which suggests something is missing from a purely physical view of travel cost. The **radiation model** imagines each traveler accepting the nearest opportunity better than the one at home, giving

\begin{equation*}
T_{ij} = O_i\,\frac{N_i N_j}{(N_i + N_{ij})(N_i + N_j + N_{ij})}
\tag{8.3}
\end{equation*}

where $N_{ij}$ is the population within a circle of radius $d_{ij}$ around $i$, excluding $i$ and $j$. The result does not depend on how opportunities are distributed. For uniform density $n_A$, $N_{ij} = \pi n_A d_{ij}^2$ and at large distances $T_{ij} \propto N_i N_j/d_{ij}^4$, a steeper decay than most data show. Finally, urban scaling theory treats migration as a by-product of social interactions between two populations sharing an area $A_{ij}$:

\begin{equation*}
K_{ij} = a_0\,\frac{N_i N_j}{A_{ij}}, \qquad A_{ij} = a_g\,d_{ij}^{\alpha_g}, \qquad G_M = p^{\mathrm{out}} p^{\mathrm{in}}\,\frac{a_0}{a_g}
\tag{8.4}
\end{equation*}

where $K_{ij}$ is the number of interactions, $a_0$ the interaction area per unit time of Chapter 3, and $p^{\mathrm{out}}, p^{\mathrm{in}}$ the probabilities of leaving and arriving. A two-dimensional contact area gives $\alpha_g = 2$, while a narrower corridor between distant cities gives exponents closer to 1. All these versions are symmetric in $i$ and $j$, so on their own they predict no net flow between places.

### Gibrat's, Zipf's and Ravenstein's laws

**Gibrat's law** of proportional growth states that growth rates, and their volatility, do not depend on city size. In US metropolitan areas average growth rates show only a weak size dependence, which Chapter 4 explained: incomes and costs scale with the same exponent, so real incomes, and the incentive to move, are roughly independent of size. **Zipf's law** states that the probability density of city sizes is

\begin{equation*}
P_z(N) = \frac{P_0}{N^{1+z}}, \quad z \approx 1 \qquad\Longleftrightarrow\qquad \mathrm{rank}(N) = \left(\frac{N_{\max}}{N}\right)^{z}
\tag{8.5}
\end{equation*}

where $P_0$ normalizes the distribution, $N_{\max}$ is the population of the largest city and the second form is the **rank–size rule**, obtained from the cumulative distribution. Real systems follow it only approximately: there are usually too few small towns relative to the rule, the lognormal fits the lower tail better, and results depend on how urban areas are delineated. The standard explanation, random multiplicative growth, needs two extra assumptions: equal growth statistics for all cities and a boundary condition that stops small places from shrinking indefinitely. Finally, Ernest Ravenstein's nineteenth-century **laws of migration** for England and Wales describe local moves, step-by-step chains toward large centers, distance decay, counter-currents and differences by age and sex. These qualitative observations anticipate much of what follows.

## 8.3 Demography of a system of cities

### Accounting and the matrix model

The book takes the most basic demographic statement possible. Over one year (time step 1),

\begin{equation*}
N_i(t+1) = (1 + \nu_i)\,N_i(t) + \sum_{j \neq i}\left(J_{ji} - J_{ij}\right), \qquad \nu_i = \frac{B_i - D_i}{N_i} + m_i^R + m_i^F
\tag{8.6}
\end{equation*}

where $B_i$ and $D_i$ are births and deaths per year, $m_i^R$ and $m_i^F$ net immigration rates from rural areas and abroad, and $J_{ij}$ the number of people moving from $i$ to $j$. (The book's printed version of this step has a small slip, writing $(1+\nu_i)N_i$ inside the increment and $j \neq 1$ in the sum; the form above is the consistent one.) Writing migration as $J_{ij} = m_{ij} N_i$, with $m_{ij}$ the annual probability of moving from $i$ to $j$, turns (8.6) into a **matrix population model**,

\begin{equation*}
\mathbf{N}(t+1) = \mathbf{e}\,\mathbf{N}(t), \qquad e_{ij} = \left(1 + \nu_i - m_i^{\mathrm{out}}\right)\delta_{ij} + m_{ji}
\tag{8.7}
\end{equation*}

where $\mathbf{N}$ is the vector of city populations, $\mathbf{e}$ the projection matrix or "environment", $\delta_{ij}$ the Kronecker delta and $m_i^{\mathrm{out}} = \sum_{j} m_{ij}$ the probability of leaving $i$. The system's structure is best described by the shares $n_i = N_i/N_T$ of the total population $N_T$.

### Ergodic theorems: forgetting the past

The solution of (8.7) for a constant matrix is $\mathbf{N}(t) = \mathbf{e}^t \mathbf{N}(0)$, which can be expanded in the eigenvectors $\mathbf{v}_k$ of $\mathbf{e}$:

\begin{equation*}
\mathbf{N}(t) = \sum_k \lambda_k^{\,t}\, pr_k\, \mathbf{v}_k, \qquad \mathbf{e}\,\mathbf{v}_k = \lambda_k \mathbf{v}_k
\tag{8.8}
\end{equation*}

where $\lambda_k$ are the eigenvalues and $pr_k$ the coefficients that reproduce the initial populations. The **ergodic theorems** of formal demography say when the initial state is forgotten. If $\mathbf{e}$ is **primitive**, meaning that the migration graph connects every city to every other through some path and its loops do not all share a common length factor, the Perron–Frobenius theorem guarantees a unique largest eigenvalue $\lambda_0$ whose eigenvector has all components positive. Every other term in (8.8) then decays relative to the first, all cities end up growing at the common rate $\ln \lambda_0$ (Gibrat's law), and their relative sizes are given by $\mathbf{v}_0$ (Figure 8.1). This eigenvector is the **eigenvector centrality** of the migration network, the idea behind Google's PageRank. Applied to US data for 2010, it ranks Houston and Dallas above New York and Los Angeles and projects a slowly changing hierarchy over the next century. Further theorems extend the result to time-varying and stochastic environments: the system forgets its initial sizes but not the history of the environments it has passed through. With strong mixing, cities form an integrated system; with weak mixing, as across national borders, they evolve almost independently.

```{code-cell} python
:tags: [hide-input]
# Matrix population model, Equation (8.7): 8 cities, gravity-like migration with unequal attractiveness.
rng = np.random.default_rng(8)
K = 8
xy = rng.uniform(0, 1000, size=(K, 2))                         # city locations (km)
d = np.linalg.norm(xy[:, None] - xy[None, :], axis=2) + np.eye(K)
attract = rng.lognormal(0, 0.5, K)                            # destination preference
m = 0.02 * attract[None, :] / (d / 300) ** 2                  # m[i, j]: probability i -> j per year
np.fill_diagonal(m, 0)
m *= 0.03 / m.sum(axis=1, keepdims=True)                      # 3% of residents move each year
nu = rng.normal(0.006, 0.002, K)                              # vital rates
e = np.diag(1 + nu - m.sum(axis=1)) + m.T                     # Equation (8.7)
lam, vec = np.linalg.eig(e)
order = np.argsort(-lam.real)
lam, vec = lam.real[order], vec[:, order].real
v0 = np.abs(vec[:, 0]) / np.abs(vec[:, 0]).sum()              # leading eigenvector (shares)
tau = 1 / np.log(lam[0] / lam[1])                             # relaxation time (years)

T = 800
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for N0, ls in [(rng.lognormal(0, 1.0, K), "-"), (np.ones(K), "--")]:
    N, shares = N0.copy(), []
    for t in range(T):
        shares.append(N / N.sum()); N = e @ N
    shares = np.array(shares)
    for k, col in zip(range(3), [c1, c2, c3]):
        ax.plot(shares[:, k], color=col, ls=ls, lw=1.6)
for k, col in zip(range(3), [c1, c2, c3]):
    ax.axhline(v0[k], color=col, lw=0.8, ls=":")
ax.set_xlabel("Years"); ax.set_ylabel("Population share $n_i$")
glue("tau8", float(tau), display=False)
glue("gr8", float(100 * np.log(lam[0])), display=False)
plt.show()
```

*Figure 8.1. Population shares of three cities in a synthetic system of eight cities linked by gravity-like migration (3% of residents moving each year). Solid and dashed lines start from two different initial distributions; both converge to the shares of the leading eigenvector (dotted), and the system then grows at {glue:text}`gr8:.2f`% per year. The ratio of the two largest eigenvalues gives a relaxation time of about {glue:text}`tau8:.0f` years.*

## 8.4 Net flows, Gibrat's law and Zipf's law

### Only net flows change relative sizes

Write the migration current as a symmetric plus an antisymmetric part,

\begin{equation*}
J_{ij} = \frac{\hat{j}^S_{ij} + \hat{j}^A_{ij}}{2}\,\frac{N_i N_j}{N_T}, \qquad \gamma_{N_i} = \nu_i - \sum_j \hat{j}^A_{ij}\, n_j
\tag{8.9}
\end{equation*}

where $\hat{j}^S_{ij} = \hat{j}^S_{ji}$, $\hat{j}^A_{ij} = -\hat{j}^A_{ji}$, and $\gamma_{N_i}$ is the resulting growth rate of city $i$. The gravity law is the purely symmetric case, $\hat{j}^S_{ij} = G_M N_T\,\phi(d_{ij})$, which moves people but changes no city's size. Only the antisymmetric part, a net preference, matters for relative growth. Total population grows at the average vital rate $\bar\nu = \sum_i \nu_i n_i$, and the shares obey

\begin{equation*}
n_i(t) = (1 + \eta_i)\,n_i(t-1), \qquad \eta_i = \nu_i - \bar\nu - \hat{j}^A_i, \quad \hat{j}^A_i = \sum_j \hat{j}^A_{ij}\,n_j
\tag{8.10}
\end{equation*}

where $\hat{j}^A_i$ is the net per capita migration rate out of city $i$. Gibrat's law, $\eta_i \to 0$ on average, therefore requires net migration to offset differences in vital rates: cities with more births than average must send out more migrants. US metropolitan areas show this anticorrelation, though weakly.

### Zipf's law as a stationary state

Treat the remaining fluctuations as random, $dn = \sigma_n\,n\,dW$, with $dW$ a Wiener increment and $\sigma_n^2$ the growth-rate variance. The share distribution then obeys a Fokker–Planck equation (Chapter 4),

\begin{equation*}
\frac{\partial P(n,t)}{\partial t} = -\frac{\partial J_n}{\partial n}, \qquad J_n = -\frac{\partial}{\partial n}\left(\frac{\sigma_n^2}{2}\,n^2 P\right)
\tag{8.11}
\end{equation*}

where $J_n$ is the probability current along the size axis. A stationary state with zero current gives

\begin{equation*}
P_0(n) = \frac{P_0}{\sigma_n^2\, n^2}
\tag{8.12}
\end{equation*}

which is Zipf's law ($z = 1$) when $\sigma_n^2$ is independent of size, as Gibrat's law requires. If instead $\sigma_N^2 \propto N^{\alpha_s}$, the exponent becomes $2 + \alpha_s$; a constant nonzero current, a steady flow of people up or down the hierarchy, gives $P_0 \propto 1/(\sigma_n^2 n)$ instead. The time-dependent solution is a spreading lognormal, so fitted lognormals describe transients rather than equilibria. Convergence is slow: with US growth-rate variances of order 0.001 per year, the diffusive timescale exceeds a thousand years, much longer than the roughly century-long relaxation of the migration matrix (Figure 8.2).

Zipf's law has several notable properties. It is **neutral**: zero current means no net preference for larger or smaller cities. It is a **geometric equipartition**: every proportional size range $(N, \lambda N)$ holds the same total population, so perturbations are spread across many cities and absorbed collectively (the "coherence" and "screening" noted by Cristelli, Batty and Pietronero). It is sensitive to both ends of the distribution: every size class is pegged to the largest city, and the lower tail must be propped up by small places. It is also the maximum-entropy distribution for geometric growth under these constraints. Zipf's law is thus the urban analogue of a gas at equilibrium, a neutral reference, not a hallmark of complexity.

```{code-cell} python
:tags: [hide-input]
# Random multiplicative growth of 2,000 city shares with and without a lower reflecting barrier.
rng = np.random.default_rng(81)
M, steps, sig = 2000, 4000, 0.10
logn_free = np.zeros(M); logn_bar = np.zeros(M)
floor = np.log(0.2)                                           # minimum relative size
for _ in range(steps):
    eps = rng.normal(-sig**2 / 2, sig, M)                     # zero mean growth of n
    logn_free += eps
    logn_bar = np.maximum(logn_bar + eps, floor)              # reflecting lower barrier
def rank_size(logn):
    s = np.sort(np.exp(logn))[::-1]
    return np.arange(1, s.size + 1), s
fig, ax = plt.subplots(figsize=(6.4, 3.9))
r1, s1 = rank_size(logn_bar); r2, s2 = rank_size(logn_free)
ax.loglog(r1, s1 / s1[0], color=c1, lw=2, label="with lower barrier")
ax.loglog(r2, s2 / s2[0], color=c2, lw=2, label="no barrier (spreading lognormal)")
ax.loglog(r1, 1 / r1, color=ink, ls="--", lw=1, label="Zipf, rank$^{-1}$")
sel = (r1 >= 10) & (r1 <= 1000)
zfit = -np.polyfit(np.log(r1[sel]), np.log(s1[sel]), 1)[0]
ax.set_xlabel("Rank"); ax.set_ylabel("Size relative to largest city")
ax.set_ylim(1e-5, 1.5); ax.legend(fontsize=9, loc="lower left")
glue("zfit", float(zfit), display=False)
plt.show()
```

*Figure 8.2. Rank–size plots for 2,000 synthetic cities after 4,000 years of random growth with equal mean and volatility for all (Gibrat's law). With a floor on the smallest relative size, the distribution settles near Zipf's law (fitted rank–size slope {glue:text}`zfit:.2f` between ranks 10 and 1,000). Without it, sizes keep spreading as a lognormal and the rank–size curve keeps changing shape.*

### Deviations as information

Because Zipf's law represents no selection, departures from it measure preferences. If $P'(n)$ is the observed distribution, the ratio $\gamma_n = P'(n)/P_z(n)$ tells which size classes grow more or less than neutral, and

\begin{equation*}
D_{KL}(P' \,\|\, P_z) = \sum_n P'(n)\,\log\frac{P'(n)}{P_z(n)} \ge 0
\tag{8.13}
\end{equation*}

is the information carried by selection, with $\log \gamma_n$ the "surprise" of each size class. In the US in the 2010s, midsized and large cities are bigger than Zipf's law predicts relative to New York, small towns are underrepresented, and the divergence shows no tendency to shrink. Disaggregated data show why: births grow slightly superlinearly and deaths slightly sublinearly with city size, foreign immigrants arrive overwhelmingly through the largest cities (exponent about 1.36), and young, single, college-educated people move toward particular metropolitan areas. The laws of geography describe averages over all these choices.

## 8.5 Urbanization and the demographic transition

Premodern societies rarely had more than 10–15% of people in cities. Moving food and energy was hard, and cities were unhealthy, with deaths often exceeding births, so they depended on rural migrants just to stay the same size. With rural ($R$) and urban ($U$) populations, vital rates $\nu_R$ and $\nu_U$, and a net rural-to-urban migration coefficient $\Delta j$, the book writes

\begin{equation*}
\frac{dN_R}{dt} = (\nu_R - \Delta j\,u)\,N_R, \qquad \frac{dN_U}{dt} = \big(\nu_U + \Delta j\,(1-u)\big)\,N_U
\tag{8.14}
\end{equation*}

where $u = N_U/(N_U + N_R)$ is the urbanization rate. With $\nu'_R$ and $\nu'_U$ the two bracketed effective rates and $\bar\nu = u\,\nu'_U + (1-u)\,\nu'_R$ the overall growth rate,

\begin{equation*}
\frac{du}{dt} = (\nu'_U - \bar\nu)\,u = u\,(1-u)\,(\nu_U - \nu_R + \Delta j)
\tag{8.15}
\end{equation*}

The first form is the book's; the second, a logistic equation, follows in one line of algebra and is written out here. Cities gain share when $\nu_U > \nu_R - \Delta j$, and the system "ruralizes" otherwise; the threshold involves only rural vital rates and migration. For a nearly stationary population ($\bar\nu \approx 0$), an urbanization level of 20% requires $\Delta j \approx 5\nu_R$. The **demographic transition**, a fall first in mortality and later in fertility, raises $\nu_U$ through clean water, sanitation, better food supply and less violence, and can switch a society from a low, stagnant urban share to rapid urbanization without any change in migration propensity (Figure 8.3). Because these improvements are themselves urban innovations and larger urban populations need new economic activities to support them, urbanization and demographic change reinforce each other.

```{code-cell} python
:tags: [hide-input]
# Urbanization from Equation (8.15): urban vital rate rises from -1% to +1.5% per year around year 100.
years = np.arange(0, 301)
nuR, dj = 0.008, 0.015
nuU = -0.010 + 0.025 / (1 + np.exp(-(years - 100) / 15))     # demographic transition in cities
u = np.empty(years.size); u[0] = 0.10
for t in range(years.size - 1):
    u[t + 1] = u[t] + u[t] * (1 - u[t]) * (nuU[t] - nuR + dj)
u_const = np.empty(years.size); u_const[0] = 0.10
for t in range(years.size - 1):
    u_const[t + 1] = u_const[t] + u_const[t] * (1 - u_const[t]) * (-0.010 - nuR + dj)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(years, 100 * u, color=c1, lw=2, label="urban mortality falls")
ax.plot(years, 100 * u_const, color=c2, lw=2, label="premodern rates persist")
ax2 = ax.twinx(); ax2.plot(years, 100 * nuU, color=ink2, ls=":", lw=1.2)
ax2.set_ylabel("Urban vital rate (% per yr, dotted)"); ax2.grid(False)
ax2.spines["right"].set_visible(True)
ax.set_xlabel("Years"); ax.set_ylabel("Urbanization rate $u$ (%)")
ax.legend(fontsize=9, loc="center right")
t50 = years[np.argmax(u >= 0.5)]
glue("u_end", float(100 * u[-1]), display=False)
glue("uc_end", float(100 * u_const[-1]), display=False)
glue("t50", float(t50), display=False)
plt.show()
```

*Figure 8.3. Urbanization in the two-sector model, Equation (8.15), with constant rural vital rate (0.8% per year) and migration coefficient ($\Delta j$ = 1.5% per year). If urban deaths keep exceeding births (orange), the urban share drifts down to {glue:text}`uc_end:.0f`%. If urban vital rates rise during a demographic transition (dotted line, right axis), the same migration propensity carries the system past 50% urban by year {glue:text}`t50:.0f` and to {glue:text}`u_end:.0f`% by year 300.*

## 8.6 Choice and the structure of urban systems

The laws of geography follow, sometimes inevitably, from births, deaths and migration in a connected set of cities. Migration is what makes a set of cities a system: strong flows make them "grow as one", while weak flows, as across most national borders, leave them independent unless integrated through trade and capital or by open borders as in the European Union. The gravity law, Gibrat's law and Zipf's law are average regularities that emerge under substantial averaging over time and places and under special symmetries, and Zipf's law in particular requires very long times and specific boundary conditions. More interesting are the departures from these neutral baselines: they record choices about where to study, work, raise children and retire, which break the symmetries and are naturally measured as information. Chapter 9 takes up the role of such information in growth.

## 8.7 Worked example

Two cities have equal vital rates $\nu = 1\%$ per year. Each year 2% of the residents of city 1 move to city 2 ($m_{12} = 0.02$) and 1% of city 2's residents move to city 1 ($m_{21} = 0.01$). (a) Find the long-run population ratio and the relaxation time. (b) Two cities of 2 and 0.5 million people lie 100 km apart; with $G_M = 10^{-3}$ km² per person per year and $\alpha_g = 2$, what is the gravity-law flow? (c) In a premodern society with $\nu_R = 0.5\%$ per year and stationary total population, what migration coefficient sustains 15% urbanization?

```{code-cell} python
# Worked example: two-city system, gravity flow, and premodern urbanization
nu, m12, m21 = 0.01, 0.02, 0.01
e2 = np.array([[1 + nu - m12, m21], [m12, 1 + nu - m21]])     # Equation (8.7)
lam2, vec2 = np.linalg.eig(e2)
o = np.argsort(-lam2); lam2, vec2 = lam2[o], vec2[:, o]
ratio = vec2[0, 0] / vec2[1, 0]                                # N1/N2 in the long run
tau2 = 1 / np.log(lam2[0] / lam2[1])                           # years
J = 1e-3 * 2e6 * 0.5e6 / 100**2                                # Equation (8.1), people per year
dj = 0.005 / 0.15                                              # u = nu_R / dj
for nm, v in [("we_ratio", ratio), ("we_tau", tau2), ("we_J", J), ("we_dj", 100 * dj)]:
    glue(nm, float(v), display=False)
print(f"eigenvalues {lam2.round(4)}, N1/N2 = {ratio:.2f}, tau = {tau2:.1f} yr, J = {J:.0f}/yr, dj = {dj:.3f}")
```

(a) The matrix of Equation (8.7) is $\begin{pmatrix} 0.99 & 0.01 \\ 0.02 & 1.00 \end{pmatrix}$. Its eigenvalues are $\lambda_0 = 1 + \nu = 1.01$ and $\lambda_1 = 1 + \nu - (m_{12} + m_{21}) = 0.98$, and the leading eigenvector gives $N_1/N_2 = m_{21}/m_{12} =$ {glue:text}`we_ratio:.2f`: city 2 ends up twice as large whatever the starting sizes, because it attracts migrants at twice the rate. The relaxation time is $1/\ln(\lambda_0/\lambda_1) \approx (1+\nu)/(m_{12}+m_{21}) \approx$ {glue:text}`we_tau:.0f` years.

(b) $J = 10^{-3} \times (2\times10^6)(5\times10^5)/100^2 =$ {glue:text}`we_J:.0f` people per year in each direction. Because the flow is symmetric, it alone changes neither city's size.

(c) With $\bar\nu \approx 0$, the rural equation gives $u = \nu_R/\Delta j$, so $\Delta j = 0.005/0.15 \approx$ {glue:text}`we_dj:.1f`% per year, more than six times the rural natural increase.

## 8.8 Key equations

- (8.1) Gravity law of flows between two places.
- (8.2) Maximum-entropy (doubly constrained) trip distribution.
- (8.3) Radiation model of mobility.
- (8.4) Gravity law from social interactions between two cities.
- (8.5) Zipf's law and the rank–size rule.
- (8.6) Demographic accounting for a city in a system of cities.
- (8.7) Matrix population model and the projection matrix $\mathbf{e}$.
- (8.8) Eigenvector solution; convergence to the leading eigenvector.
- (8.9) Symmetric and antisymmetric migration currents and city growth rates.
- (8.10) Dynamics of population shares; Gibrat's law as $\eta_i \to 0$.
- (8.11) Fokker–Planck equation for random multiplicative growth of shares.
- (8.12) Zero-current stationary solution: Zipf's law.
- (8.13) Kullback–Leibler divergence from Zipf's law as information from selection.
- (8.14) Two-sector model of rural and urban populations.
- (8.15) Dynamics of the urbanization rate (logistic form derived here).

## 8.9 Check your understanding

1. Why does a purely symmetric gravity law leave relative city sizes unchanged? What breaks the symmetry in real systems?
2. What property of the migration matrix guarantees that an urban system forgets its initial city sizes, and why do cities in different countries often not form one system?
3. In the two-city example, how would the long-run size ratio and the relaxation time change if both migration rates were doubled?
4. Why does random multiplicative growth produce Zipf's law only with a lower boundary condition? What happens without one?
5. Using Equation (8.12), what size distribution results if growth-rate variance falls with city size as $\sigma_N^2 \propto N^{-0.2}$?
6. A society has $\nu_R = 1\%$, $\nu_U = -0.5\%$ and $\Delta j = 1\%$ per year. Is it urbanizing? What urban vital rate is needed to start urbanization?

```{code-cell} python
:tags: [remove-cell]
glue("q3_tau", float(1 / np.log(1.01 / (1.01 - 0.06))), display=False)  # Answers to numerical questions
glue("q6_r", float(100 * (-0.005 - 0.01 + 0.01)), display=False)
```

```{admonition} Answers
:class: dropdown
1. A symmetric flow moves as many people from $i$ to $j$ as from $j$ to $i$, so the net change in each city is zero (Equation 8.9). Net preferences for particular places, such as better jobs, climate or amenities, or for particular sizes, create an antisymmetric part that shifts population.
2. The matrix must be primitive: every city must be reachable from every other through migration, with loops of lengths that share no common factor. Migration across national borders is weak compared with natural increase, so national systems evolve nearly independently.
3. The ratio depends only on $m_{21}/m_{12}$, so it stays at 0.5. The relaxation time falls to about $1/\ln(1.01/0.95) \approx$ {glue:text}`q3_tau:.0f` years, half as long.
4. With equal growth statistics, the distribution of log sizes keeps spreading as a lognormal whose variance grows with time; there is no stationary state. A floor on relative size (or a supply of new small places) reflects the probability current and allows the zero-current stationary state $P \propto 1/n^2$.
5. $P_0(N) \propto 1/(\sigma_N^2 N^2) \propto N^{-1.8}$, a flatter distribution than Zipf's law (relatively more large cities).
6. The urbanization growth factor is $\nu_U - \nu_R + \Delta j =$ {glue:text}`q6_r:.1f`% per year, so the society is ruralizing. Urbanization starts once $\nu_U > \nu_R - \Delta j = 0$, that is, once urban births exceed urban deaths.
```

## 8.10 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 8.
- Christaller, W. (1966). *Central Places in Southern Germany* (C. W. Baskin, Trans.). Prentice-Hall.
- Gabaix, X. (1999). Zipf's law for cities: An explanation. *Quarterly Journal of Economics*, 114(3), 739–767.
- Simini, F., González, M. C., Maritan, A., and Barabási, A.-L. (2012). A universal model for mobility and migration patterns. *Nature*, 484(7392), 96–100.
- Caswell, H. (2001). *Matrix Population Models: Construction, Analysis, and Interpretation* (2nd ed.). Sinauer.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
