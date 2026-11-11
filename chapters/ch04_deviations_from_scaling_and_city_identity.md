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

# 4. Deviations from scaling: predictability and the identity of cities

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 4.
```

```{admonition} Core ideas
:class: tip
1. In a complex system, deviations from average behavior carry information. The residuals of urban scaling relations measure what is particular about each city once the effects of size have been removed.
2. These **scale-adjusted metropolitan indicators** (SAMIs) are better performance measures than per capita figures. They change slowly, with memory times of decades, so urban development is strongly path dependent.
3. Urban quantities can be modeled as the outcome of multiplicative stochastic growth. The effective growth rate is the mean rate minus half the variance, $\gamma = \bar\eta - \sigma^2/2$, so a positive mean rate is not enough for growth: volatility must also be kept low.
4. Agents can reduce volatility by adapting their expenditures to fluctuating returns through feedback control. Pooling resources in groups lowers volatility further and raises the group's effective growth rate.
5. Averaging over people and over time links individual growth to city-level statistics. Scaling exponents are invariant over time only if effective growth rates do not depend on city size (a fixed point analogous to the renormalization group). Otherwise the exponents "run" with size and time.
6. In the US, growth volatilities are small and independent of size, so scaling is conserved, and SAMIs diffuse like a random walk. Today's differences between cities are the slowly accumulated record of many small events, which is the quantitative sense in which history matters.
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

## 4.1 Two problems: statistics and growth

The theory of Chapter 3 describes cities as spatial equilibria and predicts average properties at a given size. It leaves two problems open. The **problem of statistics** is that people and places differ widely: cities contain diverse cultures, professions and incomes, but also segregation and unequal access to opportunity (Chapter 6). These differences are persistent rather than fleeting, and they tend to accumulate into cumulative advantage or disadvantage. The **problem of growth** is that modern cities change quickly: populations typically grow by up to a few percent per year and urban economies by 2–4% or more, enough to double the size of an economy within a generation. How can such systems be treated as equilibria, and why do unequal growth rates not tear them apart?

The book argues that the two problems must be solved together. In simple physical systems fluctuations are mostly noise, but in complex systems variation is the raw material of selection and adaptation and therefore carries information. This chapter characterizes the deviations of cities from scaling and builds a statistical theory of where they come from.

## 4.2 Scaling with residuals

Recall the scaling relation (3.1). Taking logarithms,

\begin{equation*}
\ln Y_i(t) = \ln Y_0(t) + \beta \ln N_i(t) + \xi_i(t)
\tag{4.1}
\end{equation*}

and averaging over the $N_c$ cities of the system gives $\langle \ln Y\rangle = \ln Y_0 + \beta\langle \ln N\rangle$, where $\langle\cdot\rangle$ denotes the average over cities. The pair $(\langle\ln N\rangle, \langle\ln Y\rangle)$ is the **center** of the urban system, analogous to a center of mass; its motion over time describes the collective growth of the whole system (the subject of Chapters 8 and 9). The residuals average to zero, and can be written as deviations from the center,

\begin{equation*}
\xi_i(t) = \ln\frac{Y_i}{Y_0 N_i^{\beta}} = \left[\ln Y_i - \langle\ln Y\rangle\right] - \beta\left[\ln N_i - \langle \ln N\rangle\right]
\tag{4.2}
\end{equation*}

If the residuals are normally distributed with variance $\sigma_\xi^2$, the arithmetic average of $Y$ at a given size is

\begin{equation*}
\langle Y \rangle_N = Y_0 N^{\beta} e^{\sigma_\xi^2/2}
\tag{4.3}
\end{equation*}

If $\sigma_\xi^2$ does not depend on city size, this only rescales the prefactor and the mean-field results of Chapter 3 stand. If it does (**heteroscedasticity**), it corrects the exponent, and large variances can destroy power-law scaling altogether.

Applied to total wages in US metropolitan areas over nearly five decades, this decomposition shows a remarkably stable picture: in every year a scaling relation with nearly the same exponent fits well, the center moves smoothly as population and wages grow, and once the center's motion is removed the residuals are small, change only slowly, and are distributed symmetrically about zero.

## 4.3 Residuals as measures of local performance

Because they remove the systematic effect of size, the residuals $\xi_i$, called **scale-adjusted metropolitan indicators** (SAMIs), are better measures of a city's relative performance than per capita quantities. Per capita income or crime rates rise with city size simply because of superlinear scaling, so rankings based on them mostly reflect size. Ranked by SAMIs, smaller places can stand out: wealthy places near large cities or with attractive climate and landscape for income, university towns and places with a dominant technology firm for patents.

Several empirical properties of SAMIs recur across urban systems; the book illustrates them with studies of the United States, Brazil, India and China:

- **Persistence.** SAMIs change slowly. Their autocorrelation decays roughly exponentially, $e^{-\Delta t/\tau_d}$, with memory times $\tau_d$ of about two decades for income and three to four decades for patents in the US. A city that is relatively rich or poor tends to remain so for decades.
- **Weak cross-correlations.** The SAMIs of different quantities (income, innovation, violent crime) are only weakly related, typically explaining no more than 10–20% of each other's variation, unlike per capita quantities, which are correlated through their shared size dependence.
- **Local spatial correlation.** Nearby cities resemble each other, but in the US the correlation fades over a few hundred kilometers.
- **Approximately lognormal statistics.** In many systems the residuals are roughly normal with a variance that does not depend on city size, so urban quantities at a given size are approximately lognormal. Some quantities, such as homicides in Brazil, are exceptions.
- **Regional and national signatures.** In India, violent crime scales sublinearly and differs sharply between regions, and in China rich coastal cities stand out; deviations from scaling can also be used to correct biased population statistics.

Cities with similar SAMI histories can be grouped as "kindred" cities. A convenient distance between the SAMI time series $\boldsymbol\xi_i$ and $\boldsymbol\xi_j$ of two cities is

\begin{equation*}
d_{ij}^2 = \frac{1}{2}\left(1 - \frac{\boldsymbol\xi_i\cdot\boldsymbol\xi_j}{\lVert\boldsymbol\xi_i\rVert\,\lVert\boldsymbol\xi_j\rVert}\right)
\tag{4.4}
\end{equation*}

which is 0 for identical trajectory shapes and 1 for opposite ones; hierarchical clustering on it yields families of cities with similar development paths. Such typologies depend on the distance used and are not universal.

## 4.4 Growth with noise

To explain these statistics the book turns to a microscopic model. Let $r(t)$ be the resources of an agent (a person, household, firm or city): money, savings, education or stored energy, which can be reinvested to generate income. With income $y(t)$ and costs $c(t)$, the basic accounting is the **budget condition**

\begin{equation*}
\frac{dr}{dt} = y(t) - c(t) = \eta_r(t)\,r(t), \qquad \eta_r = \frac{y}{r} - \frac{c}{r}
\tag{4.5}
\end{equation*}

where $\eta_r$ is a stochastic growth rate (yr⁻¹). This is the same balance of incomes and costs that defines the spatial equilibria of Chapters 2 and 3, now allowed to fluctuate over time. Because the noise multiplies $r$, the equation must be integrated with the rules of Itô calculus, giving

\begin{equation*}
\ln\frac{r(t)}{r(0)} = \left(\bar\eta_r - \frac{\sigma_r^2}{2}\right)t + \sigma_r W(t) \equiv \gamma_r t + \sigma_r W(t)
\tag{4.6}
\end{equation*}

where $\bar\eta_r$ and $\sigma_r^2$ are the mean and variance of the growth rate, $\sigma_r$ is the **volatility** (yr⁻¹ᐟ²) and $W(t)$ is a Wiener process (a random walk with variance $t$). By the central limit theorem $\ln r$ becomes normally distributed, so $r$ is **lognormal**. The **effective growth rate** $\gamma_r = \bar\eta_r - \sigma_r^2/2$ is what an individual trajectory experiences in the long run, $\frac{1}{t}\ln[r(t)/r(0)] \to \gamma_r$. Net growth emerges from the noise only after a characteristic time

\begin{equation*}
t_* = \frac{\sigma_r^2}{\gamma_r^2}
\tag{4.7}
\end{equation*}

Three regimes follow (Figure 4.1). If $\bar\eta_r > \sigma_r^2/2$ resources grow, and for small volatility this soon becomes predictable. If $\bar\eta_r < \sigma_r^2/2$ resources decay despite a positive mean rate, with large fluctuations. At the critical point $\bar\eta_r = \sigma_r^2/2$, $t_*$ diverges and an agent cannot tell whether it is growing or declining. Because the drift is asymmetric, *a positive mean growth rate is not sufficient*: sustained growth requires both a positive mean and low volatility. The transition is a dynamic analogue of a phase transition and can occur at every scale, from individual lives to cities.

```{code-cell} python
:tags: [hide-input]
# Geometric random growth, Equation (4.6): same mean rate, three volatilities (invented values).
rng = np.random.default_rng(42)
dt, T, eta = 0.05, 60.0, 0.05
t = np.arange(0, T + dt, dt)
cases = [(0.10, c1, "low volatility"), (np.sqrt(2 * eta), ink2, "critical"), (0.45, c2, "high volatility")]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
medians = []
for sig, col, lab in cases:
    g = eta - sig**2 / 2
    steps = g * dt + sig * np.sqrt(dt) * rng.normal(size=(400, t.size - 1))
    lnr = np.hstack([np.zeros((400, 1)), np.cumsum(steps, axis=1)])
    ax.plot(t, np.median(lnr, axis=0), color=col, lw=2, label=f"{lab}: $\\gamma$ = {g:+.3f}")
    for k in range(3):
        ax.plot(t, lnr[k], color=col, lw=0.6, alpha=0.5)
    medians.append(np.exp(np.median(lnr[:, -1])))
ax.set_xlabel("Time (yr)"); ax.set_ylabel(r"$\ln[r(t)/r(0)]$")
ax.legend(fontsize=9, loc="lower left")
glue("med_low", float(medians[0]), display=False)
glue("med_high", float(medians[2]), display=False)
plt.show()
```

*Figure 4.1. Multiplicative random growth with the same mean growth rate (5% per year) and three volatilities. Thick lines are medians of 400 simulated trajectories and thin lines are individual examples. With low volatility the median agent multiplies its resources about {glue:text}`med_low:.0f`-fold in 60 years; at the critical volatility there is no typical growth; with high volatility the typical agent ends with about {glue:text}`med_high:.2f` of its initial resources even though the mean rate is positive.*

## 4.5 Taming volatility by feedback control

The mean and volatility of returns are largely set by the environment, but agents control their own expenditures. Write returns and expenditures relative to resources as $b_c = y/r = \bar b_c + v_c(t)$ and $a_c = c/r = \bar a_c + u_c(t)$, where $v_c$ is an uncontrollable fluctuation and $u_c$ an adjustment chosen by the agent. The error in the growth rate is then $\epsilon_r = v_c - u_c$. A standard engineering solution, as in a thermostat, is a **proportional-integral-derivative (PID) controller**,

\begin{equation*}
u_c(t) = k_P\,\epsilon_r(t) + k_I\int_0^t \epsilon_r(t')\,dt' + k_D\frac{d\epsilon_r}{dt}
\tag{4.8}
\end{equation*}

with constants $k_P$, $k_I$ and $k_D$ chosen by the agent. Only two numbers need to be remembered over time, so the rule is local and cheap. Differentiating gives a damped, driven oscillator for the error; the book derives it and its general solution. Without the derivative term ($k_D = 0$) and with the environmental forcing $dv_c/dt$ taken as white noise of intensity $\Omega^2$, the error follows an **Ornstein–Uhlenbeck process** that relaxes to zero mean at rate $k_I/(k_P+1)$ and settles into a normal distribution with variance

\begin{equation*}
\sigma_\epsilon^2 = \frac{\Omega^2}{2\,k_I\,(k_P+1)}
\tag{4.9}
\end{equation*}

Integral control ($k_I > 0$) is essential: it guarantees that the error averages to zero, and stronger control both speeds convergence and narrows the spread. The environment's variability raises the error variance proportionally, but adaptive spending filters much of it out. Effective control also creates strong correlations between income and costs over time, which is what a spatial equilibrium requires. Differences between agents in their environments and in the quality of their control then become a source of persistent inequality.

## 4.6 From individuals to groups

Averaging Equation (4.5) over a group of $N$ agents, with $r_N$ the group's mean resources, gives

\begin{equation*}
\frac{dr_N}{dt} = \left[\eta_N + \mathrm{cov}_N\!\left(\eta, \frac{r}{r_N}\right)\right] r_N
\tag{4.10}
\end{equation*}

where $\eta_N$ is the average growth rate of the members and the covariance measures whether richer members grow faster. This term, familiar from evolutionary theory as a selection effect, exposes a dilemma: growth that favors the already rich raises the group average but increases inequality, while growth that favors the poor reduces inequality but lowers the average. The tension can be resolved only if the average growth rate itself rises as inequality falls, for instance because more people can develop knowledge and enterprise (Chapter 9), and that is not automatic.

The volatility of the group average depends on how the members' fluctuations are correlated,

\begin{equation*}
\sigma_N^2 = \frac{1}{N^2}\sum_{j,k=1}^{N} \sigma_j \sigma_k \rho_{jk}
\tag{4.11}
\end{equation*}

where $\sigma_j$ is the volatility of member $j$ and $\rho_{jk}$ the correlation between members $j$ and $k$. If fluctuations are independent and equal, $\sigma_N^2 = \sigma^2/N$: pooling shrinks volatility, so the group's effective growth rate $\bar\eta - \sigma_N^2/2$ exceeds that of a typical member. This is a quantitative argument for pooling resources through insurance or public institutions. If fluctuations are fully correlated, as when everyone depends on the same employer, pooling does not help. Cities lie in between, because their residents share a common environment.

## 4.7 Cities, ergodicity and the invariance of scaling

Treating each city as a group, the book derives an equation of motion for the SAMIs of resources:

\begin{equation*}
\frac{d\xi_i}{dt} = (\gamma_i - \gamma) + (\epsilon_i - \epsilon) - \beta\,(\gamma_{N_i} - \gamma_N)
\tag{4.12}
\end{equation*}

where $\gamma_i$ and $\epsilon_i$ are the effective growth rate and fluctuation of city $i$, $\gamma_{N_i}$ its population growth rate, and quantities without index are averages over cities. The deviations behave essentially as **Brownian motion**, with drift terms that vanish when all cities share the same average growth rates. The intensive growth of the whole system, net of agglomeration effects, is $d\ln Y_0/dt = d\langle\ln Y\rangle/dt - \beta\,d\langle \ln N\rangle/dt$, the subject of Chapter 9.

Each city's trajectory is **ergodic** in the sense that its long-run growth rate converges to $\gamma_i$, with fluctuations decaying as $\sigma_i^2/t$. Whether the scaling exponent survives over time depends on how $\gamma_i$ varies with city size. Defining

\begin{equation*}
B_N = \frac{d\gamma_i}{d\ln N_i}, \qquad R_i(t) \propto N_i^{\,\beta + B_N t}
\tag{4.13}
\end{equation*}

the exponent becomes time dependent unless $B_N = 0$. $B_N$ plays the role of the beta function that describes how couplings "run" with scale in statistical physics, and true scale invariance corresponds to a fixed point, $B_N = 0$. Since mean growth rates rarely depend on size, the main source of running is the volatility term, $B_N \approx -\tfrac{1}{2}\,d\sigma_i^2/d\ln N$. If small cities are more volatile, exponents measured among them are biased, which may explain some reported variation in exponents.

For US metropolitan areas between 1969 and 2015, mean growth rates of wages show no dependence on city size, volatilities are an order of magnitude smaller than the mean rates and only weakly size dependent, and effective growth rates are independent of size. Scaling is therefore conserved, and the SAMIs diffuse: their mean squared displacement from a common starting point grows linearly in time (Figure 4.2), with faster and slower spells around recessions. SAMIs of flows such as wages add a drift (cities with higher returns on their resources pull ahead) and a narrow component of short-term noise, so their distribution is better described by two superposed Gaussians than by one.

```{code-cell} python
:tags: [hide-input]
# Synthetic SAMI diffusion: 300 cities, 47 years, random-walk deviations (invented step size).
rng = np.random.default_rng(5)
Nc, years, step = 300, 47, 0.032
xi = np.cumsum(rng.normal(0, step, (Nc, years)), axis=1)      # Equation (4.12) without drift
yrs = np.arange(1, years + 1)
msd = (xi ** 2).mean(axis=0)
D_fit = np.polyfit(yrs, msd, 1)[0]
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4))
for k in range(40):
    ax[0].plot(yrs, xi[k], color=c1, lw=0.6, alpha=0.5)
ax[0].plot(yrs, 2 * np.sqrt(msd), color=ink, lw=1.5); ax[0].plot(yrs, -2 * np.sqrt(msd), color=ink, lw=1.5)
ax[0].set_xlabel("Years since start"); ax[0].set_ylabel(r"SAMI $\xi_i$"); ax[0].set_title("Spreading trajectories")
ax[1].plot(yrs, msd, "o", ms=3, color=c2); ax[1].plot(yrs, D_fit * yrs, color=ink)
ax[1].set_xlabel("Years since start"); ax[1].set_ylabel(r"Mean of $\xi_i^2$"); ax[1].set_title("Linear growth of variance")
glue("D_fit", float(D_fit * 1000), display=False)
glue("var47", float(msd[-1]), display=False)
plt.show()
```

*Figure 4.2. Deviations from scaling generated as independent random walks for 300 synthetic cities, all starting at zero, with an invented annual step of 0.032. Left: 40 trajectories and the ±2 standard-deviation envelope. Right: the mean squared deviation grows linearly, with slope {glue:text}`D_fit:.2f`×10⁻³ yr⁻¹, reaching a variance of {glue:text}`var47:.3f` after 47 years.*

The flip side of this stability is that existing disparities between cities reverse extremely slowly. With variance accumulating at roughly this rate, the spread of SAMIs observed at any moment is the product of many decades of small, compounding events. Deviations from scaling therefore measure the accumulated identity and history of each place, and they quantify the sense in which urban development is path dependent.

## 4.8 Predictability, identity and universality

The chapter ends with two senses of universality. In the simplest sense, deviations from scaling are surprisingly small given everything that happens in cities, so cities can be modeled as slowly changing spatial equilibria. Where growth rates and fluctuations are larger, cities and whole regions show more special behavior and stronger identities, as in China and India. In a second, weaker sense, a statistical theory of growth predicts calculable corrections to scaling from fluctuations, and identifies the conditions (fixed points of scale transformations) under which power-law scaling is preserved. Quantities with higher volatility, such as crime and innovation, are natural places to test these predictions.

## 4.9 Worked example

An agent's resources have a mean growth rate $\bar\eta = 0.05$ yr⁻¹ and volatility $\sigma = 0.25$ yr⁻¹ᐟ². (a) Find its effective growth rate and the time $t_*$ needed for growth to emerge from the noise. (b) If 100 such agents with independent fluctuations pool their resources, what are the effective growth rate and $t_*$ of the pool? (c) A city's per capita income is 30% above the scaling expectation for its size. What is its SAMI, and with SAMI variance growing by 0.001 yr⁻¹ across cities, how long does it take for the typical spread of SAMIs to grow by that amount?

```{code-cell} python
eta, sig, Npool = 0.05, 0.25, 100   # Worked example: volatility, pooling and SAMIs
g1 = eta - sig**2 / 2                      # Equation (4.6)
t1 = sig**2 / g1**2                        # Equation (4.7)
sN2 = sig**2 / Npool                       # Equation (4.11), independent members
gN = eta - sN2 / 2
tN = sN2 / gN**2
xi_c = np.log(1.3)
t_spread = xi_c**2 / 0.001                 # time for variance to reach xi_c^2
glue("we_g1", float(g1), display=False)
glue("we_t1", float(t1), display=False)
glue("we_gN", float(gN), display=False)
glue("we_tN", float(tN), display=False)
glue("we_xi", float(xi_c), display=False)
glue("we_tsp", float(t_spread), display=False)
print(f"gamma = {g1:.4f}, t* = {t1:.0f} yr; pooled gamma = {gN:.4f}, t* = {tN:.2f} yr; xi = {xi_c:.3f}, t = {t_spread:.0f} yr")
```

(a) From Equation (4.6), $\gamma = 0.05 - 0.25^2/2 =$ {glue:text}`we_g1:.4f` yr⁻¹, less than half the mean rate. From Equation (4.7), $t_* = 0.0625/\gamma^2 \approx$ {glue:text}`we_t1:.0f` years: over a working life the agent cannot distinguish growth from luck.

(b) With independent fluctuations, Equation (4.11) gives $\sigma_N^2 = 0.0625/100$, so $\gamma_N \approx$ {glue:text}`we_gN:.4f` yr⁻¹ and $t_* \approx$ {glue:text}`we_tN:.2f` years. Pooling makes growth faster and almost immediately visible.

(c) The SAMI is $\xi = \ln 1.3 \approx$ {glue:text}`we_xi:.2f`. For the standard deviation of SAMIs across cities to grow by this amount, their variance must rise by $\xi^2 \approx 0.069$, which at 0.001 per year takes about {glue:text}`we_tsp:.0f` years. Large deviations from scaling are built over generations.

## 4.10 Key equations

- (4.1) Logarithmic scaling relation with city residuals.
- (4.2) Residuals (SAMIs) as deviations from the scaling relation and from the system's center.
- (4.3) Arithmetic mean at a given size for lognormal residuals.
- (4.4) Distance between SAMI trajectories for identifying kindred cities.
- (4.5) Budget condition: resources grow by the balance of income and costs.
- (4.6) Integrated multiplicative growth; effective growth rate $\gamma = \bar\eta - \sigma^2/2$.
- (4.7) Time for net growth to emerge from fluctuations.
- (4.8) PID control of expenditures.
- (4.9) Stationary error variance under proportional-integral control.
- (4.10) Group growth rate with the covariance (selection) term.
- (4.11) Volatility of a group average in terms of member volatilities and correlations.
- (4.12) Equation of motion for SAMIs.
- (4.13) Running of growth rates with size and its effect on the scaling exponent.

## 4.11 Check your understanding

1. Why is a SAMI a better indicator of a city's performance than a per capita quantity? Give an example of a ranking that would change.
2. Explain why an agent with a positive mean growth rate can still see its resources shrink over time.
3. An agent has $\bar\eta = 0.04$ yr⁻¹. What is the largest volatility $\sigma$ for which its resources still grow in the long run?
4. Using Equation (4.10), explain why maximizing average growth and reducing inequality can conflict, and what would have to be true for them not to.
5. If the residuals of a scaling relation have variance 0.09, by what factor does the arithmetic mean of $Y$ at a given size exceed $Y_0 N^\beta$?
6. What condition on growth rates ensures that a scaling exponent stays the same over time? What happens to the exponent if smaller cities have systematically higher volatility?

```{code-cell} python
:tags: [remove-cell]
glue("q3_sig", float(np.sqrt(2 * 0.04)), display=False)  # Answers to numerical questions
glue("q5_f", float(np.exp(0.09 / 2)), display=False)
```

```{admonition} Answers
:class: dropdown
1. Per capita quantities still contain the systematic effect of size: with superlinear scaling, larger cities have higher per capita incomes simply because they are larger. A SAMI compares each city with the expectation for its own size. A small university town may rank low in patents per capita among all cities but high by SAMI, because it produces far more patents than expected for a town of its size.
2. In multiplicative growth what compounds is the logarithm, whose long-run rate is $\gamma = \bar\eta - \sigma^2/2$. Losses hurt more than equal gains help (a 50% loss needs a 100% gain to recover), so if $\sigma^2/2 > \bar\eta$ the typical trajectory declines even though the average rate is positive.
3. Growth requires $\sigma^2 < 2\bar\eta$, so $\sigma < \sqrt{0.08} \approx$ {glue:text}`q3_sig:.2f` yr⁻¹ᐟ².
4. The group growth rate includes the covariance between growth rates and relative resources. If richer members grow faster, the covariance is positive and adds to group growth while widening inequality; policies that make poorer members grow faster make it negative and subtract from the average. Both goals can be met only if the average growth rate itself increases as inequality falls, for example because a more equal population can develop more knowledge and enterprise.
5. $e^{0.09/2} \approx$ {glue:text}`q5_f:.3f`, an increase of about 4.6%.
6. Effective growth rates must not depend on city size, $B_N = 0$. If small cities are more volatile, their effective growth rates are lower ($\gamma = \bar\eta - \sigma^2/2$), so $B_N > 0$ over the range of small cities; the scaling relation steepens over time and exponents fitted to small cities differ from those of large cities.
```

## 4.12 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 4.
- Bettencourt, L. M. A., Lobo, J., Strumsky, D., and West, G. B. (2010). Urban scaling and its deviations: Revealing the structure of wealth, innovation and crime across cities. *PLoS ONE*, 5(11), e13541.
- Gomez-Lievano, A., Youn, H., and Bettencourt, L. M. A. (2012). The statistics of urban scaling and their connection to Zipf's law. *PLoS ONE*, 7(7), e40393.
- Peters, O. (2019). The ergodicity problem in economics. *Nature Physics*, 15, 1216–1221.
- Gardiner, C. W. (2009). *Stochastic Methods: A Handbook for the Natural and Social Sciences* (4th ed.). Springer.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
