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

# 9. Growth, information and the rise of institutions

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 9.
```

```{admonition} Core ideas
:class: tip
1. Standard growth theory attributes long-run growth to knowledge, but models that treat ideas as an aggregate input suffer from scale effects and fine-tuning. A statistical treatment of information is needed.
2. Across nations, GDP per capita rises roughly exponentially with the urbanization rate, by about 4–5% per percentage point. Urbanization itself follows logistic curves whose speed differs greatly between countries.
3. The Price equation splits aggregate growth exactly into selection (people moving into higher-income places, firms and groups) and growth within each unit. Moving people from subsistence to urban economies gives a "speed boost" to national growth that is largest at intermediate urbanization.
4. Applied to two levels of organization, the same calculus yields Hamilton's rule: collectives grow when their benefits, weighted by how unequal groups are relative to how unequal their members are, exceed their costs.
5. For an agent who reinvests resources across uncertain events, the best long-run strategy is proportional allocation, and the growth rate gained from knowledge equals the mutual information between the agent's signals and the environment. Growth requires either free lunches or an information advantage.
6. Information aggregates through redundancy or synergy. Cities promote synergy through the division of knowledge, and institutions for public goods and common resources arise from context-specific collective action.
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

## 9.1 The question of growth

This chapter asks where economic growth comes from and how to compute its rate. The answer requires understanding how people learn, pool resources and information, and build organizations and institutions, from firms to the governance of shared resources. Cities are where such collective action is most necessary and most likely to succeed. The chapter reviews growth theory, revisits the link between urbanization and national income, decomposes growth across levels of organization, and develops a statistical theory connecting growth rates to information.

## 9.2 Knowledge in growth theory

### Exogenous growth

Equilibrium economics has trouble with growth, which requires change over time and often involves increasing returns and path dependence, the features that define cities. In the late 1950s Robert Solow asked how much of US growth a Cobb–Douglas production function could explain:

\begin{equation*}
Y = A_p\,L_p^{\alpha_y}K_p^{1-\alpha_y} \quad\Rightarrow\quad \ln A_p = \ln Y - \alpha_y \ln L_p - (1-\alpha_y)\ln K_p
\tag{9.1}
\end{equation*}

where $Y$ is total income (GDP), $L_p$ labor, $K_p$ capital, $\alpha_y$ the labor share of income (about 0.6–0.7 in the US) and $A_p$ the **total factor productivity** (TFP). Exponents summing to 1 mean constant returns to scale, which cities violate. Solow found that TFP, measured as this residual, kept growing, by roughly 1% per year in leading economies during the twentieth century. Something other than more labor and capital, plausibly technology or knowledge, drives growth, but it is hard to measure.

### Endogenous growth and its difficulties

**Endogenous growth theory**, led by Paul Romer from the late 1980s, made knowledge the engine: ideas are **nonrival** (using an idea does not use it up), largely nonexcludable, and produced by people using earlier ideas. The first models wrote output as $Y = A_p^{\sigma_A} L_p$ with ideas growing in proportion to the number of researchers. This produces a **scale effect** (not scaling): per capita growth is proportional to the size of the labor force and so accelerates without bound as population grows. A second generation adds diminishing returns to the stock of ideas,

\begin{equation*}
\frac{dA_p}{dt} = \delta_A\, f_A L_p\, A_p^{\phi_A} \quad\Rightarrow\quad \gamma_A = \frac{\gamma_L}{1-\phi_A}
\tag{9.2}
\end{equation*}

where $\delta_A$ is research productivity, $f_A$ the fraction of workers doing research, $\phi_A \le 1$ the returns to existing knowledge, $\gamma_A$ the long-run growth rate of ideas and $\gamma_L$ that of the labor force. The scale effect disappears but growth is now tied to population growth, which is counterfactual, and the solutions are fine-tuned: small parameter changes make them collapse or explode. Adding product variety with constant elasticity of substitution, as in the core–periphery model of Chapter 2, shifts the problem rather than solving it.

Jones and Romer turned the scale effect into a historical insight. With a fixed resource such as land and per capita income held at subsistence (a Malthusian regime), ideas grow as

\begin{equation*}
\frac{dA_p}{dt} = a_A\,A_p^{1/\alpha_y}, \qquad A_p(t) = \left[A_p(0)^{\frac{\alpha_y-1}{\alpha_y}} - \frac{1-\alpha_y}{\alpha_y}\,a_A\,t\right]^{-\frac{\alpha_y}{1-\alpha_y}}
\tag{9.3}
\end{equation*}

where $a_A$ combines ideas per worker, land and subsistence income, and $\alpha_y$ is now the share of the fixed resource. The solution diverges at a finite time, consistent with the faster-than-exponential growth of world output over the long run. The coupling between population, ideas and output creates a positive feedback, and modern per capita growth began when the demographic transition (Chapter 8) decoupled population from resources.

Other strands add structure: richer nations, like larger cities, have more diverse "product spaces" (Chapters 5 and 8); barriers to education, credit or professions cause **misallocation** of talent; and contrasts such as the two Koreas suggest that **institutions** matter, though which features help is ambiguous. What all lack is a statistical treatment of information.

## 9.3 Urbanization and national income

### An exponential relation

Across nations and years, GDP per capita $y$ grows roughly exponentially with the urbanization rate $u$ (in percent):

\begin{equation*}
\log_{10} y(u) = \log_{10} y(0) + a_y\,u \qquad\Longleftrightarrow\qquad y(u) = y(0)\,e^{a'_y u}, \quad a'_y = a_y \ln 10
\tag{9.4}
\end{equation*}

where $y(0)$ is income without cities and $a_y$ the slope. Pooled data give $a_y \approx 0.017$–0.023, so each percentage point of urbanization goes with about 4–5% higher income per capita. Cross sections for single years and the trajectories of individual countries over time give similar slopes, with China's and South Korea's somewhat steeper. The extrapolated rural intercept is near the subsistence level of about a dollar a day. Standard economics struggles to explain why the relation is so regular.

### Urbanization as a logistic process

Plotting against $u$ mixes two effects: the shift of people into cities and the growth of incomes within places. Over time, national urbanization follows a logistic curve,

\begin{equation*}
u(t) = \frac{u_M}{1 + e^{-s_u (t - t_0)}}, \qquad \frac{du}{dt} = s_u\,u\,(1-u), \quad s_u = \gamma_{N_U} - \gamma_{N_S}
\tag{9.5}
\end{equation*}

where $u_M \approx 1$ is the maximum level, $t_0$ the midpoint, and the speed $s_u$ equals the difference between urban and rural (subsistence) population growth rates (compare Equation 8.15). The fastest pace, $s_u/4$, occurs at $u = 1/2$. The characteristic time $1/s_u$ varies widely: several decades for the United States, Britain or France, under twenty years for Japan and about eight years for South Korea.

## 9.4 Decomposing growth: the Price equation

### Urban and subsistence economies

How does moving people between sectors affect national growth? Write log income per capita as a population-weighted average over urban ($U$) and subsistence ($S$) sectors, $\ln y = \sum_i n_i \ln y_i$ with $n_U = u$ and $n_S = 1 - u$. Its change over time splits into a change in shares and a change in incomes, the **Price equation** of evolutionary biology. For the two sectors,

\begin{equation*}
\gamma_y = \frac{d\ln y}{dt} = \gamma_S + u\,(\gamma_U - \gamma_S) + v_u \ln\frac{y_U}{y_S}
\tag{9.6}
\end{equation*}

where $\gamma_y$ is national per capita income growth, $\gamma_U$ and $\gamma_S$ are income growth rates within each sector (not the population growth rates of Equation 9.5) and $v_u = du/dt$ is the speed of urbanization. The last term is a **selection** effect: each person who moves from a low-income to a high-income sector raises the average. Because $v_u$ peaks at intermediate urbanization, so does the boost (Figure 9.1). This matches the data: national growth rates average about 2.7% per year at 40–60% urbanization and are lower in mostly rural and fully urban countries. Fits suggest $\gamma_S \approx 0$, $\gamma_U \approx 1.2$% per year and an initial log income ratio of about 3.2 (a factor of about 25). Integrating (9.6) recovers Equation (9.4): the slope $a'_y$ is set mainly by the urban–rural income gap at the start of urbanization, which in turn reflects the superlinear scaling of Chapter 3. Rapid urbanizers such as Japan, South Korea and China benefit most, but they will find high growth harder to sustain once sorting into cities is complete.

```{code-cell} python
:tags: [hide-input]
# National growth from Equation (9.6): logistic urbanization with different characteristic times.
gU, gS, a0 = 0.012, 0.0, 3.2                    # urban, subsistence income growth; ln(yU/yS) at midpoint
t = np.linspace(-400, 400, 8001)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
peaks = {}
for tau, col in zip([15, 30, 60], [c2, c1, c3]):
    s = 1 / tau
    u = 1 / (1 + np.exp(-s * t))
    vu = s * u * (1 - u)                          # Equation (9.5)
    lnratio = a0 + (gU - gS) * t
    gy = gS + u * (gU - gS) + vu * lnratio        # Equation (9.6)
    ax.plot(100 * u, 100 * gy, color=col, lw=2, label=f"$1/s_u$ = {tau} years")
    peaks[tau] = 100 * gy.max()
ax.plot(100 * u, 100 * (gS + u * (gU - gS)), color=ink2, ls="--", lw=1.2, label="no selection term")
ax.set_xlabel("Urbanization rate $u$ (%)"); ax.set_ylabel(r"Growth of GDP per capita $\gamma_y$ (% per yr)")
ax.set_xlim(0, 100); ax.set_ylim(0, 8); ax.legend(fontsize=9, loc="upper right")
glue("pk15", float(peaks[15]), display=False)
glue("pk60", float(peaks[60]), display=False)
plt.show()
```

*Figure 9.1. National per capita growth during urbanization, Equation (9.6), with invented parameters: urban incomes growing 1.2% per year, subsistence incomes not growing, and an urban–rural log income ratio of 3.2 at the midpoint. The selection term produces a hump at intermediate urbanization, peaking near {glue:text}`pk15:.1f`% per year when urbanization takes 15 years and near {glue:text}`pk60:.1f`% per year when it takes 60. Without it (dashed), growth would rise only slowly with $u$.*

### Many levels of selection

The same decomposition applies at every level: urban and rural places, cities within the urban sector, firms within cities and individuals within firms. Let $w_i/\bar w$ be the relative rate at which a unit $i$ gains people (its "fitness" in evolutionary language, without biological meaning), so that shares change as $n_i' = (w_i/\bar w)\,n_i$. Then exactly

\begin{equation*}
\gamma_y = \mathrm{cov}_i\!\left(\frac{w_i}{\bar w}, \ln y_i\right) + E_i\!\left[\frac{w_i}{\bar w}\,\gamma_i\right]
\tag{9.7}
\end{equation*}

where the covariance runs over units, $E_i$ is the population-weighted average, and $\gamma_i$ is growth within unit $i$, which can itself be expanded in the same way at the next level down. The covariance terms measure **sorting**: migration toward richer places, moves between cities, job changes between firms. The final term is the endogenous growth of individuals in their own context. Unlike growth accounting with an assumed production function, Equation (9.7) is an identity, so with data on personal and firm incomes one can measure which levels of organization contribute most. If relative growth rises with income, $(w_i - \bar w)/\bar w = a_w \ln y_i + \epsilon_i$ with $a_w > 0$ and $\epsilon_i$ noise, then

\begin{equation*}
\mathrm{cov}_i\!\left(\frac{w_i}{\bar w}, \ln y_i\right) = a_w\,\mathrm{var}(\ln y)
\tag{9.8}
\end{equation*}

so selection toward higher-income units always contributes positive growth in proportion to the variance of log incomes. Successful nations, cities and firms then raise aggregate income "as if led by an invisible hand", provided their opportunities remain open to others.

### Cooperation and Hamilton's rule

Levels of organization also conflict: firms resent taxes, workers resent low wages. The book frames this with the evolutionary calculus of altruism. Suppose belonging to a group of $N$ members costs each person $c_C$ per link but returns a benefit $b_C$ times the group's pooled resources, shared according to an allocation $n_{ij}$. With two levels (individuals in groups), the selection terms of (9.7) combine into

\begin{equation*}
\gamma_y = (N-1)\,E_i\!\left[\sigma^2_{\ln y_i}\right]\big[(b_C\,\bar n - c_C)\,r_y - c_C\big], \qquad r_y = \frac{\sigma^2_{\ln y}}{E_i\!\left[\sigma^2_{\ln y_i}\right]}
\tag{9.9}
\end{equation*}

where $\sigma^2_{\ln y_i}$ is the variance of log incomes within group $i$, $\bar n$ the average share of pooled resources received, and $r_y$ a **coefficient of relatedness** comparing inequality across the population with inequality within groups. Growth is positive when $(b_C\bar n - c_C)\,r_y > c_C$, which is **Hamilton's rule**. Groups thrive when cooperation pays well and benefits are shared fairly within them: fair, cooperative groups grow fastest. If every organization had the same unequal internal distribution, people could not choose better ones and would be tempted to free-ride. Self-interest understood narrowly at a single level produces little cooperation and low incomes; enlightened self-interest sustains collectives that pool knowledge, though they require an initial leap of trust.

## 9.5 Growth as information

### Allocating resources under uncertainty

Why are collectives more productive? The book's answer draws on information theory, the mathematics of betting and evolutionary theory. Information, measured in bits, is a measure of **choice**: about 20 well-chosen yes/no questions identify anything in the world. People in cities constantly choose how to spend time and resources among uncertain opportunities, and resources that are reinvested over many cycles grow multiplicatively, so maximizing the long-run growth rate is equivalent to maximizing the expected logarithm of resources.

Let the environment take states $e_i$ with probabilities $P(e_i)$. An agent splits its resources in fractions $f_r(e_i)$ (summing to 1) across these states, and if state $e_i$ occurs, the stake on it is multiplied by a payoff $o(e_i)$. Over many cycles the average growth rate per cycle is

\begin{equation*}
\bar\eta_r = \sum_i P(e_i)\,\ln\big[o(e_i)\,f_r(e_i)\big]
\tag{9.10}
\end{equation*}

It is maximized by **proportional betting**, $f_r(e_i) = P(e_i)$, whatever the payoffs, giving

\begin{equation*}
\bar\eta_r^{\max} = \langle \ln o\rangle - H(e), \qquad H(e) = -\sum_i P(e_i)\ln P(e_i)
\tag{9.11}
\end{equation*}

where $\langle \ln o \rangle$ is the average log payoff and $H(e)$ the Shannon entropy of the environment. Positive growth requires a **free lunch**, average rewards large enough to beat the environment's unpredictability, such as sunlight for a farmer or public investment in a city. Unpredictability costs growth, which is one reason specialized, more controlled environments can pay. If payoffs are set by a market whose odds reflect its estimated probabilities $P_m$, $o(e_i) = 1/P_m(e_i)$, then

\begin{equation*}
\bar\eta_r = D_{KL}(P \,\|\, P_m) - D_{KL}(P \,\|\, f_r)
\tag{9.12}
\end{equation*}

An agent gains from the market's errors and loses from its own; if the market is right, no one can grow. Without free lunches, growth requires an information advantage (Figure 9.2).

### Signals, learning and mutual information

Suppose the agent observes a signal $s_j$, from experience, education, research or other people, before allocating. The best strategy is then $f_r(e_i \mid s_j) = P(e_i \mid s_j)$, and the gain in growth rate from using the signal is

\begin{equation*}
\Delta\bar\eta_r = I(e;s) = \sum_{i,j} P(e_i, s_j)\,\ln\frac{P(e_i, s_j)}{P(e_i)\,P(s_j)}
\tag{9.13}
\end{equation*}

the **mutual information** between environment and signal, for any payoff structure. Knowledge raises growth by exactly the information it carries about opportunities, which explains why valuable information is local and scarce, and why people seek it. Agents learn the conditional probabilities through Bayesian updating, $f_r(e_i \mid s_j) = [P(s_j \mid e_i)/P(s_j)]\,f_r(e_i)$, exploring when naive and exploiting once their knowledge is good. Imperfect learning lowers growth by $D_{KL}[P(e \mid s)\,\|\,f_r(e \mid s)]$, so the best learners grow fastest.

```{code-cell} python
:tags: [hide-input]
# Kelly-type growth, Equations (9.10)-(9.13): two states, market odds 2:1 on each (P_m = 1/2).
f = np.linspace(0.01, 0.99, 400)
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
for P, col in zip([0.6, 0.7, 0.8], [c3, c1, c2]):
    eta = P * np.log(2 * f) + (1 - P) * np.log(2 * (1 - f))       # Equation (9.10)
    ax[0].plot(f, eta, color=col, lw=2, label=f"$P(e_1)$ = {P}")
    ax[0].plot(P, eta.max(), "o", color=col, ms=5)
ax[0].axhline(0, color=ink2, lw=0.8)
ax[0].set_ylim(-0.4, 0.25); ax[0].set_xlabel("Fraction allocated to $e_1$, $f_r$")
ax[0].set_ylabel(r"Growth rate $\bar\eta_r$ (per cycle)"); ax[0].legend(fontsize=8, loc="lower center")
ax[0].set_title("Optimum at $f_r = P$")
# Simulated resources: agent with no signal vs. agent with an 80%-reliable signal, fair odds, P(e1)=0.5.
rng = np.random.default_rng(9)
T, runs = 100, 200
e = rng.random((runs, T)) < 0.5                                   # True if e1 occurs
sig = np.where(rng.random((runs, T)) < 0.8, e, ~e)                # signal correct 80% of time
f_sig = np.where(sig, 0.8, 0.2)                                   # stake on e1 given the signal
r_sig = np.cumsum(np.log(2 * np.where(e, f_sig, 1 - f_sig)), axis=1)
H2 = -(0.8 * np.log(0.8) + 0.2 * np.log(0.2))
I_th = np.log(2) - H2                                             # Equation (9.13)
ax[1].plot(np.median(r_sig, axis=0) / np.log(10), color=c1, lw=2, label="80%-reliable signal")
ax[1].plot(np.zeros(T), color=c2, lw=2, label="no signal, $f_r = P$")
ax[1].plot(np.arange(T) * I_th / np.log(10), color=ink, ls="--", lw=1, label="$I(e;s)$ per cycle")
ax[1].set_xlabel("Cycles"); ax[1].set_ylabel(r"$\log_{10}$ resources (median)")
ax[1].set_title("Information as growth"); ax[1].legend(fontsize=8, loc="upper left")
glue("I_th", float(I_th), display=False)
glue("I_sim", float(np.median(r_sig[:, -1]) / T), display=False)
glue("dkl7", float(0.7 * np.log(1.4) + 0.3 * np.log(0.6)), display=False)
plt.show()
```

*Figure 9.2. Growth from information with two equally priced outcomes (payoff 2 on each). Left: the growth rate of Equation (9.10) as a function of the fraction staked on outcome 1; it peaks where the stake equals the true probability, and the peak equals $D_{KL}(P\,\|\,P_m)$, for example {glue:text}`dkl7:.3f` per cycle for $P = 0.7$. Overbetting quickly turns growth negative. Right: when outcomes are equally likely, an agent without information cannot grow, while an agent with a signal that is right 80% of the time grows at {glue:text}`I_sim:.3f` per cycle in simulation, close to the mutual information {glue:text}`I_th:.3f` (natural logarithms).*

### Redundancy and synergy

Information does not add up like energy. For two agents with signals $s_1$ and $s_2$,

\begin{equation*}
I(e;\{s_1,s_2\}) = I(e;s_1) + I(e;s_2) - R_I, \qquad R_I = I(s_1;s_2) - I(s_1;s_2 \mid e)
\tag{9.14}
\end{equation*}

where $R_I$ is the **coefficient of redundancy**. If $R_I > 0$, the agents know overlapping things and together know less than the sum, as in subsistence societies where every household replicates the same knowledge. Total information then does not grow with population; such societies grow slowly but stably (Chapter 7). If $R_I < 0$, information is **synergistic**: like the blind men describing an elephant, each holds a different piece and together they know more than the sum. Maximizing the growth of a collective therefore means arranging people so that their knowledge overlaps little but combines well toward a shared goal, the deep division of labor and knowledge that makes complex products possible.

Cities contain both. In US cities the number of professions scales as $N^{5/6}$, so each person covers fewer professions, $D_s/N \propto N^{-\delta}$, but spends proportionally more time on each, $t \propto N^{\delta}$ (Chapter 5). If information per person is the product of the two, it is independent of city size: depth compensates for narrowness. Income growth rates can then be similar across cities, consistent with Gibrat's law (Chapter 8), while national growth depends on how many people take part in collective learning.

### Institutions and public goods

Institutions that support pooling, for conflict resolution, basic services and common resources, are themselves products of collective action. Elinor Ostrom's synthesis of fieldwork on fisheries, forests and irrigation identified factors that favor or hinder self-governance of commons: very large, highly valuable, open-access resources with many diverse users who do not communicate tend to collapse, while leadership, shared norms and social capital, knowledge of the resource and the freedom to set local rules help. "Simple blueprints" do not work. Cities have repeatedly developed institutions for such problems (public works, metropolitan authorities, police, transit, parks, education and research), and their many organizations allow experiments with collective-choice rules; places that lack these are the areas of concentrated disadvantage of Chapter 6. Knowledge is itself a public good: because it is nonrival, much of its value escapes its creators, so it needs social investment and a fair sharing of its benefits.

## 9.6 Cities as constructed niches

Growth and change come from new productive information: better knowledge about where to put time and resources among uncertain, open-ended opportunities. Seizing free lunches and channeling scarce local knowledge into collective arrangements are the essence of the process, and cities are the environments built to make this possible. Because choices about where to live, work and collaborate are shaped by existing organizations, growth is path dependent and amplifies early ideas, not necessarily the best ones. Endogenous growth in frontier urban economies is about 1–3% per year, a doubling each generation. Since economic potential is formed early in life (Chapter 6), sustaining growth means giving as many people as possible, from childhood, access to knowledge and to environments where collaboration is natural, safe and rewarding.

## 9.7 Worked example

(a) A country urbanizes from 30% to 60%. Using Equation (9.4) with $a_y = 0.02$, by what factor does GDP per capita rise? (b) A country is 50% urban, with $1/s_u = 40$ years, urban incomes growing at $\gamma_U = 1.2$% per year, $\gamma_S = 0$ and $\ln(y_U/y_S) = 3.2$. Compute the national growth rate from Equation (9.6) and its selection part. (c) A trader faces two equally likely outcomes with fair odds of 2 on each. How fast can she grow without information, and with a signal that is right 75% of the time?

```{code-cell} python
# Worked example: urbanization-income relation, speed boost and value of information
fac = 10 ** (0.02 * (60 - 30))                               # Equation (9.4)
s, u = 1 / 40, 0.5
vu = s * u * (1 - u)                                         # Equation (9.5)
sel = vu * 3.2
gy = 0.0 + u * 0.012 + sel                                   # Equation (9.6)
p = 0.75
I = np.log(2) + p * np.log(p) + (1 - p) * np.log(1 - p)      # Equation (9.13), nats per cycle
for nm, v in [("we_fac", fac), ("we_vu", 100 * vu), ("we_sel", 100 * sel), ("we_gy", 100 * gy),
              ("we_I", I), ("we_Ib", I / np.log(2)), ("we_x", np.exp(20 * I))]:
    glue(nm, float(v), display=False)
print(f"factor {fac:.2f}; v_u {100*vu:.3f}%/yr, selection {100*sel:.2f}%, total {100*gy:.2f}%; I = {I:.4f} nats")
```

(a) The income ratio is $10^{0.02 \times 30} = 10^{0.6} \approx$ {glue:text}`we_fac:.2f`: doubling the urban share from 30% to 60% goes with roughly four times the income per capita.

(b) At $u = 0.5$, $v_u = s_u/4 = 0.025/4 =$ {glue:text}`we_vu:.3f`% per year. The selection term is $v_u \times 3.2 \approx$ {glue:text}`we_sel:.1f`% per year and the within-sector term $0.5 \times 1.2\% = 0.6\%$, so $\gamma_y \approx$ {glue:text}`we_gy:.1f`% per year. Most of the growth comes from people moving into the higher-income urban economy rather than from income growth within it.

(c) Without information the best strategy is to stake half on each outcome, which returns exactly her resources each cycle: zero growth, since $\langle \ln o\rangle = \ln 2 = H(e)$. With the signal, Equation (9.13) gives $I = \ln 2 + 0.75\ln 0.75 + 0.25\ln 0.25 \approx$ {glue:text}`we_I:.3f` nats ({glue:text}`we_Ib:.2f` bits) per cycle, so after 20 cycles her resources have grown by a factor of about {glue:text}`we_x:.0f`.

## 9.8 Key equations

- (9.1) Cobb–Douglas production and total factor productivity as a residual.
- (9.2) Semi-endogenous growth of ideas and its link to labor-force growth.
- (9.3) Malthusian coupling of ideas and population: growth toward a finite-time singularity.
- (9.4) Exponential relation between GDP per capita and urbanization rate.
- (9.5) Logistic urbanization and its speed.
- (9.6) Two-sector Price equation: within-sector growth plus a selection "speed boost".
- (9.7) Multilevel Price equation: sorting (covariance) plus within-unit growth.
- (9.8) Selection toward higher income always contributes positive growth.
- (9.9) Two-level growth and Hamilton's rule with the coefficient of relatedness.
- (9.10) Long-run growth rate of reinvested resources over uncertain events.
- (9.11) Maximum growth under proportional allocation: average log payoff minus entropy.
- (9.12) Growth against market odds as a difference of Kullback–Leibler divergences.
- (9.13) Value of a signal: growth gain equals mutual information.
- (9.14) Joint information of two agents: redundancy and synergy.

## 9.9 Check your understanding

1. What is the scale effect in early endogenous growth models, and why is it considered counterfactual?
2. Using Equation (9.6), explain why national growth tends to be highest at intermediate urbanization. What happens once a country is fully urban?
3. Why does Equation (9.8) imply that selection toward richer units always contributes positive growth? What is required for that growth to benefit the whole population?
4. State Hamilton's rule in this chapter's terms. How does unequal distribution of benefits within groups affect the formation of collectives?
5. An environment has three equally likely states and fair odds (payoff 3 on each). What is the maximum growth rate for an agent without information, and with perfect information?
6. Give an example of redundant and of synergistic information in an urban economy. Which kind grows with population?

```{code-cell} python
:tags: [remove-cell]
glue("q5_perfect", float(np.log(3)), display=False)  # Answers to numerical questions
```

```{admonition} Answers
:class: dropdown
1. Per capita growth comes out proportional to the size of the population (or research workforce), so larger and growing economies would grow faster and faster. Real per capita growth rates have stayed roughly constant while populations grew many times over.
2. The selection term $v_u \ln(y_U/y_S)$ is largest when urbanization is fastest, at about half urban, because people are moving from low-income to high-income sectors at the highest rate. When urbanization is complete, $v_u \to 0$ and growth falls back to the within-sector rate $\gamma_U$.
3. The covariance equals $a_w$ times the variance of log incomes, which is never negative; with $a_w > 0$ the term is positive whenever incomes differ. For the gain to be shared, people must be able to move into the successful units, and those units must remain open rather than capturing opportunities for a few.
4. Growth is positive when the net benefit of cooperation times relatedness exceeds its cost, $(b_C\bar n - c_C)\,r_y > c_C$. Unequal sharing within groups raises within-group variance, lowering $r_y$, so collectives form and spread more easily when their benefits are distributed fairly.
5. Without information, $\bar\eta_r = \ln 3 - \ln 3 = 0$. With perfect information the agent stakes everything on the right state each time and grows at $\ln 3 \approx$ {glue:text}`q5_perfect:.2f` nats per cycle, equal to the entropy of the environment, which is also the mutual information.
6. Redundant: many small shops offering the same service with the same know-how. Synergistic: engineers, designers, lawyers and marketers whose different knowledge combines in one product. Synergistic information can grow with population as the division of knowledge deepens; redundant information does not.
```

## 9.10 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 9.
- Solow, R. M. (1957). Technical change and the aggregate production function. *Review of Economics and Statistics*, 39(3), 312–320.
- Romer, P. M. (1990). Endogenous technological change. *Journal of Political Economy*, 98(5), S71–S102.
- Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926.
- Ostrom, E. (1990). *Governing the Commons: The Evolution of Institutions for Collective Action*. Cambridge University Press.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
