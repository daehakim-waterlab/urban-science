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

# 7. Early settlements and the history of urbanization

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 7.
```

```{admonition} Core ideas
:class: tip
1. Looking back in history strips away modern features such as markets and democracy and reveals what all cities share: ways of resolving conflict, producing and storing energy, acting collectively and redistributing resources.
2. Cities arose independently in the Old and New Worlds with a similar "urban package" of technologies for accounting, writing, law and politics. This convergent evolution makes historical cities a natural test of urban scaling theory.
3. Archaeological settlements follow the same scaling relations as modern cities: settled area grows sublinearly with population ($\alpha \approx 2/3$ for small amorphous sites, approaching $5/6$ for larger networked ones), and construction and economic output grow superlinearly.
4. Mobile hunter-gatherer camps show the opposite pattern: camp area grows superlinearly with population ($\alpha \approx 1.5$–$2$), because families keep their distance to reduce conflict, while whole foraging areas densify sublinearly.
5. A simple model that balances energy from foraging against the benefits and costs of socializing (movement and scalar stress) explains both regimes. Permanent settlement requires innovations that lower the cost of living close to non-kin.
6. Premodern economic growth was real but tiny and volatile, roughly 0.1–0.3% per year, too slow to be noticed or deliberately sustained.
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

## 7.1 What history can tell us about cities

Discussions of cities usually emphasize recent institutions such as capitalism, democracy or property rights. Looking further back shows that these are not essential. What all urban societies share are more general needs of any large group of people living together: resolving conflict, producing and storing energy, acting collectively, sustaining an identity and redistributing resources. The chapter tests whether the quantitative regularities of earlier chapters, the view of cities as **social reactors** that concentrate interactions in space and time, also hold for early settlements.

Humans are not physically specialized for any environment. Their advantage lies in general-purpose brains, used above all to deal with other people, and in the ability to reshape their surroundings. For most of the roughly 200,000 years of our species' history, humans lived as mobile hunter-gatherers. Permanent settlements and cities appeared only in about the last 10,000 years, and understanding why requires looking at both the drivers of, and the barriers to, living together at larger scales. The chapter moves from early cities (archaeology and history), to hunter-gatherer camps (ethnography and a simple model), and finally to the puzzle of slow economic growth before the Industrial Revolution.

## 7.2 Explanations for the first cities

The earliest known permanent settlements, such as Jericho in the Levant and Çatalhöyük in Anatolia, were agglomerations of farming households with at most a few thousand people, closer to small agricultural towns than to cities embedded in an urban system. By the time of the first Mesopotamian cities, however, most urban ingredients were in place. The book rejects the common view that true cities exist only within systems of cities (Chapter 8), since the smallest possible urban system would contain just one city.

Classical explanations each emphasize one function. Lewis Mumford identified defense, markets and religion as the core functions of early cities. Others stressed the pooling, storage and redistribution of resources, the rise of the state, or population pressure: the anthropologist Robert Carneiro argued that conquest or growth forced societies to develop political, religious and economic organization, and with it stratification and inequality. Ideas related to central place theory (Chapter 8) emphasize shared infrastructure, such as canals or trade routes, that required coordinated labor and produced surpluses supporting full-time administrators and priests. All of these probably played a role, but none provides a general path. The book instead asks how similar ancient settlements were to modern cities in their spatial costs and benefits, as captured by scaling relations.

## 7.3 The urban package and independent inventions

The strongest test of a general theory is a repeated experiment. Cities were invented independently in the Old World and in the pre-Columbian Americas, a case of **convergent evolution** in which similar functions arise from separate histories. The archaeologist Robert McCormick Adams compared early Mesopotamia and pre-Hispanic Mexico in the 1960s, arguing that both were variants of one underlying process. Such comparisons were controversial, criticized as deterministic by some and opposed by those who stressed the uniqueness of each culture. The book's position is that quantitative regularities follow from weak constraints on averaged behavior and leave ample room for choice, agency and culture.

The earliest cities came with a whole **urban package** of innovations: standardized rations and measures, mass construction, records of property and transactions, written laws with standard penalties, accounting, mathematics and timekeeping, political hierarchy, and abundant religious and artistic objects. Writing itself began as a combination of numbers, accounts and a limited script, so data, mathematics and language were born together. Many of these elements are absent from the simplest human societies, which use land and organize social life in quantitatively different ways.

When the Spanish reached Tenochtitlán in the early sixteenth century, they found a city of perhaps 200,000 people with a market larger and better ordered than any they had seen in Europe. It was the capital of a regional system of settlements in the Basin of Mexico with about 2,000 years of history, and it showed that markets, politics, religion and dense daily life had been invented twice.

## 7.4 Scaling in the archaeological record

### Area and population

Archaeological surveys of the Basin of Mexico cover every site from hamlets to the largest city across four cultural periods. Population cannot be counted directly, so it is estimated from proxies: the density of pottery fragments (sherds), which accumulate in proportion to people and time, and counts of houses and rooms, which indicate housing capacity; agreement between the two provides a check. The theory of Chapter 3 then predicts how settled area $A$ grows with population $N$,

\begin{equation*}
A(N) = a\,N^{\alpha}, \qquad \alpha = \tfrac{2}{3} \;\text{(amorphous)}, \quad \alpha = \tfrac{5}{6} \;\text{(networked)}
\tag{7.1}
\end{equation*}

where $a$ is the area of a settlement of one person (a baseline inverse density). A small **amorphous settlement**, a cluster of houses without streets or planned infrastructure, should follow $\alpha = 2/3$, whereas a city with a street network should follow $\alpha = 5/6$. Pooling all sites gives sublinear exponents in every period, somewhat above 2/3 because small amorphous sites dominate the sample. Separating the few large, spatially organized sites from the many small ones yields exponents close to the networked value for the former and close to 2/3 for the latter. Modern agricultural villages in the same region also follow $\alpha \approx 2/3$ but with a larger $a$, a lower density probably made possible by better transport.

Socioeconomic outputs follow the superlinear form of Chapter 3,

\begin{equation*}
Y(N) = Y_0\,N^{\beta}, \qquad \beta \approx 1 + \delta \approx \tfrac{7}{6}
\tag{7.2}
\end{equation*}

where $Y$ is an output such as the volume of construction and $Y_0$ a prefactor. Pre-Hispanic societies had no money in the modern sense, so wealth must be measured through proxies. In the Basin of Mexico, both monumental architecture and house-mound volume grow with exponents near 1.2, with lognormal deviations like those of modern cities (Chapter 4). Similar results have been found for ancestral Pueblo sites in the American Southwest and for pre-Hispanic settlements in Peru, where the prefactors rose when the region was absorbed into the Inca Empire, an episode of improved living standards.

### Classical, medieval and early modern cities

Roman cities, studied through a large database of plans and monuments, also show consistent scaling, but with a twist. Their area grows with an exponent near 2/3, as for amorphous settlements, even though Roman towns had planned street grids. The book reconciles this by letting the network's characteristic length scale vary with population, so that infrastructure is compressed in small cities; streets occupied a roughly fixed fraction of land, which made large Roman cities very crowded and led to traffic rules such as restrictions on wheeled vehicles. Medieval European cities around 1300 show area exponents between 2/3 and 5/6, approaching the networked value for the widest range of sizes. Tax records for English towns in the 1520s, which mostly capture movable wealth and income rather than land, scale superlinearly with exponents somewhat above 7/6, possibly inflated by undercounting of poor residents in larger towns. Similar studies now cover many societies, and new methods such as LiDAR surveys of forested regions (for example the low-density cities of the Maya and Angkor) are expanding the record. The evidence so far suggests that increasing returns to population scale are a general feature of human settlements.

## 7.5 Camps without cities

Most hunter-gatherers are mobile, moving several times a year to follow resources; a few, such as the salmon-fishing peoples of the Pacific Northwest, lived in permanent villages thanks to unusually rich environments. Mobile groups go through cycles of **fusion and fission**, gathering in large camps at some seasons and dispersing into family units at others. They are typically egalitarian, share food, store little, and often resolve disputes by moving away. In camps, privacy comes only from distance, and that distance is organized by kinship: closely related families camp near each other and more distant kin farther away.

### The ring model

Ethnographers of the San of southern Africa described a **ring model** in which families place their shelters around the edge of a roughly circular camp. If $N_F$ families are spaced a distance $l_F$ apart along the perimeter, then $2\pi R = l_F N_F$, and with $N = n_F N_F$ people,

\begin{equation*}
R = \frac{l_F N_F}{2\pi} \;\Rightarrow\; A(N) = \pi R^2 = \frac{l_F^2}{4\pi n_F^2}\,N^2
\tag{7.3}
\end{equation*}

where $R$ is the camp radius, $l_F$ the spacing between family sites and $n_F$ the average family size. Camp area grows as the *square* of population, so density falls as camps grow,

\begin{equation*}
n_A = \frac{N}{A} = \frac{4\pi n_F^2}{l_F^2}\,N^{-1}
\tag{7.4}
\end{equation*}

the opposite of the implosion of people into cities. A large worldwide compilation of hunter-gatherer camps confirms that camp area always scales superlinearly, with exponents around 1.5–1.7 that vary with culture and environment, smaller than the ring model's 2. Over whole foraging ranges the pattern reverses: larger groups use land more intensively, with sublinear exponents between about 2/3 and 1.

### Scalar stress

Why should people spread out when they gather? The anthropologist Gregory Johnson proposed the idea of **scalar stress**: as a group grows, the number of possible pairs grows roughly as the square of its size, so disputes multiply and consensus becomes harder. This is a negative network effect, the social counterpart of the diseconomies of scale of Chapter 2. Conflict between extended families appears to be the main source of stress and of group fission, which explains why camps place unrelated families farther apart.

## 7.6 A model of foraging and socializing

The book builds a minimal model from these ingredients. Let $E_{HG}$ be the energy stock and $I_{HG}$ the stock of social products (shared knowledge, culture, social capital) of a typical person, with dynamics

\begin{equation*}
\frac{dE_{HG}}{dt} = \gamma_0 - G_E\,\frac{N}{A}, \qquad \frac{dI_{HG}}{dt} = G\,\frac{N}{A} - \gamma_C
\tag{7.5}
\end{equation*}

where $\gamma_0$ is the energy the environment provides per person per unit time, $G_E$ the reduction in each person's harvest caused by every other person per unit area, $G$ the social benefit per interaction and $\gamma_C$ the cost of socializing. Both rates change sign at a critical density:

\begin{equation*}
\frac{dE_{HG}}{dt} = G_E\left(n_E - \frac{N}{A}\right), \qquad \frac{dI_{HG}}{dt} = G\left(\frac{N}{A} - n_I\right), \qquad n_E = \frac{\gamma_0}{G_E}, \quad n_I = \frac{\gamma_C}{G}
\tag{7.6}
\end{equation*}

Energy accumulates only below the density $n_E$ and social products only above $n_I$. If the environment is poor and socializing costly, $n_E < n_I$ and no density satisfies both, so a group must alternate between dispersed periods that replenish energy and gatherings that replenish social life: fusion and fission. If the environment is rich or socializing cheap, $n_I < n_E$, and a population can stay at a density where both grow, the precondition for a permanent settlement.

The cost of socializing depends on the size of the area used. The book writes

\begin{equation*}
\gamma_C = c_{T_0}\,R + c_{ss}\,\frac{l_{ss}}{R}
\tag{7.7}
\end{equation*}

where $R$ is the radius of the camp or foraging area ($A \sim R^2$), $c_{T_0}$ the cost of movement per unit distance, $c_{ss}$ the cost of scalar stress and $l_{ss}$ the distance below which scalar stress becomes strong. The first term penalizes large areas and the second crowding. Setting $dI_{HG}/dt = 0$ with density $N/R^2$ gives a cubic equation for the radius,

\begin{equation*}
R^3 + R_*^2\,R - \frac{G}{c_{T_0}}\,N = 0, \qquad R_* = \sqrt{\frac{c_{ss}\,l_{ss}}{c_{T_0}}}
\tag{7.8}
\end{equation*}

where $R_*$ is the radius at which scalar stress and movement costs are equal. (The book's printed form of the boundary condition uses a symbol $\epsilon$ for the movement-cost coefficient; it must equal $c_{T_0}$ for the cubic to follow.) The two limits reproduce both observed regimes:

\begin{equation*}
R \ll R_*: \; A(N) \propto N^2, \qquad R \gg R_*: \; A(N) \propto N^{2/3}
\tag{7.9}
\end{equation*}

Small, crowded camps spread out superlinearly, as in the ring model, while large foraging areas densify like amorphous settlements (Figure 7.1).

Kinship refines the small-scale result. In a genealogical tree with $n_F$ members per household, the average relatedness between two members of a group of $N$ people declines as

\begin{equation*}
\mathrm{kin}(N) = \mathrm{kin}_0\,N^{-1/n_F}, \qquad l_{ss}(N) \propto \frac{1}{\mathrm{kin}(N)} \propto N^{1/n_F}
\tag{7.10}
\end{equation*}

where $\mathrm{kin}_0$ is a constant, so people tolerate less proximity in larger, less related groups. Then $R_* \propto N^{1/(2n_F)}$, and in the camp regime

\begin{equation*}
A(N) = A_0\,N^{2 - 2/n_F} \approx A_0\,N^{1.5} \quad (n_F \approx 4)
\tag{7.11}
\end{equation*}

close to the exponents measured across ethnographic camps. The exponent depends on how a society handles stress among non-kin, so camp scaling is less universal than city scaling. In this picture, cities are latent in hunter-gatherer dynamics: a settlement becomes possible once innovations in energy supply and conflict resolution make scalar stress negligible, effectively $R_* \to 0$, leaving only the amorphous regime.

```{code-cell} python
:tags: [hide-input]
# Full solution of Equation (7.8) in dimensionless form: r^3 + r_*^2 r - n = 0, with r = R/R_*0, n = N/N_*.
def radius(n, rstar):
    return np.array([np.roots([1.0, 0.0, rs**2, -x])[np.argmin(np.abs(np.roots([1.0, 0.0, rs**2, -x]).imag))].real
                     for x, rs in zip(n, rstar)])

n = np.logspace(-3, 3, 200)
r_fixed = radius(n, np.ones_like(n))                  # constant R_* (no kinship effect)
r_kin = radius(n, n ** (1 / 8))                       # R_* grows as N^(1/(2 n_F)), n_F = 4
A_fixed, A_kin = np.pi * r_fixed**2, np.pi * r_kin**2

def slope(A, lo, hi):
    m = (n > lo) & (n < hi)
    return np.polyfit(np.log(n[m]), np.log(A[m]), 1)[0]

fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.loglog(n, A_fixed, color=c1, lw=2, label="constant $R_*$")
ax.loglog(n, A_kin, color=c2, lw=2, label=r"$R_* \propto N^{1/8}$ (kinship, $n_F = 4$)")
ax.loglog(n, np.pi * n**2, color=ink2, ls="--", lw=1, label="$N^2$")
ax.loglog(n, np.pi * n**(2 / 3), color=ink2, ls=":", lw=1, label="$N^{2/3}$")
ax.set_ylim(1e-6, 1e3)
ax.set_xlabel(r"Population $N/N_*$"); ax.set_ylabel(r"Area $A/R_{*0}^2$")
ax.legend(fontsize=9, loc="lower right")
glue("s_small", float(slope(A_fixed, 1e-3, 1e-2)), display=False)
glue("s_large", float(slope(A_fixed, 1e2, 1e3)), display=False)
glue("s_kin", float(slope(A_kin, 1e-3, 1e-2)), display=False)
plt.show()
```

*Figure 7.1. Area of a hunter-gatherer territory from the full solution of Equation (7.8), in units where the crossover radius and population equal 1. With constant $R_*$ (blue), area grows with a local slope of {glue:text}`s_small:.2f` for small camps and {glue:text}`s_large:.2f` for large foraging areas. If scalar-stress distances grow with group size through declining kinship (orange), the small-camp slope falls to {glue:text}`s_kin:.2f`, near the 1.5 of Equation (7.11).*

## 7.7 Why premodern growth was so slow

If ancient cities shared the network mechanisms of modern ones, why did sustained economic growth begin only with the Industrial Revolution? Economic historians point to fossil energy, new institutions and modern science. The book adds four observations. First, sustained growth is a property of a whole urban system: all its cities tend to grow at similar average rates (Chapter 4, with the argument developed in Chapter 8), so a golden age in one great city, whether from innovation or conquest, does not last unless it spreads across the settlement system. Second, growth is a stochastic process, and the long-run rate of a fluctuating quantity is

\begin{equation*}
\gamma = \eta - \frac{\sigma^2}{2}
\tag{7.12}
\end{equation*}

where $\eta$ is the mean annual growth rate and $\sigma$ its standard deviation (Chapter 4). High volatility can cancel a small positive mean, so reducing instability may matter more than raising average growth. Third, slow growth is invisible within a lifetime. The doubling time follows from the standard relation (not written out in the book)

\begin{equation*}
t_d = \frac{\ln 2}{\gamma} \approx \frac{70}{100\,\gamma}\ \text{years}
\tag{7.13}
\end{equation*}

so 1% per year doubles output in about 70 years. Fourth, wealth accumulated slowly is easily wiped out by epidemics, theft or climate shocks.

Lead pollution recorded in Greenland ice, a proxy for mining and economic activity, illustrates the point. Even during the height of the Roman Empire, between about 150 BC and AD 150, the average growth rate was about 0.17% per year and certainly below 0.3%, implying a doubling time of well over two centuries, imperceptible to anyone living then (Figure 7.2). Before the modern era, development was too local, too volatile and too short-lived to be recognized and deliberately sustained, even though the scaling and agglomeration effects of larger cities did transform living conditions over long periods. The informational legacies of early civilizations, from writing and counting to timekeeping, spatial planning and law, remain at the core of urban life.

```{code-cell} python
:tags: [hide-input]
# Stochastic growth: annual rates with mean 0.3% and volatility 5%, 2,000 simulated economies over 300 years.
rng = np.random.default_rng(7)
eta, sigma, T, M = 0.003, 0.05, 300, 2000
r = rng.normal(eta, sigma, size=(M, T))
logY = np.concatenate([np.zeros((M, 1)), np.cumsum(np.log1p(r), axis=1)], axis=1)
t = np.arange(T + 1)
g_theory = eta - sigma**2 / 2                                  # Equation (7.12)
g_sim = np.median(logY[:, -1]) / T
frac_down = np.mean(logY[:, 100] < 0)

fig, ax = plt.subplots(figsize=(6.4, 3.9))
for k in range(12):
    ax.plot(t, np.exp(logY[k]), color=c1, lw=0.7, alpha=0.6)
ax.plot(t, np.exp(np.median(logY, axis=0)), color=c2, lw=2.2, label="median of 2,000 runs")
ax.plot(t, np.exp(eta * t), color=ink, ls="--", lw=1.2, label=r"mean rate $\eta$ without volatility")
ax.set_yscale("log"); ax.set_xlabel("Years"); ax.set_ylabel("Output (initial = 1)")
ax.legend(fontsize=9, loc="upper left")
glue("g_theory", float(100 * g_theory), display=False)
glue("g_sim", float(100 * g_sim), display=False)
glue("frac_down", float(100 * frac_down), display=False)
plt.show()
```

*Figure 7.2. Synthetic premodern economies with a mean growth rate of 0.3% per year and a volatility of 5% per year. The typical (median) economy grows at {glue:text}`g_sim:.3f`% per year, matching $\eta - \sigma^2/2 =$ {glue:text}`g_theory:.3f`% from Equation (7.12), well below the 0.3% that a steady economy would achieve. After a century, {glue:text}`frac_down:.0f`% of the simulated economies are smaller than at the start, so slow growth would hardly be noticed.*

## 7.8 From kinship to cities

Evolutionary anthropology treats cooperation as a human universal that creates positive-sum outcomes, but it is fragile: it invites cheating and defection and requires trust. In small societies trust is carried by kinship; extending cooperation to strangers requires shared morals, law and punishment, often linked to organized religion and politics, institutions that were first formalized in early cities. The models of this chapter suggest a **tipping point** between two states. In the mobile state, large-scale sociality is episodic and unstable; in the settled state, density becomes sustainable. Permanent settlements are thus self-built cultural niches in which shared technologies and rules of conduct are the condition for taking part. Only by moving beyond kinship as the basis of trust could people build societies with deep divisions of knowledge and labor, and the economies of scale and increasing returns measured in settlements of every era are the quantitative trace of that transition.

## 7.9 Worked example

(a) In a ring-model camp, families of $n_F = 5$ people space their shelters $l_F = 12$ m apart. Compute the camp area and density for 30 and 120 people. (b) For the same model with kinship, Equation (7.11), by what factor does area grow when the camp quadruples? (c) A premodern economy has mean growth $\eta = 0.4\%$ per year and volatility $\sigma = 6\%$. Find its long-run growth rate and doubling time.

```{code-cell} python
# Worked example: ring-model camps, kinship scaling and premodern growth
lF, nF = 12.0, 5
def ring_area(N):
    return lF**2 * N**2 / (4 * np.pi * nF**2)                # Equation (7.3)
A30, A120 = ring_area(30), ring_area(120)
d30, d120 = 30 / A30 * 1e4, 120 / A120 * 1e4                 # people per hectare
fac_ring, fac_kin = 4**2, 4**(2 - 2 / nF)                    # Equations (7.3), (7.11)
gam = 0.004 - 0.06**2 / 2                                    # Equation (7.12)
td = np.log(2) / gam                                         # Equation (7.13)
for nm, v in [("we_A30", A30), ("we_A120", A120), ("we_d30", d30), ("we_d120", d120),
              ("we_fring", fac_ring), ("we_fkin", fac_kin), ("we_gam", 100 * gam), ("we_td", td)]:
    glue(nm, float(v), display=False)
print(f"A30 = {A30:.0f} m2, A120 = {A120:.0f} m2, density {d30:.0f} vs {d120:.0f} per ha")
print(f"factor ring {fac_ring:.0f}, kin {fac_kin:.2f}; gamma = {100*gam:.2f}%/yr, doubling {td:.0f} yr")
```

(a) From Equation (7.3), $A = l_F^2 N^2/(4\pi n_F^2)$. For 30 people, $A = 144 \times 900/(4\pi \times 25) \approx$ {glue:text}`we_A30:.0f` m², a density of about {glue:text}`we_d30:.0f` people per hectare. For 120 people the area is {glue:text}`we_A120:.0f` m² and the density only {glue:text}`we_d120:.0f` per hectare: four times as many people at a quarter of the density.

(b) In the ring model the area grows by $4^2 =$ {glue:text}`we_fring:.0f`. With kinship, $A \propto N^{2 - 2/5} = N^{1.6}$, so the factor is $4^{1.6} \approx$ {glue:text}`we_fkin:.1f`; the camp still thins out as it grows, but less steeply.

(c) From Equation (7.12), $\gamma = 0.004 - 0.06^2/2 = 0.004 - 0.0018 =$ {glue:text}`we_gam:.2f`% per year. From Equation (7.13), the doubling time is $\ln 2/0.0022 \approx$ {glue:text}`we_td:.0f` years. Volatility has cut the effective growth rate by almost half.

## 7.10 Key equations

- (7.1) Area–population scaling of settlements: $\alpha = 2/3$ amorphous, $5/6$ networked.
- (7.2) Superlinear scaling of socioeconomic outputs such as construction volume.
- (7.3) Ring model of hunter-gatherer camps: area grows as the square of population.
- (7.4) Camp density declines inversely with population.
- (7.5) Dynamics of energy and social products for a hunter-gatherer.
- (7.6) Critical densities for net energy gain ($n_E$) and net social gain ($n_I$).
- (7.7) Cost of socializing: movement cost plus scalar stress.
- (7.8) Cubic equation for territory radius and the crossover radius $R_*$.
- (7.9) Limits: superlinear camps ($N^2$) and sublinear foraging areas ($N^{2/3}$).
- (7.10) Decline of kinship with group size and growth of the stress distance.
- (7.11) Camp area with kinship effects, $A \propto N^{2-2/n_F} \approx N^{1.5}$.
- (7.12) Long-run growth rate of a volatile economy.
- (7.13) Doubling time for a given growth rate (standard relation added here).

## 7.11 Check your understanding

1. Why does the independent invention of cities in the Old and New Worlds strengthen the case for general urban theory?
2. Explain why population in archaeology must be estimated from proxies, and how two independent proxies help.
3. Settled area scales sublinearly in cities but superlinearly in hunter-gatherer camps. Explain the difference in terms of the costs that dominate in each case.
4. Using Equation (7.6), describe the situations $n_E < n_I$ and $n_I < n_E$. Which one allows a permanent settlement?
5. With $n_F = 4$, by what factor does camp area grow when the camp's population doubles, according to Equations (7.3) and (7.11)?
6. An economy grows at a mean rate of 0.3% per year with volatility 8% per year. What is its long-run growth rate, and what does this imply?

```{code-cell} python
:tags: [remove-cell]
glue("q5_ring", float(2**2), display=False)  # Answers to numerical questions
glue("q5_kin", float(2**1.5), display=False)
glue("q6_g", float(100 * (0.003 - 0.08**2 / 2)), display=False)
```

```{admonition} Answers
:class: dropdown
1. Two separate histories produced cities with markets, politics, religion, writing or record keeping, and similar spatial organization. Regularities found in both cannot be explained by diffusion of a single culture and so point to general processes, as convergent evolution does in biology.
2. The people who lived in ancient settlements cannot be counted, so archaeologists infer population from traces they left, such as accumulated pottery fragments or the number of rooms and houses. Each proxy has its own biases; when two independent methods give similar estimates, confidence in both increases.
3. In cities, the cost of moving across a larger area dominates, so people pack more densely as cities grow (sublinear area). In camps, the cost of scalar stress from living close to non-kin dominates, so families spread out as camps grow (superlinear area). At the scale of whole foraging ranges, movement costs dominate again and density rises with population.
4. If $n_E < n_I$, any density low enough to gain energy is too low for social products to grow, so the group must alternate between dispersal and gatherings. If $n_I < n_E$, densities between $n_I$ and $n_E$ allow both to grow at once; this is the condition for a permanent settlement.
5. In the ring model the area grows by $2^2 =$ {glue:text}`q5_ring:.0f`; with kinship, $2^{1.5} \approx$ {glue:text}`q5_kin:.2f`.
6. $\gamma = 0.003 - 0.08^2/2 = 0.003 - 0.0032 =$ {glue:text}`q6_g:.2f`% per year: slightly negative. Despite a positive average year, the typical long-run path shrinks, so reducing volatility (through storage, trade or institutions) would raise growth more than raising the mean.
```

## 7.12 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 7.
- Adams, R. McC. (1966). *The Evolution of Urban Society: Early Mesopotamia and Prehispanic Mexico*. Aldine.
- Ortman, S. G., Cabaniss, A. H. F., Sturm, J. O., and Bettencourt, L. M. A. (2015). Settlement scaling and increasing returns in an ancient society. *Science Advances*, 1(1), e1400066.
- Kelly, R. L. (2013). *The Lifeways of Hunter-Gatherers: The Foraging Spectrum*. Cambridge University Press.
- Mumford, L. (1961). *The City in History: Its Origins, Its Transformations, and Its Prospects*. Harcourt, Brace and World.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
