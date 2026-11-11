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

# 6. Neighborhoods and the conditions for human development

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 6.
```

```{admonition} Core ideas
:class: tip
1. The benefit–cost balance of urban life is evaluated differently by every household and firm. Sorting in space creates neighborhoods, niches where particular groups can live at lower cost, and these niches shape the lives of the people who grow up in them.
2. In the ecological tradition of the Chicago School, outcomes such as poverty and crime arise from feedbacks between individuals and their local environment. Wilson's vicious cycle of concentrated poverty, collective efficacy and the age-dependent results of the Moving to Opportunity experiment all point to cumulative (dis)advantage over the life course.
3. Even mild preferences about neighbors can produce strong segregation (the Schelling model), so spatial patterns are fluid and sensitive to preferences and barriers.
4. In developing cities, access to basic services can be summarized by a geometric-mean index $X_i$. Its spread across neighborhoods follows $\sigma = b^H\sqrt{\bar X(1-\bar X)}$, with a heterogeneity index $b^H \approx 0.7$ in Brazil and South Africa, close to an all-or-nothing pattern.
5. Neighborhood sorting can be measured as information: selection weights $w_{ij}$, Kullback–Leibler divergences for each neighborhood and each income group, and their average, the mutual information $I(y;n)$ between income and place.
6. Information measures, like the Theil index, decompose exactly across levels of aggregation. Coarse-graining loses information and fine-graining requires more, which is why neighborhoods need theories of their own beyond the citywide regularities of earlier chapters.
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

## 6.1 Why cities are divided into neighborhoods

Chapter 5 showed that large cities sustain enormous diversity of people and activities. That diversity is not spread evenly. Within every city people cluster by income, ethnicity, occupation and lifestyle, and the resulting **neighborhoods**, places with distinct populations, services and cultures, appear to be a universal feature of urban life, found in ancient cities as well as modern ones.

The reason lies in the book's central relation between benefits and costs, $y - c$, which each household, firm and organization weighs differently, in daily decisions (Chapter 4) and in long-term investments in knowledge and children (Chapter 9). Structured urban space offers niches where particular groups connect at lower cost, from migrant enclaves to clusters of wealthy households or kindred businesses. Clustering supports agglomeration and mutual help but also produces segregation and unequal exposure to opportunity, which matters most for children. The chapter covers **neighborhood effects** in US cities, services and inequality in developing cities, and a way to measure neighborhood sorting in units of information.

## 6.2 Neighborhood effects and cumulative (dis)advantage

### The ecological view

The Chicago School of urban sociology treated the city as a **human ecology**, a system of people distributed in space and time under forces of competition, selection and accommodation. Two lessons from this tradition frame the chapter. First, individual socioeconomic outcomes are not determined by personal traits alone but by the opportunities, relationships, costs and benefits of the local environment; ordinary people can drift into harmful behavior in a bad setting (sometimes called the Lucifer effect) and can act for the common good in a supportive one. Second, structural factors such as racism or a "culture of poverty" are not stand-alone causes but arise together with the system dynamics in which they are embedded.

### Wilson's vicious cycle

Interest in neighborhood effects was revived by William Julius Wilson's study of Chicago in the 1970s and 1980s, when African American poverty became concentrated in inner-city neighborhoods. Wilson blamed neither discrimination alone nor individual behavior but a self-reinforcing process: Black men were disproportionately employed in manufacturing; when those jobs vanished, households became poorer, families strained and middle-class residents left. Those who remained became **socially isolated**, cut off from income and from the contacts that link people to the wider city, so a modest occupational bias was amplified into concentrated poverty. His remedy was to restore employment through jobs and retraining rather than to target people by race or income.

The book contrasts this mechanism with two others using simple **causal graphs**. "Broken windows" policing assumes that suppressing minor disorder prevents serious crime; Sampson and Raudenbush argued that disorder and crime are both symptoms of weak **collective efficacy**, the willingness of residents to intervene for the common good, built on cohesion and trust. Each graph points to a different intervention (jobs, policing or community organization). All describe **cumulative (dis)advantage**, cycles that tie spatial concentration to the amplification of individual outcomes over time, and separating the prime movers from the amplifying links is the key to such "wicked problems".

### Evidence from moving

The **Moving to Opportunity** experiment of the 1990s randomly offered housing vouchers to low-income families in public housing in five US cities, some restricted to low-poverty neighborhoods. Early evaluations found better adult mental health but no gains in earnings or education. Separating children by their age at the move changed the picture: those who moved young later earned more and were more likely to attend college, teenagers gained little, and tax records for millions of people confirmed that the benefit grows with the length of childhood exposure. People adapt to their local environments, and adaptations made in childhood last.

## 6.3 Segregation from mild preferences

Alongside empirical studies, a modeling tradition asks how simple rules of residential choice can generate segregated neighborhoods. Its reference model is due to Thomas Schelling. Two types of agents occupy a checkerboard with some empty cells. An agent is content if the fraction of like neighbors is at least a threshold; otherwise it moves to an empty cell. Starting from a random arrangement and iterating until nobody wants to move, the system typically ends with large single-type clusters, even when every agent would accept being in a local minority (Figure 6.1).

```{code-cell} python
:tags: [hide-input]
# Schelling model on a 50 x 50 torus: two types, 10% empty cells, tolerance threshold 3/8.
from matplotlib.colors import ListedColormap
rng = np.random.default_rng(6)
L, thr = 50, 0.375
grid = rng.choice([0, 1, 2], size=L * L, p=[0.10, 0.45, 0.45]).reshape(L, L)

def similarity(g):
    """Fraction of like neighbors (Moore neighborhood) for each occupied cell."""
    same = np.zeros(g.shape); occ = np.zeros(g.shape)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = np.roll(np.roll(g, dx, 0), dy, 1)
            occ += nb > 0
            same += (nb == g) & (g > 0)
    return np.where(occ > 0, same / np.maximum(occ, 1), 1.0)

def mean_similarity(g):
    return similarity(g)[g > 0].mean()

g0 = grid.copy(); s_init = mean_similarity(g0)
flat = grid.ravel()
for sweep in range(200):
    sim = similarity(grid).ravel()
    unhappy = np.flatnonzero((flat > 0) & (sim < thr))
    if unhappy.size == 0:
        break
    empties = list(np.flatnonzero(flat == 0))
    for a in rng.permutation(unhappy):        # each unhappy agent moves to a random empty cell
        e = rng.integers(len(empties))
        flat[empties[e]], flat[a] = flat[a], 0
        empties[e] = a
s_final = mean_similarity(grid)

cmap = ListedColormap([bg, c1, c2])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6))
for a_, g_, t_ in zip(ax, [g0, grid], ["Random start", f"After {sweep} sweeps"]):
    a_.imshow(g_, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    a_.set_title(t_); a_.set_xticks([]); a_.set_yticks([]); a_.grid(False)
glue("sch_init", float(s_init), display=False)
glue("sch_final", float(s_final), display=False)
plt.show()
```

*Figure 6.1. A Schelling simulation with two types (blue, orange) and 10% empty cells (light). Each agent is content if at least 3 of every 8 occupied neighbors are of its own type, so it tolerates being in a local minority. The average share of like neighbors rises from {glue:text}`sch_init:.2f` in the random start to {glue:text}`sch_final:.2f` at the end, a strongly segregated pattern.*

The model is a relative of the Ising model of magnetism with a fixed fraction of each type. Real residential decisions are noisier, and continuous types (such as income), varied thresholds or multidimensional preferences can soften the transition to strong segregation or remove it. The general point stands: the spatial distribution of types is fluid and sensitive to mild preferences and to barriers such as discriminatory policies, so segregation can emerge from apparently innocent choices and still lead to very different lives.

## 6.4 Neighborhoods in developing cities

Environments also adapt to people. In fast-growing cities of Asia, Africa and Latin America much infrastructure is still being built, and many neighborhoods are informal settlements with only incipient connections to the rest of the city. The book gives three reasons to approach development at the neighborhood scale, often called **localizing** the Sustainable Development Goals.

- **Equity.** Most urban inequality lies between neighborhoods, so citywide averages hide the extremes. Policies must be judged by their **distributional effects** (variances, inequality indices, full distributions); flat fees for water or power, for example, are regressive.
- **Design and accountability.** Cheap top-down solutions imposed on poor neighborhoods often create unlivable places and poverty traps, whereas incremental upgrading with residents as coproducers, the way admired old cities evolved, is feasible at the neighborhood scale.
- **Collective efficacy and politics.** Neighborhoods are natural units for organizing, from Saul Alinsky's confrontational campaigns in US cities to Slum Dwellers International (SDI), a federation of slum communities in more than 30 countries. SDI combines peer-to-peer exchange with facts collected by residents themselves (savings groups, enumerations, settlement profiles), so that data become a means of building trust and negotiating with governments.

Surveys of hundreds of informal settlements, mostly in sub-Saharan Africa, show that residents rank water and drainage first, then housing, sanitation, land tenure and electricity: mostly basic services that connect households to the city's networks.

## 6.5 Access to services across scales

### A multiplicative index

Census data from Brazil and South Africa allow a systematic comparison of service access across all neighborhoods. For neighborhood $i$ the book defines a **sustainable development index**

\begin{equation*}
X_i = \left(x_i^{\mathrm{water}}\, x_i^{\mathrm{electricity}}\, x_i^{\mathrm{sanitation}}\, x_i^{\mathrm{homes}}\right)^{1/4}
\tag{6.1}
\end{equation*}

where each $x_i$ is the fraction of residents with access to an improved water source, electricity, improved sanitation and permanent housing. As a geometric mean, $X_i$ lies between 0 (some service entirely absent) and 1 (universal access), and it treats all components as essential, like a production function or the Human Development Index of Chapter 1. Further dimensions, such as education or clean energy, can be added to the product without changing the definition.

Total income in Brazilian and South African metropolitan areas scales with an exponent indistinguishable from 7/6 (Chapter 3), giving larger cities more resources per person, and average service levels do rise with city size, clearly in South Africa and weakly in Brazil. The averages, however, hide large differences between neighborhoods.

### How heterogeneity depends on the mean

Because $X_i$ is bounded, its spread across neighborhoods must vanish when nobody or everybody has services and can be largest near $\bar X = 0.5$. The book therefore writes the standard deviation across the neighborhoods of a city as

\begin{equation*}
\sigma = b^H \sqrt{\bar X\,(1 - \bar X)}
\tag{6.2}
\end{equation*}

where $\bar X$ is the city's mean index and $b^H$, between 0 and 1, is a **heterogeneity index**. The square root is the standard deviation of a Bernoulli variable, so $b^H = 1$ means all-or-nothing provision and $b^H = 0$ equal access everywhere. A developing city moves through the $(\bar X, \sigma)$ plane toward $(1, 0)$, and cross sections of many cities trace a **Kuznets curve**, with inequality largest at intermediate access (Figure 6.2). Estimates are about 0.73 for Brazil and 0.71 for South Africa, much closer to all-or-nothing than to equal sharing, and $b^H$ grows with the scale of the units compared: most inequality lies *between* neighborhoods, as in US cities. Between the 2001 and 2011 South African censuses, services improved and this inequality fell in most cities.

```{code-cell} python
:tags: [hide-input]
# Synthetic cities: neighborhood indices drawn from beta distributions with b_H = 0.7, Equation (6.2).
rng = np.random.default_rng(62)
b_true, n_city, n_nb = 0.7, 40, 80
kappa = 1 / b_true**2 - 1                      # beta(a, b) variance = m(1-m)/(a+b+1)
means, sds = [], []
for m in rng.uniform(0.1, 0.95, n_city):
    X = rng.beta(m * kappa, (1 - m) * kappa, n_nb)
    means.append(X.mean()); sds.append(X.std())
means, sds = np.array(means), np.array(sds)
s = np.sqrt(means * (1 - means))
b_fit = (sds * s).sum() / (s**2).sum()          # least squares through the origin

xm = np.linspace(0, 1, 200)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(xm, np.sqrt(xm * (1 - xm)), color=ink, lw=1.2, label="$b^H = 1$ (all or nothing)")
ax.plot(xm, b_fit * np.sqrt(xm * (1 - xm)), color=c2, ls="--", label=f"fit, $b^H$ = {b_fit:.2f}")
ax.axhline(0, color=ink2, lw=1, label="$b^H = 0$ (equal access)")
ax.scatter(means, sds, color=c1, s=22, zorder=3, label="synthetic cities")
ax.set_xlabel(r"Mean service index $\bar X$"); ax.set_ylabel(r"Std. dev. across neighborhoods $\sigma$")
ax.set_xlim(0, 1); ax.set_ylim(-0.02, 0.56); ax.legend(fontsize=9, loc="upper right")
glue("bH_fit", float(b_fit), display=False)
plt.show()
```

*Figure 6.2. Spread of a bounded service index across neighborhoods for 40 synthetic cities, each with 80 neighborhoods drawn from a beta distribution whose variance corresponds to $b^H = 0.7$. The points follow a Kuznets-like arch, with most inequality at intermediate mean access, and Equation (6.2) recovers $b^H \approx$ {glue:text}`bH_fit:.2f`. The black arch is the all-or-nothing limit.*

### Spatial clustering

The Gini coefficient and the standard deviation say how unequal a city is but not how inequality is arranged in space. For that the book uses **Moran's I**, the correlation between values at locations within a chosen distance. In its standard form (written here for reference; the book describes it in words)

\begin{equation*}
I_M = \frac{N}{\sum_{i,k} c_{ik}}\;\frac{\sum_{i,k} c_{ik}\,(X_i - \bar X)(X_k - \bar X)}{\sum_i (X_i - \bar X)^2}
\tag{6.3}
\end{equation*}

where $N$ is the number of units and $c_{ik}$ a spatial weight equal to 1 if units $i$ and $k$ lie within the distance threshold and 0 otherwise. $I_M$ approaches 1 for clustered patterns, $-1$ for a checkerboard and 0 for a random arrangement; unlike the Gini coefficient, it and $\sigma$ are unchanged by a linear rescaling of the variable. In South African cities service access is strongly clustered within a few kilometers, income and race even more so, and stronger clustering goes with larger $b^H$. Such inequality is not inevitable, but reducing it may mean passing through a stage where it is highest and conflict most likely.

## 6.6 Neighborhood sorting as information

### Selection weights

Knowing someone's income, how well can we guess where they live, and vice versa? Labels such as "rich" or "Black" neighborhoods are crude, since every neighborhood mixes types. The book answers with US census block groups (about 1,500 people each): household income across a metropolitan area is close to lognormal (Chapter 4), whereas neighborhood income patterns are complex, persistent over decades and specific to each place. Let $P(y_i)$ be the citywide fraction of households in income bin $i$ and $P(y_i \mid n_j)$ the fraction in neighborhood $n_j$. The two are related by

\begin{equation*}
P(y_i \mid n_j) = w_{ij}\, P(y_i)
\tag{6.4}
\end{equation*}

which defines the **selection weights** $w_{ij} = P(y_i \mid n_j)/P(y_i)$, normalized so that $\sum_i w_{ij} P(y_i) = 1$ for every neighborhood. Equation (6.4) has two readings. It has the form of the replicator equation of population genetics, where $w_{ij}$ is the fitness of type $i$: values above 1 mean selection for, below 1 selection against, and $w_{ij} = 1$ means neutrality. Here selection acts in space rather than across generations. It is also Bayes' theorem,

\begin{equation*}
w_{ij} = \frac{P(n_j \mid y_i)}{P(n_j)} = \frac{P(y_i \mid n_j)}{P(y_i)} = \frac{P(y_i, n_j)}{P(y_i)\,P(n_j)}
\tag{6.5}
\end{equation*}

where $P(n_j)$ is the probability of living in $n_j$ regardless of income, $P(n_j \mid y_i)$ the probability for a household in income bin $i$, and $P(y_i, n_j)$ the joint probability. So $\log w_{ij}$ is the pointwise mutual information between place and income. Selection is the opposite of disorder: a rich pattern of neighborhoods carries a lot of information.

### Information for each neighborhood and each income group

Averaging $\log w_{ij}$ over the incomes in a neighborhood gives

\begin{equation*}
\log w_j = \sum_i P(y_i \mid n_j)\,\log \frac{P(y_i \mid n_j)}{P(y_i)} = D_{KL}\!\left[P(y \mid n_j)\,\|\,P(y)\right]
\tag{6.6}
\end{equation*}

the **Kullback–Leibler divergence** between the neighborhood's income distribution and the city's (Appendix C of the book). It measures how much additional information is needed to describe neighborhood $j$ once the citywide distribution is known, that is, how long a local explanation it requires; with base-2 logarithms it is in bits. Averaging instead over neighborhoods for a given income bin,

\begin{equation*}
\log w_i = \sum_j P(n_j \mid y_i)\,\log \frac{P(n_j \mid y_i)}{P(n_j)} = D_{KL}\!\left[P(n \mid y_i)\,\|\,P(n)\right]
\tag{6.7}
\end{equation*}

measures how unevenly households of income $y_i$ are spread across the city, the strength of neighborhood effects for that income level. In US cities the most atypical neighborhoods are those with the highest and lowest average incomes; the richest households are the most segregated, the poorest next, and middle-income households the most mixed. Different income groups therefore make different residential choices, by preference or necessity, and realistic models must make choice depend on income. Both averages lead to one number per city,

\begin{equation*}
I(y;n) = \sum_j P(n_j)\, \log w_j = \sum_i P(y_i)\, \log w_i = \sum_{i,j} P(y_i, n_j)\,\log w_{ij}
\tag{6.8}
\end{equation*}

the **mutual information** between income and neighborhood. If every neighborhood were a statistical microcosm, a random sample of the city, $I(y;n) = 0$; the more each neighborhood has its own character, the larger it is. It quantifies the average extra complexity a theory of neighborhoods must have beyond a theory of the city as a whole. The book maps $I(y;n)$ across US metropolitan areas and finds the strongest sorting in some large, fast-growing cities and the weakest in some smaller Midwestern ones, with values well above what random sorting would give (Figure 6.3).

```{code-cell} python
:tags: [hide-input]
# Synthetic city: 150 neighborhoods of 1,500 households, lognormal incomes, sorted vs. randomly mixed.
rng = np.random.default_rng(63)
J, n = 150, 1500
mu = rng.normal(0, 0.6, J)                               # neighborhood mean log income
logy = mu[:, None] + rng.normal(0, 0.6, (J, n))          # household log incomes
edges = np.quantile(logy, np.linspace(0, 1, 11))         # citywide deciles: P(y_i) = 0.1
def info(ly):
    b = np.clip(np.searchsorted(edges, ly, side="right") - 1, 0, 9)
    C = np.stack([np.bincount(r, minlength=10) for r in b]).astype(float)
    Pyn = C / n                                          # P(y_i | n_j)
    Py = C.sum(0) / C.sum()                              # P(y_i)
    Pny = C / C.sum(0)                                   # P(n_j | y_i)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_j = np.nansum(Pyn * np.log2(Pyn / Py), axis=1)          # Equation (6.6)
        kl_i = np.nansum(Pny * np.log2(Pny * J), axis=0)           # Equation (6.7), P(n_j) = 1/J
    return kl_j, kl_i, (kl_j / J).sum()                            # Equation (6.8)
kl_j, kl_i, I_sort = info(logy)
kl_j0, kl_i0, I_rand = info(rng.permutation(logy.ravel()).reshape(J, n))

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
ax[0].scatter(logy.mean(1), kl_j, s=14, color=c1, label="sorted city")
ax[0].scatter(logy.mean(1), kl_j0, s=14, color=c2, label="random mixing")
ax[0].set_xlabel("Neighborhood mean log income"); ax[0].set_ylabel(r"$\log_2 w_j$ (bits)")
ax[0].set_title("By neighborhood"); ax[0].legend(fontsize=8)
d = np.arange(1, 11)
ax[1].bar(d - 0.2, kl_i, 0.4, color=c1); ax[1].bar(d + 0.2, kl_i0, 0.4, color=c2)
ax[1].set_xlabel("Citywide income decile"); ax[1].set_ylabel(r"$\log_2 w_i$ (bits)")
ax[1].set_title("By income group"); ax[1].set_xticks(d)
glue("I_sort", float(I_sort), display=False)
glue("I_rand", float(I_rand), display=False)
glue("kl_top", float(kl_i[-1]), display=False)
glue("kl_mid", float(kl_i[4]), display=False)
plt.show()
```

*Figure 6.3. Information measures for a synthetic city whose neighborhoods differ in mean income, compared with the same households placed at random. Left: neighborhoods with extreme mean incomes carry the most information, Equation (6.6). Right: the top and bottom deciles are the most segregated ({glue:text}`kl_top:.2f` bits for the top decile versus {glue:text}`kl_mid:.2f` for the fifth), Equation (6.7). The mutual information is {glue:text}`I_sort:.2f` bits for the sorted city and only {glue:text}`I_rand:.3f` bits under random mixing, a finite-sample residue.*

## 6.7 Inequality, aggregation and scale

Information measures also describe inequality. Henri Theil defined an inequality index that is itself a Kullback–Leibler divergence,

\begin{equation*}
T_I(y) = \frac{1}{N}\sum_{k=1}^{N} \frac{y_k}{\bar y}\,\log \frac{y_k}{\bar y} = \sum_i q(y_i)\,\log\frac{q(y_i)}{P(y_i)} = D_{KL}\!\left[q(y)\,\|\,P(y)\right]
\tag{6.9}
\end{equation*}

where $y_k$ is the income of individual $k$ in a population of $N$, $\bar y$ the mean income, $P(y_i)$ the population share of income bin $i$ and $q(y_i) = (y_i/\bar y)\,P(y_i)$ its share of total income. The index is zero when everyone earns the same. Its great advantage is exact decomposition. Splitting the population into groups $n_j$, such as neighborhoods,

\begin{equation*}
T_I(y) = T_I(n) + \sum_j s_j\, T_I(y \mid n_j)
\tag{6.10}
\end{equation*}

total inequality is inequality between groups, $T_I(n)$, computed from group mean incomes, plus a weighted average of inequality within groups. With the Theil index as defined in (6.9), the weights that make (6.10) exact are the groups' income shares $s_j = P(n_j)\,\bar y_j/\bar y$; the book writes the weights as population shares $P(n_j)$, which is the exact form for the closely related mean log deviation. The mutual information has the same property for any number of levels. If neighborhoods $n_j$ are split further into subunits $m$,

\begin{equation*}
I(y; m, n) = I(y; n) + \sum_j P(n_j)\, I(y; m \mid n_j)
\tag{6.11}
\end{equation*}

so the information at a fine level equals that at the coarser level plus the average information gained within each coarse unit. This recursive structure, which the Gini coefficient lacks, lets one search for the scales, places and barriers at which a city is most strongly sorted.

This also settles a methodological tension. Physicists and many economists average over large populations; ethnographers study small groups in detail. Equation (6.11) shows that coarse-graining discards information and fine-graining requires more. The scaling laws and lognormal statistics of Chapters 3 and 4 hold for whole cities because they average over neighborhood patterns, which need theories of their own; ignoring them yields blunt policies. US and Canadian neighborhoods are becoming more segregated by income, a rise in mutual information called **neighborhood polarization**.

## 6.8 Ladders and traps

Describing neighborhoods requires information beyond the citywide theory of Chapters 2–5: how different groups select places, by choice or necessity. Selection can concentrate disadvantage, but it also creates distinct human ecologies with lower costs, better services or trusted neighbors, where subcultures and businesses incubate and newcomers gain a foothold. Indian census data, for instance, show slum households with better access to toilets and electricity than rural ones but worse than other urban ones. A cheap, poor neighborhood can thus be a ladder or a trap. New data from community surveys, phones and remote sensing also capture how people mix during the day (the time geography of Chapter 2). What is missing, in the book's view, is a causal theory of human development over the life course that explains how any neighborhood can be improved.

## 6.9 Worked example

(a) A neighborhood has water access 0.9, electricity 0.8, sanitation 0.5 and permanent housing 0.7. Compute $X_i$ with Equation (6.1) and compare with the arithmetic mean. (b) A city has mean index $\bar X = 0.6$ and $b^H = 0.7$; what spread across neighborhoods does Equation (6.2) predict? (c) A city has two neighborhoods: A with 600 households, of which 50% are low, 40% middle and 10% high income, and B with 400 households split 10%, 40% and 50%. Compute the selection weights, the information for each neighborhood and the mutual information $I(y;n)$ in bits.

```{code-cell} python
# Worked example: service index, heterogeneity and neighborhood information
x = np.array([0.9, 0.8, 0.5, 0.7])
X_geo, X_ari = x.prod() ** 0.25, x.mean()                    # Equation (6.1)
sig = 0.7 * np.sqrt(0.6 * 0.4)                               # Equation (6.2)
Pn = np.array([0.6, 0.4])                                    # P(n_A), P(n_B)
Pyn = np.array([[0.5, 0.4, 0.1], [0.1, 0.4, 0.5]])           # P(y | n)
Py = Pn @ Pyn                                                # citywide P(y)
w = Pyn / Py                                                 # Equation (6.4)
klA, klB = (Pyn * np.log2(w)).sum(axis=1)                    # Equation (6.6)
I = Pn @ np.array([klA, klB])                                # Equation (6.8)
for nm, v in [("we_Xg", X_geo), ("we_Xa", X_ari), ("we_sig", sig), ("we_PyL", Py[0]),
              ("we_PyH", Py[2]), ("we_wAL", w[0, 0]), ("we_wAH", w[0, 2]), ("we_wBH", w[1, 2]),
              ("we_klA", klA), ("we_klB", klB), ("we_I", I)]:
    glue(nm, float(v), display=False)
print(f"X = {X_geo:.3f} (arith {X_ari:.3f}), sigma = {sig:.3f}, P(y) = {Py}, w =\n{w.round(3)}")
print(f"D_KL A = {klA:.3f} bits, B = {klB:.3f} bits, I = {I:.3f} bits")
```

(a) $X_i = (0.9 \times 0.8 \times 0.5 \times 0.7)^{1/4} = 0.252^{1/4} \approx$ {glue:text}`we_Xg:.3f`, slightly below the arithmetic mean of {glue:text}`we_Xa:.3f`. The geometric mean penalizes the weak sanitation score more heavily, and it would drop to zero if any service were missing.

(b) $\sigma = 0.7\sqrt{0.6 \times 0.4} \approx$ {glue:text}`we_sig:.3f`, compared with a maximum of $\sqrt{0.24} \approx 0.49$ for all-or-nothing provision.

(c) Citywide, $P(\text{low}) = 0.6 \times 0.5 + 0.4 \times 0.1 =$ {glue:text}`we_PyL:.2f`, $P(\text{middle}) = 0.40$ and $P(\text{high}) =$ {glue:text}`we_PyH:.2f`. In A, $w_{\text{low}} = 0.5/0.34 \approx$ {glue:text}`we_wAL:.2f` and $w_{\text{high}} = 0.1/0.26 \approx$ {glue:text}`we_wAH:.2f`; in B, $w_{\text{high}} \approx$ {glue:text}`we_wBH:.2f`, while middle incomes have $w = 1$ in both (no selection). Equation (6.6) gives {glue:text}`we_klA:.3f` bits for A and {glue:text}`we_klB:.3f` bits for B: the smaller neighborhood deviates more from the city because the city is dominated by A. The mutual information is $0.6 \times$ {glue:text}`we_klA:.3f` $+\, 0.4 \times$ {glue:text}`we_klB:.3f` $\approx$ {glue:text}`we_I:.3f` bits, out of a maximum of $\log_2 2 = 1$ bit for complete separation into two neighborhoods.

## 6.10 Key equations

- (6.1) Sustainable development index: geometric mean of access to four basic services.
- (6.2) Standard deviation of the index across neighborhoods and the heterogeneity index $b^H$.
- (6.3) Moran's I, a measure of spatial clustering (standard form, not written out in the book).
- (6.4) Neighborhood income distribution as the citywide distribution times selection weights.
- (6.5) Selection weights from Bayes' theorem; $\log w_{ij}$ as pointwise mutual information.
- (6.6) Information for a neighborhood: KL divergence of its income distribution from the city's.
- (6.7) Information for an income group: KL divergence of its spatial distribution from the population's.
- (6.8) Mutual information between income and neighborhood, the overall strength of sorting.
- (6.9) Theil index of inequality as a KL divergence between income and population shares.
- (6.10) Decomposition of the Theil index into between-group and within-group inequality.
- (6.11) Multilevel decomposition of mutual information across scales of aggregation.

## 6.11 Check your understanding

1. In Wilson's account, what turns a modest occupational difference between groups into concentrated poverty? Why does he recommend targeting jobs rather than race or income?
2. Why does the Moving to Opportunity experiment look ineffective when all children are pooled, but effective when children are grouped by age at the move?
3. A neighborhood has full access to water, electricity and housing but none to improved sanitation. Compare its index (6.1) with the arithmetic mean of the four fractions and explain why the book prefers the geometric mean.
4. A city has $\bar X = 0.5$ and $b^H = 0.72$. What is the standard deviation of $X_i$ across its neighborhoods, and what would it be with all-or-nothing provision?
5. What does $I(y;n) = 0$ mean for a city? Why should the richest and poorest income groups show the largest values of $\log w_i$?
6. A metropolitan area has a total Theil index of 0.40, of which 0.10 is between neighborhoods. What share of inequality lies within neighborhoods, and what would a policy focused only on average neighborhood income miss?

```{code-cell} python
:tags: [remove-cell]
glue("q4_s", float(0.72 * np.sqrt(0.25)), display=False)  # Answers to numerical questions
glue("q6_w", float((0.40 - 0.10) / 0.40 * 100), display=False)
```

```{admonition} Answers
:class: dropdown
1. Job losses in the occupations where the group was concentrated reduced incomes, strained families and drove middle-class residents away, leaving a socially isolated neighborhood with weakened institutions. Each step makes the next more likely, a vicious cycle. Because the trigger was the loss of employment, Wilson argued that creating jobs and training would reverse the cycle, whereas targeting by race or poverty would treat symptoms.
2. The benefit of a better neighborhood grows with the length of childhood exposure. Children who moved young gained a lot, teenagers little or nothing, and pooling the two groups diluted the effect, as did the focus on adult outcomes in the early evaluations.
3. The geometric mean is $(1 \times 1 \times 0 \times 1)^{1/4} = 0$, while the arithmetic mean is 0.75. All four services are essential and cannot substitute for one another, so a missing service should mean failure, as in UN-Habitat's definition of a slum household.
4. $\sigma = 0.72\sqrt{0.5 \times 0.5} =$ {glue:text}`q4_s:.2f`; with $b^H = 1$ it would be 0.50, the largest possible spread.
5. Every neighborhood has the same income distribution as the city, so knowing where someone lives tells you nothing about their income. The extremes of the income distribution have the most distinctive residential choices: the rich can afford to concentrate in exclusive areas, and the poor are confined to the cheapest ones, whereas middle incomes are spread across many mixed neighborhoods.
6. The within-neighborhood share is $0.30/0.40 =$ {glue:text}`q6_w:.0f`%. A policy aimed at average neighborhood incomes addresses only the between-group term and leaves most inequality, among households living side by side, untouched.
```

## 6.12 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 6.
- Wilson, W. J. (1987). *The Truly Disadvantaged: The Inner City, the Underclass, and Public Policy*. University of Chicago Press.
- Schelling, T. C. (1971). Dynamic models of segregation. *Journal of Mathematical Sociology*, 1(2), 143–186.
- Sampson, R. J., Raudenbush, S. W., and Earls, F. (1997). Neighborhoods and violent crime: A multilevel study of collective efficacy. *Science*, 277(5328), 918–924.
- Chetty, R., Hendren, N., and Katz, L. F. (2016). The effects of exposure to better neighborhoods on children: New evidence from the Moving to Opportunity experiment. *American Economic Review*, 106(4), 855–902.
- Theil, H. (1967). *Economics and Information Theory*. North-Holland.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
