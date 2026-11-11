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

# 5. Diversity, specialization and urban productivity

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 5.
```

```{admonition} Core ideas
:class: tip
1. Diversity is a hallmark of complex systems. In cities the most stable and measurable kind is **functional diversity**, the variety of what people and firms do, which reflects a deep division of labor and knowledge.
2. Sociology (Wirth, Fischer), economics (Smith, Durkheim, Hayek) and Jacobs's evolutionary view all relate diversity to population size and connectivity. Larger, more connected populations support more subcultures, more specialization and more novelty.
3. Diversity can be quantified with ecological tools: richness, Shannon entropy, the Simpson (Herfindahl–Hirschman) index and the Hill numbers. Diversity has costs as well as benefits, because more specialized parts make a system more dependent on reliable exchange.
4. In US cities the number of establishments grows linearly with population, while the richness of business types grows only slowly. In the limit of infinitely fine taxonomies the number of professions scales as $N^{1-\delta}$, and occupational abundances follow a universal, Zipf-like distribution.
5. If the number of functions each person can access through the network is fixed, $k\,d_s = I_T$, then rising connectivity $k \propto N^{\delta}$ implies more specialization per person ($d_s \propto N^{-\delta}$) and higher productivity ($y \propto N^{\delta}$).
6. A connected, specialized phase pays only when the value of a connection exceeds its cost, which defines a minimum population threshold. Technologies that cheapen connectivity, including the internet, tend to complement cities rather than replace them.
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

## 5.1 Diversity as a property of complex systems

Simple physical systems have no diversity: every electron is identical. Moving up through chemistry, biology and the social sciences, variety becomes more and more central, and among human beings every person is distinct. Large cities concentrate this variety to an extraordinary degree, with hundreds of languages spoken in the largest metropolises and a greater density of cultures, professions and ways of life than any natural ecosystem. Diversity sits on the boundary between accident and function, which makes it hard to measure and predict; yet it is also what allows evolutionary processes to turn noise into invention.

This chapter concentrates on diversity that is **functional** and therefore stable and observable: what people and organizations *do*. Its basis is the **division of labor and knowledge**, together with the networks that recombine specialized knowledge into goods, services and new ideas.

## 5.2 Ideas about where diversity comes from

### Subcultures and the urban way of life

Classical sociology, from Durkheim and Simmel in Europe to the Chicago School, saw the city as dissolving traditional social structures. Louis Wirth counted **heterogeneity** as one of the three defining features of urbanism, alongside size and density: urban social relations are more fluid and segmented, people hold multiple identities, and norms are less rigid. These changes were often read as social pathology, as **anomie** (weak normative guidance) and **alienation**.

Claude Fischer's **subcultural theory of urbanism** reversed the causal story. A larger urban population attracts and sustains more cultural groups; these compete for members, some reach the critical mass needed to persist and intensify, and diffusion among them produces new identities and more "unconventionality". In this ecological view diversity is the product of more connection, not of disintegration. It runs opposite to physical intuition, where stronger interactions usually make a system more uniform: in cities, being selectively connected to more people brings more freedom of choice.

### The division of labor

Splitting production into tasks performed by different specialists is among the oldest ideas in social science. Adam Smith made it the source of the wealth of nations and observed that the division of labor is limited by the extent of the market, which in turn depends on transport costs, trust, institutions and finance, all of which cities provide. Smith also identified three sources of gain: learning by repetition, time saved by not switching tasks, and the mechanization of simplified tasks. Herbert Simon later emphasized the value of organizing tasks in stable modules. Marx stressed the costs: specialization within rigid hierarchies can alienate workers and narrow their skills.

Durkheim regarded the division of labor as a universal principle of societies, organisms and ecosystems, held together by **organic solidarity**, the mutual dependence of specialists. Hayek argued that knowledge is dispersed and local and that prices coordinate it, so no central planner can gather it all. Jane Jacobs, in her later work, described economic development as a cycle of **differentiation** and **generalization**: a new activity succeeds, spreads and becomes common (cars, phones, the internet, programming languages), and then serves as the base for further differentiation. Diversity is the seed of this process, and a city that loses it, as single-industry cities have, loses its capacity to generate a future. The book points out that her analogies with ecology have been criticized for paying too little attention to human agency and institutions, a theme it returns to in Chapter 9.

## 5.3 Measuring diversity

Ecologists have long measured biological diversity, and their tools carry over to cities. Let $P_i = N_i/\sum_j N_j$ be the fraction of individuals (people, establishments) of type $i$, with $D_s$ types in all. The simplest measure is the **richness** $D_s$, the number of types present. Measures that also account for abundances include the **Shannon entropy**

\begin{equation*}
H = -\sum_{i=1}^{D_s} P_i \ln P_i
\tag{5.1}
\end{equation*}

which counts the number of yes/no questions needed to identify a type (in bits if the logarithm is base 2), and the **Simpson** or **Herfindahl–Hirschman (HH) index**,

\begin{equation*}
\lambda_{HH} = \sum_{i=1}^{D_s} P_i^2, \qquad \frac{1}{D_s} \le \lambda_{HH} \le 1
\tag{5.2}
\end{equation*}

the probability that two randomly chosen individuals are of the same type. In economics it measures market concentration (with $P_i$ the market shares of firms), and its inverse is a measure of diversity. Richness, the exponential of the entropy and the inverse Simpson index are members of one family, the **Hill numbers**

\begin{equation*}
{}^{q}D = \left(\sum_{i=1}^{D_s} P_i^{\,q}\right)^{1/(1-q)}
\tag{5.3}
\end{equation*}

with ${}^{0}D = D_s$, ${}^{1}D = e^{H}$ (as a limit) and ${}^{2}D = 1/\lambda_{HH}$. Small $q$ weights rare types, large $q$ only the most common ones. The consumption index with constant elasticity of substitution in the core-periphery model (Chapter 2) has the same mathematical form, which explains Krugman's description of it as a taste for variety. The book also gives the entropy of lognormal abundances and the closely related Theil index of inequality.

Diversity is not free. In population genetics, a system with $N_I$ information-carrying elements, each with error rate $\epsilon_I$, can function only if

\begin{equation*}
N_I\,\epsilon_I < I_T
\tag{5.4}
\end{equation*}

where $I_T$ is an information threshold (the **error catastrophe**). More diverse parts require better error control, and the control mechanisms themselves must be encoded. Cities face an analogue: they can integrate great diversity only if their many specialized parts are reliable, which requires institutions such as law and policing that restrain antisocial behavior and free riding. These are costly and can overreach, but when they work they protect the kind of differences that help cities thrive.

## 5.4 Businesses in US cities

Establishment-level data for the United States, with businesses classified in a hierarchical industry taxonomy from broad two-digit sectors to fine six-digit types, reveal three regularities that the book documents in detail:

- The number of establishments scales linearly with population, about one for every 20 or so residents in every city, as expected for a basic individual need.
- **Business richness** $D_s(N)$ grows only logarithmically with city size and saturates in the largest cities at the number of categories the taxonomy allows.
- The **rank–abundance** distribution of business types, from the most common (offices of physicians, restaurants, real estate agents, lawyers) to the rarest, has the same shape in every city.

The book fits the universal rank–abundance curve with a power law, an exponential cutoff and a saturation factor near the taxonomy's limit,

\begin{equation*}
P(\mathrm{rank}) = P_0\,\mathrm{rank}^{-\alpha_r}\,e^{-\mathrm{rank}/\mathrm{rank}_0}\,\phi_r(\mathrm{rank}, D_{s,\max})
\tag{5.5}
\end{equation*}

with $\alpha_r \approx 0.5$ and $\mathrm{rank}_0$ of a few hundred. Because the rarest type present in a city of size $N$ has roughly one establishment, its rank is the richness, $P(D_s) \approx 1/N_f$ with $N_f \propto N$ establishments. Solving gives, for an infinitely fine taxonomy,

\begin{equation*}
D_s(N) \approx \mathrm{rank}_0 \ln N
\tag{5.6}
\end{equation*}

an open-ended but slow growth of business diversity. Every city has a common core of services, a kind of start-up kit. As cities grow they add rarer types, while primary activities such as farming and mining become relatively less abundant and professional, scientific, technical and managerial services more abundant (the number of lawyers' offices, for instance, scales superlinearly). Cities are therefore not specialized in the sense of Henderson's model (Chapter 2): even famous industry clusters sit inside a typical, nearly universal urban business ecology.

## 5.5 Professions and the limit of fine taxonomies

How many professions are there in a large city? The answer depends on how finely occupations are classified, and occupational taxonomies are themselves revised as new jobs (data scientists, for example) emerge from residual categories. The book shows how to obtain answers that do not depend on the taxonomy.

Across US metropolitan areas the number of distinct professions grows with employment $N_e \propto N$ and then saturates, a pattern well described by

\begin{equation*}
D_s(N_e) = d_{s0}\,\frac{(N_e/N_0)^{\nu_p}}{1 + (N_e/N_0)^{\nu_p}}
\tag{5.7}
\end{equation*}

where $d_{s0}$ is the maximum number of professions at a given resolution, $N_0$ the size at which saturation sets in, and $\nu_p$ an exponent. Both $d_{s0}$ and $N_0$ grow as the taxonomy becomes finer, but $\nu_p$ does not depend on resolution, and $d_{s0}/N_0^{\nu_p}$ stays constant. In the limit of infinite resolution the saturation disappears and

\begin{equation*}
D_s(N) = D_{s0}\,N^{\nu_p}, \qquad \nu_p \approx 0.84 \approx 1 - \delta
\tag{5.8}
\end{equation*}

so the number of professions scales like the infrastructure exponent of Chapter 3. Larger cities are more diverse as a whole, yet each resident covers a narrower share of activities: the number of professions per person, $D_s/N \propto N^{-\delta}$, falls with size.

The same scaling implies the full distribution of occupations. If the rarest of $D_s(N)$ ranked occupations has a single member, the probability of the occupation of rank $i$ is

\begin{equation*}
P(i\,|\,N) = \frac{1-\nu}{\nu}\,\frac{i^{-1/\nu}}{1 - D_s(N)^{(\nu-1)/\nu}}
\tag{5.9}
\end{equation*}

with $\nu = \nu_p$: a Zipf-like distribution with exponent $1/\nu \approx 1.2$, the same for all cities once adjusted for size (Figure 5.1). Occupations thus appear in a **nested sequence**: the functions found in larger cities are latent in smaller ones and become explicit once the population is large enough for their expected abundance to reach one person. This mirrors the hierarchy of central places (Chapter 8) and the hierarchy of products observed among nations.

```{code-cell} python
:tags: [hide-input]
# Universal occupational distribution, Equation (5.9) with nu = 5/6; richness set by N P(D_s) = 1.
nu = 5 / 6

def P_rank(i, Ds):
    return (1 - nu) / nu * i ** (-1 / nu) / (1 - Ds ** ((nu - 1) / nu))   # Equation (5.9)

def richness(N):
    lo, hi = 1.0, N                                   # bisection on log D for N P(D|D) = 1
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if N * P_rank(mid, mid) > 1 else (lo, mid)
    return mid

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4))
rich = []
for N, col in zip([1e4, 1e5, 1e6, 1e7], [ink2, c3, c1, c2]):
    Ds = richness(N); rich.append(Ds)
    i = np.arange(1, int(Ds) + 1)
    ax[0].loglog(i, N * P_rank(i, Ds), color=col, label=f"N = {N:.0e}")
    ax[1].loglog(i / Ds, N * P_rank(i, Ds), color=col, lw=1.2, alpha=0.8)
ax[0].axhline(1, color=ink2, lw=0.8, ls=":")
ax[0].set_xlabel("Occupation rank $i$"); ax[0].set_ylabel("Workers in occupation")
ax[0].set_title("Raw abundances"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("Rank / richness, $i/D_s$"); ax[1].set_ylabel("Workers in occupation")
ax[1].set_title("Rescaled ranks")
b_rich = np.polyfit(np.log10([1e4, 1e5, 1e6, 1e7]), np.log10(rich), 1)[0]
glue("Ds_small", float(rich[0]), display=False)
glue("Ds_large", float(rich[-1]), display=False)
glue("b_rich", float(b_rich), display=False)
plt.show()
```

*Figure 5.1. Synthetic occupational distributions for cities of 10⁴ to 10⁷ people from Equation (5.9) with $\nu = 5/6$, where the richness is set by requiring the rarest occupation to have one worker (an idealized, infinitely fine taxonomy, so richness is far larger than in any real classification). Left: larger cities have more workers in every occupation and reach further down the ranking, from about {glue:text}`Ds_small:.0f` to about {glue:text}`Ds_large:.0f` occupations; richness grows with a fitted exponent of {glue:text}`b_rich:.2f`, close to $\nu$. Right: plotted against rank divided by richness, the curves fall on one line, the universality the book describes.*

Distributional measures follow from Equation (5.9). The Shannon entropy grows with city size toward a finite ceiling of order $1/\delta$; the book reads it as a "game of six questions" for $\delta = 1/6$, since in a large city about six well-chosen yes/no questions identify a typical person's occupation. Treating ranks as continuous, the HH index approaches

\begin{equation*}
\lambda_{HH} \to \frac{\delta^2}{1-\delta^2}
\tag{5.10}
\end{equation*}

which is about 0.029 for $\delta = 1/6$, an "unconcentrated" labor market. Larger values of $\delta$ (more nonlinear scaling) mean lower distributional diversity.

## 5.6 Specialization, connectivity and productivity

Why should the number of professions scale as $N^{1-\delta}$, and why should more specialized cities be more productive? The book's answer starts from **autarky**: a self-sufficient household performs a fixed set of basic functions (food, shelter, clothing, energy) with few connections. As connections become possible, households externalize functions to others and specialize, but they still need everything, now obtained through exchange. If they do so efficiently, each function given up is replaced by one connection gained, so that the number of functions accessible to each person is conserved:

\begin{equation*}
\frac{\Delta k}{k} = -\frac{\Delta d_s}{d_s} \;\Rightarrow\; k\,d_s = I_T
\tag{5.11}
\end{equation*}

where $k$ is a person's connectivity, $d_s = D_s/N$ the number of functions (occupations) per person, and $I_T$ a constant analogous to the information threshold in (5.4): the number of essential functions a household needs. With $k = k_0 N^{\delta}$ from Chapter 3, the book maximizes wages subject to (5.11) and obtains

\begin{equation*}
d_s(N) = \frac{I_T}{k_0}\,N^{-\delta}, \qquad y_w(N) \propto \frac{1}{d_s} \propto N^{\delta}
\tag{5.12}
\end{equation*}

so each person performs fewer tasks, spends more time on each, learns more and earns more in larger cities, and $D_s = N d_s \propto N^{1-\delta}$ as observed. US wage data show the expected superlinear scaling, with the product of wages per person and occupations per person roughly independent of city size.

### Two phases of a network

The book sets this argument in a broader picture of networks with two phases (it summarizes the comparison in a table):

- In a **disconnected phase**, connectivity is low and every household performs the same functions. The system is redundant and robust, but learning is slow, productivity per person is low, and total information does not grow with population: a large society knows collectively no more than a typical family.
- In a **connected phase**, connectivity grows with size, people specialize and depend on each other, and information, diversity and productivity per person all grow as $N^{\delta}$. The upper limit of this growth, where productivity is proportional to population, is the Metcalfe limit $\delta \to 1$.

Connections are costly. Treating each exchange as a current $J$ dissipating energy as $R_J J^2$ (Chapter 3), the cost per person grows like connectivity, $c_c = c_0 N^{\delta}$. The net gain from connecting is then

\begin{equation*}
\Delta r = y_w - c_c = (y_{w0} - c_0)\,N^{\delta}
\tag{5.13}
\end{equation*}

where $y_{w0}$ and $c_0$ are the benefit and cost prefactors. The connected phase cannot develop at all if $c_0 > y_{w0}$, that is, if a connection costs more than it yields. Requiring the net gain to exceed the productivity of the disconnected state gives a **minimum population**,

\begin{equation*}
N \ge \left(\frac{y_{w0}}{y_{w0} - c_0}\right)^{1/\delta}
\tag{5.14}
\end{equation*}

which echoes Fischer's critical mass for a subculture (Figure 5.2). As populations grow, the transition becomes inevitable. It can also happen at fixed size when technology, institutions or trust lower the cost of connecting, and it can be gradual or sudden. The book argues that for most of human history societies remained disconnected for want of trust, institutions and infrastructure (Chapter 7).

```{code-cell} python
:tags: [hide-input]
# Net gain of the connected phase, Equations (5.13)-(5.14), delta = 1/6 (invented cost ratios).
delta = 1 / 6
N = np.logspace(0, 9, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
thresholds = []
for ratio, col in zip([0.3, 0.6, 0.8, 1.1], [c3, c1, c2, ink2]):
    gain = (1 - ratio) * N ** delta                  # in units of y_w0
    ax.semilogx(N, gain, color=col, label=f"$c_0/y_{{w0}}$ = {ratio}")
    if ratio < 1:
        thresholds.append((1 / (1 - ratio)) ** (1 / delta))
ax.axhline(1, color=ink, lw=1, ls="--", label="disconnected productivity")
ax.set_xlabel("Population $N$"); ax.set_ylabel(r"Net gain $\Delta r / y_{w0}$")
ax.set_ylim(-1.5, 6); ax.legend(fontsize=9, loc="upper left")
glue("thr_06", float(thresholds[1]), display=False)
glue("thr_08", float(thresholds[2]), display=False)
plt.show()
```

*Figure 5.2. Net gain from connectivity, Equation (5.13), for four ratios of connection cost to benefit, with $\delta = 1/6$. The connected phase beats the disconnected state (dashed line) only beyond a population threshold, Equation (5.14): about {glue:text}`thr_06:.0f` people for a cost ratio of 0.6 but about {glue:text}`thr_08:.0f` for 0.8. If a connection costs more than it yields (ratio 1.1), the connected phase never pays.*

## 5.7 Technological networks and the city

The same reasoning applies to networks other than cities. Rough estimates of the size of the internet show it growing superlinearly with the number of people online: the number of hosts with an exponent near 1.3 and the number of web pages much faster, close to the Metcalfe limit. Wikipedia offers a cleaner case: contributors and links grow superlinearly with the number of articles, edits are proportional to contributors (a fixed cost per connection), and readership grows faster still, the signature of a network in the connected phase. Such information networks grow explosively while benefits outstrip costs and eventually settle into a regime where both scale alike.

Is the internet a substitute for cities, bringing the "death of distance"? The evidence suggests not. Internet infrastructure is itself urban: the number of IP addresses in US metropolitan areas scales superlinearly with population, like GDP. Online content and use are concentrated in larger cities, and new communication technologies, from newspapers and the telegraph to mobile phones, have usually started in large cities and reinforced them. Very large cities such as Lagos or Mumbai could hardly function today without mobile phones. The book's view is that connected networks of different kinds tend to mesh and reinforce each other; one would replace another only if it offered all of its advantages and more.

Two further points close the section. First, extreme specialization often needs protected environments inside organizations (firms, governments, universities), yet the value of that knowledge depends on openness at the network level, so organizations must keep forming and dissolving, helped by open labor markets, entrepreneurship and open platforms. Second, a connected network is not robust the way a redundant disconnected one is. Losing nodes or links (as in the COVID-19 lockdowns) destroys information and reverses learning; such losses are partly reversible, but transitions that destroy connectivity and critical knowledge may be hard to undo.

## 5.8 The value of diversity

Some of the diversity of cities is necessary, the functional specialization tied to production, and some is accident, the tolerated unconventionality and experimentation that let a misfit skill or idea find a place. Large cities attract people, especially the young, the specialized and migrants, who search for matches, information and value, and they become crucibles of new possibilities when connecting to strangers is cheap. Whether this diversity emancipates or traps, creates or destroys culture, and builds social capacity or alienates depends on keeping it open-ended and connected; balancing its benefits against its costs is a permanent feature of urban life.

## 5.9 Worked example

Consider a system of cities with $\delta = 1/6$. (a) City A has 200,000 people and 400 distinct professions at the finest available resolution. Using Equation (5.8), estimate the number of professions in city B with 3.2 million people, and the number of professions per 1,000 residents in each. (b) By what factor are average wages higher in B? (c) In a region where a connection costs 75% of what it yields, what is the minimum population for the connected phase to pay?

```{code-cell} python
d = 1 / 6   # Worked example: professions, wages and the connectivity threshold
NA, NB, DA = 2e5, 3.2e6, 400
DB = DA * (NB / NA) ** (1 - d)              # Equation (5.8)
perA, perB = DA / NA * 1000, DB / NB * 1000
wage_ratio = (NB / NA) ** d                 # Equation (5.12)
Nmin = (1 / (1 - 0.75)) ** (1 / d)          # Equation (5.14)
glue("we_DB", float(DB), display=False)
glue("we_perA", float(perA), display=False)
glue("we_perB", float(perB), display=False)
glue("we_w", float(wage_ratio), display=False)
glue("we_Nmin", float(Nmin), display=False)
print(f"D_B = {DB:.0f}, per 1000: {perA:.2f} vs {perB:.2f}, wage ratio {wage_ratio:.2f}, N_min = {Nmin:.0f}")
```

(a) The population ratio is 16, so $D_B = 400 \times 16^{5/6} \approx$ {glue:text}`we_DB:.0f` professions. Per 1,000 residents this is {glue:text}`we_perA:.2f` in A but only {glue:text}`we_perB:.2f` in B: the larger city is more diverse overall and more specialized per person.

(b) From Equation (5.12), wages scale as $16^{1/6} \approx$ {glue:text}`we_w:.2f`, about 59% higher in B.

(c) From Equation (5.14), $N \ge (1/0.25)^{6} = 4^6 \approx$ {glue:text}`we_Nmin:.0f` people. Cutting the cost ratio to 0.5 would lower the threshold to $2^6 = 64$.

## 5.10 Key equations

- (5.1) Shannon entropy of the distribution of types.
- (5.2) Simpson or Herfindahl–Hirschman concentration index and its bounds.
- (5.3) Hill numbers, a family of diversity indices including richness, $e^H$ and the inverse Simpson index.
- (5.4) Error-catastrophe condition limiting the number of informational elements.
- (5.5) Universal rank–abundance distribution of business types.
- (5.6) Logarithmic growth of business richness with city size.
- (5.7) Saturating growth of occupational richness at finite taxonomic resolution.
- (5.8) Scale-invariant scaling of the number of professions, exponent $1-\delta$.
- (5.9) Universal Zipf-like distribution of occupations.
- (5.10) Large-city limit of the HH index of occupations.
- (5.11) Conservation of accessible functions: connectivity times functions per person.
- (5.12) Specialization per person and wages as functions of city size.
- (5.13) Net gain of connectivity in the connected phase.
- (5.14) Minimum population for the connected phase to pay.

## 5.11 Check your understanding

1. Contrast Wirth's and Fischer's explanations of urban heterogeneity. Which one is closer to the network view of Chapter 3, and why?
2. A city has four occupations with shares 0.4, 0.3, 0.2 and 0.1. Compute its richness, Shannon entropy (natural log), HH index and inverse Simpson index.
3. Explain why the number of distinct business types grows much more slowly than the number of establishments.
4. Why does the number of professions per person decrease with city size, and how is this related to higher wages in larger cities?
5. With $\delta = 1/6$, by how much must the cost-to-benefit ratio of a connection fall to lower the population threshold of Equation (5.14) from one million to one thousand?
6. Give two reasons why the internet has not made large cities obsolete.

```{code-cell} python
:tags: [remove-cell]
P = np.array([0.4, 0.3, 0.2, 0.1])  # Answers to numerical questions
glue("q2_H", float(-(P * np.log(P)).sum()), display=False)
glue("q2_l", float((P**2).sum()), display=False)
glue("q2_inv", float(1 / (P**2).sum()), display=False)
r1 = 1 - 1 / 1e6 ** (1 / 6)
r2 = 1 - 1 / 1e3 ** (1 / 6)
glue("q5_r1", float(r1), display=False)
glue("q5_r2", float(r2), display=False)
```

```{admonition} Answers
:class: dropdown
1. Wirth linked heterogeneity to the loosening of social ties in large, dense populations, with risks of anomie and alienation. Fischer argued that size creates diversity by allowing many subcultures to reach critical mass, compete and exchange members, so diversity results from more connection. Fischer's view is closer to Chapter 3, where larger cities have more connections per person and these drive new outcomes.
2. Richness is 4. $H = -\sum P_i \ln P_i \approx$ {glue:text}`q2_H:.3f`. $\lambda_{HH} = 0.16 + 0.09 + 0.04 + 0.01 =$ {glue:text}`q2_l:.2f`, and the inverse Simpson index is {glue:text}`q2_inv:.2f`, between 1 and the richness of 4.
3. Establishments serve basic needs and scale linearly with population. A new type appears only when the city is large enough for its expected number of establishments to reach about one; because abundances decline steeply with rank, each new type requires a much larger population, so richness grows roughly logarithmically.
4. If the number of functions a person can access is fixed, $k d_s = I_T$, rising connectivity $k \propto N^{\delta}$ forces $d_s \propto N^{-\delta}$. People who perform fewer tasks spend more time on each, learn more and produce more, so wages rise as $N^{\delta}$.
5. The threshold is $N^* = [1/(1-r)]^{1/\delta}$, so $r = 1 - N^{*-\delta}$. For $N^* = 10^6$, $r \approx$ {glue:text}`q5_r1:.2f`; for $N^* = 10^3$, $r \approx$ {glue:text}`q5_r2:.2f`. Lowering the cost ratio from about 0.9 to about 0.68 cuts the threshold by a factor of a thousand.
6. Internet infrastructure and use are themselves concentrated in cities (IP addresses scale superlinearly with city population), and online tools are most valuable where life is most complex and connected, so they complement face-to-face interaction; a substitute would have to offer all the advantages of physical proximity, which current technologies do not.
```

## 5.12 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 5.
- Fischer, C. S. (1975). Toward a subcultural theory of urbanism. *American Journal of Sociology*, 80(6), 1319–1341.
- Jacobs, J. (1969). *The Economy of Cities*. Random House.
- Bettencourt, L. M. A., Samaniego, H., and Youn, H. (2014). Professional diversity and the productivity of cities. *Scientific Reports*, 4, 5393.
- Hill, M. O. (1973). Diversity and evenness: A unifying notation and its consequences. *Ecology*, 54(2), 427–432.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
