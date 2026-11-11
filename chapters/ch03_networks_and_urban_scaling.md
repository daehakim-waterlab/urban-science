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

# 3. Networks of interaction and the scaling of cities

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 3.
```

```{admonition} Core ideas
:class: tip
1. Within an urban system, many urban quantities vary with population as power laws $Y = Y_0 N^{\beta}$. Socioeconomic outputs scale superlinearly ($\beta \approx 7/6$), infrastructure volumes sublinearly ($\beta \approx 5/6$) and basic individual needs linearly ($\beta \approx 1$).
2. The excess of the superlinear exponent above one roughly equals the deficit of the infrastructure exponent below one, $\delta \approx 1/6$. This suggests that social interactions and built space are two sides of one self-consistent system.
3. Urban scaling theory derives these exponents from four principles: cities are mixing populations, infrastructure grows incrementally and in a decentralized way, human effort is bounded, and outputs are proportional to local social interactions.
4. Balancing the value of interactions against the cost of moving across the city sets the city's area. A coupling $G$ stays roughly constant across sizes, and an optimal value $G^*$ maximizes net output.
5. Mobility costs also scale as $N^{1+\delta}$, so the ratio of output to dissipation does not depend on size, and cities are not limited in size by transport costs alone.
6. The theory predicts many observable effects: denser social networks, faster contagion, taller buildings, higher land values, a faster pace of life, and topological tests of access in informal settlements. Cities are best seen as social reactors, not organisms or machines.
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

## 3.1 Why look at scaling?

The simplest way to study a population of similar systems beyond the distribution of their sizes (Chapter 8) is to ask how their **extensive** properties, those that describe the system as a whole such as total output or total road surface, change on average with size. Per-person quantities (densities and rates) are called **intensive**. For a set of cities $i = 1, \ldots, N_c$ in one urban system, the book writes

\begin{equation*}
Y_i(t) = Y_0(t)\,N_i(t)^{\beta}\,e^{\xi_i(t)}
\tag{3.1}
\end{equation*}

where $Y_i$ is an extensive urban quantity, $N_i$ the population, $Y_0$ a **prefactor** common to all cities of the system (it may change over time), $\beta$ the **scaling exponent** and $\xi_i$ the **residual** of city $i$. The residuals average to zero over cities; if their variance does not depend on city size, $Y = Y_0 N^\beta$ holds on average and $Y$ is said to obey a **scaling law**. If the residuals are very large, the pattern dissolves into noise. Chapter 4 is devoted to the residuals. The exponent is an elasticity,

\begin{equation*}
\beta = \frac{d \ln Y}{d \ln N} = \frac{dY/Y}{dN/N}
\tag{3.2}
\end{equation*}

the average percentage change in $Y$ for a 1% change in population. If $\beta = 1$, per capita quantities $y = Y/N$ do not depend on size, which is what one expects of a system without effective interactions, such as the energy of an ideal gas. **Sublinear** scaling ($\beta < 1$) indicates economies of scale, **superlinear** scaling ($\beta > 1$) increasing returns, and both signal interactions among the parts. A scaling law implies scale invariance: a small town and a megacity are "the same kind of thing" at different sizes, so measurements at one scale carry predictions for others.

Scaling laws are familiar elsewhere: the ideal gas law (linear), the mass–luminosity relation of stars (superlinear), Kleiber's law of metabolism (exponent near 3/4) and the species–area law of ecology (roughly 0.15–0.3). Each reflects how energy is managed in an approximate equilibrium under conservation constraints.

## 3.2 Three classes of urban scaling

Data on cities in the United States, Europe, China and many other countries reveal a consistent pattern; the book tabulates estimates for dozens of quantities and urban systems. Three classes stand out:

- **Socioeconomic rates** such as GDP, wages, patents, specialized employment and also violent crime scale superlinearly, with exponents typically near $7/6 \approx 1.17$.
- **Infrastructure volumes**, such as road surface and built-up area, scale sublinearly with exponents near $5/6 \approx 0.83$.
- **Individual and household needs**, such as the number of jobs, dwellings and household water or electricity use, scale roughly linearly.

The book links these regimes to different kinds of organization and growth: sublinear quantities reflect structural economies of scale and support bounded (subexponential) growth, superlinear ones reflect social and informational network effects and allow faster-than-exponential growth, and linear ones grow exponentially with the population.

Much of the difference between urban systems is carried by the prefactor $Y_0$: cities in a rich country may produce several times more per person than cities of the same size in a poorer country, yet in both a doubling of city size raises output per person by a similar proportion. How prefactors change over time is a question of development and growth (Chapters 5 and 9).

The crucial clue is the symmetry of the exponents. Writing them as $\beta = 1 + \delta$ for socioeconomic outputs and $\beta = 1 - \delta$ for infrastructure, both deviations are close to $\delta = 1/6$. If built-up area grows as $A_n = A_0 N^{1-\delta}$ and output as $Y = G N^2/A_n \propto N^{1+\delta}$, then

\begin{equation*}
\frac{A_n}{N}\cdot\frac{Y}{N} = G
\tag{3.3}
\end{equation*}

is the same for all city sizes. Built space per person times output per person is conserved: what residents of large cities gain in social interaction they give up in private space, and vice versa. This **duality between physical and social space** echoes the qualitative observations of Jacobs and Wirth.

```{code-cell} python
:tags: [hide-input]
# Synthetic urban system with three scaling regimes (invented exponents and noise).
rng = np.random.default_rng(11)
N = 10 ** rng.uniform(4.7, 7.3, 200)
regimes = [("Output (superlinear)", 7/6, c1), ("Households (linear)", 1.0, ink2),
           ("Road area (sublinear)", 5/6, c2)]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
fits = []
for lab, b, col in regimes:
    Y = N ** b * np.exp(rng.normal(0, 0.2, N.size))        # Equation (3.1) with Y0 = 1
    bh, ah = np.polyfit(np.log10(N), np.log10(Y), 1)
    fits.append(bh)
    ax.loglog(N, Y / Y.mean(), "o", ms=2.5, color=col, alpha=0.45)
    xx = np.logspace(4.7, 7.3, 50)
    ax.loglog(xx, 10 ** (ah + bh * np.log10(xx)) / Y.mean(), color=col, label=f"{lab}: fit {bh:.2f}")
ax.set_xlabel("City population $N$"); ax.set_ylabel("Quantity / mean (log scale)")
ax.legend(fontsize=9, loc="upper left")
glue("fit_sup", float(fits[0]), display=False)
glue("fit_sub", float(fits[2]), display=False)
plt.show()
```

*Figure 3.1. A synthetic urban system of 200 cities in which a socioeconomic output, a household quantity and road area are generated from Equation (3.1) with exponents 7/6, 1 and 5/6 and lognormal residuals. Ordinary least squares on the logarithms recovers {glue:text}`fit_sup:.2f` and {glue:text}`fit_sub:.2f` for the nonlinear cases. All numbers are invented.*

## 3.3 Network effects and their limits

A network is described by a graph: $N$ nodes and the links between them, encoded in an $N \times N$ matrix $F_{ij}$ (one for each type of tie $m$, $F^m_{ij}$). The **degree** of node $i$, $k_i = \sum_j F_{ij}$, counts its links; its average $k$ and variance across the population characterize the network. Networks are models: friendship cannot be measured directly, but it shows up in measurable flows of people, goods and information.

**Network effects**, often summarized as Metcalfe's law, say that the value of a network grows with the number of links rather than nodes. If everyone were linked to everyone,

\begin{equation*}
K(N) = \frac{N(N-1)}{2} \approx \frac{N^2}{2}
\tag{3.4}
\end{equation*}

and value would scale with exponent 2. This is an upper bound. In real cities people can reach only part of the population in the time and with the effort available, and working out exactly how much leads to the observed exponents.

## 3.4 The amorphous settlement

The theory is built in four steps; the book sets out each in detail. The first is a settlement without streets: dwellings scattered over an area $A$ with a characteristic radius $R$. Why does it have the size it has, rather than being more compact or more spread out? Suppose people move around a path of length $\ell$ and can interact with others within a small distance, so that $a_0 \ell$ is their **interaction area** (analogous to a cross-section). The expected number of contacts per person and the resulting output per person are

\begin{equation*}
k = \frac{a_0 \ell}{A}(N - 1), \qquad y = g\,k = G\,\frac{N-1}{A}, \qquad G \equiv g\,a_0\,\ell
\tag{3.5}
\end{equation*}

where $g$ converts an interaction into output (money or energy per interaction) and $G$ is a **coupling**, akin to a conductivity, that turns population density into output per person. Income is no longer imposed from outside, as it was in Chapter 2: it arises from interactions.

Moving across the settlement costs $c_T = c_{T0} R \propto c_{T0} A^{1/2}$ per unit time. If the settlement extends just as far as the benefit of interacting can pay for the cost of crossing it, $G(N-1)/A = c_{T0} A^{1/2}$, and

\begin{equation*}
A(N) = \left[\frac{G}{c_{T0}}(N-1)\right]^{2/3} \propto N^{2/3}, \qquad Y = G\frac{N(N-1)}{A} \propto N^{4/3}
\tag{3.6}
\end{equation*}

Area is sublinear and output superlinear by the same amount ($\delta = 1/3$). This is the right kind of result but the wrong number: real cities are not amorphous.

## 3.5 Four principles and the scaling exponents

To do better the theory takes the structure of built space into account. It rests on four principles:

1. **Mixing populations.** A city develops so that its residents can, in principle, reach any part of it with the resources available. This entry condition, $G N/A = c_{T0} A^{H_m/2}$, now fixes the city's overall extent $A$ but not the average rate of interaction. Here $H_m$ is the fractal dimension of people's paths: 0 for staying in one place, 1 for a line through the city and 2 for paths that fill the area.
2. **Incremental, decentralized networks.** Infrastructure is added gradually as people settle and occupies no more space than needed. Unlike river networks or blood vessels, urban networks are not trees: each new dwelling is connected locally to its neighbors. The network length per person is then the typical distance between people, $(A/N)^{1/2}$, so the network area is $A_n \propto N (A/N)^{1/2}$.
3. **Bounded human effort.** The effort a person puts into moving and interacting is limited by time and capabilities, so $G$ does not depend on city size, $dG/dN = 0$. Gains with size come from network effects, not from people working harder.
4. **Outputs proportional to interactions.** Total output is the sum over interaction types of value per interaction times the number of interactions, $Y = \sum_m g_m K^m$.

With these principles, interactions take place on the networked space $A_n$ rather than on the total area. Following each person's **worldline** (life path) through space and time, as in time geography (Chapter 2), and averaging over types and people (a **mean-field approximation**), the book obtains

\begin{equation*}
Y = \bar g\,\frac{a_0 \ell}{A_n}(N-1)N \approx G\,\frac{N^2}{A_n}, \qquad y = \frac{Y}{N} = G\,\frac{N}{A_n}
\tag{3.7}
\end{equation*}

where $\bar g$ is the average value per interaction. Combining the entry condition with the network area gives, for cities on a two-dimensional surface,

\begin{equation*}
A \propto N^{\alpha},\quad \alpha = \frac{2}{2+H_m}; \qquad A_n \propto N^{1-\delta},\quad Y \propto N^{1+\delta},\quad \delta = \frac{H_m}{2(2+H_m)}
\tag{3.8}
\end{equation*}

For $H_m = 1$ this gives $\alpha = 2/3$, $\delta = 1/6$, infrastructure exponent $5/6$ and output exponent $7/6$, matching the data. Network length scales like land area, $L_n \propto N^{\alpha}$, and the number of interactions per person grows as $k \propto N^{\delta}$. The book generalizes the result to $D$ dimensions. If people stopped moving ($H_m \to 0$), $\delta \to 0$ and agglomeration effects would vanish.

## 3.6 Moving things around: infrastructure and dissipation

Urban infrastructure is organized in levels, from local lanes to highways (and likewise for pipes and cables); larger cities have more levels, and the levels overlap rather than branch like a tree, as Christopher Alexander argued in "A city is not a tree".

Treating movements of people, goods and information as **currents** on such a network, with the current conserved between levels (a car entering a highway does not disappear) and resistive losses on each segment, the total power dissipated is

\begin{equation*}
W(N) = W_0\,N^{1+\delta}
\tag{3.9}
\end{equation*}

Mobility costs therefore scale superlinearly with the *same* exponent as socioeconomic output. This is not a network effect but the physics of flows: dissipation grows with the square of the current. Decentralized networks, which allow many alternative routes, keep the exponent low. Organisms do the opposite, slowing their per-cell metabolism as they grow (Kleiber's law), whereas cities maintain individual consumption and intensify interaction.

Because $Y/W$ does not depend on $N$, the efficiency of a city does not deteriorate with size: cities are not limited in size by movement costs as long as they remain productive, which is why cities of all sizes exist and why much larger ones remain possible.

## 3.7 The best value of the coupling

Finally, the city is cast as an equilibrium. Maximizing net output $\mathcal{L} = Y - W$ under the entry and network constraints shows that both terms grow with the coupling $G$, but at different rates: $Y_0 \propto G^{1-\alpha}$ and $W_0 \propto G^{\alpha}$. Net output vanishes at $G = 0$ and at an upper limit $G_{\max}$, beyond which transport costs exceed the benefits and the city breaks apart. In between it is maximized at

\begin{equation*}
G^* = \left(\frac{1-\alpha}{\alpha}\right)^{1/(2\alpha - 1)} G_{\max}
\tag{3.10}
\end{equation*}

which for $\alpha = 2/3$ gives $G^* = G_{\max}/8$ (Figure 3.2). Cities with $G < G^*$ underuse their social potential, typically poor cities with weak infrastructure; cities with $G > G^*$ sprawl and waste their productivity in unnecessary movement. Data for US metropolitan areas show $G$ roughly constant across sizes and below its maximum. The tension between the value of interactions and the faster-rising cost of moving is, in the book's view, at the root of most planning problems, and the framework suggests measuring and improving the parameters behind $G$, $c_{T0}$ and network efficiency.

```{code-cell} python
:tags: [hide-input]
# Net output L(G) = a G^(1-alpha) - b G^alpha with alpha = 2/3 (invented a, b; arbitrary units).
alpha, a, b = 2/3, 1.0, 1.0
Gmax = (a / b) ** (1 / (2 * alpha - 1))
G = np.linspace(0, 1.15 * Gmax, 600)
Y, W = a * G ** (1 - alpha), b * G ** alpha
Gstar = ((1 - alpha) / alpha) ** (1 / (2 * alpha - 1)) * Gmax          # Equation (3.10)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(G, Y, color=c1, label="Social output $Y_0 \\propto G^{1-\\alpha}$")
ax.plot(G, W, color=c2, label="Mobility cost $W_0 \\propto G^{\\alpha}$")
ax.plot(G, Y - W, color=ink, lw=2, label="Net output $Y_0 - W_0$")
ax.axvline(Gstar, color=c3, ls="--", lw=1); ax.axvline(Gmax, color=ink2, ls=":", lw=1)
ax.text(Gstar, -0.32, " $G^*$", color=c3); ax.text(Gmax, -0.32, " $G_{max}$", color=ink2)
ax.axhline(0, color=ink2, lw=0.6)
ax.set_xlabel("Coupling $G$ (arbitrary units)"); ax.set_ylabel("Prefactor (arbitrary units)")
ax.legend(fontsize=9, loc="upper left"); ax.set_ylim(-0.4, 1.25)
glue("Gratio", float(Gmax / Gstar), display=False)
plt.show()
```

*Figure 3.2. Prefactors of social output and mobility cost as functions of the coupling $G$, with $\alpha = 2/3$ and invented constants. Net output is positive between 0 and $G_{\max}$ and peaks at $G^*$, which here lies a factor of {glue:text}`Gratio:.0f` below $G_{\max}$, as Equation (3.10) predicts.*

The book also reviews alternative explanations of superlinear scaling and stresses a limit of the whole approach: scaling describes population averages, while inequalities within cities require going beyond averages, the subject of later chapters.

## 3.8 Observable consequences

### Social networks and contagion

The theory predicts that the advantages of cities come through socioeconomic networks. Mobile phone records from several countries confirm that the number of contacts per person grows superlinearly with city size, close to the predicted $N^{1/6}$, while the **clustering** of contacts (the share of one's contacts who know each other) stays the same. Degrees are broadly, roughly lognormally, distributed, as expected from multiplicative growth of connections.

For contagion, the **reproductive number** $\mathcal{R}$, the average number of secondary cases per case, depends on the mean and spread of the degree distribution. For a lognormal degree distribution,

\begin{equation*}
\mathcal{R} = P_I\,\frac{\langle k^2\rangle}{\langle k\rangle} = P_I\,e^{\sigma^2} k(N) = P_I\,k_0\,e^{\sigma^2} N^{\delta}
\tag{3.11}
\end{equation*}

where $P_I$ is the probability of transmission per contact and $\sigma^2$ the variance of $\ln k$. Larger cities should therefore have faster and larger epidemics: in the simple SIR model the final number of susceptibles $S_\infty$ satisfies $S_\infty = S_0 e^{-\mathcal{R}(1 - S_\infty/N)}$, and the vaccination share needed to stop transmission, $p_c = 1 - 1/\mathcal{R}$, rises with city size. The same mechanism speeds the spread of information and innovations.

### Finite social horizons

Since $k \propto N^{\delta}$, the fraction of the city one knows, $k/N \propto N^{\delta - 1}$, falls with size: people in larger cities know more people but a smaller share of the whole, which creates the information overload described by Stanley Milgram and keeps decisions local. Yet urban networks remain **searchable**: the information needed to find a path to anyone grows only as $H \approx H_0 \ln N$.

### Land, buildings and energy

Remote sensing of built-up surfaces confirms the sublinear scaling of networked area. Over time, however, the prefactor of urban land has been growing nearly everywhere, so most cities are becoming less dense even as large cities remain denser than small ones. If its growth rate $\gamma_A$ is constant,

\begin{equation*}
A_0(t) = A_0(0)\,e^{\gamma_A t}
\tag{3.12}
\end{equation*}

Because the prefactor varies as $(G/c_{T0})^{1/3}$, rising incomes and cheaper transport expand cities everywhere, whatever local planning does; slowing expansion requires mobility alternatives that save more time and money than cars.

The rising density of people over built space must be accommodated by using less floor space per person or by building taller. With $h_f$ the height of a floor and $a_f$ the floor space per person, average building height scales as

\begin{equation*}
h_b(N) = a_f\,h_f\,\frac{N}{A_n} \propto N^{\delta + \delta_a}
\tag{3.13}
\end{equation*}

where $\delta_a$ is the (small, negative) exponent of floor space per person, so heights grow roughly as $N^{0.1}$ for whole metropolitan areas and faster, near $N^{1/3}$, in fully built-up urban cores. Output per unit of built area, $Y/A_n \propto N^{2\delta}$, grows faster than income per person, which is why land and housing become so expensive in large cities; the book's summary gives an exponent of $1 + 2\delta \approx 4/3$ for land values. The shape of buildings matters for energy: heat loss is proportional to surface area, a cube minimizes the surface-to-volume ratio of a box, and per capita building energy use is proportional to space per person times the surface-to-volume ratio. Cities with taller buildings use less energy per person in buildings and transport.

### Productivity and the pace of life

A standard Cobb–Douglas production function, used to describe national and urban economies, follows from scaling relations for wages, labor, capital income and capital:

\begin{equation*}
Y = A_p\,L_p^{a_Y} K_p^{1-a_Y}, \qquad A_p(N,t) = A_{p0}(t)\,N^{\beta_A} e^{\xi^A(t)}
\tag{3.14}
\end{equation*}

where $L_p$ and $K_p$ are labor and capital, $a_Y$ the wage share of output and $A_p$ the **total factor productivity**. The exponent $\beta_A = a_Y(\beta_{Y_w} - \beta_{L_p}) + (1-a_Y)(\beta_{Y_k} - \beta_{K_p})$ is positive because wages scale superlinearly while labor scales linearly. In this view the production function is not a fundamental law but an emergent average.

People also walk faster in larger cities. If the energy dissipated in walking, proportional to $v_w^2$, is paid from income per person, then $v_w \propto N^{\delta/2}$; observed exponents are closer to this energetic prediction ($\approx 0.08$) than to $\delta$. The pace of life rises with city size, whereas the pace of biological life (heart rate) falls with the size of organisms.

### Informal settlements

Where people settle faster than infrastructure arrives, as in the informal settlements home to about a billion people, the network does not reach every building. Topology offers a diagnosis: a city is a surface punctured by its blocks, and within each block one can ask whether every parcel touches a street. Repeatedly building the "dual graph" of adjacent parcels gives a **block complexity** index; values of 2 or less mean universal street access, and higher values identify parcels with no direct access. Minimal sets of new paths that give every parcel access can then be computed, allowing neighborhoods to be upgraded gradually without demolition.

## 3.9 Cities as social reactors

Scaling laws apply to gases, stars, organisms, ecosystems and cities, but with quantitatively different exponents, so cities are neither organisms nor machines to be optimized. Their combinatorial possibilities make detailed planning impossible, and their networks are decentralized and organized around realizing social network effects rather than maximizing energy efficiency. The book's summary image is the city as a **social reactor**: a built environment that concentrates and accelerates encounters among diverse people, enabling the innovation on which a creative social species depends. Turning this mechanism into a theory of innovation and growth requires further ingredients, developed in the following chapters.

## 3.10 Worked example

An invented urban system follows the theoretical exponents ($\delta = 1/6$). A city of 500,000 has a GDP of 25 billion dollars and 80 km² of built-up (networked) area. Estimate (a) GDP, GDP per capita and networked area for a city of 2 million in the same system, (b) the coupling $G = (A_n/N)(Y/N)$ for both cities, and (c) by how much contacts per person and land value per unit of built area differ between them.

```{code-cell} python
N1, Y1, An1, N2, d = 5e5, 25e9, 80.0, 2e6, 1/6   # Worked example: scaling a city up by a factor of 4
r = N2 / N1
Y2 = Y1 * r ** (1 + d)                 # Equation (3.1) with beta = 1 + delta
An2 = An1 * r ** (1 - d)               # infrastructure exponent 1 - delta
G1 = (An1 / N1) * (Y1 / N1)            # Equation (3.3), km2 $ per person^2
G2 = (An2 / N2) * (Y2 / N2)
glue("we_Y2", float(Y2 / 1e9), display=False)
glue("we_y1", float(Y1 / N1 / 1e3), display=False)
glue("we_y2", float(Y2 / N2 / 1e3), display=False)
glue("we_An2", float(An2), display=False)
glue("we_G1", float(G1), display=False)
glue("we_G2", float(G2), display=False)
glue("we_k", float(r ** d), display=False)
glue("we_land", float(r ** (2 * d)), display=False)
print(f"Y2 = {Y2/1e9:.1f} G$, y1 = {Y1/N1:.0f}, y2 = {Y2/N2:.0f}, An2 = {An2:.0f} km2, G1 = {G1:.3e}, G2 = {G2:.3e}")
```

(a) The population ratio is 4. GDP scales as $4^{7/6}$, giving about {glue:text}`we_Y2:.0f` billion dollars; GDP per capita rises from {glue:text}`we_y1:.0f` to {glue:text}`we_y2:.1f` thousand dollars. Networked area scales as $4^{5/6}$, giving about {glue:text}`we_An2:.0f` km².

(b) For the smaller city $G = (80/5\times10^5)(5\times10^4) =$ {glue:text}`we_G1:.1f` km² dollars per person² (built area per person times GDP per person). The larger city gives {glue:text}`we_G2:.1f`, the same value, as Equation (3.3) requires.

(c) Contacts per person scale as $N^{\delta}$, so they are $4^{1/6} \approx$ {glue:text}`we_k:.2f` times higher in the larger city; output (and land value) per unit of built area scales as $N^{2\delta}$, a factor of {glue:text}`we_land:.2f`.

## 3.11 Key equations

- (3.1) Scaling relation with prefactor, exponent and city-specific residual.
- (3.2) The scaling exponent as an elasticity.
- (3.3) Conservation of built space per person times output per person across city sizes.
- (3.4) Number of links in a fully connected network (Metcalfe's upper bound).
- (3.5) Interactions and output per person in an amorphous settlement; definition of the coupling $G$.
- (3.6) Area and output of an amorphous settlement from the balance of interaction value and transport cost.
- (3.7) Mean-field output on networked space.
- (3.8) Scaling exponents for land area, infrastructure and output in terms of the mobility dimension $H_m$.
- (3.9) Superlinear scaling of power dissipated by flows on infrastructure networks.
- (3.10) Optimal coupling relative to its maximum.
- (3.11) Reproductive number of contagion as a function of city size.
- (3.12) Exponential expansion of the land-area prefactor over time.
- (3.13) Average building height from density and floor space per person.
- (3.14) Cobb–Douglas production function with size-dependent total factor productivity.

## 3.12 Check your understanding

1. Explain the difference between extensive and intensive urban quantities, and why a linear scaling relation suggests the absence of interaction effects.
2. Why did the amorphous settlement model give exponents that are too far from one, and which principle of Section 3.5 corrects this?
3. Using Equation (3.8), compute $\alpha$ and $\delta$ for $H_m = 1/2$ and for $H_m = 2$. What happens to agglomeration effects as people become less mobile?
4. Why does the ratio $Y/W$ not depend on city size, and what does this imply for the existence of very large cities?
5. In a system with $\delta = 1/6$, by what factor does the reproductive number of a disease differ between a city of 10 million and one of 100,000, if $\sigma^2$ and $P_I$ are the same?
6. A planner proposes to build a highway to reduce congestion. Using the ideas of this chapter and of Chapter 2, discuss its likely effects on urban land area and density.

```{code-cell} python
:tags: [remove-cell]
def al(H): return 2 / (2 + H)  # Answers to numerical questions
def de(H): return H / (2 * (2 + H))
glue("q3_a1", float(al(0.5)), display=False)
glue("q3_d1", float(de(0.5)), display=False)
glue("q3_a2", float(al(2.0)), display=False)
glue("q3_d2", float(de(2.0)), display=False)
glue("q5_R", float(100 ** (1/6)), display=False)
```

```{admonition} Answers
:class: dropdown
1. Extensive quantities describe the whole city (total GDP, total road area), intensive ones are per person or per area (wages, density). If $Y \propto N$, each person contributes the same amount regardless of how many others are present, which is what one expects when people do not affect each other's outputs.
2. In the amorphous settlement interactions take place over the whole area, so density over the total land drives output and gives $\delta = 1/3$. Recognizing that people interact on the networked space that grows incrementally with population (principle 2), and that mixing only sets the city's extent, reduces $\delta$ to 1/6.
3. For $H_m = 1/2$: $\alpha = 2/2.5 =$ {glue:text}`q3_a1:.2f` and $\delta = 0.5/5 =$ {glue:text}`q3_d1:.2f`. For $H_m = 2$: $\alpha =$ {glue:text}`q3_a2:.2f` and $\delta =$ {glue:text}`q3_d2:.3f`. As $H_m \to 0$, $\delta \to 0$: without movement, agglomeration effects disappear.
4. Both $Y$ and $W$ scale as $N^{1+\delta}$, so their ratio is constant. Transport costs rise with size, but so does output, at the same rate, so movement costs alone do not cap city size.
5. $\mathcal{R} \propto N^{1/6}$, so the ratio is $100^{1/6} \approx$ {glue:text}`q5_R:.2f`.
6. Faster roads lower the cost of movement per unit distance, $c_{T0}$. Through the travel-time budget (Chapter 2) and the prefactor $A_0 \propto (G/c_{T0})^{1/3}$, the city tends to spread out: urban land per person increases, density falls, trips become longer and new congestion can appear (induced demand). Total dissipation may rise rather than fall.
```

## 3.13 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 3.
- Bettencourt, L. M. A. (2013). The origins of scaling in cities. *Science*, 340(6139), 1438–1441.
- Bettencourt, L. M. A., Lobo, J., Helbing, D., Kühnert, C., and West, G. B. (2007). Growth, innovation, scaling, and the pace of life in cities. *Proceedings of the National Academy of Sciences*, 104(17), 7301–7306.
- West, G. B., Brown, J. H., and Enquist, B. J. (1997). A general model for the origin of allometric scaling laws in biology. *Science*, 276(5309), 122–126.
- Alexander, C. (1965). A city is not a tree. *Architectural Forum*, 122(1), 58–62.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
