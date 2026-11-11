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

# 2. Classical models of urban space and where a city ends

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 2.
```

```{admonition} Core ideas
:class: tip
1. Classical models from geography and economics explain how a central market organizes the space around it: transport costs make land rent fall with distance, and competition for land sorts activities into rings.
2. Krugman's core-periphery model shows that increasing returns, a taste for variety and transport costs can make an initially even population collapse into one agglomeration once transport becomes cheap enough; the outcome is path dependent.
3. Marshall's external economies (specialization, labor pooling and knowledge spillovers) explain why firms and workers cluster, while Henderson's utility curves add the costs of size to predict city sizes.
4. The Alonso–Muth–Mills monocentric model turns the central market into a labor market: housing prices, dwelling size and density all decline from the center, and the city ends where urban rent falls to agricultural rent. Its predictions are mostly about the signs of relationships.
5. People keep their daily travel time roughly constant, so faster transport makes cities spatially larger rather than saving time.
6. A city should be defined by function, as the area that contains the daily life paths of its inhabitants; in practice this means delineations based on commuting flows, such as metropolitan statistical areas and functional urban areas.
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

## 2.1 Space as a product of self-organization

The oldest mathematical models of urban space come from economics and geography, and they share one powerful idea: spatial structure need not be designed, because it emerges when many agents interact and compete for locations. Most of them describe not a city but a **central market** surrounded by places of production, and show how transport costs differentiate the land around it and limit its reach. Later models turn the market for goods into a market for labor, with everyone working in a central business district. The chapter covers agglomeration in economic geography, the internal structure of a single city in urban economics, and the role of time and travel, which leads to the problem of drawing a city's boundary. The book is critical of many assumptions, but the core concepts recur throughout.

## 2.2 Rings around a market: the von Thünen model

In the early nineteenth century Johann Heinrich von Thünen, a landowner in northern Germany, asked what determines the value of a piece of land. His answer was that land is worth what it allows its user to earn by producing goods that can be sold at market. He imagined an **isolated state**: a uniform agricultural plain with a single market town at its center, where everything is sold. What distinguishes one parcel from another is only its distance $R$ from the market.

If farmers compete for land, the rent a parcel can command equals the income it yields after paying production and transport costs. For a crop $i$ grown at distance $R$, the annual rent per unit area is

\begin{equation*}
y_i(R) = q_i\,(p_i - c_i) - q_i\,c_{T,i}\,R
\tag{2.1}
\end{equation*}

where $q_i$ is the yield (tonnes per hectare per year), $p_i$ the market price and $c_i$ the production cost per tonne, and $c_{T,i}$ the cost of moving one tonne over one kilometer. Rent falls linearly with distance, more steeply for crops that are heavy or perishable and so expensive to transport. Each parcel goes to the crop that can pay the most, so the land-use pattern follows the upper envelope of the lines (2.1): goods with high value per area and high transport costs are grown close to the market, cheap and easily moved goods farther out, and beyond the point where every $y_i$ falls to zero there is no commercial agriculture at all. The result is a set of concentric rings of land use.

This is the first economic model with explicit space and the first spatially heterogeneous market equilibrium. Its weaknesses are equally clear: prices, yields and costs are imposed from outside, and nothing changes over time. Still, it asks the right question: what sets the extent of a market, and how does it change with new goods or cheaper transport?

## 2.3 Agglomeration from increasing returns: the core-periphery model

Paul Krugman's core-periphery model (1991) was the first to show that a minimal set of standard economic assumptions can make economic activity concentrate spontaneously in one region. It rests on two ideas. Manufacturing enjoys **economies of scale**, so producing for a larger market lowers the cost per unit, while agriculture does not. And goods are costly to transport, so producers prefer to locate near their customers. When most consumers are farmers spread over the land, transport costs favor dispersed production. But as manufacturing workers concentrate they create their own demand, and once enough of the market is in one place, scale economies and low transport costs reinforce each other. This **positive feedback**, or circular causation, can trigger a sudden concentration of population and production.

### The ingredients

The model has two regions. Farmers are tied to the land and split equally between them; manufacturing workers move to whichever region offers the higher **real wage**. Consumers spend a fixed share $\mu$ of income on manufactured goods and the rest on food, through a Cobb–Douglas utility

\begin{equation*}
U = c_M^{\,\mu}\,c_F^{\,1-\mu}
\tag{2.2}
\end{equation*}

where $c_F$ is food consumption and $c_M$ is an index of manufactured goods consumption. In the model $\mu$ also equals the share of workers in the population. The index is of constant elasticity of substitution (CES) form,

\begin{equation*}
c_M = \left[\sum_{i=1}^{n_M} q_i^{(\sigma - 1)/\sigma}\right]^{\sigma/(\sigma - 1)}
\tag{2.3}
\end{equation*}

where $n_M$ is the number of distinct manufactured products, $q_i$ the quantity of product $i$ consumed and $\sigma > 1$ the **elasticity of substitution**. With large $\sigma$ products are near substitutes; as $\sigma \to 1$ each variety becomes more valuable. If all $n_M$ products sell at the same price $p$ and total spending is $Y$, then $q_i = Y/(p\,n_M)$ and

\begin{equation*}
c_M = n_M^{1/(\sigma - 1)}\,\frac{Y}{p}
\tag{2.4}
\end{equation*}

so utility rises with the number of varieties even at fixed spending. This **taste for variety** is a form of increasing returns to the scale of the economy, but note that it is built into the utility function, not derived. Because each firm sells a distinct product, firms face monopolistic rather than perfect competition.

Transport is represented by **iceberg costs**: of every $T \geq 1$ units shipped to the other region only one arrives, so imported goods cost $T$ times more. Workers migrate toward the region with the higher real wage. A simple adjustment rule for the share $\lambda$ of workers in region 1 is

\begin{equation*}
\frac{d\lambda}{dt} = \gamma\,(\omega_1 - \omega_2)\,\lambda\,(1-\lambda)
\tag{2.5}
\end{equation*}

where $\omega_1$ and $\omega_2$ are the real wages and $\gamma$ a rate constant. The book uses a closely related discrete rule.

### Solving for wages

For a given $\lambda$, real wages follow from the conditions that each region's income is spent on goods from both regions and that markets clear. With farmers' wages set to one, the standard equations are

\begin{equation*}
\begin{aligned}
Y_1 &= \mu\lambda w_1 + \tfrac{1-\mu}{2}, \qquad
G_1 = \left[\lambda w_1^{1-\sigma} + (1-\lambda)(w_2 T)^{1-\sigma}\right]^{1/(1-\sigma)},\\
w_1 &= \left[Y_1 G_1^{\sigma-1} + Y_2 G_2^{\sigma-1} T^{1-\sigma}\right]^{1/\sigma}, \qquad
\omega_1 = w_1\,G_1^{-\mu}
\end{aligned}
\tag{2.6}
\end{equation*}

and symmetrically for region 2, where $Y$ is regional income, $G$ the regional price index of manufactured goods, $w$ the nominal wage of workers and $\omega$ the real wage. The equations are nonlinear and are solved numerically; the book derives them step by step (with a fuller treatment in its Appendix A).

### Results

The symmetric state $\lambda = 1/2$ is always an equilibrium, but it becomes unstable when transport costs fall below a **break point**

\begin{equation*}
T^{*} = \left[\frac{\sigma(1+\mu) - 1}{\sigma(1-\mu) - 1}\cdot\frac{1+\mu}{1-\mu}\right]^{1/(\sigma-1)}
\tag{2.7}
\end{equation*}

which requires $\sigma(1-\mu) > 1$. Below $T^*$, any small imbalance grows until all workers sit in one region, which one being decided by history. Above it, dispersion is stable, but for a range of intermediate costs full agglomeration is also stable, so the system shows **hysteresis**: the outcome depends on where it started (Figure 2.1). A larger manufacturing share $\mu$ and a smaller $\sigma$ (stronger preference for variety) both favor agglomeration.

```{code-cell} python
:tags: [hide-input]
# Core-periphery model, Equations (2.5)-(2.6), with invented parameters mu = 0.4, sigma = 5.
mu, sig = 0.4, 5.0

def real_wages(lam, T):
    w1 = w2 = 1.0
    for _ in range(500):
        Y1 = mu * lam * w1 + (1 - mu) / 2; Y2 = mu * (1 - lam) * w2 + (1 - mu) / 2
        G1 = (lam * w1**(1 - sig) + (1 - lam) * (w2 * T)**(1 - sig))**(1 / (1 - sig))
        G2 = (lam * (w1 * T)**(1 - sig) + (1 - lam) * w2**(1 - sig))**(1 / (1 - sig))
        n1 = (Y1 * G1**(sig - 1) + Y2 * G2**(sig - 1) * T**(1 - sig))**(1 / sig)
        n2 = (Y1 * G1**(sig - 1) * T**(1 - sig) + Y2 * G2**(sig - 1))**(1 / sig)
        if abs(n1 - w1) + abs(n2 - w2) < 1e-10:
            break
        w1, w2 = 0.5 * (w1 + n1), 0.5 * (w2 + n2)
    return w1 * G1**-mu, w2 * G2**-mu

def run(lam0, T, steps=150, gamma=6.0):
    lam = [lam0]
    for _ in range(steps):
        o1, o2 = real_wages(lam[-1], T)
        lam.append(np.clip(lam[-1] + gamma * (o1 - o2) * lam[-1] * (1 - lam[-1]), 1e-6, 1 - 1e-6))
    return np.array(lam)

T_star = ((sig * (1 + mu) - 1) / (sig * (1 - mu) - 1) * (1 + mu) / (1 - mu))**(1 / (sig - 1))  # (2.7)
cases = [(1.4, 0.55, c1, "solid"), (1.7, 0.55, c2, "solid"), (1.7, 0.85, c2, "dashed"),
         (2.2, 0.85, c3, "solid")]
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for T, l0, col, ls in cases:
    ax.plot(run(l0, T), color=col, ls=ls, label=f"T = {T}, start {l0}")
ax.set_xlabel("Adjustment steps"); ax.set_ylabel(r"Share of workers in region 1, $\lambda$")
ax.set_ylim(0.4, 1.02); ax.legend(fontsize=9, loc="center right")
glue("T_star", float(T_star), display=False)
plt.show()
```

*Figure 2.1. Migration dynamics in the core-periphery model for $\mu = 0.4$ and $\sigma = 5$, for which the break point (2.7) is $T^* =$ {glue:text}`T_star:.2f`. With cheap transport ($T = 1.4$) a small initial imbalance grows into full agglomeration. At $T = 1.7$ the outcome depends on the start: a nearly even population returns to dispersion, while a strongly unequal one completes the concentration (hysteresis). With expensive transport ($T = 2.2$) even a large imbalance disperses.*

The model founded the **new economic geography**, whose variants share home-market effects, circular causality, sudden agglomeration, path dependence and hysteresis. The book is frank about the limits: iceberg costs between abstract regions have little to do with real geography, static equilibrium cannot describe growth, utility is assumed, and nineteenth-century manufacturing fits neither service economies nor preindustrial cities. The predictions about cities are qualitative.

## 2.4 Inside the city: from Chicago's rings to external economies

### Concentric zones

The first model of a city's internal structure was ethnographic. In the 1920s Ernest Burgess of the Chicago School described Chicago as concentric zones around the central business district, from a "zone of transition" housing poor newcomers to progressively wealthier rings farther out. The rings idealize reality, but they carry von Thünen's logic into the city and stress social sorting.

### Marshall's external economies

Why do firms and workers concentrate at all? In 1890 Alfred Marshall identified three advantages of **industrial districts** that do not come from market transactions themselves and are therefore called **external economies**:

- **Specialization**: a larger concentrated market supports a finer division of labor, a spatial version of Adam Smith's principle that the division of labor is limited by the extent of the market (Chapter 5).
- **Labor pooling**: workers and firms in the same place find better matches and insure each other against shocks.
- **Knowledge spillovers**: ideas and know-how circulate among people in proximity, which modern economics calls learning effects or information spillovers. This channel, the hardest to measure, links cities to innovation and growth (Chapter 9).

### Optimal city size

If agglomeration had only advantages, everyone would live in one giant city. In the 1970s Vernon Henderson added **diseconomies of agglomeration** (congestion, living costs, crime, pollution) by assuming that utility first rises and then falls with population, which gives an "optimal" city size; cities specialized in different export industries would have different optima. But real cities form a continuum of sizes (Chapter 8) and are not very specialized (Chapter 5), and Chapter 3 shows that the benefits and costs of size typically scale in the same way with population, so cities of all sizes can coexist.

## 2.5 The monocentric city of urban economics

### The Alonso model

William Alonso (1964) transferred von Thünen's mathematics to urban land. Everyone commutes to the center and divides income $y$, net of other spending, between land rent $c_R(R)$ and commuting cost $c_T = c_{T0}R$, so

\begin{equation*}
c_R(R) = y - c_{T0}\,R, \qquad R_{\max} = \frac{y - c_{RA}}{c_{T0}} \approx \frac{y}{c_{T0}}
\tag{2.8}
\end{equation*}

where $c_{T0}$ is the commuting cost per unit distance (per year) and $c_{RA}$ the rent of agricultural land at the urban edge. Rents are highest at the center and fall to the agricultural level at the edge $R_{\max}$. The approximation holds when urban incomes far exceed agricultural rents. A striking prediction is that richer cities and cheaper transport produce *larger* and presumably less dense cities, the opposite of what many planners hope for.

### Consumers, housing and density

The full model of Mills, Muth, Wheaton and others, synthesized by Brueckner, adds a utility function $U(c, a_f)$ of non-housing consumption $c$ and dwelling floor area $a_f$, and a housing price $p_f(R)$ per unit floor area. The budget constraint is

\begin{equation*}
y - c_{T0} R = c + p_f(R)\,a_f
\tag{2.9}
\end{equation*}

All residents are identical and free to move, so in equilibrium they must all reach the same utility $U_{\max}$ wherever they live. This **spatial equilibrium** condition fixes how prices vary across space. Differentiating it with respect to distance gives the central result, often called the Muth condition,

\begin{equation*}
a_f\,\frac{dp_f}{dR} = -\,c_{T0}
\tag{2.10}
\end{equation*}

At the margin, the extra commuting cost of living a little farther out is exactly offset by cheaper housing. Housing prices therefore fall with distance, and because people consume more space when it is cheaper, dwellings get larger toward the edge: small apartments near the center, large houses in the suburbs.

On the supply side, developers combine land and capital to produce floor space with decreasing returns to building height, and competition drives their profits to zero. Land rents and building heights then track housing prices. The resulting **population density** is floor area per unit land divided by floor area per person, and the city's population is its integral over the disk,

\begin{equation*}
n_A(R) = \frac{a_H(R)}{a_f(R)}, \qquad N = 2\pi \int_0^{R_{\max}} R\,n_A(R)\,dR
\tag{2.11}
\end{equation*}

where $a_H$ is the floor area built per unit land area. Density falls from the center outward. The edge of the city is where urban land rent drops to the agricultural rent (Figure 2.2).

```{code-cell} python
:tags: [hide-input]
# Monocentric city with Cobb-Douglas utility U = c^(1-alpha) a^alpha (invented numbers).
alpha, y, t = 0.3, 40.0, 1.6          # housing share, net income (k$/yr), commuting cost (k$/yr per km)
k = 1.0 / y ** (1 / alpha)             # sets the common utility level (price 1 at the center)
R = np.linspace(0, y / t, 400)
p = k * (y - t * R) ** (1 / alpha)     # price per m2 that leaves utility equal at every R
a = alpha * (y - t * R) / np.maximum(p, 1e-12)  # dwelling size from utility maximization
p_ag = 0.1                             # agricultural-equivalent price at the edge
Rmax = R[np.argmin(np.abs(p - p_ag))]
inside = R <= Rmax

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4))
ax[0].plot(R[inside], p[inside], color=c1)
ax[0].axhline(p_ag, color=ink2, lw=0.8, ls=":")
ax[0].set_xlabel("Distance from center $R$ (km)"); ax[0].set_ylabel("Housing price (relative to center)")
ax[0].set_title("Price falls with distance")
dens = 1 / a[inside]                   # one floor per unit land: density = 1/a_f
ax[1].plot(R[inside], dens / dens[0], color=c2)
ax[1].set_xlabel("Distance from center $R$ (km)"); ax[1].set_ylabel("Relative density $n_A/n_A(0)$")
ax[1].set_title("Density falls with distance")
glue("mono_Rmax", float(Rmax), display=False)
glue("mono_ratio", float(a[inside][-1] / a[0]), display=False)
plt.show()
```

*Figure 2.2. A numerical monocentric city with Cobb–Douglas preferences (housing share 0.3) and invented income and commuting cost. The price that keeps utility equal everywhere falls with distance until it reaches the agricultural level at about {glue:text}`mono_Rmax:.0f` km (left). Dwellings at the edge are {glue:text}`mono_ratio:.1f` times larger than at the center, so density (right, assuming one floor everywhere) falls to about a fifth of its central value.*

### City size and the limits of the approach

Two global conditions close the model: the boundary condition at $R_{\max}$ and the population integral (2.11). In a **closed city**, with fixed population, a larger $N$ means a larger area, lower utility, smaller dwellings, higher housing and land prices, taller buildings and higher densities. In an **open city**, migration fixes utility at the level offered by the rest of the urban system; then the edge again satisfies $R_{\max} \approx y/c_{T0}$, and area and population vary together only through other variables such as income and transport costs. The book works through all these comparative statics, with derivations in its Appendix B.

Incomes and transport costs are taken as given, so there are no increasing returns to size, and without specific utility and production functions the model predicts only the *signs* of relationships. Global data on urban extent broadly confirm them, and also show strong quantitative regularities, such as the change of density with city size, that Chapter 3 explains.

The cost–benefit logic of the budget constraint remains useful, but stylized utility functions and homogeneous rational agents can yield disturbing policies when stretched too far. An economic model of crime as an occupational choice cannot explain why most poor people never commit crimes, whereas criminologists see crime as the outcome of life histories in specific social settings. What is missing is a statistical description of heterogeneous, strategic populations and their interactions.

## 2.6 Time, travel and the extent of cities

### Life paths in space and time

Torsten Hägerstrand's **time geography** follows individuals rather than averages. Each person traces a **life path** in a space-time diagram, limited by **capability constraints** (how far one can travel in a given time, which defines a reachable *prism*), **coupling constraints** (being in the same place at the same time as others) and **authority constraints** (institutions controlling access to places and times). Long mainly descriptive, these ideas are central to the theory of Chapter 3.

### The travel-time budget

Transport studies have found a remarkably stable regularity: across very different places and modes, people spend on average a little over one hour per day traveling, a constant often called the **travel-time budget** (or Marchetti's constant). As speeds increase, distances traveled grow while time stays roughly the same. If the daily budget $\tau$ is split between a trip out and a trip back at average speed $v$, the radius and area a person can routinely reach are

\begin{equation*}
R_{\tau} \approx \frac{v\,\tau}{2}, \qquad A_{\tau} \approx \pi \left(\frac{v\,\tau}{2}\right)^2
\tag{2.12}
\end{equation*}

so the reachable area grows with the square of speed. Time, not distance, is the real transport cost, which explains **induced travel demand**: new roads let people travel farther rather than save time, with more congestion, energy use and emissions. Walking cities were a few kilometers across; modern metropolitan areas extend tens of kilometers in radius.

## 2.7 Defining a city by what it does

In everyday usage a "city" is often a political unit, which can be much smaller than the integrated urban area around it, and none of the models above refers to such units. Defining a complex system requires a theory of what it does. If a city is a network of socioeconomic interactions in space and time, its boundary should enclose the daily life paths of people who interact regularly. Such **functional urban areas**, or metropolitan areas, are integrated labor markets.

In practice the key data are commuting flows. The United States has defined **metropolitan statistical areas** (MSAs) from census commuting data since the mid-twentieth century; they are built from whole counties, which can include large unsettled areas or cut off peripheral populations. The EU–OECD definition of functional urban areas works from finer units:

1. identify an urban **core** of contiguous high-density grid cells from gridded population data;
2. map the core onto local administrative units, which form the city proper;
3. add to the **commuting zone** every surrounding unit from which at least 15% of employed residents commute to the core, fill in enclosed units and drop isolated ones.

Functional definitions reveal consistent quantitative properties of cities across nations; political units and density thresholds generally do not. A density threshold makes area trivially proportional to population, $A = N/n_A$, where densities vary little, and can turn dense rural villages into "cities". This sensitivity to spatial units is the **modifiable areal unit problem**; the book's advice is to keep function above form.

The classical models leave durable concepts: self-organizing networks of interaction, shaped by and shaping space and time, and costs of movement and land, paid from urban incomes, that differentiate land uses. They lack microscopic, statistical foundations and a link to information, which the following chapters develop.

## 2.8 Worked example

(a) Two crops compete for land around a market. Crop A yields 20 t ha⁻¹ yr⁻¹ with a net price $p - c = 400$ \$ t⁻¹ and transport cost 20 \$ t⁻¹ km⁻¹; crop B yields 10 t ha⁻¹ yr⁻¹ with $p - c = 500$ \$ t⁻¹ and transport cost 5 \$ t⁻¹ km⁻¹. Where is the boundary between the rings, and where does agriculture end?

(b) Residents have a daily travel-time budget of 1.1 h. Estimate the radius and area of the routinely reachable region for walking (5 km h⁻¹) and for driving at an average door-to-door speed of 35 km h⁻¹.

```{code-cell} python
qA, mA, tA = 20, 400, 20     # Worked example: von Thunen rings and travel-time budget
qB, mB, tB = 10, 500, 5
R_AB = (qA * mA - qB * mB) / (qA * tA - qB * tB)   # equal rents from Equation (2.1)
R_end = mB / tB                                     # crop B rent reaches zero
tau = 1.1
R_walk, R_car = 5 * tau / 2, 35 * tau / 2           # Equation (2.12)
glue("we_RAB", float(R_AB), display=False)
glue("we_Rend", float(R_end), display=False)
glue("we_Rwalk", float(R_walk), display=False)
glue("we_Rcar", float(R_car), display=False)
glue("we_Awalk", float(np.pi * R_walk**2), display=False)
glue("we_Acar", float(np.pi * R_car**2), display=False)
print(f"R_AB = {R_AB:.2f} km, R_end = {R_end:.0f} km; walk {R_walk:.2f} km, car {R_car:.2f} km")
```

(a) From Equation (2.1), $y_A = 20(400) - 20(20)R = 8000 - 400R$ and $y_B = 10(500) - 10(5)R = 5000 - 50R$ (\$ ha⁻¹ yr⁻¹). Crop A pays more near the market; the rents are equal at $R = 3000/350 \approx$ {glue:text}`we_RAB:.1f` km, beyond which crop B takes over. Crop B's rent falls to zero at {glue:text}`we_Rend:.0f` km, the edge of commercial agriculture.

(b) From Equation (2.12), walking gives $R_\tau \approx$ {glue:text}`we_Rwalk:.1f` km and $A_\tau \approx$ {glue:text}`we_Awalk:.0f` km²; driving gives about {glue:text}`we_Rcar:.0f` km and {glue:text}`we_Acar:.0f` km². A sevenfold increase in speed enlarges the reachable area about fiftyfold.

## 2.9 Key equations

- (2.1) Von Thünen land rent of a crop as a function of distance to the market.
- (2.2) Cobb–Douglas utility splitting spending between manufactured goods and food.
- (2.3) CES index of manufactured goods with elasticity of substitution $\sigma$.
- (2.4) Taste for variety: utility grows with the number of products at fixed spending.
- (2.5) Migration of workers toward the region with the higher real wage.
- (2.6) Short-run equilibrium of the core-periphery model: income, price index, nominal and real wages.
- (2.7) Break point of transport costs below which the dispersed state is unstable.
- (2.8) Alonso model: rent declining with distance and the radius of the city.
- (2.9) Household budget constraint with commuting and housing costs.
- (2.10) Muth condition: the housing price gradient offsets the commuting cost gradient.
- (2.11) Population density and total population of a monocentric city.
- (2.12) Radius and area reachable within a daily travel-time budget.

## 2.10 Check your understanding

1. In the von Thünen model, why are perishable, high-value crops grown nearest the market? What would happen to the rings if transport costs fell for all crops?
2. Which assumption of the core-periphery model creates increasing returns, and why does the book stress that it is assumed rather than derived?
3. Compute the break point $T^*$ for $\mu = 0.3$ and $\sigma = 4$. Is the dispersed state stable for $T = 1.5$?
4. Explain, using the Muth condition (2.10), why dwellings are larger in the suburbs of a monocentric city.
5. In the Alonso model, by what factor does the radius of a city change if net incomes rise by 20% and commuting costs per kilometer fall by 20%?
6. Why might a definition of cities based only on a population density threshold give misleading results? What does a commuting-based definition add?

```{code-cell} python
:tags: [remove-cell]
m3, s3 = 0.3, 4.0  # Answers to numerical questions
glue("q3_T", float(((s3 * (1 + m3) - 1) / (s3 * (1 - m3) - 1) * (1 + m3) / (1 - m3))**(1 / (s3 - 1))), display=False)
glue("q5_f", float(1.2 / 0.8), display=False)
```

```{admonition} Answers
:class: dropdown
1. Rent falls with distance at a rate $q_i c_{T,i}$. Crops that are costly to transport per unit area lose rent fastest, so they can outbid others only close to the market, while their high value per area lets them pay the highest rents there. If all transport costs fell, rent lines would flatten, every ring would widen and the cultivated area would extend farther from the market.
2. The CES utility (2.3) makes consumers better off with more product varieties at the same spending, Equation (2.4), so a larger market (more firms and varieties) raises real wages. This preference is postulated in the utility function; the model does not explain why people value variety or how strong the effect is.
3. $T^* = [(4 \times 1.3 - 1)/(4 \times 0.7 - 1) \times 1.3/0.7]^{1/3} \approx$ {glue:text}`q3_T:.2f`. Since $1.5 < T^*$, the dispersed state is unstable and the workers agglomerate in one region.
4. Moving out by $dR$ raises commuting cost by $c_{T0}\,dR$; in equilibrium the housing price must fall by $c_{T0}\,dR/a_f$ per unit floor area to compensate. Cheaper space induces households to consume more of it, so $a_f$ increases with distance.
5. $R_{\max} \approx y/c_{T0}$, so the radius changes by $1.2/0.8 =$ {glue:text}`q5_f:.1f`, a 50% increase (and the area by a factor of 2.25).
6. Density thresholds depend on the spatial units used and on local settlement patterns: they may split one integrated labor market into pieces, miss low-density suburbs, or count dense rural villages as urban. Commuting flows reveal which places actually function together, so the boundary encloses the daily interactions that make a city.
```

## 2.11 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 2.
- Krugman, P. (1991). Increasing returns and economic geography. *Journal of Political Economy*, 99(3), 483–499.
- Fujita, M., Krugman, P., and Venables, A. J. (1999). *The Spatial Economy: Cities, Regions, and International Trade*. MIT Press.
- Alonso, W. (1964). *Location and Land Use: Toward a General Theory of Land Rent*. Harvard University Press.
- Brueckner, J. K. (1987). The structure of urban equilibria: A unified treatment of the Muth–Mills model. In E. S. Mills (Ed.), *Handbook of Regional and Urban Economics*, Vol. 2. North-Holland.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
