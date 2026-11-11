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

# 10. What cities are for, and the challenges ahead

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 10.
```

```{admonition} Core ideas
:class: tip
1. Urban science treats cities as processes: social interactions, movement, the balancing of costs and benefits, learning and investment. Its general laws describe averages over populations and time, while the uniqueness of people and places carries the information that drives change.
2. Three themes recur throughout the book. Urban life is a dynamic balancing act between costs and benefits, connectivity is the condition for taking part, and information is both the structure of cities and the engine of their change.
3. Poverty in cities is above all disconnection. Cities open paths to development but often close them to some residents, with costs for everyone through network effects.
4. Cities are for producing form, culture, art and social creativity, things that are primarily informational and that no other human arrangement produces as well.
5. The coming challenges are gigacities of 50–80 million people, development in a million informal neighborhoods, the decline of cities in shrinking regions, the decarbonization of urban energy, and the integration of all of these into global sustainable development.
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

## 10.1 A general logic of cities

The book began with classical models of cities as spatial equilibria and ended with a statistical, multiscale picture that can be tested in many contexts. Along the way it showed that urban processes can be modeled and measured from individuals to nations, that the properties of cities persist across history and geography, and that development and inequality arise together through spatial sorting and selection. It also showed that demographic and economic growth are properties of urban *systems*, sustained by exchanges of people, goods, energy and information among cities of all sizes. This kind of integration is historically recent; today it supports long-run exponential growth, provided people can invest time and effort creatively and act together.

The final chapter returns to Jane Jacobs's three pieces of advice from Chapter 1. First, study **processes**: interactions, movement in space and time, the management of costs and benefits, learning and investment. Elaborated in larger and larger networks, these processes explain cities as approximate spatial equilibria, their professional and neighborhood structure, the urban package of the first cities and the microscopic basis of growth. Second, combine reasoning from general principles with evidence. Scaling relations and the laws of geography were derived as averages over populations and time; they describe systems as wholes and do not apply to any particular person or city, a distinction that is often confused. Third, look for "unaveraged clues". Averages blur novelty, so understanding innovation means measuring how people and places differ. The book did this by unpacking averages hierarchically into finer processes, which led to the central result that information does not add up like energy: it is local and scarce, yet powerful when combined synergistically.

## 10.2 Balance, connectivity and information

**Balance.** Spatial equilibrium is a useful device, but at a deeper level urban life is a continual *balancing act* in which costs, energetic or economic, must keep pace with benefits. Households, firms and governments each manage this balance in their own domain. Understanding how they do so brings together feedback control (Chapter 4), scaling (Chapter 3) and stochastic growth (Chapters 4 and 8), linking everyday decisions to the laws of geography.

**Connectivity.** Living in a city means depending on many other people and organizations for work, exchange, services, civic life and learning. Choosing well is a constant work in progress, in environments rich in opportunity but also full of barriers and limited social horizons. Social networks keep urban life fluid and able to change, and they make any general optimum impossible: cities are imperfect systems that can keep improving. Connectivity matters most for inequality. To be cut off from transport, housing, services, rights or information is especially damaging in a city, where subsistence is not an option. Following the capabilities view of human development, the book describes poverty as fundamentally a state of disconnection rather than only low income. Great cities absorb enormous numbers of poor migrants and open paths to prosperity, yet every city also excludes some residents by creating ghettos, blocking integration or closing opportunities for learning and enterprise. Through network effects, such exclusion harms the whole population, not only those excluded.

**Information.** The diversity of professions, businesses and neighborhoods is information in the technical sense: real cities differ from random arrangements of the same ingredients because of agency and choice (Chapters 5, 6 and 8). These patterns express synergies among different skills and knowledge. Paying the rising costs of connectivity in large cities makes sense only because of the productivity gains from deep divisions of knowledge, and heterogeneity, density, interdependence and complementarity are what allow societies to embed more information and build greater collective capacity (Chapter 9).

## 10.3 What cities are for

Lewis Mumford argued that the purpose of cities is to turn power and energy into form, culture and creativity. Large cities produce few material goods; what they offer the world is form, culture, art, symbols and social creativity, outputs that are primarily informational. These are the most valuable and most durable products of human societies and the hardest to make. Their persistence across history is evidence of how fundamental cities are; we know no other way to produce them.

## 10.4 Gigacities

World population is expected to peak within the next few decades, and with it will come the largest cities that will ever exist. By the end of the century each of the ten largest cities may exceed 50 million people, perhaps reaching 70 or 80 million, roughly twice the size of today's Tokyo metropolitan area (about 40 million). These **gigacities** will be in still-urbanizing regions of Africa and Asia; Lagos and Mumbai are typical candidates. They currently have large infrastructure deficits and weak institutions, and more than half of their residents live in informal settlements. The hope is that they will chart their own path to development and become the model cities of this century, as London and Paris were in the nineteenth and New York and Tokyo in the twentieth.

If the problem is "too many people", the book argues, the solution must also be many people: new forms of interdependence and information that release the increasing returns latent in very large cities. Urban scaling cannot determine what these cities will be like, but it can frame expectations, and the book invites readers to calculate them. Using the scaling relations of Chapter 3 (restated here, as Chapter 10 itself has no equations), a city that grows from $N_1$ to $N_2$ people changes an extensive quantity $Y$ by

\begin{equation*}
\frac{Y_2}{Y_1} = \left(\frac{N_2}{N_1}\right)^{\beta}, \qquad \beta \approx \tfrac{2}{3}\ (\text{land area}),\quad 1 - \delta \approx \tfrac{5}{6}\ (\text{infrastructure}),\quad 1 + \delta \approx \tfrac{7}{6}\ (\text{output})
\tag{10.1}
\end{equation*}

and a per capita quantity $y = Y/N$ by

\begin{equation*}
\frac{y_2}{y_1} = \left(\frac{N_2}{N_1}\right)^{\beta - 1}
\tag{10.2}
\end{equation*}

where $\delta \approx 1/6$. These are average expectations under constant prefactors; actual outcomes depend on whether institutions, infrastructure and connectivity keep pace (Chapter 4). Figure 10.1 applies them to a doubling from Tokyo's size. The challenge is less technical or financial than one of innovation, cultural change and politics: collective-action solutions suited to new cultures and contexts at an unprecedented scale.

```{code-cell} python
:tags: [hide-input]
# Scaling expectations, Equations (10.1)-(10.2), for a city growing from 40 to 80 million people.
d = 1 / 6
items = [("Land area", 2 / 3), ("Infrastructure", 1 - d), ("Population", 1.0),
         ("Output, wages", 1 + d), ("Road congestion cost", 1 + d)]
ratio = 80 / 40
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4))
names = [n for n, _ in items]
tot = [ratio ** b for _, b in items]
per = [ratio ** (b - 1) for _, b in items]
cols = [c3, c3, ink2, c1, c2]
ax[0].barh(names, tot, color=cols); ax[0].axvline(ratio, color=ink, lw=0.8, ls=":")
ax[0].set_xlabel("Factor for whole city"); ax[0].set_title("Totals"); ax[0].invert_yaxis()
ax[1].barh(names, per, color=cols); ax[1].axvline(1, color=ink, lw=0.8, ls=":")
ax[1].set_xlabel("Factor per person"); ax[1].set_title("Per capita"); ax[1].invert_yaxis()
ax[1].set_yticklabels([]); ax[1].set_xlim(0.7, 1.15)
glue("g_area", float(tot[0]), display=False)
glue("g_infra_pc", float(per[1]), display=False)
glue("g_out_pc", float(per[3]), display=False)
plt.show()
```

*Figure 10.1. Expected changes when a city doubles from 40 to 80 million people, from the average scaling exponents of Chapter 3 (Equations 10.1–10.2). Land area grows by a factor of only {glue:text}`g_area:.2f`, infrastructure per person falls to {glue:text}`g_infra_pc:.2f` of its former level, and output and wages per person rise by a factor of {glue:text}`g_out_pc:.2f`, as do per capita congestion and other interaction costs. Real outcomes depend on whether connectivity and institutions keep up.*

## 10.5 Development in a million neighborhoods

About a billion people live in roughly a million informal and underserved neighborhoods (Chapter 6). Most are in fast-growing low- and middle-income countries, but informal settlements also exist in rich countries, from homeless encampments in North American and European cities to overcrowded quarters in wealthy Asian cities. A rule of thumb is that about a fifth of a city's population cannot afford market housing, and more where land is scarce, building is costly or speculation is rife. The architect John Turner described "housing as a verb": a home is the precondition for services, an address, privacy and safety, emergency help and civic participation. Building these foundations across a million neighborhoods requires incremental improvements that progressively connect people, create incentives for investing in their own development and make the gains positive-sum for advantaged and disadvantaged residents alike. In effect, the processes that built cities as networks must be run forward faster and more fairly. Combining technology, information and community organization makes this possible, but a worldwide collaboration in which communities and researchers produce knowledge together remains to be built.

## 10.6 Shrinking cities

Elsewhere populations are set to decline: in eastern and southern Europe, Japan, northeastern China and parts of the American Midwest, and increasingly in other high-income regions. Migration from growing to shrinking places would be the simplest remedy but is politically difficult, and without it policies have rarely reversed decline. Shrinking cities typically depended on manufacturing that lost competitiveness, or on mining and other primary industries. Some, such as Pittsburgh, stopped shrinking after national investment, economic restructuring and the growth of universities, but many remain far smaller than half a century ago. Decline is uneven across the urban hierarchy: the largest cities, such as Tokyo, Moscow or Milan, may keep growing while small towns and rural areas empty, producing an even more urbanized world.

Shrinking cities face a double squeeze. On the benefit side, the best public goods, such as advanced medical care and higher education, are found in large, well-connected cities, which therefore attract both young and old. On the cost side, infrastructure outlives the population it was built for. The same lag between buildings and people that produces slums in fast-growing cities leaves shrinking cities with aging networks whose maintenance a smaller population cannot support. A simple illustration (not a model from the book) makes the logic explicit. If maintenance costs $C_I$ stay fixed while population $N(t)$ declines, the per capita cost and the per capita benefit from agglomeration evolve as

\begin{equation*}
c(t) = \frac{C_I}{N(t)}, \qquad y(t) = y_0\,N(t)^{\delta}
\tag{10.3}
\end{equation*}

so a population falling at rate $r$ raises the per capita cost at rate $r$ and lowers per capita benefits at rate $\delta r$. Rising costs and falling benefits feed emigration, debt and decay, a vicious cycle (Figure 10.2). Urban science can help foresee such dynamics and identify where they can be managed or reversed, but how to do so when most cities in a country are shrinking remains an open challenge.

```{code-cell} python
:tags: [hide-input]
# Equation (10.3) with feedback: emigration rises with the net per capita squeeze (invented parameters).
years = np.arange(0, 61)
d = 1 / 6
def run(fb):
    N = [1.0]
    for t in years[1:]:
        y = N[-1] ** d                                 # benefits per person (relative)
        c = 0.25 / N[-1]                               # fixed infrastructure cost per person
        net = y - c - 0.75                             # 0 at the start: balanced city
        rate = max(-0.01 + fb * min(net, 0.0), -0.2)   # baseline decline plus feedback
        N.append(N[-1] * (1 + rate))
    N = np.array(N)
    return N, N ** d - 0.25 / N
N0, net0 = run(0.0)
N1, net1 = run(0.03)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(years, 100 * N0, color=c1, lw=2, label="population, no feedback")
ax.plot(years, 100 * N1, color=c2, lw=2, label="population, with feedback")
ax.set_xlabel("Years"); ax.set_ylabel("Population (% of initial)")
ax2 = ax.twinx(); ax2.grid(False); ax2.spines["right"].set_visible(True)
ax2.plot(years, net0 - 0.75, color=c1, ls=":", lw=1.5)
ax2.plot(years, net1 - 0.75, color=c2, ls=":", lw=1.5)
ax2.set_ylabel("Net benefit per person (dotted)")
ax.legend(fontsize=9, loc="lower left")
glue("N0_end", float(100 * N0[-1]), display=False)
glue("N1_end", float(100 * N1[-1]), display=False)
plt.show()
```

*Figure 10.2. An illustrative shrinking city (not a model from the book). Population declines by 1% per year while infrastructure costs stay fixed, so the net benefit per person (dotted, right axis) falls below its initial level. Without feedback the city keeps {glue:text}`N0_end:.0f`% of its population after 60 years. If emigration also responds to the worsening balance, decline accelerates and only {glue:text}`N1_end:.0f`% remain.*

## 10.7 Decarbonizing urban energy

Cities of more than a million people became common only with fossil fuels, whose combustion is disrupting the carbon cycle and causing climate change, ocean acidification, ice loss, sea-level rise and biodiversity loss. The remedy is to decouple energy from carbon by capturing sunlight directly with solar panels and wind turbines. Costs have fallen so fast that, according to the book, the price of solar electricity dropped about sevenfold after 2012 and undercuts fossil generation in many sunny places, although storage, subsidies and technological and financial lock-in remain obstacles. A global transition within a couple of decades may be feasible. For a city, though, replacing its energy system is like a heart transplant: it requires knowing how energy flows through the urban economy so that the operation does not harm the patient.

Three features of cities shape this transition. First, large cities have some of the highest power densities on Earth. A power density is energy use per unit area and time,

\begin{equation*}
p = \frac{E}{A\,\Delta t}
\tag{10.4}
\end{equation*}

where $E$ is energy (J), $A$ area (m²) and $\Delta t$ the time interval (s), so $p$ is in W m⁻²; this conversion is added here. A typical Manhattan block uses about 1,000 kWh per square meter per year, more than 100 W m⁻² (Figure 10.3). That exceeds what can be harvested from sunlight on the same footprint, so dense cores will keep importing much of their power from suburbs and rural areas. Second, high consumption means large opportunities for efficiency, through building shape and materials (Chapter 3) and electrified transport. Third, cheap clean energy would make every urban process cheaper, freeing resources for reinvestment and innovation, and would make it possible to recycle almost everything, since recycling costs energy. If suburban rooftops supplied central districts and food and materials circulated within metropolitan regions, the footprint of urban life could shrink and land could be returned to nature. It could also unsettle urban systems by weakening the reasons for small towns specialized in primary production and manufacturing.

```{code-cell} python
:tags: [hide-input]
# Power density, Equation (10.4): kWh per m2 per year converted to W per m2; solar supply band is indicative.
kwh = np.logspace(0, 4, 200)
W = kwh * 3.6e6 / (365.25 * 24 * 3600)                    # Equation (10.4)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.loglog(kwh, W, color=c1, lw=2)
ax.axhspan(5, 20, color=c3, alpha=0.18, label="typical rooftop solar output (indicative)")
examples = [("rural district", 3), ("suburb", 30), ("dense residential", 300), ("Manhattan-like block", 1000)]
for name, x in examples:
    w = x * 3.6e6 / (365.25 * 24 * 3600)
    ax.plot(x, w, "o", color=c2, ms=6)
    ax.annotate(name, (x, w), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=9, color=ink2)
ax.set_xlabel("Energy use per land area (kWh m$^{-2}$ yr$^{-1}$)")
ax.set_ylabel("Power density (W m$^{-2}$)"); ax.set_xlim(0.3, 2e4)
ax.legend(fontsize=9, loc="lower right")
glue("W_manh", float(1000 * 3.6e6 / (365.25 * 24 * 3600)), display=False)
plt.show()
```

*Figure 10.3. Power density, Equation (10.4), against annual energy use per unit land area. The example points are invented round numbers spanning rural land to a dense urban core; a Manhattan-like block at 1,000 kWh m⁻² yr⁻¹ corresponds to about {glue:text}`W_manh:.0f` W m⁻². The shaded band is an indicative range for the average output of solar panels covering the same footprint, well below the needs of dense cores.*

## 10.8 Cities and global sustainable development

These challenges converge in one goal: development that is fair, environmentally sustainable and open-ended. This is the practical aim of urban science and requires the humanities, social sciences, ecology, physical sciences and engineering to work together. It is less far-fetched than it sounds, being an extrapolation of the processes analyzed in the book. International goals and policy frameworks call for critical progress by 2030, and many large cities are setting more ambitious targets than their nations, with dozens of the largest reporting that their emissions have already peaked. The hardest cases remain the gigacities and fast-growing urban areas of developing regions. Political turmoil, congestion, pollution and conflict are part of an urban world, but when cities are allowed to work, these problems can be exposed, mitigated and sometimes solved through courage, cooperation, new knowledge and new forms of action. Building a fairer and more sustainable world is difficult, but it is what cities are for.

## 10.9 Worked example

(a) A city of 15 million people with average income $y_1$ grows to 75 million. Using Equations (10.1)–(10.2) with $\delta = 1/6$, estimate the factors by which its land area, total infrastructure, total output and income per person change. (b) Convert 1,000 kWh m⁻² yr⁻¹ to W m⁻² with Equation (10.4). If solar panels deliver 15 W m⁻² on average, what fraction of the block's needs can its own footprint supply? (c) A city's population falls by 30% while infrastructure costs stay fixed. By what factor does the per capita infrastructure cost change, and by what factor do per capita agglomeration benefits change, according to Equation (10.3)?

```{code-cell} python
# Worked example: gigacity scaling, power density and a shrinking city
d, R = 1 / 6, 75 / 15
f_area, f_inf, f_out, f_pc = R ** (2 / 3), R ** (1 - d), R ** (1 + d), R ** d   # Equations (10.1)-(10.2)
p = 1000 * 3.6e6 / (365.25 * 24 * 3600)                                         # Equation (10.4)
frac = 15 / p
c_fac, y_fac = 1 / 0.7, 0.7 ** d                                                # Equation (10.3)
for nm, v in [("we_area", f_area), ("we_inf", f_inf), ("we_out", f_out), ("we_pc", f_pc),
              ("we_p", p), ("we_frac", 100 * frac), ("we_c", c_fac), ("we_y", y_fac)]:
    glue(nm, float(v), display=False)
print(f"area x{f_area:.2f}, infra x{f_inf:.2f}, output x{f_out:.2f}, per capita x{f_pc:.2f}")
print(f"p = {p:.0f} W/m2, solar share {100*frac:.0f}%, cost x{c_fac:.2f}, benefit x{y_fac:.3f}")
```

(a) The population ratio is 5. Land area grows by $5^{2/3} \approx$ {glue:text}`we_area:.2f`, infrastructure by $5^{5/6} \approx$ {glue:text}`we_inf:.2f` and output by $5^{7/6} \approx$ {glue:text}`we_out:.2f`, so income per person rises by $5^{1/6} \approx$ {glue:text}`we_pc:.2f`, about 31% on average, provided connectivity and institutions grow with the city.

(b) One kWh is $3.6\times10^6$ J and a year is about $3.16\times10^7$ s, so $p = 1000 \times 3.6\times10^6/3.16\times10^7 \approx$ {glue:text}`we_p:.0f` W m⁻². Panels delivering 15 W m⁻² could supply only about {glue:text}`we_frac:.0f`% of the block's needs; the rest must be imported.

(c) Per capita cost rises by $1/0.7 \approx$ {glue:text}`we_c:.2f`, while per capita benefits fall by a factor of $0.7^{1/6} \approx$ {glue:text}`we_y:.3f`. Costs move much more than benefits, which is why fixed infrastructure becomes a burden in shrinking cities.

## 10.10 Key equations

Chapter 10 of the book contains no equations. The relations below are restated from Chapter 3 or added here to support calculations the book invites.

- (10.1) Expected change of extensive urban quantities with population (from Chapter 3).
- (10.2) Expected change of per capita quantities (from Chapter 3).
- (10.3) Per capita infrastructure cost and agglomeration benefit in a shrinking city (illustration added here).
- (10.4) Power density as energy per unit area and time (conversion added here).

## 10.11 Check your understanding

1. What does the book mean by saying that its general laws apply to systems but not to particular cities or people? Why does this matter for policy?
2. Explain why disconnection may describe urban poverty better than low income alone.
3. Why are gigacities described as an organizational rather than a technical challenge? What can scaling relations tell us about them, and what can they not?
4. Using Equation (10.2), by what factor would income per person change if a city of 20 million doubled? By what factor would infrastructure per person change?
5. Explain the double squeeze on shrinking cities. Why might the largest cities in a shrinking country keep growing?
6. Why will dense city centers continue to import energy even with abundant cheap solar power?

```{code-cell} python
:tags: [remove-cell]
glue("q4_inc", float(2 ** (1 / 6)), display=False)  # Answers to numerical questions
glue("q4_inf", float(2 ** (-1 / 6)), display=False)
```

```{admonition} Answers
:class: dropdown
1. Scaling relations and the laws of geography are averages over many cities and over time; individual cities deviate from them persistently (Chapter 4), and individuals differ even more. Policies based only on averages miss the local information and specific opportunities that drive change.
2. In a city, almost everything needed for a decent life, including jobs, services, housing, safety and information, comes through connections to other people and organizations. Without them, people cannot use the opportunities around them, and unlike rural households they cannot fall back on subsistence. Income is only one of the resulting capabilities.
3. The money and engineering to build infrastructure matter, but the binding constraint is creating institutions, forms of cooperation and connectivity that work at an unprecedented scale and in new cultural contexts. Scaling relations give average expectations for area, infrastructure, output and costs at a given size; they cannot say whether a particular city will realize those expectations.
4. Income per person changes by $2^{1/6} \approx$ {glue:text}`q4_inc:.2f` and infrastructure per person by $2^{-1/6} \approx$ {glue:text}`q4_inf:.2f`.
5. Benefits fall because the best services and opportunities concentrate in larger, better-connected cities, which attract the young and the old. Costs per person rise because infrastructure built for a larger population must still be maintained by fewer people. The largest cities keep the best services and the strongest network effects, so in a shrinking country they can gain people at the expense of smaller places.
6. Their power density, over 100 W m⁻² in the densest cores, exceeds what solar panels on the same footprint can produce on average, so energy must come from surrounding lower-density areas.
```

## 10.12 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 10.
- Mumford, L. (1961). *The City in History: Its Origins, Its Transformations, and Its Prospects*. Harcourt, Brace and World.
- Jacobs, J. (1969). *The Economy of Cities*. Random House.
- Sen, A. (1999). *Development as Freedom*. Oxford University Press.
- MacKay, D. J. C. (2009). *Sustainable Energy—Without the Hot Air*. UIT Cambridge.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
