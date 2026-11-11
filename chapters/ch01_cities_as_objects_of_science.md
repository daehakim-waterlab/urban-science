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

# 1. Cities as objects of science

```{admonition} Read with
:class: note
Bettencourt (2021), Chapter 1.
```

```{admonition} Core ideas
:class: tip
1. Humanity has become mostly urban within a few generations; since the late 2000s more than half of all people live in cities, and almost all future population growth will be urban.
2. Urbanization and human development rise together across nations, but the association is noisy: cities are necessary for fast development, not sufficient for it.
3. Urban problems are interconnected, so they resist one-at-a-time fixes. Scientific understanding is valuable because it narrows the space of interventions to those that work with the system rather than against it.
4. The idea of the city as a problem of **organized complexity**, articulated by Jane Jacobs following Warren Weaver, grew into the modern view of cities as complex adaptive systems.
5. Cities show five general properties of complex systems: heterogeneity, interconnectivity, scaling, circular causality and evolution.
6. Urban science links phenomena across scales, from individuals and neighborhoods to whole cities and national urban systems, and the rest of the book builds a common theory for them.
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

## 1.1 An urbanizing planet

Cities are recent in human history. Permanent settlements appeared only around ten thousand years ago, yet in that short time urban life has reshaped the landscape, the atmosphere and the human species itself. The pace is now faster than ever. By United Nations estimates the world crossed the threshold of an urban majority around 2007, and the rural population is expected to stop growing within a few years of that, so that practically every additional person on the planet will be an urban dweller. The fastest change is in Asia and Africa, where many cities have grown from modest towns to metropolitan areas of many millions within a single lifetime.

The simplest measure of this transition is the **level of urbanization**, the share of a population living in urban areas,

\begin{equation*}
u(t) = \frac{N_u(t)}{N_u(t) + N_r(t)} = \frac{N_u(t)}{N_T(t)}
\tag{1.1}
\end{equation*}

where $N_u$ and $N_r$ are the urban and rural populations, $N_T$ is the total population and $t$ is time (years). What counts as "urban" differs between national statistical agencies, a problem taken up in Chapter 2, so comparisons of $u$ between countries must be read with care.

Demographers often describe the transition with a simple rule: the urban population grows faster than the rural one by a roughly constant margin, the **urban–rural growth difference** $r$ (yr⁻¹). Writing this as $d\ln(N_u/N_r)/dt = r$ and using (1.1) gives the logistic equation

\begin{equation*}
\frac{du}{dt} = r\,u\,(1-u), \qquad u(t) = \frac{1}{1 + e^{-r(t - t_{1/2})}}
\tag{1.2}
\end{equation*}

where $t_{1/2}$ is the year in which half the population is urban. Urbanization is slow at first, fastest when $u = 1/2$, and saturates as few rural people remain. Since $N_r = (1-u)N_T$, the rural population grows at the rate

\begin{equation*}
\frac{1}{N_r}\frac{dN_r}{dt} = g_T - \frac{1}{1-u}\frac{du}{dt}
\tag{1.3}
\end{equation*}

where $g_T = d\ln N_T/dt$ is the growth rate of the total population. The rural population peaks when the two terms balance, which happens once urbanization is well advanced while total growth is slowing (Figure 1.1). This is a stylized model, not a forecast, but it shows why a rural peak is an almost inevitable stage of the transition.

```{code-cell} python
:tags: [hide-input]
# Stylized urban transition: logistic total population and logistic urbanization (invented parameters).
t = np.arange(1900, 2101)
NT = 11.0 / (1 + np.exp(-0.035 * (t - 1995)))       # total population (billions)
u = 1 / (1 + np.exp(-0.025 * (t - 2007)))            # Equation (1.2), t_half = 2007
Nu, Nr = u * NT, (1 - u) * NT
t_peak = t[np.argmax(Nr)]

fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(t, Nu, color=c1, label="Urban")
ax.plot(t, Nr, color=c2, ls="--", label="Rural")
ax.plot(t, NT, color=ink2, lw=1, label="Total")
ax.axvline(2007, color=ink2, lw=0.8, ls=":")
ax.axvline(t_peak, color=c2, lw=0.8, ls=":")
ax.set_xlabel("Year"); ax.set_ylabel("Population (billions)")
ax.legend(loc="upper left")
glue("rural_peak", float(t_peak), display=False)
glue("rural_peak_val", float(Nr.max()), display=False)
plt.show()
```

*Figure 1.1. A stylized urban transition built from Equation (1.2) with an invented growth difference of 0.025 yr⁻¹ and an urban majority in 2007, combined with a logistic total population. The rural population peaks in {glue:text}`rural_peak:.0f` at about {glue:text}`rural_peak_val:.1f` billion and declines thereafter. The numbers are illustrative only.*

## 1.2 Cities and human development

Why do people keep moving to cities, often at great personal cost and in spite of crowding, pollution and the loss of familiar ways of life? Because cities offer access to jobs, services, education and other people on a scale that rural life cannot. The transformation of East Asian cities over the second half of the twentieth century, from war damage and poverty to some of the wealthiest urban regions on Earth, is the most dramatic recent illustration, and no country has achieved sustained high growth without cities.

At the national level this shows up as a strong positive association between urbanization and income. If $y$ is real gross domestic product (GDP) per capita, then across nations and over time, roughly

\begin{equation*}
\log_{10} y \approx a + b\,u
\tag{1.4}
\end{equation*}

where $a$ and $b > 0$ are fitted constants and $u$ is the urbanization level of Equation (1.1), here in percent. Individual national trajectories scatter widely around this average line, however. Some countries urbanize without much growth in income, and others grow richer without urbanizing much. Large cities usually also score higher than their countries on composite measures of well-being such as the human development index, which combines income, life expectancy and education; the clear exceptions are cities in countries torn by conflict. The book explains the average relation (1.4) in Chapter 9.

The lesson is twofold. Cities are a necessary condition for rapid development, but they are not sufficient: urban areas can also become trapped in conflict, segregation, poverty and failing services. The difference between success and paralysis lies in whether the potential of cities for cooperation and learning is realized, and understanding when it is realized is a central goal of urban science.

## 1.3 What a science of cities needs

The big questions of urbanization cut across disciplines. Why is urbanization so relentless and so universal? When do cities produce fast development and when do they fail? Can rapidly urbanizing societies become environmentally sustainable in time? Answering them requires knowledge about innovation, human decision making under uncertainty, settlement and mobility, resource use, inequality and ecological change, all of which meet in cities. Cities also generate copious evidence, which makes them a natural laboratory.

The book argues that progress depends on understanding the **processes** that cities make possible, rather than only describing their structures. Scientific theories formalize processes of change; states that change slowly are often described as **equilibria**, in which opposing tendencies balance in particular ways. Chapters 2 to 4 develop such a framework for cities, assembling ingredients that have traditionally been studied separately, at different scales, by economics, geography, sociology, planning and engineering.

Three ingredients are emphasized:

- **Integration and synthesis** of ideas from many fields, which forces each piece to be revised and new pieces to be invented.
- **A broad and growing empirical base**, from individuals to entire systems of cities, built with new data and methods.
- **Diversity of experience and perspective**, across places, histories and social groups, which makes urban science a platform for producing knowledge together with residents, civic organizations, governments and businesses.

## 1.4 Why urban problems resist piecemeal solutions

Most urbanization happens without the guidance of planners or scientists. In the fastest-growing cities much of the housing and economic activity is **informal**, and planners and engineers typically arrive after the fact and must adapt. Historically, successful urban development owed little to explicit theory.

Every city, large or small, has a familiar list of problems: congestion, pollution, crime, poverty, inequality, unaffordable housing and inadequate infrastructure. These are often called **wicked problems**, a term from planning theory for problems that have no clear formulation, interact with one another and have no final solution. They persist even when budgets grow and leadership changes, which suggests that their causes lie in the way the parts of a city interact.

Science helps less by solving specific problems than by changing the framework within which solutions are sought. In fields with predictive theory, such as physics, chemistry and engineering, theory eliminates most conceivable designs and points to the few that work with the governing dynamics rather than against them, which makes good solutions cheaper and more likely to succeed. For cities we do not yet have comparable knowledge, for example of how to create jobs and make the economy more sustainable at the same time, and calls to make cities "smarter" with information technology beg the question of which interventions the underlying dynamics actually favor.

## 1.5 From metaphors to complex adaptive systems

Cities have long been compared with organisms, beehives, ecosystems and nervous systems. Each analogy captures something, but none suffices: cities are larger, use energy at higher densities and generate new information faster than any of these systems, and they combine many complex systems, social, economic, infrastructural and ecological, into a whole whose dynamics are more open-ended than those of any part.

Several intellectual traditions prepared the modern view:

- In **sociology**, the human ecology of the Chicago School and the work of Patrick Geddes treated the properties of cities as systemic: new behaviors, organizations and ways of using space emerge from interactions among people. This line of work stresses collective social properties of places and the importance of collective action problems for well-being.
- In **architecture and planning**, a sequence of influential urbanists, among them Lewis Mumford, Kevin Lynch, Jane Jacobs, William Whyte, Christopher Alexander and John Turner, developed ecological and evolutionary ideas of the city. The recognition that cities are complex adaptive systems, not artifacts that can be rearranged at will, now informs international agendas such as the UN Sustainable Development Goals.

The clearest early statement came from **Jane Jacobs** in 1961. Drawing on Warren Weaver's classification of scientific problems, she distinguished problems of **simplicity** (a few variables, as in planetary orbits), problems of **disorganized complexity** (very many variables whose averages behave predictably, as in a gas) and problems of **organized complexity**, in which a few dozen quantities vary at the same time and are linked in subtle ways. Cities belong to the third class. Causality in them is circular, so change tends to come as vicious or virtuous cycles.

Interdependence is easy to see from the point of view of a single resident. Daily life requires housing, water, clean air, food, transport, schooling, health care, child care, safety and work, each delivered by different people and institutions, and each constrained by the resident's time, budget and location. City agencies, by contrast, usually manage these services separately, and cutting the links between them can perpetuate problems such as concentrated poverty and segregation. Jacobs proposed a research strategy to match: focus on **processes** rather than structures, reason **inductively** from particular cases to general features, and look for **unaveraged clues**, the small and local agents of change that averages hide. The book adopts this strategy and notes where its models depart from it.

## 1.6 Five properties of cities as complex systems

Complex systems resist a precise definition, so it is more useful to list the kinds of processes they show. Cities display five in particular.

**Heterogeneity.** People, firms and neighborhoods differ in occupation, income, culture and ethnicity, and these differences vary across urban space. Policies designed for the "average" resident can therefore be ineffective or wasteful (Chapters 5 and 6), and whether diversity is a problem or a resource is itself a scientific question.

**Interconnectivity.** Economic development, public health and services are linked through networks of people, organizations and infrastructure. In a population of $N$ people the number of possible pairwise contacts is

\begin{equation*}
K_{\max} = \frac{N(N-1)}{2} \approx \frac{N^2}{2}
\tag{1.5}
\end{equation*}

which grows much faster than $N$. Each person can realize only a small fraction of these contacts, and Chapter 3 shows how the realized number grows with city size.

**Scaling.** The character of cities changes systematically with their size. Within a nation, larger cities are usually denser, use their infrastructure more intensely, are more productive and are more expensive. Such regularities are summarized by power laws of the form

\begin{equation*}
Y(N) = Y_0\,N^{\beta}
\tag{1.6}
\end{equation*}

where $Y$ is an urban quantity (such as total output or road length), $N$ the city population, $Y_0$ a prefactor and $\beta$ the **scaling exponent**. Socioeconomic outputs typically have $\beta > 1$ (increasing returns), infrastructure $\beta < 1$ (economies of scale). Per capita, $y = Y/N = Y_0 N^{\beta - 1}$, so each person in a larger city produces more when $\beta > 1$ (Figure 1.2). The advantages and costs of size roughly offset each other, which is part of why cities of very different sizes coexist (Chapters 2 and 3).

**Circular causality.** Is a city rich because it has good infrastructure, or does it have good infrastructure because it is rich? Both, and the question matters for policy. Treating cities as systems in approximate spatial equilibrium, where such mutual dependencies are resolved together, is the subject of Chapters 2 and 3.

**Evolution.** Cities change over time, gradually and in a history-dependent way, as people and organizations acquire information and use it strategically in uncertain environments. Knowledge and collective action drive economic expansion and better public services. Connecting the noisy, idiosyncratic behavior of individuals with aggregate outcomes such as national growth rates is the subject of Chapters 4 and 9.

```{code-cell} python
:tags: [hide-input]
# Synthetic preview of urban scaling (Chapter 3): invented exponents and noise.
rng = np.random.default_rng(7)
N = 10 ** rng.uniform(4.5, 7.2, 150)                          # city populations
Y_soc = 2e3 * N ** 1.15 * np.exp(rng.normal(0, 0.25, N.size))  # Equation (1.6), beta > 1
Y_inf = 40.0 * N ** 0.85 * np.exp(rng.normal(0, 0.25, N.size))  # beta < 1
b_soc = np.polyfit(np.log10(N), np.log10(Y_soc), 1)[0]
b_inf = np.polyfit(np.log10(N), np.log10(Y_inf), 1)[0]

fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5))
for a, Y, b, col, lab in [(ax[0], Y_soc, b_soc, c1, "Output"), (ax[1], Y_inf, b_inf, c2, "Infrastructure")]:
    a.loglog(N, Y, "o", ms=3, color=col, alpha=0.6)
    xx = np.logspace(4.5, 7.2, 50)
    c = np.polyfit(np.log10(N), np.log10(Y), 1)
    a.loglog(xx, 10 ** np.polyval(c, np.log10(xx)), color=ink)
    a.set_xlabel("City population $N$"); a.set_title(f"{lab}: fitted $\\beta$ = {b:.2f}")
ax[0].set_ylabel("Urban quantity $Y$ (arbitrary units)")
glue("b_soc", float(b_soc), display=False)
glue("b_inf", float(b_inf), display=False)
plt.show()
```

*Figure 1.2. Synthetic cities generated from Equation (1.6) with invented exponents of 1.15 (left) and 0.85 (right) and lognormal noise. Least-squares fits in logarithms recover {glue:text}`b_soc:.2f` and {glue:text}`b_inf:.2f`. On logarithmic axes a power law is a straight line whose slope is the exponent; Chapters 3 and 4 explain where the exponents come from and what the scatter means.*

## 1.7 Linking scales: a plan of the book

Urban science has to connect phenomena that are measured at one scale with their causes at another. Outcomes such as economic growth and human development are usually recorded for whole cities or nations, but they originate in the decisions and opportunities of people at home, at work and in their neighborhoods, and they are amplified by network effects at the scale of the city. A useful picture is a ladder of scales: billions of individuals, millions of neighborhoods, thousands of cities and a few national and global urban systems, with different mechanisms acting at each rung.

The chapters climb this ladder:

- **Chapter 2** reviews classical models from geography, economics and sociology that treat cities as places of interaction and exchange, and the practical question of where a city ends.
- **Chapter 3** introduces urban scaling and a theory of cities as coupled social and spatial networks, from which many scaling laws follow.
- **Chapter 4** develops the statistics of urban quantities: deviations from scaling as scale-free measures of performance, and the conditions under which scaling emerges or fails.
- **Chapter 5** relates the diversity of occupations and businesses to city size, information and productivity.
- **Chapter 6** turns to neighborhoods, spatial sorting and the conditions for human development, including informal settlements.
- **Chapter 7** tests the theory on settlements of the past and asks what made permanent settlements possible.
- **Chapter 8** studies systems of cities and the empirical "laws of geography" through demographic dynamics.
- **Chapter 9** links urbanization, information and economic growth, and the role of institutions.
- **Chapter 10** draws the threads together and looks at the challenges ahead.

The aim throughout is a single theoretical framework that makes falsifiable predictions and can be confronted with the fast-growing body of urban data.

## 1.8 Worked example

An invented country has 50 million people growing at $g_T = 1.2\%$ per year. Its urbanization level is $u = 0.60$ and rises by 0.8 percentage points per year. Find (a) whether its rural population is growing or shrinking, (b) the implied urban–rural growth difference $r$, and (c) the number of years until $u = 0.75$ if $r$ stays constant.

```{code-cell} python
gT, u0, du = 0.012, 0.60, 0.008   # Worked example: rural growth, growth difference, time to u = 0.75
g_rural = gT - du / (1 - u0)                       # Equation (1.3)
r = du / (u0 * (1 - u0))                           # from Equation (1.2)
logit = lambda x: np.log(x / (1 - x))
t75 = (logit(0.75) - logit(u0)) / r                # solving Equation (1.2) for time
glue("we_grural", float(g_rural * 100), display=False)
glue("we_r", float(r * 100), display=False)
glue("we_t75", float(t75), display=False)
print(f"rural growth = {g_rural*100:.2f} %/yr, r = {r*100:.2f} %/yr, years to u=0.75 = {t75:.1f}")
```

(a) From Equation (1.3), the rural growth rate is $0.012 - 0.008/(1 - 0.60) = 0.012 - 0.020$, or {glue:text}`we_grural:.1f`% per year. Although the country as a whole is still growing, its rural population is already shrinking.

(b) From Equation (1.2), $r = (du/dt)/[u(1-u)] = 0.008/(0.60 \times 0.40)$, about {glue:text}`we_r:.1f`% per year: urban areas grow about three percentage points per year faster than rural ones.

(c) Solving (1.2) for time gives $\Delta t = [\ln(u_2/(1-u_2)) - \ln(u_1/(1-u_1))]/r = [\ln 3 - \ln 1.5]/r$, about {glue:text}`we_t75:.0f` years. The logistic model slows down as $u$ approaches one, so the next 15 percentage points take longer than a linear extrapolation (19 years) would suggest.

## 1.9 Key equations

- (1.1) Level of urbanization: urban share of the total population.
- (1.2) Logistic urbanization from a constant urban–rural growth difference.
- (1.3) Growth rate of the rural population; a rural peak occurs when it reaches zero.
- (1.4) Average cross-national relation between log income per capita and urbanization.
- (1.5) Number of possible pairwise contacts in a population of $N$.
- (1.6) Urban scaling law with exponent $\beta$; per-capita quantities scale as $N^{\beta - 1}$.

## 1.10 Check your understanding

1. Explain in your own words why cities can be necessary but not sufficient for rapid economic development.
2. What distinguishes a problem of organized complexity from one of disorganized complexity? Give an urban example of each.
3. Choose one urban problem in a city you know and explain how heterogeneity, interconnectivity and circular causality each make it harder to solve with a single policy.
4. A country's urban–rural growth difference is 3% per year and half its people are urban today. Using Equation (1.2), what share will be urban in 30 years?
5. In a system of cities with $\beta = 1.15$ for total output, by how much does output per person differ between a city of 4 million and one of 250,000?
6. Why does the number of possible contacts (1.5) overstate the number of actual social interactions, and why does that matter for how urban quantities grow with size?

```{code-cell} python
:tags: [remove-cell]
u30 = 1 / (1 + np.exp(-0.03 * 30))  # Answers to numerical questions
glue("q4_u", float(u30 * 100), display=False)
glue("q5_ratio", float((4e6 / 2.5e5) ** 0.15), display=False)
```

```{admonition} Answers
:class: dropdown
1. Cities bring people, firms and institutions close together, which allows specialization, exchange and learning that rural economies cannot sustain, so fast development without cities is unknown. But proximity also creates congestion, conflict and opportunities for exclusion; if institutions, infrastructure and cooperation are lacking, cities can grow in population without growing in income or well-being.
2. Disorganized complexity involves very many weakly coupled variables whose averages are predictable, such as the total daily water demand of a large city. Organized complexity involves a moderate number of strongly interdependent variables, such as the coupled evolution of a neighborhood's housing prices, school quality, safety and business mix, where averages hide the mechanism.
3. Answers will vary. For example, for housing affordability: residents differ in income and needs (heterogeneity), housing depends on transport, jobs and zoning (interconnectivity), and high prices both result from and drive the attraction of new residents and firms (circular causality).
4. With $t_{1/2}$ today, $u = 1/(1 + e^{-0.03 \times 30})$, about {glue:text}`q4_u:.0f`% urban.
5. The ratio of per-capita outputs is $(4\times10^6/2.5\times10^5)^{0.15} = 16^{0.15}$, about {glue:text}`q5_ratio:.2f`, so each person in the larger city produces roughly half as much again.
6. People have limited time and can only meet those they can reach in space; the realized number of contacts per person grows much more slowly than $N$. Whether total interactions grow faster than $N$, and by how much, sets the scaling exponents derived in Chapter 3.
```

## 1.11 Further reading

- Bettencourt, L. M. A. (2021). *Introduction to Urban Science: Evidence and Theory of Cities as Complex Systems*. MIT Press. Chapter 1.
- Jacobs, J. (1961). *The Death and Life of Great American Cities*. Random House.
- Weaver, W. (1948). Science and complexity. *American Scientist*, 36, 536–544.
- Rittel, H. W. J., and Webber, M. M. (1973). Dilemmas in a general theory of planning. *Policy Sciences*, 4, 155–169.
- Batty, M. (2013). *The New Science of Cities*. MIT Press.

---

*Figures in this chapter are generated by the Python code shown. Text and figures: © Daeha Kim, CC BY-NC 4.0.*
