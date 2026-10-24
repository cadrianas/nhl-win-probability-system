# ETH Zürich Postdoctoral Position in Soccer Analytics

## Application Strategy and Hockey Portfolio Upgrade

**Date:** 10 September 2026\
**Position:** Postdoctoral Position in Soccer Analytics, ETH Zürich\
**Group:** Algorithms and Visualization Group, Social Networks Lab\
**PI:** Prof. Dr. Ulrik Brandes\
**Application deadline:** 30 November 2026

------------------------------------------------------------------------

## 1. Position summary

The ETH Zürich Social Networks Lab is recruiting a postdoctoral
researcher in soccer analytics. The position combines:

-   research on methods for match and performance analysis;
-   teaching and student supervision;
-   collaboration with professional-football stakeholders;
-   development of an independent research agenda and profile.

The profile is broad: a doctorate in computer science, mathematics,
statistics, sports science with strong computation, or a related area.
They emphasize enthusiasm for data and sports (including football),
curiosity, creativity, critical thinking, and an interest in theory,
empirical work, and substantive interpretation.

A particularly important sentence in the advertisement is:

> "Please DO NOT APPLY if this position is a means to an end. We are
> seeking candidates who WANT to be part of THIS group."

Therefore, the application needs to demonstrate genuine interest in
sports analytics and this particular research environment, rather than
presenting the position as simply another quantitative postdoc.

------------------------------------------------------------------------

## 2. Overall fit

**Estimated fit: approximately 8--8.5/10.**

The main gap is not quantitative methodology or enthusiasm for sports.
It is the lack of previous **soccer-specific analytics research**.

### Strong matches

-   PhD with a focus on Mathematics and Statistics.
-   Extensive mathematical and statistical modelling experience.
-   Network science and temporal-network analysis.
-   Scientific software development.
-   Spatiotemporal graph attention networks (ST-GAT).
-   LSTM and probabilistic neural-network modelling.
-   Python and R.
-   Theory combined with empirical analysis.
-   Experience interpreting models substantively rather than treating
    them as purely predictive tools.
-   Teaching experience as a sole instructor, guest lecturer, Lead TA,
    and tutorial coordinator.
-   Experience supporting/supervising undergraduate computational
    research.
-   Existing independent sports-analytics portfolio using NHL data.

### Main gap

No previous soccer-analytics research or publication.

This is mitigated by the fact that the advertisement does **not**
require previous soccer-analytics experience. It asks for enthusiasm for
sports and football alongside strong quantitative skills.

------------------------------------------------------------------------

## 3. Sports background and authentic motivation

The application should **not** pretend that football is Adriana's
favourite sport or that she has always wanted to become a soccer
analyst.

The authentic story is stronger:

-   Adriana is European and grew up in a culture where football is a
    normal part of sporting life.
-   She likes football.
-   Her stronger personal sporting interests are **ice hockey and
    rugby**.
-   She independently began doing hockey analytics because of her
    genuine interest in sports and quantitative questions.
-   The ETH position provides an opportunity to turn an existing
    independent interest in sports analytics into a serious research
    direction.

Possible framing:

> I grew up in Europe, where football is difficult to avoid even if you
> try. While my own sporting loyalties lean more toward ice hockey and
> rugby, I have always followed football and am fascinated by the
> quantitative questions that team sports create. That interest has
> increasingly crossed into my research life: independently of my
> academic work, I began analysing NHL event data, first through
> expected-goal modelling and more recently through temporal and
> network-based questions.

Then:

> The opportunity at ETH therefore appeals to me not simply as a new
> application for methods I already know, but as an opportunity to make
> sports analytics a serious part of my research agenda.

This is preferable to manufacturing a "lifelong football obsessive"
narrative.

------------------------------------------------------------------------

## 4. Core application narrative

The strongest story is **not**:

> Infectious-disease modeller wants to transfer modelling skills to
> soccer.

Instead:

> Researcher whose methodological identity increasingly centres on
> networks, temporal dynamics, statistical modelling and machine
> learning has independently begun applying those interests to sports
> analytics and now wants to bring the two strands together.

A useful progression is:

**Mathematical modelling → network analysis → temporal networks →
scientific software → spatiotemporal graph ML → sports analytics**

or, more specifically:

**Epidemic networks → temporal-network software → GATs → sports event
sequences/networks → soccer analytics**

This makes the transition look deliberate rather than random.

------------------------------------------------------------------------

## 5. Network-science background

This should be prominent because of the research group.

### `temporal_networks`

Adriana independently developed the `temporal_networks` Python package
for analysing temporal networks.

Case studies include:

-   Helsinki City Bikes, 2016--2020 (\~11.77 million trips; 34 monthly
    graphs).
-   ADS-B aviation networks, 2019--2021 (36 monthly graphs).

Methods include:

-   network properties;
-   centrality measures;
-   community detection;
-   temporal comparisons.

The package is being developed toward a JOSS submission.

### Other network/graph work

-   Metapopulation epidemic modelling across transportation networks.
-   ST-GAT neural surrogate models for epidemic dynamics/pathogen
    importation.
-   `wikipediaGATN`.
-   Undergraduate project combining synthetic mobility, gravity models
    and GNNs.
-   Network analysis in infectious-disease research.

This gives substantial evidence that network data science is not a
superficial addition to the CV.

------------------------------------------------------------------------

## 6. Existing hockey analytics portfolio

The hockey projects should be prominent in this application because they
demonstrate that the interest in sports analytics predates the ETH
vacancy.

### Expected Goals Hockey

MoneyPuck NHL shot data covering approximately 2014--2026.

Existing analysis includes comparison of MoneyPuck expected goals with a
logistic-regression model.

Results previously obtained include approximately:

-   MoneyPuck Brier score: 0.0598
-   Logistic regression Brier score: 0.0637
-   MoneyPuck ECE: 0.015
-   Logistic regression ECE: 0.0024
-   MoneyPuck AUC: 0.772
-   Logistic regression AUC: 0.704

Also examined 3-on-3 situations and game-state effects.

Repository/project: **Expected_Goals_Hockey**

### Gaussian Process Regression Hockey

Question: how offensive behaviour changes when a team trails by two
goals in the third period.

Design:

-   training: 2014--15 through 2023--24;
-   validation: 2024--25 and 2025--26;
-   60-second temporal bins.

Preliminary findings included:

-   mean xG per shot increased substantially from the first to final
    five minutes;
-   shot volume decreased;
-   strong behaviour change in approximately the final three minutes.

Repository/project: **GP_regression_Hockey**

### Planned projects

-   Real-Time NHL Win Probability.
-   GNN Passing/Possession modelling using PyTorch Geometric,
    GAT/NRI-type approaches.

------------------------------------------------------------------------

## 7. Which hockey project should be improved?

Do **not** start a completely unrelated project solely for the ETH
application.

Improve an existing project or develop one of the already-planned
extensions.

### Priority 1: Passing/Possession Network or GNN Project

**Best methodological fit with ETH if appropriate data can be
obtained.**

Potential concepts:

-   players as nodes;
-   passes/interactions as edges;
-   temporal networks;
-   possession sequences;
-   player or line interaction patterns;
-   network changes by game state;
-   embeddings or graph neural networks;
-   prediction linked to possession quality or shot creation.

Why this is attractive:

-   directly connects sports analytics with Adriana's network-science
    background;
-   demonstrates graph ML;
-   creates an obvious bridge to soccer passing networks;
-   makes the ETH application coherent.

**Constraint:** suitable NHL passing/possession data may be difficult to
obtain. Data availability should be investigated before committing.

------------------------------------------------------------------------

### Priority 2: Real-Time NHL Win Probability

Potentially the strongest conventional data-science portfolio project.

Could combine:

-   sequential event data;
-   score differential;
-   time remaining;
-   manpower/game state;
-   shot quality;
-   team effects;
-   calibration;
-   uncertainty;
-   interpretability;
-   real-time updating.

This would demonstrate mature predictive modelling and substantive
sports interpretation.

------------------------------------------------------------------------

### Priority 3: Upgrade Expected Goals Hockey

Probably the **lowest-cost high-value option** because substantial work
already exists.

Do not simply fit another xG classifier.

Possible upgrade directions:

#### A. Sequence-aware xG

Model the events preceding a shot rather than treating shots
independently.

Questions:

-   Does the sequence leading to a shot affect scoring probability?
-   How much information is lost by shot-only xG models?
-   Do rebounds, rushes, passes, possession changes, or prior events
    alter scoring probability?

#### B. Network context and shot quality

Investigate whether player/team interaction structure preceding shots
predicts scoring probability.

#### C. Game-state dependent xG

Explore how xG calibration/performance changes by:

-   score differential;
-   period/time remaining;
-   manpower;
-   empty net;
-   overtime;
-   tactical situations.

#### D. Model calibration and uncertainty

Turn the existing MoneyPuck comparison into a more rigorous study of:

-   discrimination vs calibration;
-   temporal validation;
-   calibration drift across seasons;
-   uncertainty;
-   model generalization.

This could become a polished research-style portfolio project rather
than simply a model comparison.

------------------------------------------------------------------------

### Priority 4: Extend GP Regression Hockey

Scientifically interesting and statistically distinctive, but less
directly connected with ETH's network focus.

Possible improvements:

-   model multiple score states;
-   hierarchical/team-specific effects;
-   quantify tactical transition points;
-   relate changes to goalie-pull timing;
-   compare seasons/teams;
-   uncertainty-aware interpretation.

Worth maintaining, but probably not the first project to optimize
specifically for ETH.

------------------------------------------------------------------------

## 8. Recommended decision rule

### First investigate data availability for the Passing/Possession project.

If suitable data exist:

**Build the network/GNN hockey project.**

If the required data are unavailable or prohibitively difficult to
obtain:

**Upgrade Expected Goals Hockey**, preferably toward
event-sequence/spatiotemporal context.

Avoid spending most of September and October collecting inaccessible
data when an existing dataset can support a strong project.

The goal is a **finished, documented, defensible project by November**,
not the most ambitious possible idea.

------------------------------------------------------------------------

## 9. What the improved project should contain

Regardless of the project selected, aim for a repository that looks like
a small research project rather than a notebook dump.

Suggested structure:

``` text
project/
├── README.md
├── LICENSE
├── pyproject.toml or requirements.txt
├── data/
│   └── README.md
├── notebooks/
│   └── exploratory_analysis.ipynb
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── evaluation/
│   └── visualization/
├── scripts/
├── results/
│   ├── figures/
│   └── tables/
├── tests/
└── docs/
    └── methodology.md
```

### README should explain

1.  Research question.
2.  Why it matters in hockey.
3.  Dataset.
4.  Methodology.
5.  Validation strategy.
6.  Main results.
7.  Interpretation.
8.  Limitations.
9.  Reproducibility instructions.
10. Potential extension to other invasion/team sports, particularly
    football where appropriate.

Do not overstate the soccer connection. Let the methodological
transferability be obvious.

------------------------------------------------------------------------

## 10. Project quality criteria

The ETH application does not require the project to be published.

A strong portfolio project should instead demonstrate:

### Research thinking

A real question rather than "I tried algorithm X."

### Methodological justification

Explain why the chosen model makes sense.

### Validation

Prefer temporal/out-of-sample validation rather than random train/test
splits where inappropriate.

### Calibration

Especially important for probability models such as xG and win
probability.

### Interpretation

Explain what the result means tactically or substantively.

### Critical thinking

Discuss where the model fails and what information is missing.

### Reproducibility

Clean repository, reusable code, documented environment and data
provenance.

### Visualization

Clear figures that communicate sporting behaviour rather than merely ML
metrics.

------------------------------------------------------------------------

## 11. Three most important achievements statement

ETH requests a publication list plus a statement describing the
candidate's **three most important achievements**.

Do not automatically choose the three highest-profile publications.

A potentially stronger combination for this position:

### Achievement 1: Infectious-disease modelling and inference

Show ability to develop mathematical models that answer empirical
questions.

Possible material:

-   COVID-19 intervention modelling;
-   Bayesian calibration;
-   uncertainty quantification;
-   identifiability;
-   HPV transmission/vaccination modelling;
-   variant dynamics.

Purpose: demonstrate mathematical/statistical research maturity.

### Achievement 2: Network methods and scientific software

Focus on:

-   `temporal_networks`;
-   temporal network analysis;
-   transportation networks;
-   graph ML/ST-GAT where appropriate;
-   independent computational work.

Purpose: establish direct methodological alignment with the Social
Networks Lab.

### Achievement 3: Independent sports analytics portfolio

Focus on:

-   NHL event data;
-   expected goals;
-   calibration;
-   game-state analysis;
-   GP regression;
-   improved network/event-sequence project if completed.

Purpose: prove genuine sports-analytics motivation.

This third achievement is useful precisely because it was
**self-initiated**. Nobody required Adriana to work on sports analytics.

------------------------------------------------------------------------

## 12. CV strategy for ETH

For this application, the CV should probably differ from the
infectious-disease postdoc CV.

Bring forward:

-   network science;
-   machine learning;
-   scientific computing;
-   sports analytics;
-   software;
-   teaching.

Consider a section such as:

**Selected Computational & Sports Analytics Projects**

Potential entries:

-   NHL Expected Goals and Model Calibration
-   Temporal Modelling of NHL Game-State Effects
-   `temporal_networks`
-   ST-GAT Epidemic/Transportation Network Surrogate Models
-   upgraded sports-network project

Do not bury hockey projects under "Other Projects."

------------------------------------------------------------------------

## 13. Cover-letter strategy

The letter must answer two questions:

### Why are you suitable?

Because of the combination of:

-   mathematics/statistics;
-   networks;
-   temporal modelling;
-   graph ML;
-   scientific software;
-   empirical modelling;
-   teaching;
-   independent sports analytics.

### Why do you actually want THIS position?

Because it brings together two strands that have increasingly converged:

1.  professional research in network/temporal/computational modelling;
2.  independently pursued sports analytics.

The letter should avoid sounding like:

> I have transferable skills and would be happy to apply them to
> football.

Instead:

> I have deliberately begun exploring sports analytics and want it to
> become a serious component of my research agenda. ETH's combination of
> network data science, methodological development, substantive
> interpretation and access to professional football makes this a
> particularly compelling environment in which to do that.

------------------------------------------------------------------------

## 14. Potential research identity

One possible longer-term research identity emerging from this position
is:

> **Network and spatiotemporal data science for complex dynamical
> systems, with applications to sports and population dynamics.**

This would allow Adriana to retain the strongest parts of her existing
methodological background without remaining exclusively an
infectious-disease modeller.

Potential future research questions could involve:

-   dynamic interaction networks;
-   event sequences;
-   spatial-temporal dependence;
-   tactical state transitions;
-   uncertainty-aware prediction;
-   graph representation learning;
-   network evolution;
-   interpretable sports models.

------------------------------------------------------------------------

## 15. Immediate next steps

1.  **Do not start coding immediately.**
2.  Inspect available NHL data and determine whether passing/possession
    interactions can realistically be reconstructed.
3.  Inspect the current `Expected_Goals_Hockey` repository and identify
    what can be reused.
4.  Define one precise research question.
5.  Design validation before choosing increasingly complicated models.
6.  Build the project as reproducible research rather than a collection
    of notebooks.
7.  Aim to have the core analysis finished well before the 30 November
    ETH deadline.
8.  Update README, figures and documentation.
9.  Add the project prominently to the ETH CV.
10. Use the finished project in the suitability/career-goals letter and
    three-achievements statement.

------------------------------------------------------------------------

## 16. Working principle

**Do not build a soccer project merely to prove interest in soccer.**

A polished hockey project that genuinely demonstrates:

-   sports knowledge;
-   curiosity;
-   network thinking;
-   temporal modelling;
-   rigorous statistics;
-   critical interpretation;
-   reproducible computation

is more persuasive than a rushed soccer project manufactured for an
application.

The ultimate application story is:

> I did not discover sports analytics when I saw this vacancy. I was
> already doing it. ETH is where I want to take that interest seriously.
