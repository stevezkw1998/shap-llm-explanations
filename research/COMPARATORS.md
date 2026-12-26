# Comparing one-coordinate probability targets with region search

This review concerns the query in [the sklearn replay](SKLEARN.md). We checked
the published methods and the public implementations at the pinned revisions
below. No upstream code is bundled or represented as having run in our timing
study.

Two models can agree on the predicted class throughout a region while their
probabilities differ. For example, class-1 scores 0.51 and 0.61 are both wins
under a majority rule, but only the latter satisfies a 0.60 target. A class
flip therefore cannot serve as the reference answer here. A numerical match
also needs the same fixed features, closed bounds, equality convention, input
precision, nearest-distance objective and treatment of infeasibility.

| Method | What matches | What would have to change |
| --- | --- | --- |
| [Counterfactual Maps, Khouna, Ferry & Vidal, NeurIPS 2026, v3](https://arxiv.org/abs/2602.09128v3) | Search for the nearest projected target region under a norm after global preprocessing. The paper covers exact search. The [released generator](https://github.com/vidalt/CF-Maps/blob/b15e0512e4fa7997d9f8b55aa6dae3768f25d26b/cfmaps/cfgenerator/cfmaps.py#L29-L72) exposes complete extraction and a budgeted mode, with [L1 bounds](https://github.com/vidalt/CF-Maps/blob/b15e0512e4fa7997d9f8b55aa6dae3768f25d26b/cfmaps/cfgenerator/cfmaps.py#L330-L373). | Its public query takes a desired class. The extraction bounds are model-level. One would need probability-aware regions, a query-specific fixed-coordinate slice, float32 projection and a completeness check for empty results. Passing precomputed custom rectangles would put that work on the caller. |
| [FACET, VanNostrand et al., SIGMOD 2024](https://doi.org/10.1145/3626729) | Indexed robust regions, weighted distances and [box constraints in bit-vector search](https://github.com/PeterVanNostrand/FACET/blob/70d981fcae021d68cbec848bb87f813fc7ed942c/explainers/facet.py#L855-L923) are relevant to fixed coordinates. | The binary query targets the opposite class. [Soft voting](https://github.com/PeterVanNostrand/FACET/blob/70d981fcae021d68cbec848bb87f813fc7ed942c/explainers/facet.py#L490-L555) constructs majority regions. Its [boundary handling](https://github.com/PeterVanNostrand/FACET/blob/70d981fcae021d68cbec848bb87f813fc7ed942c/explainers/facet.py#L700-L744) uses tolerances. An index miss alone would not establish exhaustive infeasibility for our target. |
| [OCEAN, Parmentier & Vidal, ICML 2021](https://proceedings.mlr.press/v139/parmentier21a.html) | A flexible optimization formulation can express restrictions on features and leaf scores. The [current CP interface](https://github.com/vidalt/OCEAN/blob/48b103f495b252ae6d37f923e46e604de603cab4/ocean/cp/_explainer.py#L149-L216) supports fixed features. Its [XGBoost parser](https://github.com/vidalt/OCEAN/blob/48b103f495b252ae6d37f923e46e604de603cab4/ocean/tree/_parse_xgb.py#L33-L56) already handles strict comparisons via float32 predecessors. | The exposed target is a class. [CP](https://github.com/vidalt/OCEAN/blob/48b103f495b252ae6d37f923e46e604de603cab4/ocean/cp/_model.py#L193-L218) and [MIP](https://github.com/vidalt/OCEAN/blob/48b103f495b252ae6d37f923e46e604de603cab4/ocean/mip/_model.py#L261-L286) enforce pairwise score dominance. Direct probability constraints, exact numerical semantics and validation of solver status would require an adaptation. The [integer score scaling](https://github.com/vidalt/OCEAN/blob/48b103f495b252ae6d37f923e46e604de603cab4/ocean/cp/_managers/_tree.py#L216-L271) also matters near a threshold. |

These interfaces do not directly expose a matched end-to-end operation. This
is a limitation of the comparison, not a limitation on what the underlying
algorithms could express. We therefore report no head-to-head runtime,
ranking or novelty claim. A future adaptation should count extraction or
solver setup, keep the entire objective fixed and report timeouts separately
from proven empty sets.

The score function of one edited feature is closely related to
[individual conditional expectation](https://doi.org/10.1080/10618600.2014.907095).
A finite grid can skip a narrow cell. Our reference tests the split itself,
its adjacent representable values, the bounds and the original value when
in range. The paired compiled baselines use exact cells, including
infeasible queries. This geometric observation and the use of tree regions
are established techniques.
