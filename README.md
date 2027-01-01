# mixture-screening-lab

When a surrogate trained on measured solubilities of drugs in solvent mixtures is asked about a drug it has never seen, how far can its ranking of formulations be trusted, and how many measurements on the new drug does a surrogate-guided search save compared with choosing formulations at random?

The study uses one public table, five models and four experiments (E0 to E3). The protocol and the claims below were committed before any experiment ran. Results are added in later commits; a change to the protocol after results were visible would be listed under "Changes to the protocol" (none so far).

## Protocol

### Data

The table is the drug solubility task of CheMixHub (Rajaonson et al. 2025), pinned at commit `356c16b99e38b56a91b5219d33db410fc372d538` of `github.com/chemcognition-lab/chemixhub`: `processed_DrugSolubilityData.csv` and `compounds.csv` from `datasets/drug-solubility/processed_data`, checked by sha256 in `scripts/fetch_data.py`. The measurements were compiled from the literature by Bao et al. (2024). The data licence is CC BY 4.0 and the benchmark code is MIT (see the licence line at the end for the citation).

- A row is one formulation: one drug, one or two solvents with mole fractions that sum to 1, and one temperature. The label `y` is the column `value`. The source study calls it LogS with S in g/100 g; the unit column of the CSV says g/L and the CheMixHub paper writes ln(S). I did not find the base of the logarithm in the parts of these sources that I read, so errors are reported in the units of the column and are never converted.
- The id and fraction columns are text lists. A row whose fraction list is shorter than its id list lost a zero entry when the lists were built. For those rows both fractions are taken from the raw table of the same commit (`raw_data/DrugSolubilityData.csv`, columns `comp_1` and `comp_2`, divided by 100), and the data check compares the fractions of all other rows with the raw table.
- The drug mole fraction column is 1.0 in every row and is not used. A solvent with zero fraction stays in the id list, so that a pure-solvent row stays inside its series, and carries zero weight.
- Solvent system: the sorted tuple of the listed solvent ids. Formulation key: drug, solvents with a positive fraction and their mole fractions (6 decimals), temperature (2 decimals).
- The data check (`results/data_check.json`) reports the rows whose mole fractions do not sum to 1 within 1e-6, the rows that list a compound twice, the rows with a short fraction list and the counts used below.

### Features

A formulation is described by the drug, the solvents with their mole fractions and the temperature.

- Drug: Morgan count fingerprint (radius 2, 1024 bits, RDKit) and five RDKit descriptors: MolLogP, TPSA, MolWt, NumHDonors, NumHAcceptors.
- Solvents: the mole-fraction-weighted mean of the solvent fingerprints and of the same five descriptors.
- Temperature and the number of solvents with a positive fraction.
- Fingerprint bits that are set in fewer than 3 of the training compounds of their role (drug or solvent) are dropped. The rule uses training rows only and no labels.

The features do not depend on the order of the solvents (a test shuffles it), and a two-solvent example is computed by hand in a test.

### Models

All models use these features; the Deep Sets network uses their per-component form.

| Model | What it predicts | Hyper-parameters chosen on the inner validation set |
| --- | --- | --- |
| global mean | mean of the training labels | none |
| drug mean | mean of the training labels of the drug; a drug that is not in the training rows gets the global mean | none |
| ridge | linear model on standardized features | alpha in 1, 10, 100, 1000, 10000 |
| HGB | scikit-learn `HistGradientBoostingRegressor`, learning rate 0.1, `l2_regularization` 1.0, `min_samples_leaf` 20 | `max_leaf_nodes` in 15, 63; number of iterations up to 150 |
| Deep Sets | ensemble of 5 networks | weight decay in 1e-5, 1e-3; number of epochs up to 40 |

Deep Sets network: a drug encoder and a solvent encoder, each Linear(input, 64), ReLU, Linear(64, 32). They act on the log1p fingerprint counts and the standardized descriptors of one compound. The solvent embedding is the sum over solvents of mole fraction times encoder output (the Zaheer et al. 2017 form). A head Linear(66, 64), ReLU, Linear(64, 1) takes the two embeddings, the standardized temperature and the standardized number of solvents. Training uses squared error on standardized labels, Adam with learning rate 0.002 and batch size 1024, and every member has its own initialization and its own shuffling. The prediction is the mean of the members and the uncertainty is their standard deviation (divisor n).

Hyper-parameters are chosen only inside the training part of a fold. An inner validation set is cut from it: 20 percent of the rows for the random split, whole groups adding up to about 20 percent of the rows for the grouped splits. The grid above is scored by RMSE on that set, and the chosen setting is refit on the whole training part.

### E0: what can be predicted at all

The variance of the label is split with the law of total variance into four parts, given as fractions of $\mathrm{Var}(y)$. The parts are: between drugs, between solvent systems of one drug, between compositions of one drug and solvent system, and within a formulation (temperature and repeated entries). A hand-made table with known parts checks the code in a test.

### E1: splits

- Random split by measurement, 5 folds.
- Split by drug: groups are drugs, so the test drugs are new.
- Split by solvent system: groups are solvent systems, so the test mixtures are new combinations of compounds that occur elsewhere.
- Check split by drug and solvent system together (the grouping used by the source study), HGB only, to compare with the holdout error that the source study reports.

Every split is repeated 3 times with seeds 0, 1 and 2, which change the fold assignment and the training randomness. For grouped splits the groups are shuffled with the seed and the shuffled list is cut into 5 parts with about equal row counts; a test asserts that no group occurs on both sides. Metrics on the pooled out-of-fold predictions of each repetition: RMSE, MAE, Spearman rho over all rows, and the mean over drugs of the Spearman rho inside a drug. Reported as the mean and standard deviation over the 3 repetitions. The per-fold MAE (mean and standard deviation over folds) is kept for the comparison with the published table.

Paired differences (drug minus random, solvent system minus random, and model against model) are averaged over the repetitions and get a 95 percent percentile interval from 1000 bootstrap resamples of the drugs (not of the rows). Spearman uses weighted mid-ranks, so the resample only changes the weights.

Two diagnostics of the random split: the share of test rows that have a training row with the same formulation key apart from the temperature, and the MAE of predicting such a row by the training row nearest in temperature.

### E2: screening campaigns

- Drugs with at least 30 measurements take part (the threshold is fixed here). Each one is held out entirely and the models are trained on the other drugs (leave one drug out).
- Candidates: the distinct formulation keys of the drug; a key that occurs more than once gets the mean of its labels. The label of a candidate is revealed when the candidate is chosen.
- Base model: 3 seeds of a 5-member Deep Sets ensemble, weight decay 1e-4 fixed in advance. The number of epochs is chosen per seed on whole validation drugs (10 percent of the training drugs), then the model is refit on all training drugs.
- Online correction, refit after every batch on the revealed candidates: the residual $y - \mu$ (the ensemble mean $\mu$) is regressed on the temperature, the mean solvent MolLogP and the mean solvent TPSA (standardized with the training rows) by ridge with penalty 1.0 and an unpenalized intercept, so the intercept is the mean residual. The uncertainty is not corrected.
- Strategies: random; surrogate greedy (highest corrected mean); surrogate upper confidence bound (corrected mean plus 1.0 times the ensemble standard deviation; the 1.0 is fixed here). Three controls that are not part of the claims: greedy with the uncorrected base model, the online correction alone (random first batch, prior mean 0), and the highest temperature first.
- Budgets 5, 10, 20 and 40 measurements, picked in batches of 5. A budget $B$ is evaluated only for drugs with at least $2B$ candidates, and the number of drugs is reported.
- Metrics after $B$ picks, with $N$ candidates and $K=\lceil 0.1N\rceil$: the best value found divided by the best value of the drug after a min-max scaling of the labels of the drug to [0, 1] (so 1 means the best candidate was found); the hit (at least one of the $K$ best candidates was picked); the recall of the $K$ best candidates. The $K$ best are taken by label, ties by row order.
- Exact random baseline: $P(\text{hit}) = 1 - \binom{N-K}{B}/\binom{N}{B}$ and $E[\text{recall}] = B/N$; the expected scaled best value follows from the order statistics of the labels. A test compares all three with brute-force enumeration on a tiny case. The random strategy is also simulated with the 3 seeds as a check.
- Equivalent random budget: $B_{eq} = \text{recall} \times N$, the number of random measurements with the same expected recall.
- Ranking trust: the Spearman rho inside the drug between the base ensemble mean and the labels of all candidates, before any label is revealed.
- Reported per strategy: the mean over drugs (each drug averaged over the 3 seeds) with a 95 percent bootstrap interval over drugs, and the paired difference to the exact random baseline with its interval.

### E3: label quality

- Duplicates: groups of rows with the same formulation key and different labels, the rows they touch, and the spread of the labels inside the groups.
- Stereochemistry: pairs of drugs whose structures are the same once stereo marks are removed, and the rows they touch. The same count after removing counter-ions.
- Noise floors: the pooled standard deviation inside duplicate groups, and the scatter of the points of one formulation around a quadratic curve in temperature (formulations with at least 5 temperatures). The share of the model error that each floor could explain is its variance divided by the MSE of the model.

### Compute

CPU only, at most 1.2 GB resident per process, 4 torch threads, runs saved so that a stopped run resumes. Each timing is recorded with the load average of the machine.

## Method notes

Each claim below has its source, the form in which it is tested and what counts as a failure. The thresholds are my choices, fixed before the runs, and are not taken from a source.

1. Random splits look better than what a new compound gets. The pinned dataset files carry no sentence about splits: the metadata file (`processed_data/croissant.json`) describes the columns and the licence, and the datasets README is generic. The nearest published statements are the reason that Bao et al. (2024) give for their grouped split, "to ensure that the same solute-binary solvent systems measured at different solvent ratios or temperatures were not repeated across the training and test sets", and the call of Rajaonson et al. (2025, Section 5) for "rigorous evaluation beyond simple random splits". Form tested: for every model except the constant ones, RMSE on the drug split minus RMSE on the random split, with the bootstrap interval over drugs. The claim holds for a model if the interval lies above 0. It fails for this study if the interval of the model with the lowest drug-split RMSE contains 0. The mechanism is supported if more than half of the random-split test rows have a training row with the same formulation key apart from the temperature.
2. Published numbers on the random split. Rajaonson et al. (2025, arXiv 2506.12231v2) report in Table 2 the MAE on 5-fold random splits (70/10/20 train, validation, test) of tuned models. Two rows of the drug solubility column could be read: 0.087 ± 0.006 (graph network with attention) and 0.065 ± 0.005 (graph network with Deep Sets), under the column header ln(S). The other rows of the table could not be read. The comparison is with my per-fold MAE on the random split. The setups differ (molecule encoders, tuning budget, 80 instead of 70 percent of the rows for training, my own folds, unknown logarithm base), so the comparison is of orders of magnitude. The published level is reproduced if the best of my models has a random-split MAE of at most 0.13, twice the smaller published value; otherwise I say that it is not reproduced.
3. Published holdout error on grouped data. Bao et al. (2024) report a mean absolute error of 0.33 in LogS on their holdout set, for LightGBM and XGBoost, with a 75/25 split grouped by drug and solvent system. The check split with HGB is compared with it. I call the two compatible if my MAE is within 0.15 of 0.33. Their features (MACCS keys, RDKit descriptors and melting points), tuning and single split differ from mine.
4. Ranking on a new drug. The ranking is called usable if the median over drugs of the within-drug Spearman rho of the base ensemble is at least 0.5. The threshold is a choice.
5. Surrogate-guided search saves measurements. For the greedy and the UCB strategy, at budgets 10, 20 and 40, the paired difference of the recall to the exact random recall $B/N$ with its interval over drugs. The strategy saves measurements at a budget if the interval lies above 0. The claim fails for a strategy if its interval contains 0 at budgets 20 and 40. The equivalent random budget says how many.

Method references that are used but not tested: Morgan fingerprints (Rogers and Hahn 2010, abstract read), the Deep Sets form (Zaheer et al. 2017, abstract read: the main theorem characterizes permutation invariant functions), and early-recognition metrics. Truchon and Bayly (2007, abstract read) show that the enrichment factor "is not sensitive to ranking performance before and after the cutoff"; the recall after $B$ picks used here has the same limit, because it ignores the order of the picks. The bodies of Truchon and Bayly (2007) and of Wu et al. (2018, MoleculeNet) were not read.
