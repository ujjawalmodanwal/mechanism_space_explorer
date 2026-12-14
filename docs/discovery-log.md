# Discovery log: MD settings, checks and fixes

This file records how the reaction candidates were found: every MD
run, every check run on the results, every fault the checks exposed,
and what each fix changed. Section 7 does the same for refinement.
It is written for the report; PLAN.md section 11 holds the same
findings as risks and decisions.

All MD and metadynamics runs finished on 2026-11-18. Everything after
that is analysis of the saved trajectories, which are never edited.

## 1. MD runs

Engine: xtb 6.7.1, GFN2-xTB. Each replicate starts from a frame of an
unbiased equilibration (100 ps at the bath temperature, inside the
wall, after an xtb optimization of the start structure), then runs
10 ps of RMSD metadynamics.

| Setting | Value | Why |
|---|---|---|
| Bath | 300 K (600 K in the sweep only) | Zhang, Xu, Lan, JCTC 2023 (HCHO + NH3) |
| Step, dump | 0.5 fs, 5 fs | no SHAKE in biased runs; events need < 10 fs |
| Bias | RMSD metadynamics, alp 0.7 bohr^-2, save 1 | Zhang 2023; Grimme 2019 |
| Push (kpush) | per atom x atoms, scanned | Grimme's 0.02 x N rule, then the sweep |
| Wall | logfermi sphere, xtb defaults (6000 K, beta 10 bohr^-1) | Zhang 2023 |
| Wall radius | hcho_nh3 4.3 A, hcooh 4.3 A, hcooh_h2o 4.8 A, cpd_ma 6.5 A | Zhang's 4.3 A, scaled by mass at equal density |
| Replicates | 50 per group | |

Runs, all at 10 ps:

| System | Sweep groups | Production | Biased runs |
|---|---|---|---|
| hcho_nh3 | 300 K and 600 K x 0.015-0.035 per atom, 1 group | 300 K, 0.03 and 0.035, 6 groups | 1000 |
| hcooh (trans and cis starts) | same | same | 1000 |
| hcooh_h2o | same | same | 1000 |
| cpd_ma (endo and exo starts) | 300 K x 0.01-0.04, 1 group | from the sweep: 0.01, 0.015, 0.02 | 350 |

Production groups 1-4 are the main runs and 5-6 the check runs
(section 3.1). Wall times on 10 cores, one xtb thread per run:
production 13-34 min per system; cpd_ma 1.9 h over its two sweeps.

## 2. Faults found and fixed

In the order found. "Rerun" means the MD was run again; "re-analyzed"
means only event detection and freezing were redone.

| # | Fault | Found by | Fix | Effect |
|---|---|---|---|---|
| F1 | xtb reads the wall radius in bohr; we wrote Angstrom, so "4.0" was a 2.12 A wall | reading xtb's input rules | `wall_block` converts to bohr | all earlier data archived; all MD rerun |
| F2 | `xtb --opt` crashes in some builds (Fortran format error, optimizer.f90:852) | failed start optimizations | `$opt engine=lbfgs` | start structures optimize |
| F3 | every group started from the same equilibration frames | identical group results | seeded random frame draw, seed per group | group 1 rerun at production settings |
| F4 | group overlap compared atom-numbered SMILES, which differ between runs | overlap 0 for identical reactions | compare unordered state pairs | overlap values valid |
| F5 | H-H cutoff 0.744 A (ASE 0.31 A x 1.2) below xTB's H2 bond, 0.777 A: H2 read as two H atoms | decarboxylation never found | H radius 0.37 A, scaled like the others | re-analyzed; hcooh now finds HCOOH -> CO2 + H2 68 times |
| F6 | xtb keeps integrating after a failed MD step, writing energy 0 and zero forces; atoms fly apart, read as atomization | bond-cutoff audit (3.2) | trajectories cut at the first zero-energy frame; sweep CSV counts `xtb_failed_replicates` | re-analyzed; see table below |
| F7 | event endpoints taken at the crossing; the "before" frame sits on the barrier and relaxes to the product, so the check rejects the event | product census (3.3) | endpoints taken 50 fs into each stable run, in its own state | re-analyzed; cpd_ma at 0.01 had 18 of 21 events rejected; after the fix its reactions kept went 3 -> 7 and the MD's exo Diels-Alder adduct appears |
| F8 | a matched literature pair replaced an MD pair | reviewing the literature code | MD-found literature reactions get only a label | see section 4 |

F6, runs broken by xtb and sampling kept after the cut (300 K):

| System | 0.025 | 0.03 | 0.035 |
|---|---|---|---|
| hcho_nh3 | 3/50 | 44/300 (94% kept) | 186/300 (71% kept) |
| hcooh | 0/50 | 28/300 (96%) | 56/300 (87%) |
| hcooh_h2o | 0/50 | 15/300 (98%) | 102/300 (86%) |
| cpd_ma | 39/50 (49%) | 46/50 (33%) | 47/50 (21%) |

cpd_ma at 0.01, 0.015 and 0.02: 0, 2 and 26 of 50 broken. A single
point on the frame where xtb broke converges in 14 SCF cycles, so the
fault is inside xtb's MD step, not the geometry; atoms had been thrown
about 1.2 A past the wall just before. Most runs break after 5 ps.

Consequence: the first sweep's agreement with Zhang's 12% reactive
runs (HCHO + NH3, 0.20 Eh) came from broken runs. After F5-F7 that
push gives no reactive run in 50. We cannot tell from the paper
whether its count screened out such runs.

## 3. Checks

### 3.1 Main versus check groups

Do 100 independent runs (other start frames and seeds) find what the
200 main runs found? Production, both pushes together:

| System | Main reactions seen 2+ times | Also in check | Single-event reactions not shared |
|---|---|---|---|
| hcho_nh3 | 2 | 2 | 8 |
| hcooh | 3 | 2 | 2 |
| hcooh_h2o | 5 | 4 | 4 |

The main channels agree in both (hcooh decarboxylation 44 main / 24
check, dehydration 17 / 8); the two misses were seen 3-4 times in the
main runs, near chance (a reaction seen 4 times in 200 runs has about
a 1 in 8 chance of not appearing in 100). Rare reactions are not
converged: each 100 runs add 1-3. The production sets use all 600
runs. Numbers after F5-F7; results in
`data/<system>/checks/group_comparison.csv`. Script:
`scripts/checks/compare_groups.py`.

### 3.2 Bond-cutoff audit

Events in all 600 hcho_nh3 production runs at three cutoffs (bond if
distance < scale x sum of covalent radii), graph only:

| Scale | Events | With 2+ radicals |
|---|---|---|
| 1.1 | 595 | 58% |
| 1.2 (used) | 488 | 80% |
| 1.3 | 458 | 72% |

1.1 adds flicker (H leaving formaldehyde and returning, 65 + 43
times); 1.3 changes little. The kept reactions are the same at all
three, so the cutoff is not why reactions are missing. The commonest
rejected event, the whole box into atoms (138), exposed F6. Run before
F6 and F7. Script: `scripts/checks/bond_audit.py`.

### 3.3 Product census

Independent of the event finder: one frame per ps of every run
(stopping at xtb breaks) is optimized with GFN2-xTB and its molecules
listed, then compared with every frozen set. About 18,000
optimizations, 3 minutes. Before F7:

- hcho_nh3, hcooh, hcooh_h2o: the frozen sets held every molecule
  except radicals (rejected by design) and molecules seen in one run
  (HCN, HNC, HNCO, a nitrone). Methanimine from aminomethanol never
  appears.
- cpd_ma: a Diels-Alder norbornene adduct in one run (0.01, rep_18,
  from 130 fs to the end) that no frozen set held. This exposed F7.

After F5-F7 (final sets): hcho_nh3, hcooh and hcooh_h2o hold every
molecule seen in two or more runs except two carbenes, aminohydroxy-
carbene and dihydroxycarbene (2 runs each). cpd_ma (census over all
350 runs, sets from 0.01-0.02 only): both Diels-Alder adducts are in
the final set; the molecules it lacks are radicals (C4H3O3, C5H5,
C2H3, C3HO; rejected by design) and products of the 0.025-0.04 runs,
which the production set does not use. Results in
`data/<system>/checks/census.csv`. Script: `scripts/checks/census.py`.

### 3.4 Endpoint mismatches in cpd_ma

After F7, cpd_ma still rejects 58 of its 111 production events because
an optimized end changes identity. Classified (30 after-ends, 28
before-ends): almost all are loose maleic anhydride-cyclopentadiene
contacts that count as bonded in the hot MD (C9H8O3 keys 4569, 9dec,
b612) and fall apart into the two molecules when optimized, and
distorted cyclopentadienes that relax to the normal one. These are
correct rejections: the MD state is not a minimum. None is a
Diels-Alder adduct.

## 4. Literature reactions

Rule (decided 2026-11-18): a literature reaction whose two states the
MD already joined only gets `literature_name` on that MD reaction. One
the MD missed is added as a hand-built reaction with
`source=literature`, and reported apart from MD discoveries.

| System | Reaction | MD found it? |
|---|---|---|
| hcooh | decarboxylation, HCOOH -> CO2 + H2 | yes, after F5 (labelled) |
| hcooh_h2o | water-assisted decarboxylation | yes, after F5 (labelled) |
| hcho_nh3 | aminomethanol -> CH2=NH + H2O | no: hand-built from the MD's own aminomethanol |
| cpd_ma | endo Diels-Alder | no: hand-built |
| cpd_ma | exo Diels-Alder | yes, after F7: 1 event at 0.01 (labelled; face checked, carbonyl carbons 2.75 A from the CH2) |

Hand-built geometries: `systems/*/lit_*.xyz`, same atom order as the
start file; Diels-Alder adducts made by an xtb optimization with the
two new C-C bonds held at 1.56 A, then a free one, and checked for
face (endo: carbonyl carbons 2.71 A from the C=C, 3.51 A from the CH2).

## 5. Known limits, later work

- The MD misses reactions that need a set approach or come second:
  aminomethanol dehydration (about 55 kcal/mol, after addition in the
  same run) and, at most pushes, the Diels-Alder. Later: runs started
  from the intermediates, then keep a flagged reaction only if the MD
  still misses it.
- Rare reactions are not converged (3.1).
- Events with two or more radicals are rejected because closed-shell
  engines cannot treat them; most of hcho_nh3's activity is of this
  kind.
- The census should become an `nrnet` check run after every freeze.

## 6. Final candidate sets

Frozen 2026-11-18 after F5-F7, in `candidates/<system>/` (format:
README). These are what every engine refines.

| System | Runs | Events | Reactions (MD + hand-built) | Molecules | Rejected: 2+ radicals / mismatch |
|---|---|---|---|---|---|
| hcho_nh3 | 600 (0.03, 0.035) | 173 | 13 (12 + 1) | 15 | 153 / 0 |
| hcooh | 600 (0.03, 0.035) | 652 | 4 (4 + 0) | 8 | 554 / 0 |
| hcooh_h2o | 600 (0.03, 0.035) | 184 | 10 (10 + 0) | 11 | 128 / 0 |
| cpd_ma | 150 (0.01, 0.015, 0.02) | 111 | 38 (37 + 1) | 44 | 4 / 58 |

Main reactions, events in brackets:

- hcho_nh3: HCHO + NH3 -> aminomethanol (7), -> CO + H2 + NH3 (3);
  hydroxycarbene + NH3 -> aminomethanol (1); HCHO + NH3 -> CH2=NH +
  H2O directly (1); hand-built aminomethanol -> CH2=NH + H2O.
- hcooh: decarboxylation (68), dehydration (25), two radical steps.
- hcooh_h2o: dehydration (21), water-assisted dehydration (3; the
  water is among the reacting molecules), orthoformic acid HC(OH)3
  (11), decarboxylation beside a bystander water (10), water-assisted
  decarboxylation (1, labelled; see F12 in 7.3), carbonic acid + H2
  (3).
- cpd_ma: the commonest product (12) is not a Diels-Alder adduct but a
  one-bond zwitterion, a maleic anhydride carbonyl O bonded to a
  cyclopentadiene C; likely an xTB artefact, which refinement with the
  other engines will test. Also a [2+2] adduct, ring-opened and
  CO2-loss products, the exo Diels-Alder adduct (1), and the
  hand-built endo one. cpd_ma's production push was chosen from the
  sweep, not run separately: 0.01-0.02, where few runs break.

## 7. Refinement

Each engine refines the four frozen sets with `nrnet refine`.
`scripts/checks/refine_summary.py` writes one row per reaction and
ranking temperature to `data/<system>/checks/refine_<engine>.csv`:
status, route, imaginary frequency, forward and reverse barriers and
dG_rxn in kcal/mol, using the network's rule (G_TS minus the G of the
reacting molecules only).

### 7.1 Faults found and fixed

Numbering continues from section 2. The first xTB pass (2026-11-19)
ran at 2 threads per system, the resume at 4; its results are in
`~/mse-archive-2026-11-18/refine_xtb_mixed_threads/`.

| # | Fault | Found by | Fix | Effect |
|---|---|---|---|---|
| F9 | Sella raises `RuntimeError` ("Geometry update ODE is taking too long to converge!") when its internal-coordinate step will not solve; the error stopped the whole refine | hcooh_h2o and cpd_ma refines crashed (cpd_ma after 2.8 h, 24 of 38 reactions) | `saddle_step` records the attempt as `saddle_not_converged` with Sella's message and moves to the next pair; engine failures (`CalculationFailed`) still pass through | both runs finished; one cpd_ma reaction records this status |
| F10 | tblite's default of 250 SCF cycles is too few on stretched geometries | 16 of 65 reactions ended `engine_error` (hcho_nh3 6, hcooh_h2o 2, cpd_ma 8) | `max_iterations: 1000` for xtb in `configs/engines.yaml`; converged results are unchanged | retry of the 16: 9 now end on a real search status (5 endpoint_mismatch, 4 wrong_imaginary_count), none confirmed; 7 still fail at 1000 cycles. Stronger mixer damping (0.1) was tried on 4 and rejected: it lands on different SCF solutions (R007 confirmed -> endpoint_mismatch) |
| F11 | the thread count changes outcomes on borderline geometries | R002 and R007 gave different statuses in a 1-thread probe and the 2-thread run | xTB refines run with `OMP_NUM_THREADS=1`; all four sets rerun from scratch | see the table below; 1 thread is also 5x faster on these molecules |

F11, two hcho_nh3 reactions repeated at each thread count (1000 SCF
cycles). Each status repeated exactly at a fixed count:

| Threads | R002 | R007 | R007 wall time |
|---|---|---|---|
| 1 (twice) | endpoint_mismatch | confirmed | 2.3 s |
| 2 (twice) | engine_error (SCF) | endpoint_mismatch | 10.6-11.9 s |
| 4 | endpoint_mismatch | confirmed | 11.1 s |

### 7.2 xTB results (1 thread, 1000 SCF cycles)

Rerun from scratch on 2026-11-19, all four systems in parallel, one
thread each. Molecules: every one is a true minimum except one cpd_ma
species that relaxes into another (`endpoint_changed`).

| System | Reactions | Confirmed | Barrierless | Endpoint mismatch | Wrong imaginary count | Endpoint changed | SCF failure | Wall time |
|---|---|---|---|---|---|---|---|---|
| hcho_nh3 | 13 | 4 | 1 | 5 | 1 | 1 | 1 | 12 s |
| hcooh | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 105 s |
| hcooh_h2o | 10 | 6 | 0 | 2 | 0 | 0 | 2 | 116 s |
| cpd_ma | 38 | 7 | 4 | 8 | 11 | 3 | 5 | 3.4 h |

SCF failures left at 1000 cycles: hcho_nh3 R008; hcooh_h2o R004
(water-assisted dehydration, 3 events) and R006 (HCOOH + H2O ->
carbonic acid + H2); cpd_ma R007, R014, R028, R029, R034.

Free-energy barriers against the literature (kcal/mol):

| System | Reaction | xTB dG_act | Literature |
|---|---|---|---|
| hcho_nh3, 298 K | HCHO + NH3 -> aminomethanol (R004) | 26.4 | 34; 31.4 (Zhang, B3LYP-D3/def2-SVP) |
| hcho_nh3, 298 K | aminomethanol dehydration (R013) | 60.8 | 55.0-55.9 (230-234 kJ/mol) |
| hcooh, 1000 K | decarboxylation (R001) | 93.6, see 7.3 | similar to dehydration |
| hcooh, 1000 K | dehydration (R002) | 74.7 | dominant in gas phase |
| cpd_ma, 298 K | Diels-Alder endo (R038) / exo (R008) | 8.0 / 10.3, endo by 2.3 | endo by 2.2 |

The literature values may be energies or enthalpies, not free
energies at these temperatures; sources are still to add.

### 7.3 First confirmed saddle, and an assisted-reaction label

Both found in the 1-thread results of 7.2 and decided on 2026-11-19
(PLAN D16, D17). The 7.2 results are archived in
`~/mse-archive-2026-11-18/refine_xtb_first_confirmed/`.

- **The search kept the first confirmed pair, not the lowest saddle.**
  hcooh R001 (decarboxylation) has two confirmed saddles joining the
  same ends. Pair 1: -2393 cm^-1, dE_act 65.0, dG_act 64.9 (the
  four-centre H2 elimination; first xTB pass, where pair 0 hit the
  250-cycle cap). Pair 0: -310 cm^-1, dE_act 115.6, dG_act 93.6 (the
  1-thread rerun, where pair 0 converges). Which saddle is kept decides
  whether decarboxylation or dehydration (74.7) is the faster channel.
  Fix (D16): every attempt runs and the record keeps the lowest-G
  confirmed saddle; `attempt_ts_energy_ev` keeps each confirmed
  attempt's energy. Under the new rule all three hcooh R001 pairs
  confirm: pairs 1 and 2 the same -2393 cm^-1 saddle, pair 0 one
  43.6 kcal/mol higher in energy; pair 1 is kept (dG_act 64.9).
- **A barrierless band first beat a confirmed saddle (fixed the same
  day).** The first version of D16 let a barrierless attempt win. On
  hcooh_h2o R003 (dehydration), pair 0 confirmed a saddle at dG_act
  74.7, but pair 2's product end had relaxed to a structure 56.6
  kcal/mol above its reactant end (separated CO + H2O lie at dG_rxn
  +19.5), its band rose steadily to that end, and the step read as
  barrierless; the clamp rule would then have set the barrier to 19.5.
  Fix: a confirmed saddle beats a barrierless band, and a barrierless
  attempt no longer ends the search. The run with the faulty rule was
  stopped and all four sets rerun.
- **F12: an assisted reaction was matched by whole states.**
  `candidate_matches_states` compared full states, so hcooh_h2o's MD
  decarboxylation with water as a bystander (R001, reacting molecules
  HCOOH -> CO2 + H2, 10 events, dG_act 93.57, the same as bare HCOOH)
  took the label `decarboxylation_water_assisted`. Fix (D17): match on
  the reacting molecules. Re-freezing hcooh_h2o moved the label to
  R002, an MD event (1) whose reacting molecules include the water
  (HCOOH + H2O -> CO2 + H2 + H2O), so under the label-only rule
  nothing is added. Reactions, species and keys are otherwise
  unchanged; three pair geometries moved by under 0.001 A and one
  (R005, a doublet) by 0.17 A, the xTB relaxation not repeating
  exactly. The old set is in
  `~/mse-archive-2026-11-18/candidates_hcooh_h2o_before_F12/`.

### 7.4 First ML results against xTB (partial, 2026-11-19)

Done by 09:20: AIMNet2 on the three small systems, UMA on hcooh. MACE,
Egret-1 and Egret-1t are still on hcooh, UMA on hcooh_h2o. Six jobs share
the CPUs, so wall times are not comparable yet. Each ML engine runs
`--seed-from xtb`: the xTB saddle is tried first, then the engine's own
band on every pair, and D16 keeps the lowest confirmed saddle.

**F13: AIMNet2 ignores spin (fixed: PLAN D18, AIMNet2-NSE).**
`aimnet2-wb97m-d3_0` is a closed-shell model (`is_nse` is False). aimnet
0.2.6 drops `mult` with a warning ("Input mult=[2.0] is ignored ... use
an NSE model"), and all three logs show it. Every doublet (CHO2, H, CHO,
CH4NO, ...) is therefore computed as the closed-shell state. Example,
CHO2 -> CO2 + H at 1000 K: dG_rxn +6.7 and +20.5 (hcooh R003, R004)
against -33.1 and -25.3 with xTB and -18.8 and -32.3 with UMA.
MACE-OMol25 reads `atoms.info["spin"]` as `total_spin`, and UMA has
`spin` in its `r_data_keys`; Egret is already `closed_shell_only`.
Fix: AIMNet2 now runs `aimnet2-nse_0` (same registry, sha256
b98b3449...). Check: O2 singlet and triplet give the same energy under
the old model (-4091.529 eV both) and differ under NSE (triplet 1.37 eV
lower); HCHO moves by 0.03 eV. `test_aimnet_engine_reads_spin` guards
it. All AIMNet2 refines rerun; the closed-shell results and logs are in
`~/mse-archive-2026-11-18/refine_aimnet_closed_shell/`. The AIMNet2
columns below are from the old model, kept as the record of the fault.

**Seeds.** Counts per engine and system. "Seed higher by" compares the
seed's saddle with the best band saddle when both confirmed.

| Engine, system | xTB seeds | Seed confirmed | Saddle only from the seed | Seed higher by (kcal/mol) |
|---|---|---|---|---|
| AIMNet2, hcooh | 4 | 3 | 1 (R003, radical) | 0.0 (R001, R002) |
| AIMNet2, hcooh_h2o | 6 | 6 | 2 (R005, R007, radicals) | 0.0 (R001, R003, R008, R010) |
| AIMNet2, hcho_nh3 | 4 | 2 | 1 (R004) | 0.5 (R013) |
| UMA, hcooh | 4 | 4 | 0 | 0.0 (all four) |

- Whenever the seed and a band both confirmed, they reached the same
  saddle (within 0.5 kcal/mol). The seed does not bias the result.
- The seed matters when the engine's own bands fail. In hcho_nh3 R004
  (HCHO + NH3 -> aminomethanol), AIMNet2's three bands ended
  wrong_imaginary_count, wrong_imaginary_count, endpoint_mismatch; only
  the seed gave a saddle. The other seed-only cases are radicals (F13).
- A seed can fail where xTB succeeded: AIMNet2 hcho_nh3 R006 (seed
  wrong_imaginary_count; all three bands confirm) and R007 (seed
  saddle_not_converged; the band confirms).
- The kept saddles stay close to xTB's (Kabsch RMSD 0.04-0.15 A), except
  AIMNet2 hcho_nh3 R006 (0.33), R007 (0.82), R013 (0.33) and UMA hcooh
  R002 (1.10; UMA's seed and bands reach the same saddle).
- Pairs still disagree within one engine: the confirmed attempts span
  17.9 kcal/mol for UMA hcooh R003 and 6.5 for AIMNet2 hcho_nh3 R006, so
  D16 (search every pair) is needed for the ML engines too.
- AIMNet2 hcooh_h2o R008 confirms a saddle but has no free energies: its
  product HC(OH)3 (CH4O3-1b786c83) relaxes to an `imaginary_minimum`.

**Barriers, closed-shell reactions (dG_act, kcal/mol).**

| Reaction | T (K) | xTB | AIMNet2 | UMA | Literature |
|---|---|---|---|---|---|
| hcooh R001, decarboxylation | 1000 | 64.9 | 79.4 | 68.3 | similar to dehydration |
| hcooh R002, dehydration | 1000 | 74.7 | 74.0 | 63.3 | dominant in gas phase |
| hcho_nh3 R004, HCHO + NH3 -> aminomethanol | 298 | 26.4 | 45.2 | | 34; 31.4 |
| hcho_nh3 R006, HCHO -> CO + H2 | 298 | 68.1 | 101.2 | | |
| hcho_nh3 R013, aminomethanol dehydration | 298 | 60.8 | 58.1 | | 55.0-55.9 |

xTB alone makes HCOOH decarboxylation the faster channel. AIMNet2 (by
5.4) and UMA (by 5.0) make dehydration faster, as the literature says.
AIMNet2 repeats its hcooh barriers in hcooh_h2o (79.35, 73.97).

**Check: reaction free energies against gas-phase tables.** Reference
from 298 K enthalpies of formation and entropies (NIST/JANAF). Heat
capacity changes are ignored, worth a few kcal/mol at 1000 K.

| Reaction | T (K) | Tables | xTB | AIMNet2 | UMA |
|---|---|---|---|---|---|
| HCOOH -> CO2 + H2 | 1000 | -26.5 | -38.2 | -32.3 | -30.0 |
| HCOOH -> CO + H2O | 1000 | -26.7 | +19.5 | -27.3 | -27.0 |
| HCHO -> CO + H2 | 298 | -8.3 | +31.0 | -8.5 | |
| HCHO -> CO + H2 | 600 | -16.2 | +22.6 | -16.9 | |

xTB puts every CO-forming step 39-46 kcal/mol too high; AIMNet2 and UMA
land within 1 kcal/mol. Open question: whether this error suppressed CO
channels in the xTB nanoreactor MD itself.

### 7.5 AIMNet2-NSE rerun (PLAN D18, 2026-11-19)

The three small systems, rerun with `aimnet2-nse_0`, seeded from xTB, 1
thread each, all three in parallel beside four other jobs. Wall time:
hcooh 706 s, hcooh_h2o 1755 s, hcho_nh3 1500 s. No spin warnings; every
species is a true minimum (8, 11 and 15). Confirmed saddles: hcooh 4 of
4, hcooh_h2o 8 of 10, hcho_nh3 6 of 13 (closed-shell model: 3, 8, 4).

**Radicals now agree in sign with xTB and UMA** (1000 K, kcal/mol):

| Reaction | dG_act xTB / old / NSE / UMA | dG_rxn xTB / old / NSE / UMA |
|---|---|---|
| HOCO -> CO2 + H (hcooh R003) | 2.1 / 17.7 / 31.4 / 26.3 | -33.1 / +6.7 / -26.2 / -18.8 |
| HCOO -> CO2 + H (hcooh R004) | 0.3 / barrierless / 9.2 / 2.0 | -25.3 / +20.5 / -41.5 / -32.3 |

The NSE model and UMA put HCOO lower in dG_rxn than HOCO (by 15.3 and
13.6); xTB reverses the order. xTB lets HOCO fall apart almost freely
(2.1); both ML engines give it a real barrier. hcooh and hcooh_h2o now
give the same AIMNet2 numbers for the same reactions (79.55/79.59,
79.06/79.06, 31.40/31.43, 9.21/9.21); the closed-shell model had given
HCOO -> CO2 + H barrierless in one and 27.0 in the other.

**Closed-shell barriers also moved, by up to 5 kcal/mol** (dG_act):

| Reaction | T (K) | xTB | old | NSE | UMA | Literature |
|---|---|---|---|---|---|---|
| HCOOH decarboxylation (R001) | 1000 | 64.9 | 79.4 | 79.6 | 68.3 | similar to dehydration |
| HCOOH dehydration (R002) | 1000 | 74.7 | 74.0 | 79.1 | 63.3 | dominant in gas phase |
| HCOOH + H2O -> HC(OH)3 (hcooh_h2o R008) | 1000 | 67.4 | no G | 83.1 | | |
| HCHO + NH3 -> aminomethanol (R004) | 298 | 26.4 | 45.2 | 43.4 | | 34; 31.4 |
| HCHO -> CO + H2 (R006) | 298 | 68.1 | 101.2 | 103.2 | | |
| aminomethanol dehydration (R013) | 298 | 60.8 | 58.1 | 58.5 | | 55.0-55.9 |

Correction to 7.4: with the NSE model, AIMNet2's two HCOOH channels are
tied (dehydration lower by 0.5), not 5.4 apart. UMA still makes
dehydration faster (by 5.0) and xTB decarboxylation (by 9.8).

**Reaction free energies against the tables** (7.4 check, NSE added,
plus HCO -> H + CO from the same tables):

| Reaction | T (K) | Tables | xTB | NSE | UMA |
|---|---|---|---|---|---|
| HCOOH -> CO2 + H2 | 1000 | -26.5 | -38.2 | -29.5 | -30.0 |
| HCOOH -> CO + H2O | 1000 | -26.7 | +19.5 | -27.8 | -27.0 |
| HCHO -> CO + H2 | 298 | -8.3 | +31.0 | -5.9 | |
| HCO -> H + CO (hcho_nh3 R001) | 298 | +9.0 | +39.9 | +1.9 | |

The xTB CO error holds for the radical step too (+30.9 against the
tables). NSE is within 3 kcal/mol on the closed-shell rows and 7.1 low
on HCO.

**Seeds under the NSE model.** The xTB seed confirmed in 11 of 14 tries
(hcooh R001 saddle_not_converged; hcho_nh3 R006 wrong_imaginary_count,
R007 endpoint_mismatch; each still confirmed by a band). Only hcooh_h2o
R010 (H2CO3 -> CO2 + H2O) got its saddle from the seed alone. The
radical "seed-only" cases of 7.4 were artifacts: the bands now confirm
them. Seed and band now sometimes reach different saddles, and the
energy order can differ from the G order at 1000 K: in hcooh R002 and
hcooh_h2o R003 the seed's saddle is 2.4 kcal/mol higher in energy but
lower in G, so D16 keeps it; in hcooh_h2o R001 the seed's is 4.1 lower
in energy and a band's is kept. D16 ranks by G as intended.

### 7.6 Engine cost, and a force-call undercount (2026-11-19)

**F14: `force_calls` counts optimizer steps, not calculator calls (small
for AIMNet2; corrected the same day).** Each stage adds its step count
(`steps`, `steps x (images - 2)` for the band, `6 x atoms` for the
frequencies); Sella makes extra calls inside a step. Counting real
`Calculator.calculate` calls (7.7) gives 1.03x the count for band
attempts and 1.25x for seed attempts (AIMNet2-NSE). A first estimate
here said about 3x, from timed single calls (UMA 0.027 s, MACE 0.277 s
on the hcooh R001 saddle) against wall time per counted call in the runs
(UMA 0.081 s, MACE 0.88 s); that gap is real but is not the counter, and
its cause (CPU sharing between 8 jobs, or per-call cost inside the
search) is open. Cost comparisons (E4) use wall time.

**Cost per engine so far (hcooh, 4 reactions):** AIMNet2-NSE 12 min,
UMA 51 min, MACE 1.9 h for R001 alone (7949 counted calls; dG_act 67.8,
-2321 cm^-1, seed route, 0.06 A from xTB's saddle). MACE-OMol25
extra_large is about 10x slower per call than UMA, and threads do not
help on these molecules (0.28, 0.30, 0.31 s at 1, 2, 4 threads). Egret-1
and Egret-1t had not finished R001 after 2.3 h despite ~0.1 s per
molecule-optimization call, which points to searches running to their
step caps; to check when their first reaction lands.

MACE reaction free energies (species only, all four hcooh reactions):
-29.9, -27.1, -19.1, -33.1 kcal/mol, within 0.8 of UMA's (-30.0, -27.0,
-18.8, -32.3): the two OMol25 models agree closely on thermochemistry.

Egret R001 (hcooh decarboxylation), 2026-11-19: Egret-1 confirmed from
the seed (0.07 A from xTB's saddle; bands saddle_not_converged,
confirmed, confirmed) in 2.9 h; Egret-1t, the TS-trained model, found
no saddle on any attempt (seed saddle_not_converged; bands
wrong_imaginary_count, endpoint_mismatch, endpoint_mismatch) in 3.6 h.
Both spent about 0.7 s per counted call against 0.25 s per call in
their seed stages. Not the cause of the gap: switching the calculator
between 11 band images (351 ms per MACE call) costs the same as reusing
one structure (359 ms). xTB on cpd_ma: R014 (an SCF failure in 7.2) has
run 4.5 h without finishing, at full CPU, mostly in BLAS. In the
first-confirmed run R014 took 11176 s for one attempt (7193 counted
calls, 1.55 s per call, against about 3 ms on cpd_ma's other
reactions: SCF near the 1000-cycle cap on every call) and ended
engine_error; D16 now searches every pair. R028 and R034 behaved the
same way (7417 and 7059 calls before engine_error).

### 7.7 Seed versus band: cost and reliability (2026-11-19)

Each attempt of the AIMNet2-NSE refine was rerun on its own and timed,
with real `Calculator.calculate` calls counted (three systems in
parallel, 1 thread each, eight jobs on the machine). Every status
repeated the 7.5 refine exactly.

| Attempt | Count | Confirmed | Median wall time | Median real calls |
|---|---|---|---|---|
| Seed (Sella from xTB's saddle) | 14 | 11 (79%) | 5 s | 262 |
| Band (own NEB on one pair) | 49 | 27 (55%) | 84 s | 7050 |

Pooled over AIMNet2-NSE, UMA and MACE records (21 seeded reactions),
the seed confirmed 18 of 21 tries (86%) and a single band 40 of 69
(58%). Where both confirmed (17 reactions), they reached the same saddle
in 13; in 4 they differ by 2.4-4.2 kcal/mol in energy, and D16 kept the
band's saddle in 2 (hcooh_h2o R001, hcho_nh3 R013). The seed failed on 3
reactions that a band confirmed (hcooh R001, hcho_nh3 R006, R007), and a
band never found what the seed alone found except hcooh_h2o R010.

Cost on the 14 seeded reactions: seeds 2 min, their bands 34 min. Bands
on the 13 unseeded reactions (xTB found no saddle): 27 min. A
seed-first rule (bands only when the seed fails or there is no seed)
would have cost 2 + 6 + 27 = 35 min instead of 63 (44% less), and would
have kept a higher saddle in 2 of 17 reactions (about 4 kcal/mol in
energy). It also ties the ML saddles to xTB's mechanisms, which is what
the study compares, so it suits only engines too slow for D16.

### 7.8 MACE on a Kaggle GPU (benchmark, 2026-11-19)

MACE-OMol25 extra_large, mace-torch 0.3.17, one call at a time on two
saddles (hcooh R001 MACE, 5 atoms; cpd_ma R001 xTB, 20 atoms), median of
30 calls after 3 warm-up calls. Mac rows: 1 thread, other jobs running.

| Device | dtype | 5 atoms (ms) | 20 atoms (ms) |
|---|---|---|---|
| Mac CPU (the runs) | float64 | 277 | 1151 |
| Kaggle T4 GPU | float64 | 86 (3.2x) | 188 (6.1x) |
| Kaggle T4 GPU | float32 | 76 (3.6x) | 74 (15.6x) |
| Kaggle CPU, 1 thread | float64 | 349 | 1337 |

GPU float64 energies match CPU float64 to 0.001 meV; float32 moves them
by -0.08 and +0.42 meV. At 5 atoms float32 and float64 cost the same on
the GPU, so the call is launch-bound and the GPU mostly idle: several
processes can share it. Not adopted yet (runs left as they are); float32
would need a check on forces and frequencies before use. The GPU was
one T4 of a T4 x2 session (float64 at about 1/32 of its float32 rate,
which explains the 20-atom gap); a P100 should narrow it, untested.
Confirmed on a second run: model on cuda:0 (Tesla T4), 196 ms per
20-atom float64 call over 300 calls, peak GPU memory 1810 MB.
The Mac rows were slowed by the other jobs: on an idle core MACE takes
218 ms at 20 atoms, not 1151 (7.21).

### 7.9 DFT cost per gradient (2026-11-19)

One ORCA 6.1.1 energy and gradient, wB97M-V/def2-TZVPD, 4 processes, on
xTB saddles, with two other refines running: hcooh R001 (5 atoms) 22 s,
hcho_nh3 R004 (8 atoms) 30 s. At the AIMNet2-NSE call counts (7.5,
53k / 129k / 101k counted calls for hcooh / hcooh_h2o / hcho_nh3) a full
D16 refinement in DFT would take about 13, 45 and 35 days on 4 cores. A
seed-only DFT attempt (median 262 real calls, 7.7) is about 1.5-2 h per
reaction.

### 7.10 Per-attempt time limit for xTB (PLAN D19, 2026-11-19)

The xTB cpd_ma refine had finished 13 of 38 reactions by 08:21 and then
spent 4.9 h on R014 (7.6). It was stopped at 13:20 without writing an
exit line, so the AIMNet2 and UMA cpd_ma runs kept waiting, and
restarted from a new source snapshot with `attempt_time_limit_s: 1200`.
The 13 finished reactions are kept; R014 onward runs under the limit.
Tests: `test_search_pair_attempt_time_limit` and related cases in
tests/test_ts_search.py (limit hit, alarm cleared, no limit, a stage
that catches Exception, first-status rule); 35 passed.

Result: the restarted run finished in 1675 s. R014 ended `time_limit`
after 20.0 min; the other 24 reactions took 8 min together. All 38:
confirmed 7, barrierless 4, endpoint_mismatch 8, wrong_imaginary_count
11, endpoint_changed 3, engine_error 4 (SCF), time_limit 1; the same
spread as 7.2. Diels-Alder at 298 K: endo (R038) 8.0, exo (R008) 10.3
kcal/mol, endo lower by 2.3 (literature 2.2).

AIMNet2-NSE on cpd_ma (seeded from xTB, 1 thread, 4531 s, no spin
warnings): reactions confirmed 11, wrong_imaginary_count 8,
endpoint_mismatch 7, endpoint_changed 6, saddle_not_converged 5,
barrierless 1; species ok 38, endpoint_changed 5, imaginary_minimum 1.
Diels-Alder at 298 K: endo 25.5, exo 26.6 kcal/mol (endo lower by 1.1;
xTB 8.0 / 10.3), dG_rxn -11.7 / -12.9 (xTB -35.6 / -35.7). To check in
the analysis: a bimolecular dG_act includes the entropy loss of
association (roughly +10 to +13 kcal/mol at 298 K), so xTB's 8.0 puts
the saddle's enthalpy near or below the reactants'.

UMA on cpd_ma (seeded from xTB, 1 thread, 18522 s): reactions confirmed
8, saddle_not_converged 9, wrong_imaginary_count 8, endpoint_mismatch 7,
endpoint_changed 4, barrierless 2; species ok 42, endpoint_changed 2.
Diels-Alder at 298 K: endo 23.2, exo 25.2 kcal/mol (endo lower by 2.0;
AIMNet2 25.5 / 26.6, xTB 8.0 / 10.3), dG_rxn -14.3 / -14.8. UMA and
AIMNet2 agree within 2.3 kcal/mol on both barriers; xTB sits 15-17
lower. xTB, AIMNet2-NSE and UMA are now complete on all four systems.

### 7.11 MACE on Kaggle, hcooh (2026-11-19)

Bundle 0f50206+dirty (built 07:06 UTC), T4 x2, float64, seeded from xTB,
full D16 search. hcooh: species 8 ok, reactions 4 of 4 confirmed, 3.24 h
(R001 40.0 min, R002 67.6, R003 80.1, R004 5.7). R001 repeats the Mac
CPU run (7964 against 7949 counted calls, dG_act 67.8 both); the Mac's
partial run is archived in ~/mse-archive-2026-11-18/
mace_hcooh_mac_cpu_partial/. Barriers at 1000 K (kcal/mol): R001 67.8,
R002 63.4, R003 27.2, R004 0.8, within 1.2 of UMA (68.3, 63.3, 26.3,
2.0); dehydration below decarboxylation by 4.4. Per counted call 0.305 s
with this job alone on its GPU, against 0.086 s for one call: the gap
of F14 appears without CPU sharing, so its cause sits in the search, not
in contention.

**F15: parallel jobs raced to download the model.** hcooh_h2o and
hcho_nh3 started at the same moment as hcooh and failed after 30 s with
"Model download failed and no local model found"; only hcooh got the
file. The runner still exited 0. Fix: the runner loads the engine once
before starting the jobs and exits non-zero if any system fails; the
rerun of the two systems downloads the model in a notebook cell first.

### 7.12 ORCA benchmark at the study's DFT level (2026-11-19)

`scripts/checks/orca_benchmark.py`, wB97M-V/def2-TZVPD TightSCF, ORCA
6.1.1, xTB saddles, idle Mac (4 performance + 6 efficiency cores),
results in data/benchmarks/orca_benchmark.csv. Wall seconds:

| Saddle | Atoms | SP, 4 proc | SP, 8 proc | EnGrad, 4 proc | EnGrad, 8 proc |
|---|---|---|---|---|---|
| hcooh R001 | 5 | 4.5 | 4.8 | 7.4 | 7.7 |
| hcho_nh3 R004 | 8 | 6.5 | 6.3 | 11.1 | 9.8 |
| hcooh_h2o R008 | 8 | 9.2 | 8.3 | 16.0 | 13.9 |
| cpd_ma R038 | 20 | 146 | 128 | 273 | 218 |

8 processes gain 0-20% over 4 (only 4 performance cores). Analytic
frequencies are not available for this functional: ORCA stops with "DFT-NL
dispersion correction analytic Hessian not yet implemented: Please use
!NUMFREQ instead". Frequencies therefore cost 6N gradients (5 atoms
about 4 min, 8 atoms 9-13 min, 20 atoms 7-9 h). The 7.9 timings (22 and
30 s per gradient) were taken with other jobs running and through ASE.

### 7.13 MACE on Kaggle, hcooh_h2o and hcho_nh3 (2026-11-20)

Rerun of the two F15 failures with the same bundle (0f50206+dirty, T4
x2, one system per GPU, float64, seeded from xTB, full D16 search),
11:00-20:41 UTC on 2026-11-19; merged on 2026-11-20.

| system | reactions | confirmed | other statuses | wall | per counted call |
| --- | --- | --- | --- | --- | --- |
| hcooh_h2o | 10 | 8 | 1 endpoint_mismatch, 1 wrong_imaginary_count | 9.69 h | 0.316 s |
| hcho_nh3 | 13 | 4 | 7 endpoint_mismatch, 1 saddle_not_converged, 1 wrong_imaginary_count | 8.67 h | 0.322 s |

Counted calls match UMA within 6 % on all three small systems (MACE
37990 / 109830 / 96367 against UMA 39065 / 111455 / 91296), and MACE
wall time is 3.6-5.0x UMA's. Per counted call stays at 0.31-0.32 s from
5 to 8 atoms.

Projection for cpd_ma (20 atoms, 38 reactions, UMA 240016 counted
calls, largest reaction 16162): 240k calls at 0.32 s (flat with size)
to 0.70 s (scaled by the 7.8 benchmark, 86 to 188 ms for 5 to 20 atoms)
gives 21-47 h on one T4. The runner gives one GPU per system, so one
11.5 h session covers a quarter to a half; the largest single reaction
(1.4-3.1 h) fits in one session, and resume skips finished reactions.

### 7.14 One system on both Kaggle GPUs (2026-11-21)

The runner gave one GPU per system, so cpd_ma alone left the second T4
idle. Added: `nrnet refine --reactions ID ... --skip-species`;
scripts/kaggle/plan_split.py (greedy split, heaviest reaction first, on
another engine's counted calls); make_bundle `--split-file` (stored as
splits/<system>.json); the runner runs each part in its own copy under
work-dir/parts/ and appends each part's new bytes to the main results
before packaging (CSV header kept once). Plan for cpd_ma from UMA calls
(data/cpd_ma/kaggle_split.json): 19 + 19 reactions, 119997 against
120019 calls. Check: AIMNet2 on hcooh, split 2 + 2 on the Mac CPU, 80 s;
the joined files equal the repo's run (same 4 statuses and routes, TS
energies equal to 0.000 meV, 8 species, 13 call rows, one header, 4 TS
frames). A resume from that zip skipped all and added no rows (2 s).
Expected cpd_ma wall on two T4s: 11-24 h, one or two sessions.

### 7.15 cuEquivariance kernels for MACE (2026-11-21)

The Kaggle MACE logs said "cuequivariance or cuequivariance_torch is not
available". Test on a Kaggle T4, MACE-OMol extra_large, float64, cpd_ma
reactant (20 atoms), 20 force calls on jittered geometries after one
warm-up call: 268 ms per call without, 129 ms with (2.07x); |dE| 4.5e-9
eV, max |dF| 3.6e-8 eV/A, so results stay comparable with the three
small systems run without it. Added `enable_cueq` to the mace block of
configs/engines.yaml (false by default) and make_bundle `--enable-cueq`
(sets it true in the bundle); the notebook installs cuequivariance,
cuequivariance-torch and cuequivariance-ops-torch-cu<CUDA major> first.
The cpd_ma bundle uses both the split (7.14) and the kernels.

### 7.16 ANI-1xnr added, Egret removed (PLAN D21, 2026-11-21)

ANI-1xnr loads through torchani 2.12 (`models.ANI1xnr`, 8-network
ensemble, BLYP/TZV2P, H C N O; weights `ani1xnr.pt`, sha256
beef541802e4cb3d...). The weights repository (atomistic-ml/ani-1xnr) has
no license file; torchani downloads them, the repository does not ship
them. Run in float64 for finite-difference frequencies. Cost on the Mac,
1 thread, after one warm-up call, 20 force calls on jittered geometries:
2.8 ms per call for HCHO (4 atoms), 4.5 ms for the cpd_ma endo adduct
(20 atoms), against about 1150 ms for MACE-OMol25 at 20 atoms (7.8).
New uv extra `ani` in its own environment; the lock gained 16 packages
and changed no existing pin. No spin input, so `closed_shell_only`:
reactions it can compute (no radical on either side, from the xTB
results) are hcho_nh3 10 of 13, hcooh 2 of 4, hcooh_h2o 7 of 10, cpd_ma
37 of 38, 56 of 65 in all. Egret-1 and Egret-1t removed from code,
settings, tests, Makefile and README; their hcooh results and the three
checkpoints moved to the archive outside the repository.

### 7.17 ANI-1xnr refine on all four systems (2026-11-21)

Seeded from xTB, 1 thread per system, all four in parallel on the Mac:
hcooh 202 s, hcho_nh3 720 s, hcooh_h2o 819 s, cpd_ma 1934 s (UMA took
5.1 h on cpd_ma). Confirmed saddles: hcooh 2/4, hcooh_h2o 4/10, hcho_nh3
4/13, cpd_ma 4/38; 14 of 65, against xTB 21, AIMNet2 29 and UMA 22 (MACE
cpd_ma still on Kaggle). Of the 56 reactions it can compute, 42 end
without a saddle; on cpd_ma 12 wrong_imaginary_count, 10
endpoint_mismatch, 5 endpoint_changed, 5 barrierless. Neither
Diels-Alder saddle is confirmed (R008 exo, R038 endo: endpoint_mismatch;
UMA 25.2 / 23.2, AIMNet2 26.6 / 25.5 kcal/mol). Hydroxycarbene
(CH2O-63452dc2) is not a minimum on ANI-1xnr (-208 cm^-1), so hcho_nh3
R009 is confirmed but has no barrier; cpd_ma has 4 species
endpoint_changed and 2 imaginary_minimum.

Forward barriers where ANI-1xnr confirmed (kcal/mol; xTB, AIMNet2, UMA,
MACE, ANI-1xnr; 1000 K for hcooh and hcooh_h2o, 298.15 K otherwise):

| Reaction | xTB | AIMNet2 | UMA | MACE | ANI-1xnr |
|---|---|---|---|---|---|
| HCOOH -> CO2 + H2 (hcooh R001) | 64.9 | 79.5 | 68.3 | 67.8 | 60.2 |
| HCOOH -> CO + H2O (hcooh R002) | 74.7 | 79.1 | 63.3 | 63.4 | 45.5 |
| HCOOH + H2O -> HC(OH)3 (hcooh_h2o R008) | 67.4 | 83.1 | 76.5 | 76.7 | 83.9 |
| H2CO3 -> CO2 + H2O (hcooh_h2o R010) | 37.2 | 42.8 | 39.6 | 39.3 | 32.6 |
| HCHO + NH3 -> aminomethanol (hcho_nh3 R004) | 26.4 | 43.4 | 39.2 | 39.4 | 55.7 |
| HCHO -> CO + H2 (hcho_nh3 R006) | 68.1 | 103.2 | 81.5 | 81.9 | 72.6 |
| aminomethanol dehydration (hcho_nh3 R013) | 60.8 | 58.5 | 55.1 | 55.0 | 41.0 |
| vinylcyclopentadiene H shift (cpd_ma R027) | 27.1 | 36.1 | 26.6 | - | 30.4 |

ANI-1xnr departs from the mean of UMA and MACE by -18 to +16 kcal/mol,
in both directions, so this is not a uniform shift. The CO-forming and
dehydration steps come out lowest, as a GGA (BLYP) reference would
predict; the HCHO + NH3 addition comes out 16 kcal/mol higher. UMA and
MACE agree within 0.5 kcal/mol on every reaction they share. Summary
CSVs: data/<system>/checks/refine_ani1xnr.csv (and refine_mace.csv for
hcooh_h2o and hcho_nh3, written now).

### 7.18 Duplicates within each system (PLAN D22, 2026-11-21)

Read from stored results only. MD events to reactions, merged by `freeze`
on stereo-aware reacting molecules: hcooh 98 -> 4, hcooh_h2o 56 -> 10,
hcho_nh3 20 -> 13, cpd_ma 56 -> 38 (230 -> 65). Within a system, no two
reactions share both sides in either direction, so the undirected count
equals the row count in every system. `refine` keeps one saddle geometry
per reaction (`ts.extxyz`) and one geometry per species key, so nothing
is left to merge. Confirmed saddles kept as energies only, more than
0.1 kcal/mol from the kept saddle (xtb, aimnet, uma, mace, ani1xnr):
hcooh 1, 1, 1, 1, 1; hcooh_h2o 1, 2, 1, 1, 1; hcho_nh3 0, 1, 0, 0, 2;
cpd_ma 0, 0, 0, -, 0; 14 in all. Across systems, hcooh's four reactions
all reappear in hcooh_h2o (hcooh R001-R004 = hcooh_h2o R001, R003, R005,
R007); by D22 they stay in both.

Energy-only saddles by reaction, energy relative to the kept saddle in
kcal/mol (seed = search started from xTB's saddle; pair N = the engine's
own band on the N-th MD pair). The kept saddle is the lowest G at the
first ranking temperature (D16), so a saddle lower in E can lose on G.

| System | Engine | Reaction | Kept from | Other saddle |
|---|---|---|---|---|
| hcooh | xtb | R001 HCOOH -> CO2 + H2 | pair 1 (= pair 2) | pair 0: +43.6 |
| hcooh | aimnet | R002 HCOOH -> CO + H2O | seed | pair 1: -2.4 |
| hcooh | uma | R003 CHO2 -> CO2 + H | seed (= pair 1) | pairs 0, 2: +17.9 |
| hcooh | mace | R003 CHO2 -> CO2 + H | pair 1 (= seed) | pairs 0, 2: +15.8 |
| hcooh | ani1xnr | R001 HCOOH -> CO2 + H2 | pair 2 | seed, pair 1: -2.9 |
| hcooh_h2o | xtb | R001 HCOOH -> CO2 + H2 | pair 2 | pairs 0, 1: +43.6 |
| hcooh_h2o | aimnet | R001 HCOOH -> CO2 + H2 | pair 2 (= pairs 0, 1) | seed: -4.1 |
| hcooh_h2o | aimnet | R003 HCOOH -> CO + H2O | seed | pairs 0-2: -2.4 |
| hcooh_h2o | uma | R005 CHO2 -> CO2 + H | pair 1 (= seed, pair 2) | pair 0: +17.9 |
| hcooh_h2o | mace | R005 CHO2 -> CO2 + H | seed (= pairs 1, 2) | pair 0: +15.8 |
| hcooh_h2o | ani1xnr | R008 HCOOH + H2O -> HC(OH)3 | pair 0 (= seed) | pair 1: -2.9 |
| hcho_nh3 | aimnet | R013 aminomethanol dehydration | pair 0 | seed: +4.2 |
| hcho_nh3 | ani1xnr | R004 HCHO + NH3 -> aminomethanol | seed | pair 2: +14.2 |
| hcho_nh3 | ani1xnr | R006 HCHO -> CO + H2 | pair 2 | pair 0: +11.3 |

The same alternative appears in hcooh and hcooh_h2o for the same engine
(xtb +43.6, uma +17.9, mace +15.8, aimnet -2.4), so these are real
saddles, not noise.

### 7.19 MACE on cpd_ma, and how close UMA and MACE are (2026-11-21)

The Kaggle session (two T4s, cuEquivariance, split of 7.14) hit its
11.5 h deadline with 33 of 38 reactions and all 44 species done; those
were merged first. The Kaggle quota had run out, so the last five ran on
the Mac CPU, one process per reaction, 1 thread each, seeded from xTB,
--skip-species, each into its own results copy, then joined by
run_refine.join_single_part (the 33-reaction folder is kept in
~/mse-archive-2026-11-18/mace_cpd_ma_33_before_local_join).

| reaction | status | wall | counted calls | per counted call |
| --- | --- | --- | --- | --- |
| R032 | endpoint_mismatch | 3.28 h | 8456 | 1.40 s |
| R035 | saddle_not_converged | 3.37 h | 7631 | 1.59 s |
| R036 | endpoint_mismatch | 2.29 h | 4039 | 2.04 s |
| R037 | wrong_imaginary_count | 2.47 h | 7715 | 1.15 s |
| R038 Diels-Alder endo | confirmed (band) | 0.51 h | 1072 | 1.70 s |

All five in 3.4 h wall (11.9 CPU-hours), against 6-8 h expected. A
counted call costs 1.2-2.0 s on one Mac thread at 20 atoms, against
0.32 s on a T4 without cuEquivariance (7.13).

MACE on cpd_ma: 8 of 38 confirmed (2 barrierless, 14
wrong_imaginary_count, 4 endpoint_changed, 7 endpoint_mismatch, 3
saddle_not_converged; species 42 ok, 2 endpoint_changed). Confirmed on
cpd_ma: xTB 7, AIMNet2 11, UMA 8, MACE 8, ANI-1xnr 4. Over all 65
reactions MACE has 24 confirmed (xTB 21, AIMNet2 29, UMA 22, ANI-1xnr
14). All five engines now cover all four systems.

Diels-Alder at 298.15 K (493.15 K), kcal/mol: endo 22.0 (31.2), exo
23.7 (32.9), exo minus endo 1.7 (UMA 2.0, AIMNet2 1.1, xTB 2.3; reported
2.2). Reaction free energy endo -14.2, exo -14.8 (UMA -14.3, -14.8).
The cpd_ma R027 barrier missing from the 7.17 table is 27.0 (UMA 26.6).

New check `scripts/checks/engine_pair.py` (writes
data/<system>/checks/pair_<A>_<B>.csv): for every reaction both engines
confirmed, the free energy barrier gap, the electronic barrier gap from
the reactant and product complexes, and the saddle RMSD (Kabsch, same
atom order). UMA against MACE at the first ranking temperature: 20
shared confirmed saddles with a barrier (hcooh_h2o R007 is confirmed
without one on MACE); 13 within 0.5 kcal/mol, 15 within 1.0, largest
2.7.

| system | reaction | MACE minus UMA, dG act | dE act from reactant complex | saddle RMSD |
| --- | --- | --- | --- | --- |
| hcooh | R003 CHO2 -> CO2 + H | +0.91 | +1.75 | 0.017 A |
| hcooh | R004 | -1.22 | -0.56 | 0.027 A |
| hcooh_h2o | R005 CHO2 -> CO2 + H | +0.92 | +1.75 | 0.017 A |
| hcho_nh3 | R001 | +2.19 | +1.72 | 0.062 A |
| cpd_ma | R005 | -2.74 | -2.84 | 0.020 A |
| cpd_ma | R008 Diels-Alder exo | -1.46 | -1.16 | 0.029 A |
| cpd_ma | R038 Diels-Alder endo | -1.16 | -0.93 | 0.025 A |

Every gap above 0.5 kcal/mol is the same saddle (RMSD at most 0.06 A),
and the electronic barrier moves with it, so the two potentials
disagree on the same geometry; the search did not find different
saddles. The "within 0.5 kcal/mol on every reaction they share" of 7.17
holds for the seven reactions in that table, not for all shared
saddles; REPORT.md is corrected. hcooh R002 has RMSD 1.17 A with
barriers 0.13 apart, most likely equivalent atoms swapped (the check
does not try permutations).

### 7.20 DFT single points on the engines' structures (PLAN D23, 2026-11-22 to 23)

Setup: `scripts/checks/dft_single_points.py` runs wB97M-V/def2-TZVPD
(TightSCF, ORCA 6.1.1) on every stored saddle (EnGrad) and molecule (SP)
of all five engines: 467 jobs, 110 saddles and 357 molecules (hcooh 18 +
37, hcooh_h2o 32 + 50, hcho_nh3 22 + 69, cpd_ma 38 + 201). Two ORCA jobs
at a time, 4 processes and 1500 MB per core each. Check: hcooh xTB R001
EnGrad gives -189.668530038048 Eh, the 7.12 benchmark value to every
digit. With the IRC jobs sharing the Mac, an 8-atom EnGrad takes 15-26 s
(7.12: 11-16 s alone).

First numbers, hcooh (all 55 jobs ok). Barrier from the separated
reactant molecules, engine minus DFT on the engine's own geometries,
kcal/mol; in brackets the largest DFT atom force on the engine's saddle,
eV/A:

| reaction | xTB | AIMNet2 | UMA | MACE | ANI-1xnr |
| --- | --- | --- | --- | --- | --- |
| R001 decarboxylation | -3.92 (1.69) | +2.66 (2.02) | +0.60 (0.22) | +0.72 (0.24) | -20.27 (3.00) |
| R002 HCOOH -> CO + H2O | +10.12 (3.53) | +5.79 (1.46) | 0.00 (0.04) | +0.15 (0.10) | -17.31 (2.87) |
| R003 CHO2 -> CO2 + H | -24.62 (2.25) | +5.73 (1.29) | +0.44 (0.20) | +2.20 (0.69) | radical |
| R004 CHO2 -> CO2 + H | -0.78 (1.14) | +5.12 (0.96) | -0.35 (0.16) | -0.95 (0.36) | radical |

The two OMol25 models sit within 1 kcal/mol of DFT on their own
geometries (MACE R003 2.2), and DFT would barely move their saddles
(0.04-0.69 eV/A). AIMNet2 is 2.7-5.8 too high with forces of 1-2 eV/A;
ANI-1xnr is 17-20 too low with forces near 3 eV/A. xTB's reaction
energy for HCOOH -> CO + H2O is 56.9 against DFT 10.7 (+46.2), the same
CO-forming error seen against tables in 7.12.

**F16: Sella's IRC stops with `IRCInnerLoopConvergenceFailure` on some
saddles.** In the first pass of `scripts/checks/ml_irc.py`, 14 of 34
IRCs raised it (xTB 3 of 16, AIMNet2 11 of 18), each within seconds.
Fix: the IRC is run again with Sella's `keep_going`, which carries on
past the failed inner loop; the path is then not an exact IRC, but it
stays continuous (each step is at most dx), which is all the upper limit
needs. Rows carry `keep_going` and `inner_failures`. All 14 then gave a
path, with 1 to 394 inner failures. Two xTB paths ran to the 300-step cap
on both sides (hcooh_h2o R005, hcho_nh3 R007), and hcho_nh3 R007 ends on
other molecules than its reaction's, so it does not join the reaction's
basins: `dft_path_points.py` skips such paths and `dft_compare.py` marks
them `ends_mismatch`.

IRC totals (all engines done): 80 paths, all with a path; 21 needed
`keep_going` (AIMNet2 11 of 20, xTB 3 of 16, UMA 3 of 16, MACE 2 of 18,
ANI-1xnr 2 of 10); 5 have a side that hit the 300-step cap or stopped
short of 0.05 eV/A (xTB hcooh_h2o R005, hcho_nh3 R007; AIMNet2 hcooh
R003; UMA hcho_nh3 R001; ANI-1xnr hcooh R001); only xTB hcho_nh3 R007
ends on other molecules. On every path the engine's highest frame is
its stored saddle. Cpd_ma Diels-Alder endo and exo: 47-76 frames,
plain IRC on all four engines.

Final totals (2026-11-23). Single points: 467 of 467 ok. Six molecules
ended their engine's refinement as `imaginary_minimum` and got no single
point (`dft_single_points.py` takes only `ok` molecules). Two rows lose
their barrier for this: hcooh_h2o MACE R007 (CHO2, lowest mode -715
cm-1) and hcho_nh3 ANI-1xnr R009 (HCOH, -208 cm-1). Path points: 1,158
on the small systems (17:43-23:11) and 123 on the cpd_ma Diels-Alder
paths (23:11-03:57, about 5 min each), all ok. Only the Diels-Alder
paths were run on cpd_ma, as planned.

Mean absolute barrier error per engine and system, kcal/mol, engine
minus DFT on the engine's own geometries (rows with a number in
brackets). Last column: the range of the per-system median DFT force on
the engine's saddles. From `scripts/checks/dft_summary.py`
(data/<system>/checks/dft_summary.csv):

| engine | hcooh | hcooh_h2o | hcho_nh3 | cpd_ma | median force, eV/A |
| --- | --- | --- | --- | --- | --- |
| xTB | 9.86 (4) | 8.67 (6) | 16.59 (4) | 11.32 (7) | 1.0-2.0 |
| AIMNet2 | 4.83 (4) | 3.07 (8) | 8.02 (6) | 9.21 (11) | 1.2-1.4 |
| UMA | 0.35 (4) | 0.25 (6) | 0.43 (4) | 1.67 (8) | 0.11-0.19 |
| MACE | 1.01 (4) | 0.52 (7) | 0.93 (4) | 2.61 (8) | 0.15-0.30 |
| ANI-1xnr | 18.79 (2) | 10.69 (4) | 26.09 (3) | 13.59 (4) | 2.2-3.1 |

- UMA and MACE match DFT on their own saddles. Their few larger misses
  come with large DFT forces, so DFT would move those saddles: cpd_ma
  R015 MACE -11.4 (2.1 eV/A), R010 UMA -6.1 (2.7), R024 MACE -4.8 (3.5;
  UMA's saddle for the same reaction: +0.1 at 0.2), R001 UMA and MACE
  -2.7 and -2.8 (1.9). One miss has a small force: cpd_ma R005 UMA +2.7
  (0.24). Both models were trained on OMol25, the level of this
  reference. So this shows that they keep their training level on
  reactive structures; it is not an independent test.
- xTB is too low almost everywhere (mean signed -4.8 to -13.9).
  AIMNet2-NSE is too high on the two HCOOH systems (+4.8, +2.1) and
  mixed on the other two (-1.5, -5.1).
- ANI-1xnr's cpd_ma mean rests on one row, R006 (+49.0). DFT puts its
  saddle 38.9 below its reactant (xTB's saddle for the same reaction:
  4.0 below), so this C8H8O reactant may not be a DFT minimum at all, and
  the error there has no clear meaning. Without R006 the cpd_ma mean is
  1.8 (3 rows). On the three small systems ANI-1xnr is 10.7-26.1 off.
- Paths. On UMA and MACE paths the DFT peak sits on the engine's saddle,
  or within 0.02 of it, except hcho_nh3 R001 (UMA 0.45, 2 frames away;
  MACE 0.09, 1 frame). The DFT single point at their saddle is then
  itself an upper limit. On xTB paths the peak sits 0-2.9 above the
  saddle, up to 4 frames away; AIMNet2 0-2.1 (hcho_nh3 R006 aside);
  ANI-1xnr 0-10.2. The best limit per reaction (`bound_best`) equals the
  lowest DFT saddle energy (`saddle_sp_best`) on 13 of the 22 reactions
  with paths. Where the two differ (by 0.3 to 9.4), the lower point is
  not a limit: its own path peaks higher.
- Diels-Alder (cpd_ma R038 endo, R008 exo). DFT upper limits 7.4 (endo)
  and 9.5 (exo), from MACE's paths; endo is lower by 2.1. Engine minus
  DFT on its own saddle, endo/exo: xTB -12.5/-12.1, AIMNet2 +5.7/+4.3,
  UMA +0.7/+0.7, MACE +0.4/-0.2. The DFT force is 0.11 eV/A on the UMA
  and MACE saddles. xTB's saddles read 6.4 and 8.6 on the same scale,
  below the limits, but its paths peak 2.1 and 1.9 higher, 4 frames
  away. Free energy barriers at 298.15 K, DFT energy plus the engine's
  own G - E: 22.5/24.5 on UMA geometries and 21.6/24.0 on MACE's,
  against the engines' own 23.2/25.2 (UMA), 22.0/23.7 (MACE), 25.5/26.6
  (AIMNet2) and 8.0/10.3 (xTB). ANI-1xnr has no Diels-Alder saddle
  (7.17).
- hcho_nh3 R006 (CH2O -> CO + H2): AIMNet2 found another structure; the
  DFT run is not at fault (`scripts/checks/saddle_geometry.py`,
  data/hcho_nh3/checks/saddle_geometry_R006.csv). UMA and MACE find an
  asymmetric saddle: one C-H 1.10 A, the other H 1.60-1.67 A from C, H-H
  1.25-1.29 A. Their DFT force is 0.16-0.21 eV/A and their DFT barrier
  87.0 and 86.9. AIMNet2's saddle is symmetric: both C-H 1.29 A, H-H
  0.93 A. DFT puts it 33.1 above the UMA and MACE saddles, with 10.6
  eV/A on the carbon, and 15.2 higher again one frame along AIMNet2's
  path. Its ORCA run is a converged singlet (13 SCF cycles). AIMNet2's
  own barrier, 103.8, is about 17 above the DFT barrier. ANI-1xnr's
  saddle is a third structure (C-H 1.22 and 2.01 A, H-H 1.48 A), 37.5
  above, with 7.7 eV/A on the carbon. xTB's is close to UMA's (C-H 1.08
  and 1.80 A, H-H 1.35 A), 1.4 above.

### 7.21 One force call per engine, same machine and structures (2026-11-23)

`scripts/checks/force_call_benchmark.py`, Mac CPU, OMP_NUM_THREADS=1 and
MKL_NUM_THREADS=1, no other jobs. Three warm-up calls, then 30 timed
calls, each on the structure shaken by 0.01 A Gaussian noise (seed 0);
median per row. tblite restarts each SCF from the previous call's
density, as in the searches. Rows in
`data/benchmarks/force_call_benchmark.csv`.

| Engine | Precision | CPD + MA pair | Endo adduct | xTB saddle R001 |
|---|---|---|---|---|
| GFN2-xTB (tblite) | float64 | 3.32 ms | 3.13 ms | 3.26 ms |
| AIMNet2-NSE | weights mostly float32 | 4.26 ms | 4.28 ms | 4.28 ms |
| ANI-1xnr | float64 | 4.08 ms | 4.16 ms | 4.00 ms |
| UMA-S 1.2.1 (omol) | float32 | 38.8 ms | 38.7 ms | 37.7 ms |
| MACE-OMol25 extra_large | float64 | 222 ms | 224 ms | 218 ms |

All 20 atoms. MACE used one core: 24.4 s of CPU time against 24.8 s of
wall time for 103 calls plus loading, and VECLIB_MAXIMUM_THREADS=1 gives
the same 217 ms. Correction to 7.8: its Mac rows (277 ms at 5 atoms,
1151 ms at 20) were taken with other jobs running; on an idle core
MACE costs 218 ms, about 5x less. On the pair, MACE takes 54x
ANI-1xnr's time and 67x xTB's; ANI-1xnr and AIMNet2 sit within 1.3x of
xTB. UMA costs 39 ms, so MACE takes 5.7x UMA's time, not the
about 10x of 7.6 (also measured under load). The 4.5 ms of 7.16 repeats as 4.0-4.2 ms. Wall-time costs in 7.6,
7.13 and 7.19 stand (the real runs shared the machine); only the
per-call comparison changes. REPORT.md 4.5 and the LaTeX cost table
said 1150 ms and 'about 10x' for UMA; both corrected the same day.

UMA first failed to load: torch compiles part of the model, and its
precompiled header in the system temp folder had a changed mtime, so
clang refused it. Run with TMPDIR and TORCHINDUCTOR_CACHE_DIR pointing
at a fresh folder; deleting the stale
`$TMPDIR/torchinductor_$USER/precompiled_headers` folder fixes it for
later runs.

Machine: Apple M5, 10 cores (4 performance, 6 efficiency), 16 GB. The
timings above ran on a performance core: forced onto the efficiency
cores (`taskpolicy -c background`), xTB on the pair takes 20.5 ms
against 3.2 ms by default. Eight jobs on four performance cores would
put some on efficiency cores, which fits the 5x slower MACE call of 7.8.

UMA size, counted on the loaded model: uma-s-1p2p1 holds 291.5 million
parameters (64 experts per mixed layer) and, with fairchem's default
`merge_mole=True`, merges them into 6.3 million for the CPD + MA pair
before the first call. It runs in float32 on CPU (fairchem's `nitro`
mode needs CUDA) and compiles the merged model (`compile=True`).

### 7.22 The report updated with the DFT check (2026-11-25)

The LaTeX report (`reports/present_study/main.pdf`, now 14 pages) carries
7.20. Before the update, every number in it was checked: running
`scripts/report/report_figures.py` in a scratch copy rebuilt
`numbers_table.tex` byte for byte, and the text claims matched it and the
refine CSVs. New numbers below come from `data/<system>/checks/dft_compare.csv`
and `dft_summary.csv`.

- Figure 4 compared reaction free energies with gas-phase tables. D23
  dropped the tables, so `fig4_dft` replaces it: engine minus DFT on the
  engine's own structures, every barrier and reaction energy, symlog
  axis. New `generated/dft_table.tex` (mean absolute barrier error per
  system, range of the median DFT force). Figures 5 and 6 gain open
  markers for DFT on each engine's structures (`dg_barrier_dft_<T>`); the
  appendix table gains two DFT blocks.
- Barriers within 1 kcal/mol of DFT: UMA 18 of 22, MACE 17 of 23, AIMNet2
  2 of 29, xTB 3 of 21, ANI-1xnr 1 of 13. Too low: xTB 16 of 21.
- HCOOH at 1000 K, DFT free-energy barriers on each engine's structures,
  decarboxylation / dehydration: xTB 68.81 / 64.55, AIMNet2 76.89 / 73.27,
  UMA 67.67 / 63.28, MACE 67.08 / 63.26, ANI-1xnr 80.50 / 62.83.
  Dehydration leads on every engine's structures (3.6-4.4; ANI-1xnr 17.7),
  so xTB's reversed order (9.8 the other way) comes from its energies.
- Diels-Alder at 298.15 K, DFT on each engine's structures, endo / exo:
  xTB 20.46 / 22.40, AIMNet2 19.84 / 22.30, UMA 22.52 / 24.54, MACE
  21.60 / 23.99. Endo leads by 1.9-2.5 (reported 2.2).
- HCHO + NH3 -> aminomethanol at 298.15 K, DFT on all five engines'
  structures: 37.65-39.21, above the literature guides (31.4; about 34).
- Reaction energies: xTB's CO-forming errors are +46.2 (hcooh R002,
  hcooh_h2o R003) and +38.7 (hcho_nh3 R006); UMA and MACE are within 0.1.
- New outlier, cpd_ma R001 (C5H6 + C4H2O3 -> C9H8O3). DFT puts the
  product 35.9, 42.50, 43.37 and 36.84 above the reactants on the xTB,
  UMA, MACE and ANI-1xnr structures: above each engine's DFT saddle
  energy (29.0, 31.5, 31.9, 20.1). Engine minus DFT: UMA -17.6, MACE
  -17.8, xTB -34.5, ANI-1xnr -33.9. It makes up most of UMA's and MACE's
  cpd_ma reaction-energy means (2.26 and 2.55). The product is two
  five-membered rings joined by one C-C bond (1.585 A on UMA's
  structure). All four ORCA runs are RHF singlets, converged in 16
  cycles. So the product may not be a DFT minimum, or it may be a singlet
  biradical that closed-shell DFT overrates. An open-shell
  (broken-symmetry) single point has not been run.
- Also fixed in the report: the stale "DFT on hold", "no IRC" and "no
  DFT reference" lines, the missing xTB row in the cost table, and
  "AIMNet2 above the two OMol25 models by 2.2-21.5" (that range is from
  their mean; against UMA alone the exo gap is 1.4).

### 7.23 cpd_ma R001 is a singlet biradical (2026-12-03)

7.22 left the one-bond CPD + MA adduct (R001) above every engine's DFT
saddle on closed-shell (RHF) single points. `scripts/checks/dft_open_shell.py`
reran the saddle and the product of each engine that confirmed R001
(xTB, UMA, MACE, ANI-1xnr) as unrestricted wB97M-V/def2-TZVPD with
`BrokenSym 1,1`: ORCA converges the triplet, flips one spin and
converges the broken-symmetry (BS) singlet. Rows in
results/dft_open_shell/cpd_ma/<engine>/points.jsonl, summary in
data/cpd_ma/checks/dft_open_shell.csv. Each job took 8-12 min on 4
processes.

| Structures | <S^2> BS, product / saddle | Gain, product / saddle | Reaction energy, engine / RHF / BS | Barrier, RHF / BS |
|---|---|---|---|---|
| xTB | 0.85 / 0.39 | -8.14 / -0.92 | 1.44 / 35.90 / 27.76 | 29.00 / 28.08 |
| UMA | 0.99 / 0.66 | -18.90 / -3.69 | 24.93 / 42.50 / 23.60 | 31.48 / 27.79 |
| MACE | 1.00 / 0.68 | -19.87 / -4.15 | 25.54 / 43.37 / 23.50 | 31.92 / 27.77 |
| ANI-1xnr | 0.99 / 0.00 | -17.50 / 0.00 | 2.90 / 36.84 / 19.34 | 20.10 / 20.10 |

(kcal/mol; gain = min(0, E_BS - E_RHF).) The product is an open-shell
singlet: <S^2> near 1 and the triplet only 1.3-1.7 above the BS state
on the UMA, MACE and ANI-1xnr structures. The mapped SMILES of the frozen
reaction already drew it as charge-separated ([C+] and [C-]). With the
BS energy it lies 4.2 below the BS saddle on UMA's structures, so the
7.22 anomaly came from the closed-shell reference. Engine minus DFT,
reaction energy: UMA -17.6 -> +1.3, MACE -17.8 -> +2.0, xTB -34.5 ->
-26.3, ANI-1xnr -33.9 -> -16.4. Yamaguchi's spin projection would lower
the product by a further 1.3-1.6 and the UMA/MACE saddles by 5.1; the
BS energies are used (no projection). The DFT twins (D24) take the lower
of the two energies for these eight structures.

### 7.24 Network states lost their stereo keys (F17, 2026-12-03)

**F17: `assemble` matched MD states (connectivity keys) against species
stored under stereo keys (D12).** The first `nrnet rank` of cpd_ma kept
2 of 38 reactions for UMA: 8 were dropped as `species_not_ok` because a
state such as `C9H8O3-a4746096` (exo adduct, R008) has no species row;
refine stores it as `C9H8O3-a4746096-sa526c411`. The frozen candidate's
`product_keys` carry the stereo key; `state_a`/`state_b` do not. Fix:
`assemble.with_stereo_states` swaps, on each side, one state key for the
reacting molecule's stereo key with the same connectivity
(`chem.connectivity_key`), so endo and exo become two states. Check: the
three small systems (no stereocentres) rank exactly as before on all 30
networks (same products and scores; only the order of tied R2 scores
moved, because states are now added in sorted order). cpd_ma, xTB: 4 ->
17 states, 2 -> 11 reactions; UMA and MACE: 15 states.

### 7.25 LSODA stalls or stops on two cpd_ma networks (F18, 2026-12-03)

**F18: LSODA did not finish on the xTB twin at 493.15 K** (no answer
after 27 CPU minutes) and stopped with "Unexpected istate" on the
ANI-1xnr twin without its barrierless steps at 298.15 K. Rates there span
1e-25 to 1e13 per second. Measured on all 60 network and temperature
pairs (scratch scripts, 2026-12-03):

- LSODA needed at most 3,649 right-hand-side calls where it finished,
  and its populations summed to 1 within 1.3e-5.
- Radau agreed with LSODA within 1.4e-8 everywhere both finished, but
  took over 10 s on four networks where LSODA took 0.01 s.
- BDF agreed within 3e-5 and failed once ("step size less than
  spacing", as on the toy network in PLAN section 7).
- The matrix exponential (`scipy.linalg.expm(K t)`) is not usable:
  populations summed to 0.69-4.5 (K t reaches 4e16, and scaling and
  squaring loses the zero column sums).

Fix: `kinetics.integrate_kinetics` runs LSODA with a budget of 50,000
right-hand-side calls (`MAX_RHS_CALLS`, 14x the most it needed) and
reruns with Radau when LSODA exceeds it or fails. Both problem networks
then finished in under 0.1 s. Test: `test_simulate_falls_back_to_radau`.

The noise budget (E5) solves 1,000 noisy copies of each twin per
temperature. On hcho_nh3 at 600 K, LSODA solved 4,996 of 5,000; in the
other 4, Radau also failed and BDF solved 1. Such draws are counted in
the `unsolved` column of network_noise.csv and left out of the
fractions. BDF agreed with LSODA within 6.9e-5 on the draws both
solved.

### 7.26 Networks: each engine against its DFT twin (PLAN D24, 2026-12-03)

`scripts/checks/dft_networks.py` wrote one twin per engine and system
(results/refine/<system>/dft_<engine>/); every ok structure had a DFT
energy, so no twin lost a step. All 40 networks were ranked with
`nrnet rank`; `scripts/checks/network_compare.py` wrote
data/<system>/checks/network_{yields,agreement,rankers,swap,noise}.csv
(about 1 min per system). Main product = largest R4 yield after 1 h,
at least 1%, else no_reaction.

Engine against its twin, same main product?

| System, T | xTB | UMA | MACE | AIMNet2 | ANI-1xnr |
|---|---|---|---|---|---|
| hcooh 1000 | no (CO2+H2 1.00 vs CO+H2O 0.895) | yes | yes | yes | yes |
| hcooh_h2o 1000 | no (CO2 route 1.00 vs CO 0.895) | yes | yes | yes | yes |
| hcho_nh3 298 | yes (no reaction) | yes | yes | yes | yes |
| hcho_nh3 600 | no (aminomethanol 0.997 vs none) | yes | yes | yes | yes |
| cpd_ma 298 | yes (endo) | yes | yes | no (none vs endo 0.985) | yes (none) |
| cpd_ma 493 | no (endo 0.90 vs exo 0.655) | yes | no (exo 0.56 vs endo 0.54) | yes | yes (none) |

Twin against the UMA twin: dft_aimnet differs on hcooh_h2o (CO2 + H2 +
H2O 0.683 vs CO + 2 H2O 0.902); dft_ani1xnr on cpd_ma at both T (no
Diels-Alder step); dft_xtb on cpd_ma 493 (exo 0.655 vs endo 0.638).

Swaps (twin with part of the engine's numbers): xTB flips hcooh and
hcooh_h2o with its barriers alone and with its reaction energies alone;
on hcho_nh3 600 only its reaction energies flip it. AIMNet2's barriers
alone stop the Diels-Alder reaction at 298 K. On cpd_ma 493 the reaction
energies of xTB, MACE and AIMNet2 each swap endo and exo. Checks: swap
"none" equals the twin and sigma 0 changes nothing, on every twin.

Noise on the UMA twin's barriers, % of 200 draws with a new main product
(sigma 0.5 / 1 / 2 / 3 kcal/mol): hcooh 0/0/7.0/15.0; hcooh_h2o
0/0/7.5/15.5; hcho_nh3 298 and 600 all 0 (2 unsolved draws at 600);
cpd_ma 298 0/8.0/27.5/29.5; cpd_ma 493 7.0/26.5/45.5/45.0.

Rankers on the 30 twins (top-1 against R4): R0 4 of 28, R1 28 of 30, R2
27 of 30, R3 28 of 30; mean top-3 overlap 0.57, 0.92, 0.97, 0.98. Ties
in R2 are ordered by insertion (7.24).

### 7.27 Known steps against DLPNO-CCSD(T) (PLAN D25, 2026-12-03 to 04)

`scripts/checks/ccsdt_single_points.py`, DLPNO-CCSD(T) def2-TZVPP
def2-TZVPP/C def2/JK RIJK TightPNO TightSCF, 28 structures (UMA's;
MACE's for hcooh_h2o R002). First run: H2 failed three times ("Number of
processes (4) exceeds number of pairs (1)"; fix: processes capped at the
number of correlated pairs) and all four 20-atom cpd_ma jobs stopped in
Startup (the OpenMPI build without Fortran; rerun with a Fortran build).
The cpd_ma saddles took 52-68 min, the adducts 34 min, on 4 processes.
T1 diagnostics 0.006-0.022.

Electronic barriers (kcal/mol), CCSD(T) / wB97M-V on the same shapes:
HCOOH decarboxylation 75.98 / 73.93; dehydration 72.88 / 71.72;
water-assisted decarboxylation 49.65 / 46.89; HCHO + NH3 to aminomethanol
30.42 / 27.21; aminomethanol dehydration 60.89 / 59.71; HCHO to CO + H2
87.27 / 86.95; Diels-Alder endo 7.44 / 7.41; exo 9.50 / 9.55. Mean
absolute deviation of each column from CCSD(T): wB97M-V 1.3, UMA 1.3,
MACE 1.3, AIMNet2 7.2, xTB 10.7, ANI-1xnr 12.1 (engines on their own
shapes). CCSD(T) puts dehydration 3.1 below decarboxylation and endo 2.1
below exo. Summary: data/benchmark/ccsdt_compare.csv.

### 7.28 Report revised: formal text, legends, larger figures (2026-12-07)

`reports/present_study/main.pdf` is now 23 pages (was 17). No number
changed; the check counts were re-read from the CSVs (barriers within
1 kcal/mol of DFT: UMA 19 of 22, MACE 17 of 23; xTB too low on 16 of 21).

- Figure 6 (barriers) legend did not match the plot: the legend showed
  filled markers and one open circle for DFT, while the plot drew DFT as
  an open marker of each engine's own shape (squares, triangles, hollow
  plus and cross shapes). The legend now shows each engine's filled and
  open marker side by side. AIMNet2-NSE and ANI-1xnr moved from plus and
  cross to diamond and down-triangle in every figure, so that their open
  versions read clearly. Filled markers are drawn over larger open ones,
  so agreement shows as a filled marker inside an open one.
- Figure 7 (selectivity) legend now shows the bar and open-circle colours
  of the three families; Figure 4 (networks) keys each engine by its
  position in the row of squares, since two engines share each colour.
- Figures enlarged: fonts 8 to 9.5 pt; side-by-side panels stacked
  (Figures 5 and 7); Figure 4 split into two full-width parts
  (`fig_networks_a.pdf`, `fig_networks_b.pdf`, the second as a continued
  float); yield legends wrapped to two rows so the bars use the panel.
- Text rewritten in a formal register: the abstract names the four
  systems and their reactions before any finding; terms are defined at
  first use, with equations for the bias, bond criterion, barrier,
  rescored energy, Eyring rate, master equation, mean absolute error,
  rate ratio and noise model. "DFT twin" is called the DFT-rescored
  network in the paper. Planned work stays as text only, with no empty
  figures.

### 7.29 Review of 2026-12-07: checks, a counting fault, sources

**F19: freeze over-counted events per reaction.** When a group of events
still yielded one stereo pair, `build_candidates_from_group` set the
reaction's `n_events` to the whole group, including events whose pairs were
rejected for changing on relaxation. CPD + MA: per-reaction counts sum to
56, retained events (events minus rejections) 49. R006 lists 2 events but
stores 1 pair, so the other 6 extra events are in R009 (12 listed, 6
accepted). The small systems are unaffected (sums equal the retained
counts: 98, 56, 20). Fixed in `nrnet/nanoreactor/candidates.py`
(`n_events = counts[stereo_pair]`); the stored frozen sets were not
re-frozen. Unsearched events in CPD + MA: 3, not 10.

- Noise in closed form (`scripts/checks/noise_formula.py`,
  `data/benchmark/noise_formula.csv`): P_flip = Phi(-gap / (sqrt(2)
  sigma)) with the gap from the UMA rescored network: HCOOH 4.39,
  HCOOH + H2O 4.40, CPD + MA 2.02 (298 K) and 1.93 kcal/mol (493 K).
  Formula against simulation (%), sigma 0.5 / 1 / 2 / 3: HCOOH
  0.0/0.1/6.0/15.0 against 0/0/7.0/15.0; HCOOH + H2O 0.0/0.1/6.0/15.0
  against 0/0/7.5/15.5; CPD + MA 298 K 0.2/7.7/23.8/31.7 against
  0/8.0/27.5/29.5; 493 K 0.3/8.6/24.8/32.5 against 7.0/26.5/45.5/45.0
  (fails: near tie, reaction energies decide). Largest sigma for a 5 %
  risk: 1.89, 1.89, 0.87, 0.83 kcal/mol.
- Shared reactions (`scripts/checks/common_subset.py`,
  `data/benchmark/common_subset_mae.csv`), MAE against DFT with 95 %
  bootstrap intervals (10,000 draws, seed 0). All five models, 10
  reactions: xTB 7.25 [4.60, 9.94], UMA 0.17 [0.04, 0.32], MACE 0.34
  [0.20, 0.49], AIMNet2 5.23 [2.92, 8.13], ANI-1xnr 16.19 [10.12, 23.94].
  Four open-shell models, 17 reactions: xTB 9.94 [6.60, 13.61], UMA 0.43
  [0.20, 0.77], MACE 0.60 [0.34, 0.93], AIMNet2 4.89 [3.39, 6.79].
- Radical bound (`scripts/checks/radical_bound.py`,
  `data/benchmark/radical_bound.csv`): k_hom <= k_coll c0 exp(-dG0/kT),
  hard spheres of 4 A, dG0 from the UMA rescored free energies. HCOOH ->
  HOCO + H at 1000 K: dG0 67.9, k <= 2.5e-5 1/s, at most 8.1e-5 of the
  dehydration rate (0.31 1/s); HCOO + H: dG0 81.2, at most 1.0e-7.
  HCHO + NH3 at 600 K: HCO + H at most 2.2e-10, NH2 + H 1.8e-17 of the
  addition rate.
- Sources: the gas-phase channel order of formic acid now cites Saito et
  al., J. Phys. Chem. A 109, 5352 (2005) (shock tubes, 1300-2000 K,
  dehydration the main channel). The 2.2 kcal/mol endo-exo value had no
  primary source and is removed from the report (selectivity figure,
  numbers table, text); the coupled-cluster gap, 2.1 kcal/mol in
  electronic energy, is the reference instead.
- Report: "within 0.05 kcal/mol" on the Diels-Alder coupled-cluster
  comparison is now "within 0.1" (exo 9.50 against 9.55). Rewritten with
  standard tenses, a 200-word abstract that leads with the two findings
  (reference limit; accuracy rule), contributions set against Marks et
  al., Zhang et al. and AIMNet2-rxn, Transition1x and Singh et al. (JCTC
  2024) cited, definitions moved to an appendix, and a short outlook in
  place of the goals table. The data-versus-architecture claim is
  narrowed: two models with the same data cannot show the effect of data.
- ANI-1xnr against its training level (`dft_single_points.py --engine
  ani1xnr --model "BLYP def2-TZVPP def2/J" --label blyp_sp`, 72 points;
  `dft_compare.py --label blyp_sp --out-name blyp_compare.csv`;
  `scripts/checks/ani_blyp_split.py`, `data/benchmark/ani_blyp_split.csv`).
  Barrier MAE per system, ANI minus BLYP / BLYP minus wB97M-V / ANI minus
  wB97M-V: HCOOH (2) 9.29 / 9.49 / 18.79; HCOOH + H2O (4) 4.56 / 6.93 /
  10.69; HCHO + NH3 (3) 17.40 / 8.69 / 26.09; CPD + MA (4) 8.95 / 4.79 /
  13.59. Over all 13: 9.6 / 7.1 / 16.4. Reaction energies: 8.1-25.7 /
  4.3-12.0 / 12.6-32.6. No dispersion correction; the training level used
  TZV2P with pseudopotentials in CP2K.

### 7.30 DFT saddle points from the engines' saddles (review, 2026-12-07 to 08)

`scripts/checks/dft_saddles.py` refines HCOOH, HCOOH + H2O and HCHO + NH3
with DFT, one Sella search per engine saddle (72 seeds, 20 reactions), and
counts the ORCA runs per stage. Two processes since 2026-12-07 13:25: run A
(HCOOH + H2O) and run B (HCOOH, then HCHO + NH3); logs
`runs/dft_saddles/{a,b}.log`, one line per finished reaction in
`runs/dft_saddles/progress.log`. HCOOH finished on 2026-12-07 at 17:26
(4 of 4 reactions, 18 seeds). By 2026-12-08 07:31, all 50 seeds had
converged to a DFT saddle: 15 gave the first confirmed saddle of their
reaction, 33 landed within 0.02 kcal/mol of it, and 2 gave a different,
higher confirmed saddle (HCOOH + H2O R004 from AIMNet2-NSE, 18.2 kcal/mol
above MACE-OMol25's; HCHO + NH3 R007 from GFN2-xTB, 47.7 above
AIMNet2-NSE's), which the lowest-saddle rule drops. The first seed of a reaction costs 12 to 263 min
(endpoint relaxations up to 373 runs, end check up to 231, about 25 s per
run with both processes on 4 cores each); later seeds 1 to 7 min.

**F20: one unconverged SCF stopped run A.** At 07:31 on 2026-12-08, run A
stopped after 4 of 9 reactions, in R005 while relaxing the endpoints of the
AIMNet2-NSE seed's pair (a 4-atom doublet: CO2 with an H atom 10 A away).
ORCA's SCF started from the previous step's orbitals (AutoStart), moved
between -189.12 and -177.6 Eh, and reached its 125-cycle limit 4e-8 Eh from
convergence. ORCA ends such a run without an error code, so ASE raised
ParseError, which the script did not catch. AutoTRAH, ORCA's usual
fallback, is off with the self-consistent VV10 term of wB97M-V. The same
input from a fresh guess converged in 39 cycles (-189.1180195 Eh); with
SlowConv, in 108 cycles (-189.1180188 Eh). Fix in `dft_saddles.py`: a
failed run is repeated once from a fresh guess (orca.gbw deleted) with up
to 500 cycles, counted as one more ORCA run (`scf_retries` in each seed
row); a seed whose runs still fail is logged as engine_error, and the run
goes on. Checked by forcing a failure (MaxIter 1): one retry, forces read,
settings restored, -189.1180180 Eh. Run A restarted at 07:39; finished
reactions and species are kept and R005 is searched again (its two earlier
seed rows stay in seeds.jsonl; dft_saddle_summary.py takes the latest row
per seed). Run B still runs the old code.

**F21: mpirun crashed once.** At 12:54 on 2026-12-08, the restarted run A
stopped again, in R006 while relaxing the endpoints of its one seed (8
atoms, singlet). This time mpirun itself (OpenMPI 4.1.8) died with a
segmentation fault in its PMIx logging code (`pmix_server_log_fn`,
`orte_rml_oob_send_buffer_nb`) during ORCA's startup program, before any
SCF. ORCA exited with status 11 and ASE raised CalledProcessError, which
the F20 fix did not cover. It is a fault of the launcher, not of the
chemistry: the first in more than 5,338 ORCA runs of this check (the runs
in the seed rows; species runs come on top). The retry now also covers a
failed ORCA process, with the same fresh-guess repeat, and such failures
end a seed as engine_error. Checked with a stand-in run that fails once:
one retry, the 500-cycle block used once, settings restored, orca.gbw
deleted. R006's endpoint relaxations had run for 4.5 h and are lost
(endpoints are kept in memory only). New option `--reaction`: HCOOH + H2O
restarted at 12:57 as two processes, R006 alone and R007, R008 and R010
together. All 10 reaction signatures of the system differ, so no reaction
reuses another's result, and the split cannot change any outcome. Run B
(old code) had 2 seeds left in its last reaction, HCHO + NH3 R013.

Run B ended at 13:12 on 2026-12-08 (exit 0; HCHO + NH3 7 of 7). R006
ended at 15:39 (its one seed, AIMNet2-NSE: 376 runs, no retry) and R007,
R008 and R010 at 19:11 (exit 0, no retry); nothing failed after F21. The
run was not split further when R006 ended: refine reads the finished
reaction ids once at start, so a second process on R010 would have needed
the first one killed between two reactions, and only 4 of the 10 cores are
performance cores. The ASE warning "Geometry optimization did not
converge!" in the logs is spurious: ase/io/orca.py takes every gradient run
for an optimization and warns when "THE OPTIMIZATION HAS CONVERGED" is
missing; Python prints it once per process.

Final numbers (`dft_saddle_summary.py`; data/benchmark/dft_saddle_barriers.csv
and dft_saddle_seeds.csv). All 72 seeds reached a DFT saddle (20
reactions). Sella gradients, median (range): GFN2-xTB 11.5 (10-35), UMA 9.5
(7-12), MACE-OMol25 10 (7-15), AIMNet2-NSE 14.5 (8-63), ANI-1xnr 17.5
(13-26). Seeds that ended more than 1 kcal/mol above the saddle the
reaction kept: HCOOH + H2O R004 from AIMNet2-NSE (+18.22) and HCHO + NH3
R007 from GFN2-xTB (+47.74). In HCHO + NH3 R013, AIMNet2-NSE's saddle lies
0.13 kcal/mol below UMA's in electronic energy, but the reaction keeps
UMA's (lowest free energy at the first temperature); the other three seeds
land within 0.02 of UMA's. Electronic barrier from the separated reacting
molecules, DFT on the engine's saddle against DFT on the DFT saddle, mean
|difference| (max; n): xTB 5.68 (61.69; 13), UMA 0.07 (0.41; 13), MACE
0.04 (0.25; 15), AIMNet2 8.75 (40.28; 17), ANI 7.40 (37.02; 9); the
engine's own barrier against the DFT saddle: 11.25, 0.31, 0.77, 9.67,
10.98. ORCA runs: 6,817 for 20 reactions, median 296 per reaction
(105-902), 15% of them in Sella; 34.6 h of seed time (species stage and
the two lost searches not counted), about 30 h elapsed on up to three
processes.

DFT networks (`nrnet rank --engine dft`, `dft_network_compare.py`):
HCOOH at 1000 K, CO + H2O 91.0% and CO2 + H2 9.0%; HCOOH + H2O at 1000 K,
CO + 2 H2O 91.1% and CO2 + H2 + H2O 8.9% (after F22; 36.1, 25.4 and 38.5%
unreacted before it); HCHO + NH3, no reaction within the hour at 298.15
and 600 K. HOCO (CHO2-063d45b9) keeps an imaginary frequency with DFT, so
HCOOH + H2O R007 drops out of that network (species_not_ok). Every
DFT-rescored copy gives the DFT main product in all four cases; of the
engines' own networks only xTB's differ (CO2 + H2 in both formic acid
systems, aminomethanol at 600 K). Report: Methods 3.4, Results 4.6, the
per-engine table as Table S3 of the Supporting Information
(generated/dft_saddle_table.tex, written by report_figures.py), and a
sentence in the abstract and the conclusions (layout: 7.31).

**F22: steps that join the same two states overwrote each other.** Found
because the HCOOH + H2O DFT network left 38.5% unreacted after 1 h at
1000 K, against none for HCOOH alone, although its bare steps have the same
free-energy barriers (R001 68.04, R003 63.41 kcal/mol; 68.04 and 63.43 in
HCOOH). `build_network` (src/nrnet/network.py) adds two directed edges per
reaction to a networkx DiGraph, and add_edge on an existing pair replaces
its attributes, so when two reactions joined the same two states, the one
listed later won, whatever its barrier. In HCOOH + H2O the water-assisted
variants (R002, R004) come after the bare steps (R001, R003) and join the
same whole-box states, the water being a spectator in the bare steps.
`scripts/checks/parallel_steps.py` lists every such pair
(data/benchmark/parallel_steps.csv): only HCOOH + H2O at 1000 K, in five
networks, MACE-OMol25 and its copy (both pairs), AIMNet2-NSE and its copy
(dehydration only) and DFT (both pairs); each time the slower step won, by
11.0 to 34.8 kcal/mol. No other system or network has such a pair. Fix:
`apply_barrier` merges a step into an existing edge with the sum of the
rate constants, effective TS -kT ln(exp(-G1/kT) + exp(-G2/kT)), clamped as
before; the edge keeps the labels of the lower step. The same overwrite sat
in the swap of `network_compare.py` (a dict keyed by the pair of states),
so ReactionBarrier now carries reaction_id (set in
assemble.candidate_barrier) and the swap matches by reaction. New test
test_parallel_steps_add_their_rates (both orders; fails on the old code);
tests/test_network.py, test_assemble.py, test_ranking.py and
test_literature.py: 42 passed. `nrnet rank` on all 43 networks and
`network_compare.py` on all four systems changed only the HCOOH + H2O
networks above. R4 yields at 1000 K, before and after: MACE CO 39.5% and
CO2 18.0% against 90.1 and 9.9; its copy 35.4 and 19.0 against 87.2 and
12.8; AIMNet2 CO 0 and CO2 26.1 against 28.4 and 21.8 (main product now
CO); its copy CO 0 and CO2 68.3 against 86.5 and 13.5 (now CO); DFT 36.1
and 25.4 against 91.1 and 8.9. For the report (d2f5602 and ad89812 say
otherwise): the AIMNet2-NSE copy no longer differs from UMA's for
HCOOH + H2O (the "CO2 + H2, 68%" of 7.26 was this bug); rankers on the 30
copies, top-1 against R4, R0 4 to 3 of 28, R1 28 to 29, R2 27 to 29 and R3
28 to 29 of 30 (7.26 has the old values); Figure 8(b) and the main-product
table redrawn.
The noise table is unaffected (UMA's copy has no pair). Two side findings.
(1) The R2 ranker orders exact ties by set iteration, which changes with
PYTHONHASHSEED; across all 43 networks one first place is tied (xTB's own
HCOOH + H2O network, CH2O3 + H2 against CO2 + H2 + H2O) and no reported
count uses it, so four rank files that differed only in a tie order were
restored. (2) The engine_barrier_mae_kcal column of
data/cpd_ma/checks/network_noise.csv was stale, from before the open-shell
correction (UMA 1.67, MACE 2.61, xTB 11.32; now 1.45, 2.42, 11.19); the
noise fractions are unchanged and nothing reads the column.

### 7.31 Report split into the paper and its Supporting Information (2026-12-08)

The review asked for 12 to 15 pages. `reports/present_study/main.pdf` now
has 15 pages with its references, and the new
`reports/present_study/supporting.pdf` (supporting.tex, built on its own
with tectonic) has 5. The Supporting Information takes the former
appendices (definitions, computational cost, checks on the frozen set, DFT
saddle points per model, event criterion, numbers behind the figures), the
coupled-cluster table and the details of the data statement, as Sections
S1 to S8 and Tables S1 to S5. The two documents cite each other's numbers
as plain text, so supporting.tex has to be checked whenever the main text
renumbers (it uses Equations 1 and 2, Section 4.6 and Figures 5 to 7). No
number or claim changed. To fit the references on page 15: references in
two columns at footnotesize; float, caption and display spacing reduced
(textfloatsep 12 pt, floatsep and intextsep 10 pt, caption skip 6 pt,
display skips 7 pt); the abstract shortened from 220 to 206 words; repeated
wording cut in Sections 3.4, 4.6, 4.7, 5 and 6. The conclusions no longer
repeat the gap examples of Section 4.7, and DFT's largest deviation from
coupled cluster, 3.2 kcal/mol, now appears in Section 4.3 only.

### 7.32 Review of 2026-12-09: claims, figures, a GFN2-xTB baseline, gap errors

Claims. "Within 0.1 kcal/mol" (abstract, conclusions) now says "on average"
(mean 0.07 and 0.04, largest 0.41 and 0.25, Table 6). The reference-limit
sentence now uses the shared-reaction errors, UMA 0.17 and MACE 0.34,
against DFT's 1.3 from DLPNO-CCSD(T). To two decimals the mean deviations
from coupled cluster are DFT 1.35 (8 steps), UMA 1.28 (7), MACE 1.31 (8),
so the text says "as accurate as DFT", not "exactly". The flip formula is
written Phi(-Delta/(sqrt(2) sigma)) with sigma defined in the abstract;
"four of six system-temperature cases"; the missing full stop in the
conclusions is back.

Cost estimate (`scripts/checks/dft_cost_estimate.py`,
data/benchmark/dft_cost_estimate.csv). The "about five weeks" in the paper
had no written source. Rebuilt: force calls of each engine's reaction
refinement times one ORCA EnGrad on 4 cores (orca_benchmark.csv: 7.37,
16.03, 11.15 and 272.94 s for hcooh, hcooh_h2o, hcho_nh3, cpd_ma). UMA:
39,065, 111,455, 91,296 and 240,016 calls, so 3.3, 20.7 and 11.8 days for
the small systems (35.8 days in all) and 758 days for cpd_ma. Small
systems with the other engines' calls: xTB 24.0, MACE 36.0, AIMNet2 41.7,
ANI-1xnr 32.5 days. The paper had said five weeks "for the four systems";
the estimate holds for the three small ones only, and cpd_ma would take
about two years. Molecule relaxations and DFT frequencies are not counted.
Paper (introduction), Supporting Information S2 and REPORT.md corrected.

DFT saddle searches against a GFN2-xTB start (`scripts/checks/
dft_saddle_starts.py`; dft_saddle_stages.csv, dft_saddle_paired.csv,
dft_saddle_single_start.csv). Stages over all 72 starts: endpoint
relaxations 1,966 (29%), Sella 1,041 (15%), frequencies 845 (12%), end
checks 2,965 (43%), 6,817 in all. Starts ran in the order UMA, MACE,
AIMNet2, xTB, ANI-1xnr, and the first start of a reaction paid for the
shared stages, so per-engine stage sums (UMA 2,776 runs, xTB 292) reflect
the order, not the engine; the new figure shows the stages for all starts
together. xTB starts are the usual xTB-then-DFT route. Paired on the
reactions both started, Sella runs: UMA 119 against 200 (13 reactions;
fewer in 11, as many in 2, more in none), MACE 128 against 200 (13;
12/1/0), AIMNet2 228 against 228 (14; 7/1/6), ANI-1xnr 159 against 158
(9; 3/1/5). xTB's two long searches: hcooh R002 (35) and hcooh_h2o R003
(32). A whole refinement of the 13 reactions costs 2,689 runs from UMA's
starts and 2,770 from xTB's, which reached the same saddles: 2.9% saved.
Median DFT force on the start (eV/A): xTB 1.69, UMA 0.16, MACE 0.21,
AIMNet2 1.32, ANI-1xnr 2.36; median RMSD from the start to the DFT saddle:
0.064, 0.007, 0.011, 0.145, 0.135 A.

Gap errors (`scripts/checks/gap_errors.py`, data/benchmark/gap_errors.csv):
an engine's own barrier gap minus that of its twin, which equals the
difference of its two electronic barrier errors (the same at both
temperatures up to rounding). UMA: hcooh +0.60, hcooh_h2o +0.61, cpd_ma
-0.02 (endo +0.68, exo +0.66). MACE +0.57, +0.57, -0.69. xTB -14.04,
-14.05, +0.39 (its Diels-Alder errors, -12.46 and -12.07, cancel). AIMNet2
-3.13, -3.16, -1.37. ANI-1xnr -2.96, +4.92, no Diels-Alder pair. UMA's
values are a new column of the noise table: the independent-error rule
over-states its Diels-Alder risk.

Rankers. R0 counts 28 networks, not 30, because it ranks only products
with a reaction free energy at or below dg_threshold_ev = 0
(configs/search.yaml); the two dft_ani1xnr cpd_ma networks, without a
Diels-Alder step, have none. The paper now says so.

F19 and Figure 2. Figure 2 is drawn from the freeze totals (events, the
two rejection counts, kept = events minus rejections), which F19 did not
touch; the per-reaction n_events that F19 corrected are not drawn. Redrawn
with the current code, it shows the same numbers (652, 184, 173 and 111
events; 4, 10, 13 and 38 reactions), so the caption's note on F19 is gone.

Figures (scripts/report/report_figures.py). Figures 2 and 3: lines and
dots in place of two mirror-image hatches; Figure 3 ticks in whole
numbers. Figure 4: the drawn networks replaced by a grid, one row per step
(17) and one column per engine, steps from the reactant state above a
line and later steps below; the six detached radical steps (hcooh_h2o
R005, R007, R009; hcho_nh3 R001, R010, R011) moved to SI Table S2. Figure
5: markers spread in a beeswarm, with each engine's MAE: barriers xTB
11.2, UMA 0.7, MACE 1.3, AIMNet2 6.7, ANI-1xnr 16.4; reaction energies
16.6, 0.1, 0.3, 2.5, 19.5 kcal/mol. Figure 6: thicker literature bars in
their own lane, "ANI-1xnr: no saddle point" inside both Diels-Alder rows.
Figure 8: the HCHO + NH3 panels removed (every network leaves at least
99.9% unreacted at 298 and 600 K except xTB's at 600 K, 99.7%
aminomethanol; now said in the caption) and a gap inside each pair. New
Figure 9: (a) the stages of the DFT searches and the Sella runs per start;
(b) flip probability against sigma, Equation 10 for gaps of 4.4 and 2.0
kcal/mol with the simulated shares and 95% Wilson intervals (200 draws
minus unsolved ones).

Text. One term, "rescored copy", in the paper and the Supporting
Information (code, REPORT.md and this log keep "twin"). Sections 4.4 and
4.6 now give one number per claim; the rest sits in Table 6 (the DFT
saddle table, back in the main text, with three new rows) and SI Table S5
(new row: largest DFT point above the saddle point on each engine's IRC
paths, xTB 2.86, UMA 0.45, MACE 0.09, AIMNet2 15.24, ANI-1xnr 10.19).
Section 4.1 had said that three steps "from the reactant state" survived
in every model in HCHO + NH3; aminomethanol's dehydration starts from
aminomethanol, so it now says three steps. The limitation on radicals
states the bound in words. References completed: AIMNet2-rxn (Sci. Adv.
12, eaea1557, 2026, eight authors), Bovolenta et al. (Phys. Chem. Chem.
Phys. 26, 18692, 2024), Feldmann et al. (J. Chem. Phys. 123, 034304,
2005), Wolf, Turney and Schaefer (Phys. Chem. Chem. Phys. 22, 25638,
2020), and volume and pages for AIMNet2 (Chem. Sci. 16, 10228) and
ANI-1xnr (Nat. Chem. 16, 727).

Layout. main.pdf 15 pages with references, supporting.pdf 5; abstract 206
words. Numbering: the DFT saddle table is Table 6 and the noise table
Table 7. In the SI the old S5 (DFT saddles) is gone, so the event
criterion is S5 and data and code S7; tables: S1 cost, S2 radical steps,
S3 coupled cluster, S4 event criterion, S5 numbers. Float pages must be
90% full; the repository URL may break (xurl; it had overflowed by
17.5 pt); \footnotesize now precedes thebibliography, which removed a
13.5 pt overfull last page.

### 7.33 Review of 2026-12-09, second pass: captions, legend, URL, references

Captions. Figure 3 said "Hatched: ... connects other minima, or failed",
but failed searches are dotted in the plot. The caption now names both
fills as the legend does: hatched for a saddle point that connects other
minima, dotted for a failed search. Figure 2's caption uses the same two
words (it had said "Lines" and "Dots").

Table S5. Both citations are right: Table S5 (numbers behind Figures 6
and 7) lists the seven forward barriers of Section 4.4, and its last row
("Largest, all systems") holds the IRC peaks, at most 15.24 kcal/mol
above the saddle point. The IRC citation now reads "Table S5, last row".

Figure 9b. The six-entry legend in the upper left covered the CPD + MA
493 K interval at sigma = 1 (26.5%, 20.9 to 33.0%). The legend now sits
below the plot in two columns; each Equation 10 curve heads the column of
the systems whose gap it uses (4.39 and 4.40 kcal/mol for HCOOH and
HCOOH + H2O; 2.02 and 1.93 for CPD + MA at 298 and 493 K). Figure height
unchanged at 2.85 in.

Repository URL. xurl broke it as "m / echanism_space_explorer" in the
main text and as "mechanism_ / space_explorer" in the SI, so a copied
link could carry a space. Both now stand on a line of their own. In the
SI the line also ends after the URL; otherwise three spaces stretched to
fill it (underfull, badness 10000).

References. [12], [13] and [21] now carry their titles, checked against
the publisher records: GFN2-xTB (J. Chem. Theory Comput. 15, 1652,
2019), omegaB97M-V (J. Chem. Phys. 144, 214110, 2016) and Ribeiro et al.
(J. Phys. Chem. B 115, 14556, 2011).

Noise rule. "A 2 kcal/mol gap needs sigma below 0.87" was loose:
2.00/2.326 = 0.86. The text now names the 2.02 kcal/mol gap of CPD + MA
at 298 K (2.02/2.326 = 0.87, as in Table 7).

Layout. The longer references pushed six reference lines onto a page 16.
The bibliography's paragraph skip (2 pt between entries, from the list
settings of \footnotesize) is now 0 pt, which restored 15 pages for
main.pdf; supporting.pdf stays at 5. One underfull line remains in
reference [4] (badness 5105): "arXiv:2505.08762" cannot break in the
narrow column, and that entry and the column width are unchanged.

### 7.34 Diels-Alder adduct count and the CPD + MA run total (2026-12-14)

Run total. The paper (Table 1 and Section 3.1) counts 150 CPD + MA
metadynamics runs: the 0.010, 0.015 and 0.020 Eh-per-atom groups of the
350-run sweep in section 1. REPORT.md said "350 for cpd_ma" in its
production line; it now says 150 and names the sweep.

Adduct count. The paper did not say how often the metadynamics formed a
Diels-Alder adduct. In `data/cpd_ma/checks/census.csv` (all 350 runs) the
exo adduct (C9H8O3-a4746096) appears in one run, T300_k0.01/g1/rep_18,
from frame 200, and that run is one of the 150. No run formed the endo
adduct (hand-built, section 4). `data/cpd_ma/md_sweep.csv` agrees:
norbornene_anhydride_adduct is True only for the k = 0.01 group. The
Table 1 caption now states this.

Layout. The caption grew by two lines. main.pdf still has 15 pages;
Figure 9 moved from page 12 to page 13, beside Table 6, and the end of
Section 4.6 and the start of 4.7 moved up to page 12. The title date
(9 December 2026) and the PDF creation date (2026-12-09 12:54:42 UTC)
are unchanged: the build ran with SOURCE_DATE_EPOCH=1796820882, the old
file's creation time. supporting.pdf was not rebuilt; the main-text
numbers it cites (Equations 1-2, Section 4.6, Figures 5-7) did not change.
