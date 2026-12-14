# Mechanism Space Explorer: status report

3 December 2026. Decisions are in `PLAN.md` (D1-D25); every fix and
check, with its numbers, is in `docs/discovery-log.md`.

## Summary

The question: if a nanoreactor study swaps density functional theory for
a machine-learned potential, does it predict different products, or a
different pathway to them?

What is built: one pipeline, end to end. xTB metadynamics discovers
reactions once; the reactions are frozen to disk; then every energy
engine re-optimizes the same molecules, searches the same transition
states and computes free energies, so any difference between the
resulting networks comes from the engine alone. Four reacting systems,
five engines (GFN2-xTB, MACE-OMol25, UMA-S 1.2.1, AIMNet2-NSE,
ANI-1xnr), each system reported at its own temperatures.

Status: all five engines have refined all four systems. DFT
(ωB97M-V/def2-TZVPD) does not repeat the full refinement: with the force
calls of the UMA refinement it would take about five weeks for the three
small systems and about two years for cpd_ma on the available machine
(discovery log 7.32). Instead, DFT single points
check every structure the engines stored, plus 80 IRC paths (section
4.2). The write-up with figures:
[reports/present_study/main.pdf](reports/present_study/main.pdf), with its
Supporting Information in
[reports/present_study/supporting.pdf](reports/present_study/supporting.pdf).

Findings so far:

1. **The engine changes the chemistry.** xTB makes HCOOH
   decarboxylation the faster channel; the OMol25 models make
   dehydration faster by 4-5 kcal/mol, as the literature reports. xTB
   puts every CO-forming reaction 39-46 kcal/mol above DFT, and DFT on
   xTB's own structures gives the reported channel order again.
2. **Training data matters more than architecture.** UMA and MACE, two
   different architectures trained on the same OMol25 data, agree
   within 0.5 kcal/mol on 13 of the 20 saddles they share and within
   2.7 kcal/mol on all of them, always on the same saddle geometry.
3. **Selectivity survives, absolute barriers do not.** Every engine that
   found both Diels-Alder saddles favours endo by 1.1-2.3 kcal/mol
   (reported: 2.2), but the endo barrier itself is 8.0 kcal/mol with
   xTB and 22-26 kcal/mol with the ML engines.
4. **Reaction training alone does not help here.** ANI-1xnr, trained on
   nanoreactor data at BLYP, confirmed the fewest transition states, no
   Diels-Alder saddle, and barriers 18 kcal/mol below to 16 above the
   OMol25 pair.
5. **The discovery and filtering stages lose information,** measured in
   section 6. A redesign of event detection was planned and has been
   dropped (PLAN D24); the networks use the reactions already frozen.
6. **DFT single points side with the OMol25 pair.** UMA and MACE stay
   within 1 kcal/mol of DFT on 19 of 22 and 17 of 23 barriers;
   AIMNet2 misses by 3.1-9.2 kcal/mol on average, xTB by 8.7-16.6 and
   ANI-1xnr by 10.7-26.1. UMA and MACE learned from this DFT level, so
   this is not an independent test (section 4.2).
7. **Whole networks change with xTB, almost never with UMA.** Each
   engine's network was compared with its DFT twin (same steps and
   structures, DFT energies; PLAN D24) by the yields after one hour.
   xTB changes the main product in 4 of 6 system-temperature cases, UMA
   in none, MACE once (a near endo/exo tie at 493 K), AIMNet2 once
   (its high Diels-Alder barriers leave the start unreacted at 298 K).
   For xTB on formic acid, its barriers alone or its reaction energies
   alone are each enough to flip the product (section 4.6).
8. **Coupled cluster puts DFT itself low on the small systems.**
   DLPNO-CCSD(T)/def2-TZVPP on UMA's structures for eight known steps
   (PLAN D25): DFT is 0.3-3.2 kcal/mol below it on the six small-system
   steps and within 0.05 on the Diels-Alder pair; UMA and MACE inherit
   these gaps. Mean absolute deviation: DFT, UMA and MACE 1.3 kcal/mol,
   AIMNet2 7.2, xTB 10.7, ANI-1xnr 12.1 (section 4.7).
9. **The one-bond CPD + MA adduct is a singlet biradical.** Broken-
   symmetry DFT lowers it by 17.5-19.9 kcal/mol; UMA and MACE then sit
   within 1.3 and 2.0 kcal/mol of DFT instead of 17.6 and 17.8 below
   (discovery log 7.23).

## 1. Systems, engines, temperatures

| System | Atoms | Start | Reported at |
|---|---|---|---|
| hcooh | 5 | formic acid, trans and cis | 1000 K |
| hcooh_h2o | 8 | formic acid + water | 1000 K |
| hcho_nh3 | 8 | formaldehyde + ammonia | 298.15 K, 600 K |
| cpd_ma | 20 | cyclopentadiene + maleic anhydride, endo and exo | 298.15 K, 493.15 K |

| Engine | Model | Trained on | Charge and spin |
|---|---|---|---|
| GFN2-xTB | tblite 0.8.0 | semi-empirical method | yes |
| MACE-OMol25 | extra-large | OMol25, ωB97M-V/def2-TZVPD | yes |
| UMA | uma-s-1p2p1, OMol25 task | OMol25 and other sets | yes |
| AIMNet2-NSE | aimnet2-nse_0 | ωB97M | yes |
| ANI-1xnr | torchani 2.12 | nanoreactor data, BLYP/TZV2P | no (closed-shell only) |
| DFT check | ORCA 6.1.1 | ωB97M-V/def2-TZVPD | single points only |

Checkpoints, checksums and licences are in `README.md`. Why other
potentials (NequIP, Allegro, SpookyNet, CHGNet, M3GNet, ANI-1x/2x,
Egret) are not used: `PLAN.md`, D21.

## 2. The pipeline as built

1. **Discovery.** GFN2-xTB RMSD metadynamics (xtb 6.7.1) inside a
   spherical wall, 300 K bath, 0.5 fs step, frames every 5 fs, 10 ps per
   run, settings after Zhang et al. (JCTC 2023) and Grimme (JCTC 2019).
   Production: 600 runs per small system (two push strengths, six groups
   of 50), 150 for cpd_ma (the 0.01-0.02 groups of its 350-run sweep; one
   run formed the exo Diels-Alder adduct, none the endo).
2. **Events.** Bonds are read from distances (1.2 x covalent radii). A
   molecule counts as a state if it lives at least 50 fs; an event is a
   change between two such states.
3. **Freeze.** Only the atoms whose bonds change are kept. Events with
   two or more radicals on one side are rejected (open-shell singlets
   and triplets are out of scope). Both sides are relaxed with xTB and
   must keep their identity. Events with the same reacting molecules,
   stereochemistry included, merge into one reaction; the first three
   become its starting pairs. Known literature reactions the MD missed
   are added by hand and flagged.
4. **Refine, per engine.** Every molecule is optimized and its
   frequencies computed. Every reaction is searched from each starting
   pair (13-image path, plain then climbing; ML engines also start once
   from xTB's saddle), refined with Sella, and accepted only with
   exactly one imaginary mode below -50 cm^-1 and both ends relaxing
   back to the expected molecules. The confirmed saddle with the lowest
   free energy is kept.
5. **Network.** One graph per engine and system, nodes the state of the
   whole box. A step with no barrier keeps its arrow with
   G(TS) = max(G_A, G_B).

## 3. Discovery

| System | MD events | Rejected: two radicals | Rejected: changed on relaxing | Reactions | Known in literature |
|---|---|---|---|---|---|
| hcooh | 652 | 554 | 0 | 4 | decarboxylation (found by the MD) |
| hcooh_h2o | 184 | 128 | 0 | 10 | water-assisted decarboxylation (found) |
| hcho_nh3 | 173 | 153 | 0 | 13 | aminomethanol dehydration (added by hand) |
| cpd_ma | 111 | 4 | 58 | 38 | Diels-Alder exo (found), endo (added by hand) |

The main channels are reproducible: 100 independent check runs find
most reactions the 200 main runs saw twice or more (hcho_nh3 2 of 2,
hcooh 2 of 3, hcooh_h2o 4 of 5; hcooh decarboxylation 44 and 24 events,
dehydration 17 and 8). Rare reactions are not converged.

## 4. Results

### 4.1 Coverage: confirmed transition states

| System (reactions) | xTB | AIMNet2-NSE | UMA | MACE | ANI-1xnr |
|---|---|---|---|---|---|
| hcooh (4) | 4 | 4 | 4 | 4 | 2 |
| hcooh_h2o (10) | 6 | 8 | 6 | 8 | 4 |
| hcho_nh3 (13) | 4 | 6 | 4 | 4 | 4 |
| cpd_ma (38) | 7 | 11 | 8 | 8 | 4 |

ANI-1xnr cannot treat radicals, so 2, 3, 3 and 1 reactions of these
systems are outside its reach.

### 4.2 Steps against DFT single points (kcal/mol)

DFT (ωB97M-V/def2-TZVPD, ORCA 6.1.1) on every stored saddle and molecule
of every engine: 467 jobs, no DFT optimization (`PLAN.md` D23, discovery
log 7.20). Engine minus DFT on the engine's own structures: mean absolute
barrier error per system, saddles in brackets; last column the range of
the per-system median DFT force on the engine's saddles.

| Engine | HCOOH | HCOOH + H2O | HCHO + NH3 | CPD + MA | DFT force, eV/Å |
|---|---|---|---|---|---|
| xTB | 9.86 (4) | 8.67 (6) | 16.59 (4) | 11.32 (7) | 0.99-1.97 |
| AIMNet2-NSE | 4.83 (4) | 3.07 (8) | 8.02 (6) | 9.21 (11) | 1.19-1.38 |
| UMA | 0.35 (4) | 0.25 (6) | 0.43 (4) | 1.67 (8) | 0.11-0.19 |
| MACE-OMol25 | 1.01 (4) | 0.52 (7) | 0.93 (4) | 2.61 (8) | 0.15-0.30 |
| ANI-1xnr | 18.79 (2) | 10.69 (4) | 26.09 (3) | 13.59 (4) | 2.17-3.08 |

- UMA and MACE learned from OMol25 at this level, so their match is not
  an independent test.
- xTB puts 16 of its 21 barriers too low and every CO-forming reaction
  39-46 kcal/mol too high. Rescored with DFT, every engine's structures
  give dehydration first for HCOOH at 1000 K (by 3.6-4.4 kcal/mol; 17.7
  on ANI-1xnr's) and endo first for the Diels-Alder pair (by 1.9-2.5).
- The one-bond adduct of cpd_ma R001 had looked wrong on closed-shell
  DFT (36-43 above the reactants, above each engine's saddle). It is a
  singlet biradical: broken-symmetry <S^2> 0.85-1.00, triplet 1.3-1.7
  above. All DFT values now use the lower of the closed- and open-shell
  energies; UMA and MACE are then +1.3 and +2.0 from DFT. The reactant of
  ANI-1xnr's R006 may still not be a DFT minimum (DFT puts the saddle
  38.9 below it; error +49.0, cpd_ma mean 1.8 without it).
- IRC paths from every saddle of the small systems and from the
  Diels-Alder saddles: 79 of 80 end on the reaction's molecules. On UMA
  and MACE paths the DFT peak sits on the engine's saddle (within 0.02;
  worst 0.45). Diels-Alder DFT upper limits (energies, MACE paths): endo
  7.4, exo 9.5.

### 4.3 Barriers (forward free energy of activation, kcal/mol)

Measured from the separated reacting molecules at 1 atm.

| Reaction | T (K) | xTB | AIMNet2 | UMA | MACE | ANI-1xnr | Literature |
|---|---|---|---|---|---|---|---|
| HCOOH -> CO2 + H2 | 1000 | 64.9 | 79.5 | 68.3 | 67.8 | 60.2 | dehydration dominant in the gas phase |
| HCOOH -> CO + H2O | 1000 | 74.7 | 79.1 | 63.3 | 63.4 | 45.5 | |
| HCHO + NH3 -> aminomethanol | 298 | 26.4 | 43.4 | 39.2 | 39.4 | 55.7 | about 34; 31.4 (B3LYP-D3(BJ), Zhang 2023) |
| aminomethanol -> CH2=NH + H2O | 298 | 60.8 | 58.5 | 55.1 | 55.0 | 41.0 | 55.0-55.9 (Feldmann 2005) |
| HCHO -> CO + H2 | 298 | 68.1 | 103.2 | 81.5 | 81.9 | 72.6 | |
| Diels-Alder endo | 298 | 8.0 | 25.5 | 23.2 | 22.0 | none found | endo kinetic |
| Diels-Alder exo | 298 | 10.3 | 26.6 | 25.2 | 23.7 | none found | exo minus endo 2.2 |

- HCOOH: dehydration minus decarboxylation is +9.8 (xTB), -0.4
  (AIMNet2), -5.0 (UMA), -4.4 (MACE), -14.7 (ANI-1xnr). Only xTB
  reverses the reported order.
- Water-assisted HCOOH steps were confirmed only by MACE
  (decarboxylation 79.8, dehydration 78.3) and AIMNet2 (dehydration
  106.2). At 1000 K and 1 atm they come out above the bare steps,
  because bringing in the water costs entropy; the reported lowering
  (up to about 16 kcal/mol, Wolf, Turney, Schaefer 2020) is in
  electronic energy, so a like-for-like comparison is still to do.

### 4.4 Engine agreement and alternative saddles

- UMA and MACE agree within 0.5 kcal/mol on 13 of their 20 shared
  saddles and within 1.0 on 15. The largest gaps are cpd_ma R005
  (2.7), hcho_nh3 R001 (2.2) and the Diels-Alder pair (1.2 endo, 1.5
  exo). The saddle geometries match (RMSD at most 0.06 A) and the
  electronic barrier moves with the gap, so the two potentials
  disagree on the same structure (log 7.19).
- ANI-1xnr departs from the UMA-MACE mean by -18 to +16 kcal/mol, in
  both directions; formaldehyde's hydroxycarbene isomer is not a minimum
  on its surface.
- Some reactions have a second confirmed saddle 2-44 kcal/mol from the
  kept one; the same alternatives appear in hcooh and hcooh_h2o for the
  same engine, so they are real (log 7.18).

### 4.5 Cost

Force calls: one Mac core with nothing else running, median of 30
calls (discovery log 7.21).

| Engine | Force call (20 atoms) | Refinement wall time |
|---|---|---|
| ANI-1xnr | 4.1 ms, Mac CPU | 3-32 min per system |
| AIMNet2-NSE | 4.3 ms, Mac CPU | cpd_ma 1.3 h |
| UMA | 38 ms, Mac CPU | cpd_ma 5.1 h |
| MACE-OMol25 | 222 ms Mac CPU; 268 ms T4 GPU, 129 ms with cuEquivariance | 3.2-9.7 h per small system on a T4; cpd_ma 33 reactions in 11.5 h on two T4s, the last 5 in 3.4 h on the Mac |
| DFT, ωB97M-V/def2-TZVPD | gradient 3.6-4.5 min, 4 cores | frequencies 7-9 h per 20-atom structure |

### 4.6 Networks: each engine against its DFT twin

Ten networks per system: five engines and their DFT twins (each twin has
the engine's confirmed steps and structures, DFT single-point energies
and the engine's own G - E). Yields after one hour from the master
equation; a main product must reach 1%. Tables in
`data/<system>/checks/network_*.csv`; figure `fig_yields.pdf`.

| System, T | xTB | UMA | MACE | AIMNet2 | ANI-1xnr | UMA twin's main product |
|---|---|---|---|---|---|---|
| HCOOH, 1000 K | differs | same | same | same | same | CO + H2O (90%) |
| HCOOH + H2O, 1000 K | differs | same | same | same | same | CO + 2 H2O (90%) |
| HCHO + NH3, 298 K | same | same | same | same | same | none |
| HCHO + NH3, 600 K | differs | same | same | same | same | none |
| CPD + MA, 298 K | same | same | same | differs | same | endo adduct (50%) |
| CPD + MA, 493 K | differs | same | differs | same | same | endo adduct (64%) |

- Twins against the UMA twin (same DFT level, different steps): ANI-1xnr
  differs on CPD + MA (no Diels-Alder step), xTB at 493 K (endo/exo near
  tie). AIMNet2's earlier difference on HCOOH + H2O (CO2 + H2 68%) came
  from a network bug, fixed on 2026-12-08 (F22 in the log).
- Swaps: xTB's barriers alone or its reaction energies alone each flip
  the formic acid product; for HCHO + NH3 at 600 K only its reaction
  energies do. AIMNet2's barriers alone stop the Diels-Alder reaction at
  298 K.
- Noise on the UMA twin's barriers (200 draws per level): the formic
  acid product holds to 1 kcal/mol and changes in 7-8% of draws at 2;
  CPD + MA changes in 8% at 1 kcal/mol (298 K) and in 7% at 0.5 and 26.5%
  at 1 (493 K). UMA's barrier MAE: 0.25-0.43 small systems, 1.45 cpd_ma.
- Rankers on the 30 twins: the free-energy filter matches the kinetic
  main product in 3 of 28 cases; the three barrier-aware rankers in 29 of
  30.

### 4.7 Known steps against DLPNO-CCSD(T)

DLPNO-CCSD(T)/def2-TZVPP (TightPNO) single points on UMA's structures
(MACE's for the water-assisted decarboxylation), electronic barriers from
the separated reacting molecules; T1 diagnostics all at or below 0.022.
Full table: `data/benchmark/ccsdt_compare.csv` and Table S3 of the Supporting Information.

| Step | CCSD(T) | DFT, same shapes | UMA | MACE | AIMNet2 | xTB | ANI-1xnr |
|---|---|---|---|---|---|---|---|
| HCOOH decarboxylation | 75.98 | 73.93 | 74.53 | 74.68 | 82.85 | 72.05 | 68.48 |
| HCOOH dehydration | 72.88 | 71.72 | 71.72 | 71.89 | 86.52 | 82.41 | 55.40 |
| decarboxylation, water-assisted | 49.65 | 46.89 | - | 46.93 | - | - | - |
| HCHO + NH3 to aminomethanol | 30.42 | 27.21 | 27.17 | 27.55 | 32.28 | 16.03 | 43.47 |
| aminomethanol dehydration | 60.89 | 59.71 | 59.78 | 59.79 | 60.97 | 66.40 | 47.30 |
| HCHO to CO + H2 | 87.27 | 86.95 | 86.67 | 86.33 | 103.79 | 73.03 | 78.46 |
| Diels-Alder endo | 7.44 | 7.41 | 8.09 | 7.80 | 14.32 | -6.65 | - |
| Diels-Alder exo | 9.50 | 9.55 | 10.21 | 9.29 | 14.07 | -4.05 | - |
| mean absolute deviation | | 1.3 | 1.3 | 1.3 | 7.2 | 10.7 | 12.1 |

Coupled cluster puts dehydration 3.1 below decarboxylation (DFT: 2.2) and
endo 2.1 below exo (DFT: 2.1; reported 2.2).

## 5. Faults found and fixed

| | Fault | Fix |
|---|---|---|
| F1 | xtb reads the wall radius in bohr; a 4 A wall was 2.12 A | conversion; all data regenerated |
| F2 | `xtb --opt` crashes in some builds | other optimizer engine |
| F3 | every group started from the same equilibration frames | seeded draw per group |
| F4 | groups compared atom-numbered SMILES | compare numbering-free keys |
| F5 | H-H cutoff below xTB's H2 bond: H2 read as two atoms | H radius 0.37 A |
| F6 | xtb writes energy 0 after a failed MD step | reading stops there |
| F7 | endpoints taken at the crossing relax to the other side | frames taken away from the crossing |
| F8 | a literature pair replaced an MD pair | MD-found reactions only get a label |
| F9 | Sella's internal-coordinate step fails | recorded as not converged |
| F10 | tblite's 250 SCF cycles too few on stretched shapes | 1000 cycles |
| F11 | thread count changes borderline outcomes | one thread per job |
| F12 | an assisted reaction matched by whole states | match on reacting molecules (D17) |
| F13 | AIMNet2 wB97M-D3 ignores spin | spin-aware AIMNet2-NSE (D18) |
| F14 | force-call counter counts optimizer steps | corrected in the cost analysis |
| F15 | parallel GPU jobs raced to download the model | download first |
| F16 | Sella's IRC stops on an inner-loop failure | carry on past it (`keep_going`) |
| F17 | network states lost the stereo keys of their molecules | stereo keys on the reacting molecules |
| F18 | LSODA stalls or stops on two stiff cpd_ma networks | Radau after a 50,000-call budget |

## 6. Limitations: where information is lost

These are measured, not guessed; most need recomputation to fix.

1. **Event detection.** A single distance cutoff makes bonds flicker,
   and the 50 fs rule then removes noise and real chemistry together.
   On 100 hcho_nh3 runs: 42,351 raw state changes become 25 events.
   With separate forming and breaking distances (1.15 and 1.5 x
   covalent radii) the same rule keeps 35 events, and 18 distinct
   states shorter than 50 fs remain that the rule deletes.
2. **Two-radical events are rejected** at freeze (section 3), which
   removes bond breaking into two radicals and radical recombination.
3. **Only the first three events per reaction are searched**: 88 events
   unsearched in hcooh, 34 in hcooh_h2o, 4 in hcho_nh3, 10 in cpd_ma.
4. **Saddles that lead elsewhere are discarded.** A saddle whose ends
   are not the expected molecules (often a two-step event) is dropped
   without storing where it leads. UMA: 3 of 10 reactions in
   hcooh_h2o, 8 of 13 in hcho_nh3, 7 of 38 in cpd_ma.
5. **Failed searches are not retried** with a second method; on cpd_ma
   18-21 reactions per engine end this way.
6. **Confirmation relaxes from the saddle,** a cheap stand-in for an
   intrinsic reaction coordinate.
7. **Only the kept saddle's geometry is stored,** chosen at the first
   reporting temperature; other saddles keep only their energy.
8. **Thermochemistry:** one conformer per molecule, rotational symmetry
   number 1, no tunnelling correction, 1 atm standard state.
9. **Literature references** are partly still to be checked against
   their primary sources.
10. **Not yet run on the final data:** the network rankings and the
    engine-by-engine evaluation.

## 7. Next steps

Event detection and the transition-state search stay as they are
(PLAN D24, 2026-12-03); the frozen reactions are the input.

1. DFT saddle searches where the DFT force on an engine's saddle is
   large, so that a network on DFT's own saddles can replace the twins.
2. Broken-symmetry checks on every product and saddle that may carry two
   radical centres, not only cpd_ma R001.
3. Coupled cluster with a larger basis and on more steps.
4. Free energies: conformers, symmetry numbers, tunnelling.
5. Revisit the engines, including the reaction-trained AIMNet2-rxn.
6. Check each literature value against its primary source.

## 8. Reproducing

Setup and commands: `README.md`. Frozen reactions:
`candidates/<system>/`. Refinement results:
`results/refine/<system>/<engine>/`. Per-reaction summaries:
`data/<system>/checks/refine_<engine>.csv`
(`scripts/checks/refine_summary.py`). The MD trajectories (4.6 GB) are
not in the repository; `nrnet discover` and `nrnet sweep` regenerate
them.

## References

- L.-P. Wang et al., "Discovering chemistry with an ab initio
  nanoreactor", *Nat. Chem.* 6, 1044 (2014).
- L.-P. Wang, R. T. McGibbon, V. S. Pande, T. J. Martinez, "Automated
  discovery and refinement of reactive molecular dynamics pathways",
  *J. Chem. Theory Comput.* 12, 638 (2016).
- S. Grimme, *J. Chem. Theory Comput.* 15, 2847 (2019).
- Y. Zhang et al., "Automated exploration of reaction networks and
  mechanisms based on metadynamics nanoreactor simulations", *J. Chem.
  Theory Comput.* 19, 8718 (2023).
- J. Zeng et al., "ReacNetGenerator", *Phys. Chem. Chem. Phys.* 22, 683
  (2020).
- M. Döntgen et al., "Automated discovery of reaction pathways, rate
  constants, and transition states using reactive molecular dynamics
  simulations", *J. Chem. Theory Comput.* (2015).
- E. Martínez-Núñez et al., "AutoMeKin2021: an open-source program for
  automated reaction discovery", arXiv:2105.03078.
- M. M. Wolf, J. M. Turney, H. F. Schaefer, "High level ab initio
  investigation of the catalytic effect of water on formic acid
  decomposition and isomerization", *Phys. Chem. Chem. Phys.* (2020).
- A. Feldmann et al., "Aminomethanol water elimination: theoretical
  examination", *J. Chem. Phys.* (2005).
- J. Marks, J. Vandezande, J. Gomes, "Reliable and efficient automated
  transition-state searches with machine-learned interatomic
  potentials", arXiv:2604.00405 (2026).
- Models: see `README.md`, Citing.
