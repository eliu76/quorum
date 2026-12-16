# Expert manual gating and sources (S1-S5)

## S1: OMIP-069 (Park, Lannigan, Jaimes; Cytometry A 2020)
- Panel source: https://pmc.ncbi.nlm.nih.gov/articles/PMC8132182 (PubMed 32830910)
- Gating source: same article, Figure 1A legend (the sequential hierarchy is in the legend; the text gives only marker definitions). Exact gate boundaries are in the figure image, not read.
- Hierarchy (parent -> child, markers as stated in the legend):
  1. Exclude doublets and dead cells -> basophils (CD45+ CD123+ HLA-DR-)
  2. FSC-A/SSC-A -> lymphocytes and monocytes
  3. Lymphocytes -> CD3-TCRgd-, CD3+TCRgd+, CD3+TCRgd- populations
  4. CD3+TCRgd+ -> CD45RA and CCR7 classes
  5. CD3+TCRgd- -> CD3+CD56+ (NKT-like, split by CD2 and CD8) and CD3+CD56-
  6. CD3+CD56- -> CD4+, CD8+, double-positive, double-negative T cells
  7. CD4+ -> Tregs (CD127lo/- CD25hi), then CD39 and CD45RA
  8. CD4 and CD8 -> memory/effector classes by CCR7, CD45RA, CD27, CD28
  9. CD3-TCRgd-, CD19+ and/or CD20+ -> IgD+CD27-, IgD+CD27+, IgD-CD27+/- B cells; within IgD-CD27+/- : plasmablasts vs IgD- memory; then IgG and IgM
  10. CD3-TCRgd-HLA-DR- -> NK cells: early (CD56+CD16-), mature (CD56+CD16+), terminal (CD56-CD16+)
  11. CD3-CD19-CD56-CD14-HLA-DR+ -> pDC (CD123+) and CD11c+ DC, split by CD16 and CD1c/CD141
  12. CD3-CD19-CD20-CD14-CD123-CD127+ -> ILCs, subset by CD2 and CD4
  13. Monocytes: classical, intermediate, non-classical (text and legend differ on the CD14/CD16 description; see source)
- Final populations: CD4 and CD8 T cells, Tregs, gamma-delta T cells, NKT-like cells, B cells, NK cells, monocytes, basophils, ILCs, pDCs, conventional DCs (memory/effector subsets as listed above)

## S2: OMIP-090 (Stroukov et al.; Cytometry A 2023)
- Panel and gating source: https://pmc.ncbi.nlm.nih.gov/articles/PMC10952450 (Table 2; gating in text and Figure 1 legend)
- Hierarchy (parent -> child):
  1. Viable CD3+ CD4+ lymphocytes
  2. Split by CD25 and CD127: Treg = CD25hi CD127lo; Tconv = CD25-/+
  3. Tconv:
     - CD45RA+ -> naive (CCR7+ CD28+ CD95-), TSCM (CCR7+ CD28+ CD95hi), TEMRA (CCR7- CD28-)
     - CD45RA- CXCR5+ -> TFH
     - CD45RA- CXCR5- by CCR7 and CD28 -> TCM (CCR7+ CD28+), TTM (CCR7- CD28+), TEM (CCR7- CD28-)
     - TH subsets from TFH or memory cells by CCR4, CCR6, CCR10, CXCR3 -> TH1, TH2, TH9, TH17, TH1-like TH17, TH22
  4. Treg:
     - CD45RA+ -> naive Treg
     - CD45RA- CXCR5- -> memory Treg
     - CD45RA- CXCR5+ -> TFR
     - Alternative on total Treg by CD45RA and CD25: naive (CD45RA+ CD25+), effector (CD45RA- CD25hi), cytokine-producing (CD45RA- CD25+)
  5. Figure-only (exact gates not read): CCR3, CCR5 and TH-like gating within TFH/memory Tconv and TFR/Treg; CLA and integrin beta7 homing analysis
- Final populations: naive, TSCM, TEMRA, TFH, TCM, TTM, TEM, TH1, TH2, TH9, TH17, TH1-like TH17, TH22, naive Treg, memory Treg, TFR, effector Treg, cytokine-producing Treg

## S3: OMIP-101 (Imbratta et al.; Cytometry A 2024)
- Panel and gating source: https://pmc.ncbi.nlm.nih.gov/articles/PMC10958279 (Table 2; gating hierarchy in Figure 1 legend, summarized in the text only in part)
- Hierarchy (parent -> child):
  1. Time gate on the longer-wavelength detector of each laser; remove doublets, aggregates and reference beads
  2. Leukocytes: SSC/FSC with CD45, refined by CD45 and SSC
  3. Remove antibody aggregates (CD14 vs CD33 extremes)
  4. Remove CD66+ granulocytes; split CD66- cells by CD33:
     - CD33+ myeloid: exclude CD19+, CD3+, CD56+; select HLA-DR+
       - Monocytes by CD14/CD16: classical (CD14+CD16-), intermediate (CD14+CD16+/low), non-classical (CD14-CD16+)
       - From CD14-CD16-: mDC (HLA-DR+CD11c+)
       - CD32 and CD38 assessed on CD33+ myeloid cells
     - CD33- SSC-low lymphocytes:
       - B cells: CD3-CD4-CD56-CD19+; plasmablasts (CD38 and CD27 high) within B cells; naive (IgD+CD27-) and memory (IgD-CD27+) split further
       - NK cells: exclude CD3, CD4, CD19; CD56 dim/bright, CD16 +/-; perforin, granzyme B, CD57, CD27 characterize
       - ILCs: CD3-CD4-CD19-CD16-CD56-CD127+
       - T cells: CD3+, excluding CD19+
         - gamma-delta T (gd TCR+), subdivided by Vdelta2
         - From gd TCR- : MAIT (TRAV1.2+CD161+); then NKT-like (CD56+) and conventional T (CD56-)
         - Conventional T: CD4+CD8-, CD4-CD8+, CD4+CD8+; split by CCR7/CD45RA into naive, central memory, effector memory, EMRA; refined by CD57 and CD27
- Final populations: neutrophils (CD66+); classical, intermediate, non-classical monocytes; mDC; B cells (naive, memory, plasmablasts); NK cells (CD56 dim/bright); ILCs; gd T (Vdelta2); MAIT; NKT-like; conventional CD4 and CD8 T cell differentiation subsets
- Note: pDC not gated (no CD123 in panel)

## S4: Konecny et al. 50-color panel (bioRxiv 10.1101/2023.12.14.571745; later Cytometry A)
- Panel and gating source: https://pmc.ncbi.nlm.nih.gov/articles/PMC10760076 (Table 2; gating in text and Figure 1A-K legends; full tree in figure image)
- Hierarchy (parent -> child, from text and legends):
  1. Live CD45+ (Figure 1A legend)
  2. B cells: CD19+ CD20+; differentiation by IgM, IgD, IgG, CD24, CD27, CD38
  3. T cells: CD3+, then alphabeta vs gd (TCRgd+)
     - MAIT: CD161+ Va7.2+
     - iNKT: Va24-Ja18+
     - CD4+ and CD8+ alphabeta T cells
       - Tregs: CD25hi CD127lo within CD4+
       - Naive vs memory by CD45RA, CD45RO, CCR7
       - TRM: CD69+ CD103+
  4. NK cells: CD56 and CD161 gating, subset by CD16; NKp46 as extra marker
  5. Monocytes: CD14+CD16+ classical, CD14+CD16dim intermediate, CD14-CD16+ non-classical
  6. Lin- (CD3, CD14, CD16, CD19, CD56 negative) HLA-DR+ DCs:
     - pDC: CD303+
     - cDC: CD11c+
       - cDC1: CD141+
       - cDC2: CD1c+ (text) / FcepsilonR1+ (Figure 1I legend)
       - DC3: CD163+
  7. Basophils: CD123+ FcepsilonR1+ HLA-DR- (Figure 1I legend only)
  8. ILCs: Lin- CD2+ CD127+ (Figure 1K)
- Final populations: B cell differentiation subsets, gd T, MAIT, iNKT, CD4 and CD8 T (naive/memory/Treg/TRM), NK subsets, classical/intermediate/non-classical monocytes, pDC, cDC1, cDC2, DC3, basophils, ILCs
- Caveat: CD272 vs BTLA inconsistency in source; exact CD4/CD8 and Treg gate placements are figure-only

## S5: Gao et al. 2023, Phenomics (protocol; standardized whole-blood panels)
- Panel and gating source: https://link.springer.com/content/pdf/10.1007/s43657-022-00092-9.pdf (DOI 10.1007/s43657-022-00092-9); Table 1 for panels, gating in text and Figures 2-7
- Hierarchy (parent -> child, from text; manual gating in FlowJo):
  - Panel 1 (Fig. 2): singlets -> CD45+; CD45+ -> CD15+ (neutrophils, eosinophils; CD16 within CD15+) and CD15-; CD15- SSClow -> monocytes (CD14 vs CD16): classical (CD14hi CD16-), intermediate (CD14hi CD16+), non-classical (CD14+ CD16hi); lineage-negative (CD3, CD14, CD19, CD56) -> basophils (HLA-DR- CD123+); lineage-negative HLA-DR+ -> mDC (CD11c+ CD123-, CD16+ and CD16- subsets) and pDC (CD11c- CD123+)
  - Panel 2 (Fig. 3): lymphocytes -> CD3+ and CD3-; CD3+ -> alphabeta and gd T; gd split by Vdelta2 (Vdelta1 in legend); MAIT (CD161+ Va7.2+); NK route A: CD3- CD56+ -> CD56bright (CD56hi CD16-/low) and CD56dim (CD56low CD16+); NK route B: CD3- NKp46+ -> early, effector, terminal NK; NKT: CD3 vs CD56 within alphabeta CD8+ and CD8- T
  - Panel 3 (Fig. 4): CD3+ T -> CD4+, CD8+, DN, DP; CD4+ and CD8+ -> naive (CD45RA+ CCR7+ CD95-), TSCM (CD45RA+ CCR7+ CD95+), effector (CD45RA+ CCR7-), EM (CD45RA- CCR7-), CM (CD45RA- CCR7+); CD4+ -> Tconv and Treg (CD25hi CD127-/low); Treg -> activated (CD45RA- HLA-DR+), memory (CD45RA- HLA-DR-), naive (CD45RA+ HLA-DR-); Tconv maturation stages (Fig. 4e)
  - Panel 4 (Fig. 5): CD69, CD28, HLA-DR, CD38, CD85j, PD-1, CD57 on CD4+, CD8+, DN, DP T cells
  - Panel 5 (Fig. 6): CD4+ Th subsets Th1, Th2, Th9, Th17, Th17/Th1 by CXCR3, CCR4, CCR6; CXCR5+ Tfh (CD4+), Tfr (within Treg), CXCR5+ CD8+ T; Th-like subsets within Tfh, Treg, Tc; ICOS on each
  - Panel 6 (Fig. 7): CD19+CD20+ B -> CD21low B and CD11c+ memory B; CD27+ memory, naive, transitional, founder B by IgD, CD27, CD38, CD24; from CD27+ memory: unswitched, IgD-IgM- ; marginal zone, IgD-only and IgM-only memory on IgD vs IgM; from IgD-IgM-: plasmablasts/plasma cells (CD38 vs CD20) and class-switched B; IgG-only memory within class-switched
- Final populations: neutrophils, eosinophils, basophils, classical/intermediate/non-classical monocytes, mDC (CD16+ and CD16-), pDC, gd T (Vdelta1/Vdelta2), MAIT, NKT, CD56bright and CD56dim NK, early/effector/terminal NK, CD4+ and CD8+ naive, TSCM, effector, EM, CM T, Tconv, Treg (activated/memory/naive), Th1, Th2, Th9, Th17, Th17/Th1, Tfh, Tfr, CXCR5+ CD8+ T, Tc subsets, CD21low B, CD11c+ memory B, CD27+ memory B, naive, transitional, founder B, unswitched, marginal zone, IgD-only and IgM-only memory B, plasmablasts/plasma cells, class-switched and IgG-only memory B
- Caveats: fluorochrome-to-marker pairing in Table 1 matched by column order (unverified); exact gate boundaries in figures; text note: non-classical monocytes described as CD14+ CD16hi in text vs CD14low CD16hi in Fig. 1e caption

## Not used
- Zenodo 15723074 (spectral healthy adults): Panel.pdf and Manual-gating.pdf are binary-only through WebFetch; neither could be read.
- FlowCAP-I (DLBCL, GvHD, HSCT, WNV, ND): marker panels are in Supplementary Table 4 and gating in Supplementary Note 2, which were not reachable.
- Samusik 2016 (PMC4896314): 38-antibody panel not listed in text; full hierarchy only in Supplementary Fig. 5.
- Levine 2015 Cell (PMC4508757): this is the AML paper, not the healthy 32-marker bone marrow dataset.
- OMIP-077 (PubMed 34260151): abstract only; panel and gating not reached.
- OMIP-099 (PubMed 37814476): abstract only; full text not reached.
