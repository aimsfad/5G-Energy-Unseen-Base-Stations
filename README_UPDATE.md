# Reproduction update for proposed v1.1-camera-ready
From the repository root, with existing extracted results/V1 and results/V2:

    python reproduce_extra.py
    mkdir -p figures
    python make_figures.py results/V1/station results/V2 figures

Dependencies: pandas, numpy, matplotlib. Both commands ran successfully on the supplied archived results. audit_output.txt records the recomputed tables and sensitivity results. The five regenerated data figures are supplied separately; the workflow diagram is authored in LaTeX. No raw inputs are included. Update the repository-wide SHA256SUMS after merging these files. Obtain author approval for licensing before adding a LICENSE. Publish a new release only after reviewing the merged repository; update the paper DOI to that release afterward.
