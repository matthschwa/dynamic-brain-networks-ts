# Developmental Trajectories of Dynamic Brain Network Organization and Their Alteration in Tourette Syndrome

**Running Title:** Dynamic Brain Networks in Health and Tourette Syndrome

This repository contains the analysis code for the paper:  
*Schwarz M, Schmidgen J, Heinen TV, Yeldesbay A, Rosjat N, Schmitt FJ, Konrad K, Daun S, Bender S. "Developmental Trajectories of Dynamic Brain Network Organization and Their Alteration in Tourette Syndrome."*

## Abstract
Typical brain network maturation involves an increase in network flexibility and hemispheric specialization. Tourette syndrome (TS) disrupts these trajectories, with tic severity potentially modulating deviations. This study examined theta-band EEG source connectivity states in typically developing children and children with TS. We assessed age-related trajectories and the impact of tic severity using generalized linear modeling, accounting for sex and multiple comparisons. K-means clustering identified four recurrent source connectivity states (A–D)... *(For full abstract, refer to the publication).*

## Repository Structure
The analysis pipeline is modularized into several Python scripts:

* `pipeline.py`: Main execution script that orchestrates the entire workflow.
* `preparation.py`: Applies per-condition channel montages to raw EEGLAB recordings.
* `source_localization.py`: Performs dSPM source localization and extracts parcel time-courses using FreeSurfer annotations.
* `ciplv.py`: Computes sliding-window corrected imaginary phase-locking value (ciPLV) matrices.
* `states.py`: Performs K-means clustering on the connectivity matrices to extract network states, calculating coverage, dwell time, and transition rates.