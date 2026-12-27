#!/usr/bin/env bash
# Sleep EEG event detection with Luna (v1.2.3), one database per pass.
#
#   bash luna_pipeline.sh SAMPLE_LIST REFERENCE [UV]
#
# SAMPLE_LIST  Luna sample list (ID <tab> EDF <tab> annotations), staged with N2/N3 hypnogram annotations
# REFERENCE    1 for monopolar recordings (re-referenced to linked mastoids M1/M2), 0 if already referenced
# UV           1 for recordings whose EEG channels are stored in mV (converted to uV first); default 0
#
# Run once per combination of reference and unit, with a separate sample list for each.
set -u
LIST=$1; REF=$2; UV=${3:-0}; OUT=${OUT:-db}; mkdir -p "$OUT"
TAGNAME=$(basename "$LIST" .lst)
CH='F3,F4,FZ,C3,C4,CZ,PZ,O1,O2'

if [ "$REF" = 1 ]; then RS="RESAMPLE sig=$CH,M1,M2 sr=200 & REFERENCE sig=$CH ref=M1,M2 & "; UVC="uV sig=$CH,M1,M2 & "
else RS="RESAMPLE sig=$CH sr=200 & "; UVC="uV sig=$CH & "; fi
[ "$UV" = 1 ] || UVC=""
PRE="${UVC}${RS}FILTER sig=$CH bandpass=0.3,35 tw=2 ripple=0.02 & "            # resample before referencing
CLEAN="CHEP-MASK sig=$CH ep-th=3,3 & CHEP sig=$CH epochs & RE & "              # epoch-wise artefact rejection
SP="SPINDLES sig=$CH fc=11,13.5,15 cycles=7 th=4.5 th2=2 min=0.3 max=3 merge=0.5 q=0"
TL="t-neg=0.3,1.5 t-pos=0,1 f-lwr=0.3 f-upr=1.5"                                 # SO detection window
PSIW="segment-sec=4 segment-overlap=2"

declare -A PASS=(
  [passA_NREM]="${PRE}HYPNO & MASK ifnot=N2,N3 & RE & ${CLEAN}TAG STG/NREM & $SP so mag=2 th-mean $TL nreps=0"
  [passA_N2]="${PRE}HYPNO & MASK ifnot=N2 & RE & ${CLEAN}TAG STG/N2 & $SP so mag=2 th-mean $TL nreps=1000 per-spindle"
  [passA_N3]="${PRE}HYPNO & MASK ifnot=N3 & RE & ${CLEAN}TAG STG/N3 & $SP so mag=2 th-mean $TL nreps=0"
  [passB_NREM]="${PRE}MASK ifnot=N2,N3 & RE & ${CLEAN}TAG STG/NREM & $SP so uV-p2p=75 $TL nreps=0"
  [passB_N2]="${PRE}MASK ifnot=N2 & RE & ${CLEAN}TAG STG/N2 & $SP so uV-p2p=75 $TL nreps=0"
  [spectral]="${PRE}MASK ifnot=N2,N3 & RE & ${CLEAN}PSD sig=$CH spectrum max=30 segment-sec=4 segment-overlap=2 tukey=0.5 & PSI sig=$CH f-lwr=3 f-upr=20 f-inc=1 w=5 $PSIW"
  [psiband]="${PRE}MASK ifnot=N2,N3 & RE & ${CLEAN}PSI sig=$CH f-lwr=1 f-upr=4 w=3 $PSIW & PSI sig=$CH f-lwr=4 f-upr=8 w=4 $PSIW & PSI sig=$CH f-lwr=8 f-upr=12 w=4 $PSIW & PSI sig=$CH f-lwr=12 f-upr=16 w=4 $PSIW & PSI sig=$CH f-lwr=16 f-upr=30 w=14 $PSIW"
  [fc1216_NREM]="${PRE}MASK ifnot=N2,N3 & RE & ${CLEAN}TAG STG/NREM & SPINDLES sig=$CH fc=12,16 cycles=7 th=4.5 th2=2 min=0.3 max=3 merge=0.5 q=0 so mag=2 th-mean $TL nreps=0"
  [fc1216_N2]="${PRE}MASK ifnot=N2 & RE & ${CLEAN}TAG STG/N2 & SPINDLES sig=$CH fc=12,16 cycles=7 th=4.5 th2=2 min=0.3 max=3 merge=0.5 q=0 so mag=2 th-mean $TL nreps=0"
  [cplN]="${PRE}MASK ifnot=N2,N3 & RE & ${CLEAN}TAG STG/NREM & $SP so mag=2 th-mean $TL nreps=1000 per-spindle verbose-coupling"
)
# passA: adaptive SO threshold (twice the mean); passB: fixed 75 uV peak-to-peak; cplN: NREM coupling with 1,000 surrogates
for P in passA_NREM passA_N2 passA_N3 passB_NREM passB_N2 spectral psiband fc1216_NREM fc1216_N2 cplN; do
  luna "$LIST" -o "$OUT/${P}__${TAGNAME}.db" -s "${PASS[$P]}" > "$OUT/${P}__${TAGNAME}.log" 2>&1
done
