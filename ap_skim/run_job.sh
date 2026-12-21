#!/bin/bash
ENV=$1
shift
export XRD_STREAMTIMEOUT=1800
export XRD_REQUESTTIMEOUT=7200
echo "host: $(hostname)   inicio: $(date)"
if ! command -v lb-conda >/dev/null 2>&1; then
    source /cvmfs/lhcb.cern.ch/lib/LbEnv
fi
lb-conda "$ENV" python skim.py "$@"
status=$?
echo "fim: $(date)   status: $status"
exit $status
