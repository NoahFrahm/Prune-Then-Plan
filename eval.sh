#!/bin/bash
set -e

START_RATIO=0.0
END_RATIO=1.0
CF=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cf)
            CF="$2"
            shift 2
            ;;
        --start_ratio)
            START_RATIO="$2"
            shift 2
            ;;
        --end_ratio)
            END_RATIO="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 --cf <config> [--start_ratio <float>] [--end_ratio <float>]"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

if [[ -z "$CF" ]]; then
    echo "Error: --cf is required"
    echo "Usage: $0 --cf <config> [--start_ratio <float>] [--end_ratio <float>]"
    exit 1
fi

python -m evaluation.run_aeqa_evaluation \
    -cf "$CF" \
    --start_ratio "$START_RATIO" \
    --end_ratio "$END_RATIO"

EXIT_STATUS=$?

if [ "$EXIT_STATUS" -eq 0 ]; then
    echo "Computing grounded metrics"

    python -m evaluation.evaluate-predictions -cf "$CF"
    
    EXIT_STATUS=$?
    if [ "$EXIT_STATUS" -eq 0 ]; then
        python -m evaluation.get-scores -cf "$CF"

    fi
fi