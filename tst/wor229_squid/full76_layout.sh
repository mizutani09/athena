#!/bin/bash
# Source with WOR229_NODES set. Keep the original doubling-series layouts fixed.
nodes=${WOR229_NODES:?}
case "$nodes" in
  1) by=2; bz=2 ;;
  2) by=4; bz=2 ;;
  4) by=4; bz=4 ;;
  8) by=8; bz=4 ;;
  16) by=8; bz=8 ;;
  32) by=16; bz=8 ;;
  64) by=16; bz=16 ;;
  128) by=32; bz=16 ;;
  256) by=32; bz=32 ;;
  512) by=64; bz=32 ;;
  *)
    # 76 ranks/node = 19 * 4. One 64^3 MeshBlock/rank.
    # Pick the most cubic factorization of (19, by, bz).
    total=$((4 * nodes))
    best=1000000
    by=0
    bz=0
    for ((candidate=1; candidate*candidate<=total; candidate++)); do
      ((total % candidate == 0)) || continue
      peer=$((total / candidate))
      lo=19
      hi=19
      ((candidate < lo)) && lo=$candidate
      ((peer > hi)) && hi=$peer
      score=$((1000 * hi / lo))
      if ((score < best)); then
        best=$score
        by=$candidate
        bz=$peer
      fi
    done
    if ((by == 0 || best > 2000)); then
      echo "No sufficiently cubic one-block/rank layout for $nodes nodes" >&2
      exit 2
    fi
    ;;
esac
