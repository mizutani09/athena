#!/bin/bash
# Near-cubic layouts. One 64^3 MeshBlock per rank; 64 ranks per node.
case "${WOR229_NODES:?}" in
  1) bx=4; by=4; bz=4 ;;
  2) bx=4; by=4; bz=8 ;;
  4) bx=4; by=8; bz=8 ;;
  8) bx=8; by=8; bz=8 ;;
  16) bx=8; by=8; bz=16 ;;
  32) bx=8; by=16; bz=16 ;;
  64) bx=16; by=16; bz=16 ;;
  128) bx=16; by=16; bz=32 ;;
  *) echo "Unsupported node count: $WOR229_NODES" >&2; exit 2 ;;
esac
test "$((bx * by * bz))" -eq "$((64 * WOR229_NODES))"
