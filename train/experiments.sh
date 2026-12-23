#!/bin/sh
# Every run the page's Lab shows: one good one from scratch, and four that go wrong in useful ways.
# Safe to stop and start again; each run continues where it left off.
./run.sh clean 6000 --snap
./run.sh hot   6000 --snap --stop 1000 --lr 2e-3      # steps too big: it keeps overwriting what it just learned
./run.sh cold  6000 --snap --stop 1000 --lr 2e-5      # steps too small: right direction, no distance
./run.sh old   6000 --snap --stop 1000 --no-young     # only ever sees finished trees
./run.sh fence 6000 --snap --stop 1000 --near 2       # cells may only live close to the target while it trains
