#!/bin/sh
# Every run the page's Lab shows: one good one from scratch, and four with a single thing changed.
# Safe to stop and start again; each run continues where it left off.
./run.sh clean 6000 --snap --lr 2e-3
./run.sh hot   6000 --snap --stop 1300 --lr 1e-2                 # steps too big
./run.sh cold  6000 --snap --stop 1300 --lr 2e-5                 # steps too small: right direction, no distance
./run.sh old   6000 --snap --stop 1300 --lr 2e-3 --no-young      # only ever sees finished trees
./run.sh fence 6000 --snap --stop 1300 --lr 2e-3 --near 2        # cells may only live close to the target while it trains
