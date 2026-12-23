# Prune

![The same tree in spring, summer, autumn and winter](media/prune-poster.jpg)

A bonsai that is a neural network. Drag through it to cut; the severed part falls and shatters, and the tree grows itself back.

Open `web/index.html` in any browser with WebGL 2. There is nothing to install or build.

- **Drag through the tree** to cut. **Drag the pot** (or right-drag, two fingers, or the arrow keys) to turn. Scroll or pinch to zoom.
- **Spring, Summer, Autumn, Winter** (or keys 1 to 4) change the season while the tree is alive.
- **Show signals** colours each cell by its private channels instead of its visible colour.
- **Open the lab** to take the network apart while it runs, and to train it yourself (or add `#lab` to the address).

## The lab

### Take it apart

Each dot is one of the network's 192 hidden units. It grows with how hard the unit is working and takes the colour it pushes cells towards. Point at part of the tree to see which units work there. Mute units, turn them up, add noise to the weights or round them off, and the tree reacts at once, because it is growing from those same numbers.

There are four goals: flood the tray by muting a single unit, stunt a tree with another, prune as many units as you can, and find the fewest bits the network survives on. The error shown is the one training minimised: squared difference from the target tree, per target cell.

### Watch it learn

Scrub through a real training run, from noise to tree. Every point on the curve is a saved copy of the network, and letting go plants a seed with it. Four more runs each had one thing changed: a learning rate five times higher, one a hundred times lower, no practice on young trees, or a fence around the tree during training. The game is to tell which is which from the curve, from what a seed does, and from whether a cut on a grown tree mends.

### Train it

![Left: two units switched off and the tree has exploded. Right: the same network after 34 seconds of training in the page](media/lab-train.jpg)

Switch off two key units, or a quarter or half of the network, and the tree falls apart. Then press Start training and watch it learn to grow again without them. This is real training, not a recording: gradient descent with backpropagation through 12 to 20 steps of the automaton, on your own graphics chip (`web/trainer.js`). Every few seconds a new tree is planted from the newest weights, so you see what the network knows so far.

On an M3 Pro it makes about ten updates a second, and a broken tree is recognisable again in 10 to 20 seconds. The learning rate is yours to set, and it matters: in tests on the two-unit damage, 0.005 never settled, 0.001 bounced around, 0.0001 did best, and 0.00001 barely moved. You can also bring your own damage over from the first tab.

Training needs WebGPU (current Chrome, Edge or Safari on a computer) and about 250 MB of graphics memory. Everything else works without it.

## What is actually running

The tree is a 3D neural cellular automaton on a 48 x 40 x 40 grid. Each cell holds 16 numbers: colour, opacity, and 12 private channels it uses to talk to its neighbours. Every step, each living cell

1. looks at its 3 x 3 x 3 neighbourhood through five fixed filters (itself, three gradients, a blur difference),
2. feeds those 80 numbers plus the current season through one hidden layer of 192 units,
3. adds the result to its own 16 numbers.

All cells share the same 19,392 weights. A random half of them sit out each step, so there is no global clock. A cell with no living neighbour is empty and computes nothing. Growth starts from one cell, and the network never sees a target shape. (The lab loads the target trees, but only to measure the error and to train against.)

Cutting sets cells to zero. Whatever is no longer connected to the roots is removed from the network and handed to the physics. Everything after that is the network repairing itself.

## How it was trained

`train/target.py` generates the four target trees from curves and noise. `train/train.py` trains with backpropagation through 12 to 64 steps of the automaton. Each batch mixes young trees, trees left alone, trees cut the way a mouse stroke cuts them, and trees whose season has just changed. That is why regrowth and season changes work on a live tree.

Four choices made it learn:

- **No region mask.** Training only near the target is cheaper, but the network then reads the shape off the mask's edge and floods the grid when the mask is gone. Here every rollout runs on the full grid first, and gradients flow through exactly the cells that computed.
- **Practice from every stage of growth.** Trees are rebuilt out to a random distance from the seed and the network has to carry on from there. Each tree's error is averaged over the cells it could reach, so a lone seed counts as much as a full crown. Without both, it learned to repair a tree but never to start one.
- **Averaged weights.** At a learning rate of 2e-3 the network lurches from one update to the next and keeps losing its colours. A running average of its weights does not: 1,000 steps into a run from scratch, the newest weights grew a spring tree with an error of 1.62, and their average one with 0.90. The average is what ships.
- **Signals worth passing.** Ten of the private channels are trained to hold the cell's position and its distance to the surface. No cell is given these. It has to work them out from its neighbours, which is what "Show signals" displays.

It was trained on an Apple M3 Pro with MLX. The hot operations are small custom Metal kernels with hand-written gradients, checked against autograd (`train/nca.py`). The page's own trainer is checked against MLX in turn: `train/slope.py` writes a reference gradient, and the two agree to about 0.01%.

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mlx numpy scipy pillow
cd train
../.venv/bin/python target.py        # build the targets
./run.sh a 6000                      # train; safe to stop and restart
../.venv/bin/python evaluate.py a    # grow, cut and re-season on the full grid
../.venv/bin/python export.py a      # write web/weights.js
../.venv/bin/python lab.py a         # write web/labdata.js: grows a tree without each unit in turn
```

The weights on the page are run `a` at step 4,850. That run was warm-started from earlier experiments, so its log is not a from-scratch curve. `experiments.sh` trains one from scratch, plus the four that go wrong, and `snapshots.py` packs them for the page. The from-scratch run ends close to `a` (0.26, 0.13, 0.17 and 0.54 for the four seasons, against 0.18, 0.14, 0.15 and 0.66) and holds still for longer, but its colours are duller, so `a` stays.

## Files

| Path | What it does |
| --- | --- |
| `web/sim.js` | the network as a WebGL 2 shader |
| `web/tree.js` | smooths what is shown and finds what a cut disconnects |
| `web/debris.js` | falling pieces, crumbling, bead physics |
| `web/render.js` | soft shadows, voxel cone-traced light, depth of field |
| `web/lab.js` | the lab: live weight editing, unit activity, goals |
| `web/training.js`, `web/run-*.js` | the recorded training runs, loaded when needed |
| `web/trainer.js` | training in the page: forward, backward and Adam, on WebGPU |
| `web/sound.js` | every sound, synthesised from the physics |
| `film/` | renders the video frame by frame from the same code: `npm i && npm run wide`, and `node poster.js` |

## Prior work

The method comes from [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/) (Mordvintsev, Randazzo, Niklasson, Levin, 2020) and its 3D extension, [Growing 3D Artefacts and Functional Machines with Neural Cellular Automata](https://arxiv.org/abs/2103.08737) (Sudhakaran et al., 2021).

The typeface is [Zen Maru Gothic](https://fonts.google.com/specimen/Zen+Maru+Gothic) (SIL Open Font License, `web/fonts/OFL.txt`).
