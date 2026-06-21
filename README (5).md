# The vanishing gradient, made visible — sigmoid vs. ReLU in a deep network

A short, reproducible tutorial that *shows* the vanishing-gradient problem instead of
just describing it. We train two otherwise-identical 10-layer MLPs on the same data with
the same seed, changing only the activation function, and measure the gradient arriving
at every layer. The result: with sigmoid activations the early layers receive gradients
~6 orders of magnitude smaller than the later ones and the network never learns; with
ReLU (plus matched He initialisation) the gradient survives the depth and the network
solves the task.




## How to run

Requires Python 3.10+ and the packages below.


pip install torch numpy scikit-learn matplotlib
jupyter notebook vanishing_gradient_tutorial.ipynb


Then run all cells top to bottom (Kernel → Restart & Run All). Every figure regenerates
from scratch; nothing depends on cached state. Total runtime is well under a minute on CPU.

## How to read the notebook

The notebook is ordered as a narrative:

1. **Setup**  fixes all random seeds and defines a colourblind-safe palette.
2. **Dataset** `make_moons`, deliberately easy so any failure is attributable to the
   gradient problem and not to task difficulty.
3. **Model**  a configurable deep MLP; the only thing that changes between the two runs
   is the activation function (and its matched initialisation).
4. **Training** records the mean absolute gradient of every layer at every epoch.
5. **Figures 1–5**  activation/derivative shapes → per-layer gradient → gradient flow
   heatmap across training → loss & accuracy curves → decision boundaries.
6. **Caveats** why ReLU is *a* fix and not *the* fix (dead ReLUs, initialisation,
   batch norm, residual connections).

## Things to try (the point is to break it)

- Change `DEPTH` from 10 to 4, then to 15, and watch the effect shrink or grow.
- Set the ReLU net back to default initialisation and watch it fail too  initialisation
  is part of the story.
- Swap Adam for plain SGD and see how much harder the problem becomes.

## Accessibility

- All figures use the Okabe-Ito colourblind-safe palette and distinguish series by line
  style/marker, not colour alone.
- Heatmaps use `cividis` (perceptually uniform, colourblind-safe).
- Each figure has a plain-language description in the surrounding markdown for
  screen-reader users.

## References

See the References section at the end of the notebook (Glorot & Bengio 2010; He et al.
2015; Ioffe & Szegedy 2015; Hochreiter 1991/1998; PyTorch autograd docs).

## License

Released under the MIT License  see [`LICENSE`](LICENSE). You are free to use, modify and
redistribute this material, including for your own teaching, provided you retain the
copyright and licence notice.
