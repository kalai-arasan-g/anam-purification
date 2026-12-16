# Third-party code

The real-data experiments run the model-building functions of the Actuarial Neural Additive Model
(Laub, Pho and Wong, 2026) from the authors' repository, https://github.com/tupho289/Actuarial-NAM.
That repository has no licence file, so its code is not copied into this repository.

`fetch_anam.sh` clones it, checks out the commit used in the paper
(`a8ce9b6572e23a7e92783ff31b79a93b4c9da353`) and writes `beMTPL97_code.py`, the code cells of the
authors' `beMTPL97.ipynb` joined into one file. Our scripts execute fixed line ranges of that file
(the functions `create_subnet`, `AddSubnetOutput`, `add_calibrate_layer`,
`make_smoothness_penalty` and `build_NAM`), replacing only the dataset-specific variable lists.
A different commit may change the line numbers, so keep the pinned commit.
