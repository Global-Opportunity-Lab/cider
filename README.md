# cider
## poverty prediction and targeting with mobile phone metadata

### Documentation
Visit [cider's documentation](https://global-policy-lab.github.io/cider-documentation/intro.html). 

### Versions
This branch (`refactor/dask-migration`) runs on [Dask](https://docs.dask.org/). The original PySpark implementation is on `master`. The configs, feature names and module structure are the same; the differences are the compute engine and the `dask:` config block described below.

### Deployment
Requires Python 3.10, 3.11 or 3.12.

To install, and manage dependencies and virtual environments this project uses Poetry. Follow the [instructions](https://python-poetry.org/docs/) to
install Poetry.

From the root directory run `poetry install`. This installs the versions pinned in `poetry.lock` into a venv. Run `poetry update` only when you intend to change dependency versions.

If Poetry picks up an active conda environment instead of creating a venv, deactivate it first (`conda deactivate`) or point Poetry at an interpreter with `poetry env use /path/to/python3.12`.

Alternatively, with conda: `conda env create -f environment_minimal.yml`, `conda activate cider`, `pip install -r requirements.txt` from the repository root (this also installs cider itself in editable mode). `env.yml` and `env_v3_win.yml` are environments for the old PySpark version and do not work with this branch.

### Dask settings
cider starts a local Dask cluster from the `dask:` block of the config file. All keys are optional; the defaults are:

```yaml
dask:
  n_workers: 4
  threads_per_worker: 1
  memory_limit: auto      # memory per worker, e.g. 16GiB
  silence_logs: true
  shuffle_method: tasks   # see below
```

On larger data, give each worker more memory rather than adding workers. For example, featurizing about a year of CDR for roughly 12,000 subscribers has run with `n_workers: 7`, `threads_per_worker: 2`, `memory_limit: 16GiB`.

`shuffle_method` defaults to `tasks`. Dask's own default on a distributed cluster is the peer-to-peer shuffle (`p2p`), which fails on cider's group-bys and merges with `RuntimeError: P2P ... failed during transfer phase`. cider sets `tasks` itself, so scripts no longer need `dask.config.set({'dataframe.shuffle.method': 'tasks'})`.

If a Dask client already exists when cider starts (for example one you created to connect to a remote cluster), cider uses it and ignores `n_workers`, `threads_per_worker` and `memory_limit`.

Configs written for the PySpark version have a `spark:` block. It is ignored on this branch; replace it with a `dask:` block.

Once your venv is made you can use `poetry run [command]` to run a single CLI command inside the venv.

You can use `poetry shell` to enter into the venv.

Note: On Windows, you may need to install the [numpy+mkl wheel](https://www.lfd.uci.edu/~gohlke/pythonlibs/#numpy). Download the file, then run `pip install filename.whl` in the directory.

### Helper Functions
To support some helper functions that are portable across operating systems we use make. There are many implementations of this functionality for all
operating systems. Once you have downloaded one that suits you and setup poetry you can run:

* `make test [paths]` to run all pytests
* `make lint [paths]` to lint and apply changes automatically
* `make lint-dryrun [paths]` to lint the code but only print warnings
* `make clear-nb` to clear the results out of notebooks before committing them back to the repo. This helps avoid bloat from binary blobs, and keeps the changes to notebooks readable in diff tools.

### Contributing
Before contributing code please:

* Run `make clear-nb` if you have made any changes to Jupyter notebooks you would like to commit.
* Run `make lint [paths]` and manually correct any errors in the files you are changing.
* Run `poetry lock` if you made any changes to the dependencies in `pyproject.toml`, and commit the regenerated `poetry.lock`.
* Run `make test` and verify that the tests still pass. If they fail, confirm if they fail on master before assuming your code broke them.


### Testing
For testing we use `pytest`. Some guidelines:

* In any directory with source code there should be a `tests` folder that contains files that begin with `test_` e.g. `test_foo_bar_file.py`.
* Within each test file each function that is a test should start with the word `test`, in source code no function should start with the word `test_`.
* We should attempt to write unit tests wherever possible. These are minimal tests that confirm the functionality of one layer of abstraction. We should use the `unittest.mock` standard python library to make mock objects if one layer of unit tests requires interaction with objects from a different layer of abstraction. This ensures the tests are fast, and it decouples the pieces of code making test failures more meaningful as the failure will likely be contained in unit tests whereas one failure would propigate to cause cascading failures in integration tests.i
* We can write integration or smoke tests which attempt to run the code end-to-end. These should not be exhaustive and all such tests should take less than a few minutes to run total.
* Developers should be familiar with the `pytest` concepts of `fixtures` to make the setup for tests repeatable, `parametrize` to make a large number of variations on the same test, and `pytest.raises` to check that the correct type of errors are thrown when they should be.

## License
Copyright ©2022-2023. The Regents of the University of California (Regents). All Rights Reserved.

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.