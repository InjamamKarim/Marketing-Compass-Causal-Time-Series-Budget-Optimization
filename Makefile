PYTHON ?= /opt/homebrew/bin/python3.11
PYTEST ?= /opt/homebrew/bin/pytest
MPLCONFIGDIR ?= /tmp/mpl_cache
BLAS_ENV := OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
JUPYTER_ENV := $(BLAS_ENV) MPLCONFIGDIR=$(MPLCONFIGDIR) JUPYTER_DATA_DIR=/tmp/jupyter_data JUPYTER_CONFIG_DIR=/tmp/jupyter_cfg JUPYTER_RUNTIME_DIR=/tmp/jupyter_rt IPYTHONDIR=/tmp/ipython

.PHONY: reproduce data pipeline notebooks one-pager test clean

reproduce: pipeline notebooks one-pager test
	@echo "Full Marketing Compass reproduction complete."

data:
	$(BLAS_ENV) $(PYTHON) -m src.data.generator

pipeline:
	$(BLAS_ENV) MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) -m src.pipeline

notebooks:
	$(PYTHON) scripts/build_notebooks.py
	$(BLAS_ENV) MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTHON) scripts/execute_notebooks.py

one-pager:
	$(PYTHON) scripts/render_one_pager.py

test:
	$(BLAS_ENV) MPLCONFIGDIR=$(MPLCONFIGDIR) $(PYTEST)

clean:
	rm -rf data/processed/* reports/* docs/figures/* docs/one_pager.pdf docs/one_pager.typ
