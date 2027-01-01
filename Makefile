.PHONY: data analysis notebook clean

PYTHON ?= .venv/bin/python

data:
	$(PYTHON) scripts/download_data.py

analysis: data
	$(PYTHON) scripts/run_analysis.py

notebook:
	$(PYTHON) -m jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --output analysis.ipynb --ExecutePreprocessor.timeout=3600

clean:
	rm -rf figures/*.png results/*.csv results/*.json
