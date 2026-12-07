.PHONY: install pipeline api test

install:
	pip install -r requirements.txt && pip install -e .

pipeline:          ## raw data -> models -> valuation -> pricing -> reports & dashboard data
	python -m crpe.pipeline

api:               ## start the scoring API on http://localhost:8000/docs
	uvicorn crpe.api:app --reload --app-dir src

test:
	pytest -q
