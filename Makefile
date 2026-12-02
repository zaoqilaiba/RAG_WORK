PYTHON := D:/ProgramFiles/anaconda3/envs/pytorch-gpu/python.exe

.PHONY: setup db-up db-down ingest index eval api all

setup:
	uv pip install --python $(PYTHON) .
	uv lock

db-up:
	docker compose up -d postgres

db-down:
	docker compose down

ingest:
	$(PYTHON) -m src.cli.main ingest

index:
	$(PYTHON) -m src.cli.main index

eval:
	$(PYTHON) -m src.cli.main eval

api:
	$(PYTHON) -m src.cli.main api

all:
	$(PYTHON) -m src.cli.main all
