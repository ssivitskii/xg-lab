# Весь пайплайн одной командой: make all (~3 ч 30 мин на CPU, данные ~260 МБ). Подробности шагов — в README.
PY := .venv/bin/python

.PHONY: all setup data report site check lint test e2e

all: data report site check

setup:
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -r requirements.txt
	cd web && npm ci && npx playwright install chromium

data:
	$(PY) src/load_shots.py
	$(PY) src/features.py

# таблицы и графики отчёта
report:
	$(PY) src/baseline.py
	$(PY) src/trees.py
	$(PY) src/plots.py
	$(PY) src/nets.py
	$(PY) src/improve.py --cv --test C
	$(PY) src/improve2.py --cv --final
	$(PY) src/improve3.py --cv --final
	$(PY) src/women.py

# данные сайта и сборка
site:
	$(PY) src/export_web.py
	$(PY) src/psxg.py
	cd web && npm run build

check: lint test e2e

lint:
	$(PY) -m ruff check src tests

test:
	$(PY) -m pytest -q tests
	cd web && npm test

e2e:
	cd web && npm run e2e
